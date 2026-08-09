"""
Dual-process synchronized co-location experiment runner (Design Doc Section 6.13, M7).

Tests Hypothesis H5 and Hypothesis H6 end-to-end:
  1. Runs Tenant A solo and Tenant B solo to establish baseline latency
     distributions (mean, p50, p95, p99) and throughput.
  2. Builds 8-axis `ResourceVector`s from the solo runs and records the linear
     vector model's `predicted_slowdown`, `complementarity_score`, `coverage`,
     and `missing_dims` BEFORE co-located execution begins.
  3. Launches two `spawn`-isolated worker processes synchronized via a
     `multiprocessing.Barrier(2)` under the selected GPU sharing mode
     (`time_slicing`, `mps`, or `mig`), each writing its own `iprof` run
     directory (`coloc_a/`, `coloc_b/`).
  4. Computes per-tenant slowdown (`co_located_mean / solo_mean`), p95/p99 tail
     latency inflation, normalized aggregate throughput gain, and the H6
     prediction gap (`actual_max_slowdown - predicted_slowdown`), saving
     `colocation_report.json`.
"""

from __future__ import annotations

import json
import math
import multiprocessing as mp
import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Optional, Sequence

from ..analysis import (
    PairScore,
    build_resource_vector,
    score_pair,
    spec_from_manifest,
)
from ..schema import read_manifest, read_stages
from ..workloads import load_plugin
from .config import parse_tier
from .probe import probe_environment
from .runner import make_run
from .sweep import collectors_for_tier
from .types import Phase, StageRecord, Tier

try:
    import tomllib
except ModuleNotFoundError:  # pragma: no cover
    import tomli as tomllib  # type: ignore[no-redef]


VALID_SHARING_MODES = ("time_slicing", "mps", "mig")


@dataclass(frozen=True)
class TenantSpec:
    tenant_id: str
    workload: str
    params: dict[str, Any] = field(default_factory=dict)
    repetitions: int = 5
    focus_stage: Optional[str] = None
    mig_device: Optional[str] = None


@dataclass(frozen=True)
class ColocationConfig:
    output_dir: str
    tenant_a: TenantSpec
    tenant_b: TenantSpec
    sharing_mode: str = "time_slicing"
    tier: Tier = Tier.TIER_0
    page_cache_state: str = "warm"
    mps_pipe_dir: str = "/tmp/nvidia-mps"


@dataclass(frozen=True)
class LatencyStats:
    stage_label: str
    count: int
    mean_ms: float
    p50_ms: float
    p95_ms: float
    p99_ms: float
    throughput_rps: float


@dataclass(frozen=True)
class TenantComparison:
    tenant_id: str
    solo: LatencyStats
    colocated: LatencyStats
    slowdown_mean: float
    slowdown_p95: float
    slowdown_p99: float
    throughput_ratio: float     # coloc_rps / solo_rps


@dataclass(frozen=True)
class ColocationReport:
    sharing_mode: str
    tier: str
    tenant_a: TenantComparison
    tenant_b: TenantComparison
    aggregate_throughput_gain: float     # throughput_ratio_a + throughput_ratio_b (2.0 = ideal)
    predicted_slowdown: Optional[float]
    actual_max_slowdown: float
    h6_prediction_gap: Optional[float]   # actual_max_slowdown - predicted_slowdown
    complementarity_score: Optional[float]
    coverage: Optional[float]
    missing_dims: tuple[str, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        def _stats(s: LatencyStats) -> dict[str, Any]:
            return {
                "stage_label": s.stage_label,
                "count": s.count,
                "mean_ms": s.mean_ms,
                "p50_ms": s.p50_ms,
                "p95_ms": s.p95_ms,
                "p99_ms": s.p99_ms,
                "throughput_rps": s.throughput_rps,
            }

        def _tenant(t: TenantComparison) -> dict[str, Any]:
            return {
                "tenant_id": t.tenant_id,
                "solo": _stats(t.solo),
                "colocated": _stats(t.colocated),
                "slowdown_mean": t.slowdown_mean,
                "slowdown_p95": t.slowdown_p95,
                "slowdown_p99": t.slowdown_p99,
                "throughput_ratio": t.throughput_ratio,
            }

        return {
            "sharing_mode": self.sharing_mode,
            "tier": self.tier,
            "tenant_a": _tenant(self.tenant_a),
            "tenant_b": _tenant(self.tenant_b),
            "aggregate_throughput_gain": self.aggregate_throughput_gain,
            "predicted_slowdown": self.predicted_slowdown,
            "actual_max_slowdown": self.actual_max_slowdown,
            "h6_prediction_gap": self.h6_prediction_gap,
            "complementarity_score": self.complementarity_score,
            "coverage": self.coverage,
            "missing_dims": list(self.missing_dims),
        }

    def format_text(self) -> str:
        lines = [
            f"iprof Co-location Report (mode={self.sharing_mode}, tier={self.tier})",
            f"  Aggregate throughput gain: {self.aggregate_throughput_gain:.2f}x (2.00x = ideal)",
        ]
        if self.predicted_slowdown is not None:
            gap_str = (
                f"{self.h6_prediction_gap:+.2f}x"
                if self.h6_prediction_gap is not None
                else "n/a"
            )
            lines.append(
                f"  Predicted slowdown: {self.predicted_slowdown:.2f}x | "
                f"Actual max slowdown: {self.actual_max_slowdown:.2f}x | "
                f"H6 gap: {gap_str}"
            )
        if self.complementarity_score is not None:
            lines.append(
                f"  Pre-run complementarity: {self.complementarity_score:.3f} "
                f"(coverage={(self.coverage or 0.0):.0%}, missing={list(self.missing_dims)})"
            )
        for t in (self.tenant_a, self.tenant_b):
            lines.append(
                f"  Tenant {t.tenant_id} ({t.solo.stage_label}): "
                f"solo mean={t.solo.mean_ms:.2f} ms (p95={t.solo.p95_ms:.2f}, p99={t.solo.p99_ms:.2f}) -> "
                f"coloc mean={t.colocated.mean_ms:.2f} ms (p95={t.colocated.p95_ms:.2f}, p99={t.colocated.p99_ms:.2f}) | "
                f"slowdown={t.slowdown_mean:.2f}x"
            )
        return "\n".join(lines)


# ---------------------------------------------------------------------------
# Pure statistical & evaluation helpers
# ---------------------------------------------------------------------------

def percentile(values: Sequence[float], pct: float) -> float:
    """Linear-interpolated percentile in `[0, 100]` over a non-empty sequence."""
    if not values:
        raise ValueError("percentile requires at least one value")
    ordered = sorted(float(v) for v in values)
    if len(ordered) == 1:
        return ordered[0]
    rank = (pct / 100.0) * (len(ordered) - 1)
    lo = int(math.floor(rank))
    hi = int(math.ceil(rank))
    frac = rank - lo
    return ordered[lo] * (1.0 - frac) + ordered[hi] * frac


def summarize_tenant_latencies(
    stages: Sequence[StageRecord],
    *,
    focus_stage: Optional[str] = None,
) -> LatencyStats:
    """Compute mean/p50/p95/p99 latency (ms) and throughput (req/s) from StageRecords."""
    if focus_stage is not None:
        matched = [r for r in stages if r.stage == focus_stage]
        durations_s = [r.wall_time_s for r in matched]
        label = focus_stage
    else:
        # Group online stages by repetition index to get end-to-end per-request latency.
        online = [r for r in stages if r.phase is Phase.ONLINE]
        by_rep: dict[int, float] = {}
        for r in online:
            by_rep[r.repetition] = by_rep.get(r.repetition, 0.0) + r.wall_time_s
        durations_s = [by_rep[k] for k in sorted(by_rep)]
        label = "online_total"

    if not durations_s:
        raise ValueError(f"no stages matched for latency summary (focus_stage={focus_stage!r})")

    ms = [d * 1000.0 for d in durations_s]
    mean_s = sum(durations_s) / len(durations_s)
    return LatencyStats(
        stage_label=label,
        count=len(ms),
        mean_ms=mean_s * 1000.0,
        p50_ms=percentile(ms, 50.0),
        p95_ms=percentile(ms, 95.0),
        p99_ms=percentile(ms, 99.0),
        throughput_rps=(1.0 / mean_s) if mean_s > 0 else 0.0,
    )


def evaluate_colocation(
    *,
    sharing_mode: str,
    tier: Tier,
    tenant_a_id: str,
    solo_a: LatencyStats,
    coloc_a: LatencyStats,
    tenant_b_id: str,
    solo_b: LatencyStats,
    coloc_b: LatencyStats,
    pair_prediction: Optional[PairScore] = None,
) -> ColocationReport:
    """Compute per-tenant slowdowns, tail-latency inflation, and H6 prediction gap."""
    def _ratio(num: float, den: float) -> float:
        return (num / den) if den > 0 else 1.0

    cmp_a = TenantComparison(
        tenant_id=tenant_a_id,
        solo=solo_a,
        colocated=coloc_a,
        slowdown_mean=_ratio(coloc_a.mean_ms, solo_a.mean_ms),
        slowdown_p95=_ratio(coloc_a.p95_ms, solo_a.p95_ms),
        slowdown_p99=_ratio(coloc_a.p99_ms, solo_a.p99_ms),
        throughput_ratio=_ratio(coloc_a.throughput_rps, solo_a.throughput_rps),
    )
    cmp_b = TenantComparison(
        tenant_id=tenant_b_id,
        solo=solo_b,
        colocated=coloc_b,
        slowdown_mean=_ratio(coloc_b.mean_ms, solo_b.mean_ms),
        slowdown_p95=_ratio(coloc_b.p95_ms, solo_b.p95_ms),
        slowdown_p99=_ratio(coloc_b.p99_ms, solo_b.p99_ms),
        throughput_ratio=_ratio(coloc_b.throughput_rps, solo_b.throughput_rps),
    )

    agg_gain = cmp_a.throughput_ratio + cmp_b.throughput_ratio
    actual_max = max(cmp_a.slowdown_mean, cmp_b.slowdown_mean)
    pred = pair_prediction.predicted_slowdown if pair_prediction is not None else None
    gap = (actual_max - pred) if pred is not None else None

    return ColocationReport(
        sharing_mode=sharing_mode,
        tier=tier.name,
        tenant_a=cmp_a,
        tenant_b=cmp_b,
        aggregate_throughput_gain=agg_gain,
        predicted_slowdown=pred,
        actual_max_slowdown=actual_max,
        h6_prediction_gap=gap,
        complementarity_score=(
            pair_prediction.complementarity_score if pair_prediction is not None else None
        ),
        coverage=pair_prediction.coverage if pair_prediction is not None else None,
        missing_dims=pair_prediction.missing_dims if pair_prediction is not None else (),
    )


# ---------------------------------------------------------------------------
# TOML config loading
# ---------------------------------------------------------------------------

def load_colocation_config(path: Path | str) -> ColocationConfig:
    raw = tomllib.loads(Path(path).read_text(encoding="utf-8"))
    sharing_mode = str(raw.get("sharing_mode", "time_slicing"))
    if sharing_mode not in VALID_SHARING_MODES:
        raise ValueError(
            f"invalid sharing_mode {sharing_mode!r}; expected one of {VALID_SHARING_MODES}"
        )

    def _parse_tenant(key: str, default_id: str) -> TenantSpec:
        tbl = raw.get(key)
        if not isinstance(tbl, dict) or not tbl.get("workload"):
            raise ValueError(f"colocation config requires [{key}] with 'workload'")
        return TenantSpec(
            tenant_id=str(tbl.get("tenant_id", default_id)),
            workload=str(tbl["workload"]),
            params=dict(tbl.get("params") or {}),
            repetitions=int(tbl.get("repetitions", 5)),
            focus_stage=tbl.get("focus_stage"),
            mig_device=tbl.get("mig_device"),
        )

    return ColocationConfig(
        output_dir=str(raw["output_dir"]),
        tenant_a=_parse_tenant("tenant_a", "tenant_a"),
        tenant_b=_parse_tenant("tenant_b", "tenant_b"),
        sharing_mode=sharing_mode,
        tier=parse_tier(raw.get("tier", 0)),
        page_cache_state=str(raw.get("page_cache_state", "warm")),
        mps_pipe_dir=str(raw.get("mps_pipe_dir", "/tmp/nvidia-mps")),
    )


# ---------------------------------------------------------------------------
# Spawn-safe worker entrypoint & orchestrator
# ---------------------------------------------------------------------------

def _tenant_worker(
    spec_dict: dict[str, Any],
    out_dir: str,
    tier_value: int,
    sharing_mode: str,
    page_cache_state: str,
    mps_pipe_dir: str,
    barrier: Any,
    error_queue: Any,
) -> None:
    """Runs one tenant inside an isolated spawned process."""
    try:
        if sharing_mode == "mps":
            os.environ["CUDA_MPS_PIPE_DIRECTORY"] = mps_pipe_dir
        elif sharing_mode == "mig" and spec_dict.get("mig_device"):
            os.environ["CUDA_VISIBLE_DEVICES"] = str(spec_dict["mig_device"])

        tier = Tier(tier_value)
        probe = probe_environment()
        plugin = load_plugin(spec_dict["workload"])
        validated = plugin.validate_config(spec_dict.get("params") or {})

        run = make_run(
            workload=plugin.name or spec_dict["workload"],
            tier=tier,
            output_dir=out_dir,
            probe=probe,
            collectors=collectors_for_tier(tier),
            config_id=spec_dict["tenant_id"],
            page_cache_state=page_cache_state,
            sharing_mode=sharing_mode,
            extra_manifest={"tenant_id": spec_dict["tenant_id"], "params": validated},
        )
        try:
            with run:
                plugin.setup(validated, run)
                batch = plugin.make_request_batch(validated)
                if barrier is not None:
                    barrier.wait(timeout=120)
                for _ in range(int(spec_dict["repetitions"])):
                    plugin.run(batch, run)
        finally:
            plugin.teardown()
    except Exception as e:  # noqa: BLE001
        if error_queue is not None:
            error_queue.put((spec_dict.get("tenant_id", "unknown"), repr(e)))
        raise


def _spec_to_dict(spec: TenantSpec) -> dict[str, Any]:
    return {
        "tenant_id": spec.tenant_id,
        "workload": spec.workload,
        "params": dict(spec.params),
        "repetitions": spec.repetitions,
        "focus_stage": spec.focus_stage,
        "mig_device": spec.mig_device,
    }


def _pick_representative_stage(
    stages: Sequence[StageRecord],
    focus_stage: Optional[str],
) -> StageRecord:
    if focus_stage is not None:
        for r in stages:
            if r.stage == focus_stage:
                return r
    for r in stages:
        if r.phase is Phase.ONLINE:
            return r
    return stages[0]


def run_colocation_experiment(cfg: ColocationConfig) -> ColocationReport:
    """Execute solo baselines, record pre-run prediction, run dual-process co-location."""
    root = Path(cfg.output_dir)
    root.mkdir(parents=True, exist_ok=True)
    ctx = mp.get_context("spawn")

    solo_a_dir = root / "solo_a"
    solo_b_dir = root / "solo_b"
    coloc_a_dir = root / "coloc_a"
    coloc_b_dir = root / "coloc_b"

    def _run_solo(spec: TenantSpec, out_dir: Path) -> None:
        err_q = ctx.Queue()
        p = ctx.Process(
            target=_tenant_worker,
            args=(
                _spec_to_dict(spec),
                str(out_dir),
                cfg.tier.value,
                "solo",
                cfg.page_cache_state,
                cfg.mps_pipe_dir,
                None,
                err_q,
            ),
        )
        p.start()
        p.join()
        if p.exitcode != 0:
            err = err_q.get() if not err_q.empty() else f"exitcode={p.exitcode}"
            raise RuntimeError(f"solo run failed for {spec.tenant_id}: {err}")

    # 1. Solo baselines
    _run_solo(cfg.tenant_a, solo_a_dir)
    _run_solo(cfg.tenant_b, solo_b_dir)

    solo_a_stages = read_stages(solo_a_dir / "stages.parquet")
    solo_b_stages = read_stages(solo_b_dir / "stages.parquet")
    manifest_a = read_manifest(solo_a_dir / "manifest.json")
    gpu_spec, pcie_peak = spec_from_manifest(manifest_a)
    host_cores = int((manifest_a.get("host") or {}).get("cpu_logical_cores") or 8)

    # 2. Pre-run complementarity prediction from solo vectors (before co-location!)
    rep_a = _pick_representative_stage(solo_a_stages, cfg.tenant_a.focus_stage)
    rep_b = _pick_representative_stage(solo_b_stages, cfg.tenant_b.focus_stage)
    vec_a = build_resource_vector(
        rep_a, gpu=gpu_spec, host_logical_cores=host_cores, pcie_peak_gb_s=pcie_peak
    )
    vec_b = build_resource_vector(
        rep_b, gpu=gpu_spec, host_logical_cores=host_cores, pcie_peak_gb_s=pcie_peak
    )
    prediction = score_pair(
        vec_a,
        vec_b,
        vram_capacity_bytes=gpu_spec.vram_bytes if gpu_spec is not None else None,
    )

    # 3. Synchronized dual-process co-located execution
    barrier = ctx.Barrier(2)
    err_q = ctx.Queue()
    proc_a = ctx.Process(
        target=_tenant_worker,
        args=(
            _spec_to_dict(cfg.tenant_a),
            str(coloc_a_dir),
            cfg.tier.value,
            cfg.sharing_mode,
            cfg.page_cache_state,
            cfg.mps_pipe_dir,
            barrier,
            err_q,
        ),
    )
    proc_b = ctx.Process(
        target=_tenant_worker,
        args=(
            _spec_to_dict(cfg.tenant_b),
            str(coloc_b_dir),
            cfg.tier.value,
            cfg.sharing_mode,
            cfg.page_cache_state,
            cfg.mps_pipe_dir,
            barrier,
            err_q,
        ),
    )
    proc_a.start()
    proc_b.start()
    proc_a.join()
    proc_b.join()

    if proc_a.exitcode != 0 or proc_b.exitcode != 0:
        errs = []
        while not err_q.empty():
            errs.append(err_q.get())
        raise RuntimeError(
            f"co-location worker failed (a={proc_a.exitcode}, b={proc_b.exitcode}): {errs}"
        )

    coloc_a_stages = read_stages(coloc_a_dir / "stages.parquet")
    coloc_b_stages = read_stages(coloc_b_dir / "stages.parquet")

    # 4. Evaluate slowdowns, tail latency, and Hypothesis H6 prediction gap
    report = evaluate_colocation(
        sharing_mode=cfg.sharing_mode,
        tier=cfg.tier,
        tenant_a_id=cfg.tenant_a.tenant_id,
        solo_a=summarize_tenant_latencies(solo_a_stages, focus_stage=cfg.tenant_a.focus_stage),
        coloc_a=summarize_tenant_latencies(coloc_a_stages, focus_stage=cfg.tenant_a.focus_stage),
        tenant_b_id=cfg.tenant_b.tenant_id,
        solo_b=summarize_tenant_latencies(solo_b_stages, focus_stage=cfg.tenant_b.focus_stage),
        coloc_b=summarize_tenant_latencies(coloc_b_stages, focus_stage=cfg.tenant_b.focus_stage),
        pair_prediction=prediction,
    )

    report_path = root / "colocation_report.json"
    report_path.write_text(
        json.dumps(report.to_dict(), indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    return report
