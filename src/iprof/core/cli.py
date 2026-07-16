"""
Command-line interface for `iprof`.

Subcommands:
  - `iprof probe [--json]`: probe environment capabilities and print availability.
  - `iprof plugins`: list auto-discovered WorkloadPlugin implementations.
  - `iprof run <config.toml> [--force] [--tiers ...] [--dry-run]`: run a resumable sweep.
  - `iprof analyze <run_or_sweep_dir> [--json]`: summarize stages and telemetry.
  - `iprof validate [--output-dir ...]`: run built-in sanity checks on the harness.
"""

from __future__ import annotations

import argparse
import json
import sys
import tempfile
from pathlib import Path
from typing import Any, Optional, Sequence

from ..analysis import (
    attribute_bottleneck,
    build_resource_vector,
    place_on_roofline,
    rank_co_location_pairs,
    spec_from_manifest,
    summarize_kernels_by_stage,
)
from ..collectors import DEFAULT_TIER0_COLLECTORS
from ..schema import read_kernels, read_manifest, read_stages
from ..workloads import discover_plugins
from .config import expand_sweep_cells, load_sweep_config, parse_tier
from .probe import probe_environment
from .runner import make_run
from .sweep import run_sweep
from .types import Phase, Tier


def _cmd_probe(args: argparse.Namespace) -> int:
    result = probe_environment()
    if args.json:
        print(json.dumps(result.to_manifest_dict(), indent=2, sort_keys=True))
        return 0

    print("Available capabilities:")
    for cap in sorted(result.available, key=lambda c: c.value):
        print(f"  [OK] {cap.value}")

    print("\nUnavailable capabilities:")
    for cap, reason in sorted(result.reasons.items(), key=lambda kv: kv[0].value):
        print(f"  [--] {cap.value}: {reason}")
    return 0


def _cmd_plugins(args: argparse.Namespace) -> int:
    plugins = discover_plugins()
    if not plugins:
        print("No built-in workload plugins discovered in iprof.workloads.")
        return 0
    for name, cls in sorted(plugins.items()):
        inst = cls()
        stages = ", ".join(sp.name for sp in inst.declare_stages())
        print(f"{name}: {cls.description or '(no description)'}")
        print(f"  stages: {stages}")
    return 0


def _cmd_run(args: argparse.Namespace) -> int:
    cfg = load_sweep_config(args.config)
    tiers_override = [parse_tier(t) for t in args.tiers] if args.tiers else None
    cells = expand_sweep_cells(cfg)
    tiers = tuple(tiers_override) if tiers_override else cfg.tiers

    if args.dry_run:
        print(f"Workload: {cfg.workload} ({len(cells)} cells x {len(tiers)} tiers)")
        for cell in cells:
            for tier in tiers:
                print(f"  {cell.config_id} / {tier.name} -> {cell.params}")
        return 0

    summary = run_sweep(
        cfg,
        force=args.force,
        tiers_override=tiers_override,
    )
    print(
        f"Sweep finished: total={summary.total} executed={summary.executed} "
        f"skipped={summary.skipped} failed={summary.failed}"
    )
    if summary.errors:
        for key, err in summary.errors.items():
            print(f"  ERROR {key}: {err}", file=sys.stderr)
        return 1
    return 0


def _find_run_dirs(root: Path) -> list[Path]:
    if (root / "stages.parquet").is_file():
        return [root]
    return sorted(p.parent for p in root.rglob("stages.parquet"))


def _summarize_run_dir(run_dir: Path) -> dict[str, Any]:
    stages = read_stages(run_dir / "stages.parquet")
    manifest = (
        read_manifest(run_dir / "manifest.json")
        if (run_dir / "manifest.json").is_file()
        else {}
    )
    kernels = (
        read_kernels(run_dir / "kernels.parquet")
        if (run_dir / "kernels.parquet").is_file()
        else []
    )
    gpu_spec, pcie_peak_gb_s = spec_from_manifest(manifest)
    host_cores = int((manifest.get("host") or {}).get("cpu_logical_cores") or 8)
    kernels_by_stage = summarize_kernels_by_stage(kernels) if kernels else {}

    by_stage: dict[str, list[Any]] = {}
    for rec in stages:
        by_stage.setdefault(rec.stage, []).append(rec)

    stage_summaries: list[dict[str, Any]] = []
    vectors = []
    for stage_name, recs in by_stage.items():
        wall_ms = [r.wall_time_s * 1000.0 for r in recs]
        gpu_j = [r.gpu_energy_j for r in recs if r.gpu_energy_j is not None]
        cpu_s = [
            (r.cpu_user_s or 0.0) + (r.cpu_system_s or 0.0)
            for r in recs
            if r.cpu_user_s is not None or r.cpu_system_s is not None
        ]
        idle_s = [r.gpu_idle_time_s for r in recs if r.gpu_idle_time_s is not None]

        rep_rec = recs[0]
        roof = place_on_roofline(rep_rec, gpu_spec) if gpu_spec is not None else None
        vec = build_resource_vector(
            rep_rec,
            gpu=gpu_spec,
            roofline=roof,
            host_logical_cores=host_cores,
            pcie_peak_gb_s=pcie_peak_gb_s,
        )
        vectors.append(vec)
        stage_kernels = [k for k in kernels if k.stage == stage_name]
        kb = kernels_by_stage.get(stage_name)
        bneck = attribute_bottleneck(
            rep_rec,
            resource_scores=vec.values,
            roofline=roof,
            kernels=stage_kernels,
            kernel_breakdown=kb,
        )

        stage_summaries.append(
            {
                "stage": stage_name,
                "phase": rep_rec.phase.value,
                "count": len(recs),
                "mean_wall_ms": sum(wall_ms) / len(wall_ms),
                "mean_cpu_s": (sum(cpu_s) / len(cpu_s)) if cpu_s else None,
                "mean_gpu_energy_j": (sum(gpu_j) / len(gpu_j)) if gpu_j else None,
                "mean_gpu_idle_ms": (sum(idle_s) * 1000.0 / len(idle_s)) if idle_s else None,
                "bottleneck": bneck.label,
                "bottleneck_evidence": bneck.evidence,
                "roofline_regime": roof.regime if roof is not None else None,
                "kernel_shares": kb.share_by_class if kb is not None else None,
            }
        )

    top_pairs = rank_co_location_pairs(
        vectors,
        vram_capacity_bytes=gpu_spec.vram_bytes if gpu_spec is not None else None,
    )[:5]

    return {
        "run_dir": str(run_dir),
        "workload": manifest.get("workload"),
        "config_id": manifest.get("config_id"),
        "tier": (manifest.get("tier") or {}).get("name"),
        "stages": stage_summaries,
        "top_colocation_pairs": [
            {
                "stage_a": p.stage_a,
                "stage_b": p.stage_b,
                "admissible": p.admissible,
                "score": p.complementarity_score,
                "coverage": p.coverage,
                "predicted_slowdown": p.predicted_slowdown,
                "missing_dims": list(p.missing_dims),
            }
            for p in top_pairs
        ],
    }


def _cmd_analyze(args: argparse.Namespace) -> int:
    root = Path(args.path)
    run_dirs = _find_run_dirs(root)
    if not run_dirs:
        print(f"No stages.parquet found under {root}", file=sys.stderr)
        return 1

    reports = [_summarize_run_dir(d) for d in run_dirs]
    if args.json:
        print(json.dumps(reports, indent=2))
        return 0

    for rep in reports:
        print(
            f"Run: {rep['run_dir']} "
            f"(workload={rep['workload']} config={rep['config_id']} tier={rep['tier']})"
        )
        for st in rep["stages"]:
            parts = [
                f"  {st['stage']:<20} [{st['phase']:<7}] n={st['count']:<3} "
                f"wall={st['mean_wall_ms']:8.2f} ms"
            ]
            if st["mean_cpu_s"] is not None:
                parts.append(f"cpu={st['mean_cpu_s'] * 1000.0:7.2f} ms")
            if st["mean_gpu_energy_j"] is not None:
                parts.append(f"gpu_e={st['mean_gpu_energy_j']:6.3f} J")
            if st["mean_gpu_idle_ms"] is not None:
                parts.append(f"gpu_idle={st['mean_gpu_idle_ms']:7.2f} ms")
            print("  ".join(parts))
    return 0


def _cmd_validate(args: argparse.Namespace) -> int:
    """Quick CPU-safe validation check (full GPU validation suite arrives in Phase 6)."""
    probe = probe_environment()
    with tempfile.TemporaryDirectory() as tmp:
        out_dir = Path(args.output_dir) if args.output_dir else Path(tmp) / "validate_run"
        run = make_run(
            workload="validate_cpu",
            tier=Tier.TIER_0,
            output_dir=str(out_dir),
            probe=probe,
            collectors=DEFAULT_TIER0_COLLECTORS,
        )
        with run:
            with run.stage("cpu_busy_alloc", phase=Phase.ONLINE):
                buf = bytearray(16 * 1024 * 1024)
                acc = 0
                for i in range(1_000_000):
                    acc += i * i
                buf[0] = acc & 0xFF

        stages = read_stages(out_dir / "stages.parquet")
        assert len(stages) == 1
        rec = stages[0]
        ok = (
            rec.wall_time_s > 0
            and rec.cpu_user_s is not None
            and rec.cpu_user_s > 0
            and (out_dir / "manifest.json").is_file()
        )
        print(
            f"Validation {'PASSED' if ok else 'FAILED'}: "
            f"wall={rec.wall_time_s * 1000.0:.2f} ms, "
            f"cpu_user={(rec.cpu_user_s or 0.0) * 1000.0:.2f} ms, "
            f"active_collectors={run.active_collector_names}"
        )
        return 0 if ok else 1


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="iprof",
        description="Stage-level GPU profiling harness for multiplexed ML inference serving.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_probe = sub.add_parser("probe", help="Probe environment capabilities.")
    p_probe.add_argument("--json", action="store_true", help="Output JSON.")
    p_probe.set_defaults(func=_cmd_probe)

    p_plugins = sub.add_parser("plugins", help="List discovered workload plugins.")
    p_plugins.set_defaults(func=_cmd_plugins)

    p_run = sub.add_parser("run", help="Run a resumable sweep from a TOML config.")
    p_run.add_argument("config", help="Path to TOML sweep configuration file.")
    p_run.add_argument("--force", action="store_true", help="Re-run completed cells.")
    p_run.add_argument("--tiers", nargs="+", help="Override tiers (e.g. 0 1 or TIER_0 TIER_1).")
    p_run.add_argument("--dry-run", action="store_true", help="Print planned cells and exit.")
    p_run.set_defaults(func=_cmd_run)

    p_analyze = sub.add_parser("analyze", help="Summarize stages from a run or sweep directory.")
    p_analyze.add_argument("path", help="Path to a run directory or sweep root directory.")
    p_analyze.add_argument("--json", action="store_true", help="Output JSON.")
    p_analyze.set_defaults(func=_cmd_analyze)

    p_val = sub.add_parser("validate", help="Run harness sanity validation checks.")
    p_val.add_argument("--output-dir", default=None, help="Optional directory to keep artifacts.")
    p_val.set_defaults(func=_cmd_validate)

    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
