"""
Run runner and stage context manager.

The runner owns the RunContext, the set of active collectors, and the records
accumulated during a run. Workload plugins use it exclusively through
`runner.stage("name")`, which is the entire contract.

Sequence:

    probe = probe_environment()
    run = make_run(
        workload="rag",
        tier=Tier.TIER_0,
        output_dir="/tmp/run",
        probe=probe,
        collectors=[NvidiaEnergyCollector, PsutilProcessCollector],
    )
    with run:
        with run.stage("embed", phase=Phase.ONLINE):
            do_embedding()
        with run.stage("decode", phase=Phase.ONLINE):
            generate_tokens()

Collector activation is gated twice:
  1. Tier gate: a collector with `min_tier > ctx.tier` is skipped so a Tier 0 run
     can never accidentally turn on Tier 1 CUPTI tracing or Tier 2 Nsight Compute.
  2. Capability gate: any collector whose `required` set is not a subset of
     `ctx.capabilities` is skipped and recorded in `manifest.json`.

On `Run.__exit__`, the runner tears down collectors, harvests child records
(kernels, transfers, timeseries, gaps), and flushes `manifest.json` and Parquet
tables into `ctx.output_dir`.

Not thread-safe. One Run per profiled process. If a workload needs to profile
multiple worker processes, each spawns its own Run.
"""

from __future__ import annotations

import logging
import time
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Iterator, Optional

from ..collectors.base import Collector
from ..schema.manifest import build_manifest, utc_now_iso, write_manifest
from ..schema.parquet import (
    write_gaps,
    write_kernels,
    write_stages,
    write_timeseries,
    write_transfers,
)
from .probe import ProbeResult
from .types import (
    Capability,
    GapRecord,
    KernelRecord,
    Phase,
    RunContext,
    StageRecord,
    Tier,
    TimeseriesSample,
    TransferRecord,
)

log = logging.getLogger(__name__)


class Run:
    def __init__(
        self,
        ctx: RunContext,
        collectors: list[type[Collector]],
        *,
        write_artifacts: bool = True,
    ):
        self.ctx = ctx
        self.records: list[StageRecord] = []
        self.kernels: list[KernelRecord] = []
        self.transfers: list[TransferRecord] = []
        self.timeseries: list[TimeseriesSample] = []
        self.gaps: list[GapRecord] = []
        self.manifest: Optional[dict[str, Any]] = None
        self._active: list[Collector] = []
        self._disabled: list[tuple[str, str]] = []  # (collector name, reason)
        self._collector_classes = collectors
        self._repetition_counter: dict[str, int] = {}
        self._write_artifacts = write_artifacts
        self._start_utc: str = ""
        self._end_utc: str = ""

    # ---- lifecycle ----

    def __enter__(self) -> "Run":
        self._start_utc = utc_now_iso()
        for cls in self._collector_classes:
            # 1) Tier gate: never activate a higher-tier collector in a lower-tier run.
            if cls.min_tier.value > self.ctx.tier.value:
                reason = (
                    f"requires tier >= {cls.min_tier.name} "
                    f"(run tier is {self.ctx.tier.name})"
                )
                self._disabled.append((cls.name, reason))
                log.info("collector %s disabled: %s", cls.name, reason)
                continue

            # 2) Capability gate.
            missing = cls.required - self.ctx.capabilities
            if missing:
                missing_sorted = ", ".join(sorted(m.value for m in missing))
                reason = f"missing capabilities: {missing_sorted}"
                self._disabled.append((cls.name, reason))
                log.info("collector %s disabled: %s", cls.name, reason)
                continue

            try:
                inst = cls(self.ctx)
                inst.run_start()
            except Exception as e:  # noqa: BLE001
                self._disabled.append((cls.name, f"run_start raised: {e}"))
                log.warning("collector %s failed to start: %s", cls.name, e)
                continue
            self._active.append(inst)
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        for c in reversed(self._active):
            try:
                c.run_end()
            except Exception as e:  # noqa: BLE001
                log.warning("collector %s.run_end raised: %s", c.name, e)

        # Harvest child records emitted by active collectors.
        for c in self._active:
            try:
                self.kernels.extend(c.collect_kernels())
                self.transfers.extend(c.collect_transfers())
                self.timeseries.extend(c.collect_timeseries())
                self.gaps.extend(c.collect_gaps())
            except Exception as e:  # noqa: BLE001
                log.warning("collector %s child harvest raised: %s", c.name, e)

        self._end_utc = utc_now_iso()

        if self._write_artifacts:
            self._flush_artifacts()

    def _flush_artifacts(self) -> None:
        out = Path(self.ctx.output_dir)
        out.mkdir(parents=True, exist_ok=True)
        (out / "raw").mkdir(exist_ok=True)

        artifacts: dict[str, str] = {}

        write_stages(self.records, out / "stages.parquet")
        artifacts["stages"] = "stages.parquet"

        if self.kernels:
            write_kernels(self.kernels, out / "kernels.parquet")
            artifacts["kernels"] = "kernels.parquet"

        if self.transfers:
            write_transfers(self.transfers, out / "transfers.parquet")
            artifacts["transfers"] = "transfers.parquet"

        if self.timeseries:
            write_timeseries(self.timeseries, out / "timeseries.parquet")
            artifacts["timeseries"] = "timeseries.parquet"

        if self.gaps:
            write_gaps(self.gaps, out / "gaps.parquet")
            artifacts["gaps"] = "gaps.parquet"

        self.manifest = build_manifest(
            self.ctx,
            active_collectors=self.active_collector_names,
            disabled_collectors=self.disabled_collectors,
            artifacts=artifacts,
            start_utc=self._start_utc,
            end_utc=self._end_utc,
            stage_count=len(self.records),
        )
        write_manifest(self.manifest, out / "manifest.json")

    # ---- stage API (the workload's contract) ----

    @contextmanager
    def stage(self, name: str, phase: Phase = Phase.ONLINE) -> Iterator[StageRecord]:
        """The one line a workload author writes per stage.

        Yields the (in-progress) StageRecord so the workload can attach
        workload-specific fields (batch_size, input_tokens, output_tokens,
        gpu_kv_cache_bytes) or free-form metadata via `record.metadata`.
        """
        rep = self._repetition_counter.get(name, 0)
        self._repetition_counter[name] = rep + 1

        record = StageRecord(
            run_id=self.ctx.run_id,
            config_id=self.ctx.config_id,
            workload=self.ctx.workload,
            stage=name,
            phase=phase,
            repetition=rep,
            tier=self.ctx.tier,
            start_ns=0,  # filled in below
            end_ns=0,
            wall_time_s=0.0,
        )

        # Start collectors. If one raises here we still want the others to have
        # a chance; log and continue.
        for c in self._active:
            try:
                c.stage_start(name)
            except Exception as e:  # noqa: BLE001
                log.warning("collector %s.stage_start raised on %s: %s", c.name, name, e)

        record.start_ns = time.monotonic_ns()
        try:
            yield record
        finally:
            record.end_ns = time.monotonic_ns()
            record.wall_time_s = (record.end_ns - record.start_ns) / 1e9

            # End collectors in reverse start order (LIFO) so any teardown
            # dependencies are respected. Any raise here is logged and swallowed;
            # the record is still added with whatever fields were populated,
            # because a partial record is more useful than none.
            for c in reversed(self._active):
                try:
                    c.stage_end(name, record)
                except Exception as e:  # noqa: BLE001
                    log.warning("collector %s.stage_end raised on %s: %s",
                                c.name, name, e)

            self.records.append(record)

    # ---- introspection ----

    @property
    def disabled_collectors(self) -> list[tuple[str, str]]:
        """Collectors that were requested but not activated, with reasons."""
        return list(self._disabled)

    @property
    def active_collector_names(self) -> list[str]:
        return [c.name for c in self._active]


def make_run(
    *,
    workload: str,
    tier: Tier,
    output_dir: str,
    collectors: list[type[Collector]],
    probe: Optional[ProbeResult] = None,
    capabilities: Optional[set[Capability]] = None,
    config_id: str = "default",
    config_hash: str = "",
    page_cache_state: str = "unknown",
    sharing_mode: str = "solo",
    extra_manifest: Optional[dict[str, Any]] = None,
    write_artifacts: bool = True,
) -> Run:
    """Convenience constructor: builds the RunContext and returns a Run ready to
    use as a context manager. Prefer passing `probe=probe` so both available
    capabilities and absence reasons land in `manifest.json`.
    """
    if probe is not None:
        caps = set(probe.available)
        reasons = dict(probe.reasons)
    elif capabilities is not None:
        caps = set(capabilities)
        reasons = {}
    else:
        raise ValueError("make_run requires either `probe` or `capabilities`")

    ctx = RunContext.new(
        workload=workload,
        tier=tier,
        output_dir=output_dir,
        capabilities=caps,
        capability_reasons=reasons,
        config_id=config_id,
        config_hash=config_hash,
        page_cache_state=page_cache_state,
        sharing_mode=sharing_mode,
        extra_manifest=extra_manifest,
    )
    return Run(ctx, collectors, write_artifacts=write_artifacts)
