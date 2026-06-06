"""
Run runner and stage context manager.

The runner owns the RunContext, the set of active collectors, and the list of
StageRecords accumulated during a run. Workload plugins use it exclusively through
`runner.stage("name")`, which is the entire contract.

Sequence:

    ctx = RunContext.new(workload="rag", tier=Tier.TIER_0, output_dir=...,
                        capabilities=probe.available)
    with Run(ctx, collectors=[NvmlEnergyCollector, PsutilProcessCollector]) as run:
        with run.stage("embed", phase=Phase.ONLINE):
            do_embedding()
        with run.stage("decode", phase=Phase.ONLINE):
            generate_tokens()
    run.records  # -> list[StageRecord]

Collector activation is capability-gated: any collector whose `required` set is
not a subset of the run's available capabilities is skipped with a log line and
recorded in the manifest as unavailable. This is what makes the same runner
usable on a rented 4090 (which lacks DCGM and RAPL) and a lab A100 (which has
both) without any code changes.

Not thread-safe. One Run per profiled process. If a workload needs to profile
multiple worker processes, each spawns its own Run.
"""

from __future__ import annotations

import logging
import time
from contextlib import contextmanager
from typing import Iterator

from ..collectors.base import Collector
from .types import Phase, RunContext, StageRecord, Tier

log = logging.getLogger(__name__)


class Run:
    def __init__(self, ctx: RunContext, collectors: list[type[Collector]]):
        self.ctx = ctx
        self.records: list[StageRecord] = []
        self._active: list[Collector] = []
        self._disabled: list[tuple[str, str]] = []  # (collector name, reason)
        self._collector_classes = collectors
        self._repetition_counter: dict[str, int] = {}

    # ---- lifecycle ----

    def __enter__(self) -> "Run":
        for cls in self._collector_classes:
            missing = cls.required - self.ctx.capabilities
            if missing:
                reason = "missing capabilities: " + ", ".join(m.value for m in missing)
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
        for c in self._active:
            try:
                c.run_end()
            except Exception as e:  # noqa: BLE001
                log.warning("collector %s.run_end raised: %s", c.name, e)

    # ---- stage API (the workload's contract) ----

    @contextmanager
    def stage(self, name: str, phase: Phase = Phase.ONLINE) -> Iterator[StageRecord]:
        """The one line a workload author writes per stage.

        Yields the (in-progress) StageRecord so the workload can attach
        workload-specific metadata (KV cache size, model dims, batch size) via
        `record.metadata`. Do not modify schema fields from workload code; those
        belong to the collectors.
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


def make_run(*, workload: str, tier: Tier, output_dir: str,
             capabilities, collectors: list[type[Collector]],
             config_id: str = "default") -> Run:
    """Convenience constructor: builds the RunContext and returns a Run ready to
    use as a context manager. Prefer this over building RunContext manually in
    workload code.
    """
    ctx = RunContext.new(
        workload=workload,
        tier=tier,
        output_dir=output_dir,
        capabilities=capabilities,
        config_id=config_id,
    )
    return Run(ctx, collectors)
