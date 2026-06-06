"""
Collector interface.

A collector measures one resource. It sees each stage begin and end, and it writes
its fields into the StageRecord being built. Nothing else.

Two kinds of collector:

  IntervalCollector: reads a cumulative counter at start and end, differences it.
                     Used for energy (NVML joule counter), CPU time (psutil),
                     bytes I/O (/proc/pid/io), etc. Zero background work.
  SamplingCollector: runs a background thread reading counters at a fixed interval,
                     writes a timeseries file, and on stage_end computes stats over
                     the samples that fell inside the stage. Used for power, clocks,
                     throttle flags, PCIe throughput.

Both share the Collector ABC below. The `required` classvar declares which
capabilities the collector needs; if any are absent from the RunContext, the
CollectorRunner never instantiates the collector and records the reason.
"""

from __future__ import annotations

import abc
from typing import ClassVar

from ..core.types import Capability, RunContext, StageRecord


class Collector(abc.ABC):
    """Base for all collectors.

    Concrete subclasses declare their capability requirements and implement the
    four lifecycle methods. The base class is deliberately not a threading base;
    sampling collectors add their own thread machinery (see SamplingCollector).
    """

    # Which capabilities from core.probe must be available for this collector to
    # run. If the intersection with the run's capabilities is not equal to
    # `required`, the runner skips this collector.
    required: ClassVar[frozenset[Capability]] = frozenset()

    # Short stable name used in manifest logs and error messages. Not for
    # user-facing display.
    name: ClassVar[str] = ""

    def __init__(self, ctx: RunContext) -> None:
        self.ctx = ctx

    # ---- lifecycle ----

    def run_start(self) -> None:
        """Called once at the beginning of a run, before any stage.
        Init handles, warm up counters, allocate buffers. May raise; the runner
        catches and disables the collector with the exception as reason.
        """

    def stage_start(self, stage: str) -> None:
        """Called at the start of every stage. Read cumulative counters and stash
        them for the difference computed in stage_end.
        """

    @abc.abstractmethod
    def stage_end(self, stage: str, record: StageRecord) -> None:
        """Called at the end of every stage. Compute the difference and write into
        `record`. Only touch fields this collector is responsible for.

        Idempotent per (stage, repetition): the runner may call stage_end at most
        once per matching stage_start.
        """

    def run_end(self) -> None:
        """Called once at run end. Flush any buffered timeseries, release handles."""


class IntervalCollector(Collector):
    """Convenience base for collectors that read a cumulative counter.

    Subclass and implement `_snapshot()` to return the current cumulative value(s).
    stage_start stores the snapshot; stage_end differences and writes into the
    record.
    """

    def __init__(self, ctx: RunContext) -> None:
        super().__init__(ctx)
        self._start_snapshot: object | None = None

    @abc.abstractmethod
    def _snapshot(self) -> object:
        """Return the current cumulative values as any comparable object.
        Convention: return a dataclass or tuple; keep it small.
        """

    def stage_start(self, stage: str) -> None:
        self._start_snapshot = self._snapshot()

    def stage_end(self, stage: str, record: StageRecord) -> None:
        if self._start_snapshot is None:
            # Runner mis-sequenced calls; skip rather than corrupt the record.
            return
        end_snap = self._snapshot()
        self._write_delta(record, self._start_snapshot, end_snap)
        self._start_snapshot = None

    @abc.abstractmethod
    def _write_delta(self, record: StageRecord, start: object, end: object) -> None:
        """Write (end - start) into the appropriate fields of `record`."""
