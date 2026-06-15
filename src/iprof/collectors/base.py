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
import logging
import threading
import time
from dataclasses import dataclass
from typing import ClassVar

from ..core.types import (
    Capability,
    GapRecord,
    KernelRecord,
    RunContext,
    StageRecord,
    Tier,
    TimeseriesSample,
    TransferRecord,
)

log = logging.getLogger(__name__)


class Collector(abc.ABC):
    """Base for all collectors.

    Concrete subclasses declare their capability requirements, minimum fidelity
    tier, and implement the four lifecycle methods. The base class is deliberately
    not a threading base; sampling collectors add their own thread machinery (see
    SamplingCollector).
    """

    # Which capabilities from core.probe must be available for this collector to
    # run. If the intersection with the run's capabilities is not equal to
    # `required`, the runner skips this collector.
    required: ClassVar[frozenset[Capability]] = frozenset()

    # Minimum fidelity tier required to activate this collector. Guarantees a
    # Tier 0 run can never accidentally enable Tier 1 (CUPTI) or Tier 2 (ncu)
    # collectors and contaminate headline timing/energy numbers.
    min_tier: ClassVar[Tier] = Tier.TIER_0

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

    # ---- child record emission hooks (harvested by Run on __exit__) ----

    def collect_kernels(self) -> list[KernelRecord]:
        return []

    def collect_transfers(self) -> list[TransferRecord]:
        return []

    def collect_timeseries(self) -> list[TimeseriesSample]:
        return []

    def collect_gaps(self) -> list[GapRecord]:
        return []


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


@dataclass
class SamplePoint:
    """One timestamped bag of numeric metric readings from a SamplingCollector."""
    timestamp_ns: int
    metrics: dict[str, float]
    stage: str | None = None
    repetition: int | None = None


class SamplingCollector(Collector):
    """Base for background-polling collectors (power, clocks, throttle, active cores).

    A daemon thread polls `_sample()` every `interval_s` seconds and buffers
    `SamplePoint` instances. On `stage_end`, the collector selects all samples
    whose monotonic timestamp falls inside `[record.start_ns, record.end_ns]`.

    Short-stage rule:
      If zero samples fall inside `[start_ns, end_ns]` (for example a 2 ms
      tokenization stage under a 20 ms sampling interval), `_aggregate_samples`
      is NOT called and every sampled field on `record` remains `None` (never
      `0`). The collector records `0` in `record.metadata[f"{name}_sample_count"]`
      and updates `record.sample_count` so downstream analysis knows the sample
      confidence explicitly.
    """

    default_interval_s: ClassVar[float] = 0.02  # 20 ms

    def __init__(self, ctx: RunContext, interval_s: float | None = None) -> None:
        super().__init__(ctx)
        self._interval_s = (
            float(interval_s) if interval_s is not None else self.default_interval_s
        )
        self._lock = threading.Lock()
        self._samples: list[SamplePoint] = []
        self._stop_event = threading.Event()
        self._thread: threading.Thread | None = None

    @abc.abstractmethod
    def _sample(self) -> dict[str, float]:
        """Take one non-blocking reading and return `{metric_name: float_value}`."""

    @abc.abstractmethod
    def _aggregate_samples(
        self,
        record: StageRecord,
        window: list[SamplePoint],
    ) -> None:
        """Summarize non-empty `window` samples into `record` fields.

        Guaranteed `len(window) > 0`. Must not overwrite fields with 0 when a
        specific metric key is absent from all points in `window`.
        """

    def sample_now(self) -> SamplePoint | None:
        """Take a single sample synchronously and append it to the buffer.

        Called by the background loop and useful in deterministic unit tests.
        """
        ts = time.monotonic_ns()
        try:
            metrics = self._sample()
        except Exception as e:  # noqa: BLE001
            log.debug("collector %s._sample raised: %s", self.name, e)
            return None
        if not metrics:
            return None
        pt = SamplePoint(timestamp_ns=ts, metrics=dict(metrics))
        with self._lock:
            self._samples.append(pt)
        return pt

    def _loop(self) -> None:
        while not self._stop_event.is_set():
            self.sample_now()
            # Event.wait returns immediately when run_end() sets the stop flag.
            self._stop_event.wait(self._interval_s)

    def _start_thread(self) -> None:
        self._stop_event.clear()
        self._thread = threading.Thread(
            target=self._loop,
            name=f"iprof-sample-{self.name}",
            daemon=True,
        )
        self._thread.start()

    def _stop_thread(self) -> None:
        self._stop_event.set()
        if self._thread is not None:
            self._thread.join(timeout=max(1.0, self._interval_s * 5))
            self._thread = None

    def run_start(self) -> None:
        self._start_thread()

    def run_end(self) -> None:
        self._stop_thread()

    def stage_end(self, stage: str, record: StageRecord) -> None:
        with self._lock:
            window = [
                pt
                for pt in self._samples
                if record.start_ns <= pt.timestamp_ns <= record.end_ns
            ]
            for pt in window:
                if pt.stage is None:
                    pt.stage = stage
                    pt.repetition = record.repetition

        n = len(window)
        record.metadata[f"{self.name}_sample_count"] = n
        if record.sample_count is None:
            record.sample_count = n
        else:
            record.sample_count += n

        # Never call _aggregate_samples on an empty window: sampled fields stay None.
        if n == 0:
            return
        self._aggregate_samples(record, window)

    def collect_timeseries(self) -> list[TimeseriesSample]:
        with self._lock:
            pts = list(self._samples)
        out: list[TimeseriesSample] = []
        for pt in pts:
            for metric, val in pt.metrics.items():
                out.append(
                    TimeseriesSample(
                        run_id=self.ctx.run_id,
                        timestamp_ns=pt.timestamp_ns,
                        source=self.name,
                        metric=metric,
                        value=float(val),
                        stage=pt.stage,
                        repetition=pt.repetition,
                    )
                )
        return out
