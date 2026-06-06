"""
Process-scoped host resource collector.

Per-process, deliberately. The v1 harness reported system-wide RAM (~100GB) which
was the shared rental machine and told us nothing about the workload. All host
metrics in this design are attributed to the profiled process; the system total
is out of scope.

What we measure and why:
  * user / system CPU seconds. The split matters because system time indicates
    syscall or driver work rather than computation, which points at I/O or memory
    pressure, not compute demand.
  * voluntary and involuntary context switches. Involuntary switches indicate the
    scheduler preempted us; heavy involuntary switching during a co-location run
    is a signal that MPS or time-slicing is doing more harm than the metric shows.
  * RSS at start and end plus the delta. Delta is what a stage cost us; absolute
    RSS is context (allocator state, warm caches).
  * minor / major page faults. Major faults mean going to disk, which converts
    an apparent memory access into a storage access with three orders of
    magnitude more latency; a stage with many majors is really a storage-bound
    stage, and reporting it as memory-bound would be wrong.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from typing import ClassVar

from ..core.types import Capability, StageRecord
from .base import IntervalCollector


@dataclass(frozen=True)
class _ProcSnap:
    user_s: float
    system_s: float
    ctx_vol: int
    ctx_invol: int
    rss_bytes: int
    minor_faults: int
    major_faults: int


class PsutilProcessCollector(IntervalCollector):
    required: ClassVar[frozenset[Capability]] = frozenset({Capability.PSUTIL})
    name: ClassVar[str] = "psutil_process"

    def __init__(self, ctx) -> None:
        super().__init__(ctx)
        self._proc = None

    def run_start(self) -> None:
        import psutil  # noqa: PLC0415
        self._proc = psutil.Process(os.getpid())
        # First call to cpu_percent primes internal counters; we don't use
        # cpu_percent, but calling times() once here warms up the /proc reads
        # so the first stage isn't slower than the rest for a silly reason.
        _ = self._proc.cpu_times()

    def _snapshot(self) -> _ProcSnap:
        p = self._proc
        assert p is not None
        times = p.cpu_times()
        ctx = p.num_ctx_switches()
        mem = p.memory_info()
        # memory_full_info() would give USS, but it can be slow on Linux because
        # it walks /proc/pid/smaps. Skip for now; add a mode flag later if we
        # want it. RSS is what most tooling reports and is a defensible number.
        try:
            # Not exposed by psutil directly on Linux; read /proc for faults.
            with open(f"/proc/{os.getpid()}/stat") as f:
                fields = f.read().split()
            # /proc/pid/stat field layout: minflt=10, majflt=12 (1-indexed).
            # But the comm field can contain spaces and parens, so parse
            # around the last ')' to be safe. See `man 5 proc`.
            end_comm = 0
            for i, tok in enumerate(fields):
                if tok.endswith(")"):
                    end_comm = i
            # After the comm-and-state fields, index 3 onward is the ppid etc.
            # minflt is field 10 in the numbered spec => offset from end_comm is
            # 10 - 2 = 8 (fields 1 and 2 are pid and comm).
            minor_faults = int(fields[end_comm + 8])
            major_faults = int(fields[end_comm + 10])
        except (OSError, ValueError, IndexError):
            minor_faults = 0
            major_faults = 0

        return _ProcSnap(
            user_s=times.user,
            system_s=times.system,
            ctx_vol=ctx.voluntary,
            ctx_invol=ctx.involuntary,
            rss_bytes=mem.rss,
            minor_faults=minor_faults,
            major_faults=major_faults,
        )

    def _write_delta(self, record: StageRecord, start: object, end: object) -> None:
        assert isinstance(start, _ProcSnap) and isinstance(end, _ProcSnap)
        record.cpu_user_s = max(0.0, end.user_s - start.user_s)
        record.cpu_system_s = max(0.0, end.system_s - start.system_s)
        record.cpu_ctx_switches_vol = max(0, end.ctx_vol - start.ctx_vol)
        record.cpu_ctx_switches_invol = max(0, end.ctx_invol - start.ctx_invol)
        record.rss_start_bytes = start.rss_bytes
        record.rss_end_bytes = end.rss_bytes
        record.rss_delta_bytes = end.rss_bytes - start.rss_bytes  # can be negative
        record.page_faults_minor = max(0, end.minor_faults - start.minor_faults)
        record.page_faults_major = max(0, end.major_faults - start.major_faults)
