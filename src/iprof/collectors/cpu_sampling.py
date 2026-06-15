"""
Process-scoped CPU active-core sampling and optional Linux hardware PMU IPC.

Why measure active cores and IPC separately from total CPU seconds:
  - Total CPU seconds (`cpu_user_s + cpu_system_s`) divided by stage wall time
    gives an average, but sampling active cores over time shows whether a stage
    briefly spiked across 16 cores (ANN index build) or stayed pinned to 1 core
    (Python tokenization / GIL serialization).
  - Hardware PMU IPC (`cpu_instructions / cpu_cycles`) separates a CPU-compute-
    bound stage (high IPC, e.g. >1.5) from a host-memory-latency-bound stage
    (low IPC, e.g. <0.4 while stalling on DRAM pointer chases during ANN search).
"""

from __future__ import annotations

import ctypes
import math
import os
import platform
import struct
import time
from dataclasses import dataclass
from typing import Any, ClassVar, Optional

from ..core.types import Capability, RunContext, StageRecord, Tier
from .base import IntervalCollector, SamplePoint, SamplingCollector


class CpuSamplingCollector(SamplingCollector):
    """Samples process-scoped active cores consumed by the profiled process."""

    required: ClassVar[frozenset[Capability]] = frozenset({Capability.PSUTIL})
    min_tier: ClassVar[Tier] = Tier.TIER_0
    name: ClassVar[str] = "cpu_sampling"
    default_interval_s: ClassVar[float] = 0.02

    def __init__(
        self,
        ctx: RunContext,
        interval_s: float | None = None,
        *,
        start_thread: bool = True,
    ) -> None:
        super().__init__(ctx, interval_s=interval_s)
        self._auto_start_thread = start_thread
        self._proc: Any = None
        self._logical_cores: int = os.cpu_count() or 1
        self._prev_cpu_s: Optional[float] = None
        self._prev_wall_ns: Optional[int] = None

    def run_start(self) -> None:
        import psutil  # noqa: PLC0415
        self._proc = psutil.Process(os.getpid())
        times = self._proc.cpu_times()
        self._prev_cpu_s = float(times.user + times.system)
        self._prev_wall_ns = time.monotonic_ns()
        if self._auto_start_thread:
            self._start_thread()

    def _sample(self) -> dict[str, float]:
        if self._proc is None:
            return {}
        now_ns = time.monotonic_ns()
        times = self._proc.cpu_times()
        cpu_s = float(times.user + times.system)

        if self._prev_cpu_s is None or self._prev_wall_ns is None:
            self._prev_cpu_s = cpu_s
            self._prev_wall_ns = now_ns
            return {}

        dt_wall_s = (now_ns - self._prev_wall_ns) / 1e9
        dt_cpu_s = max(0.0, cpu_s - self._prev_cpu_s)
        self._prev_cpu_s = cpu_s
        self._prev_wall_ns = now_ns

        if dt_wall_s <= 0:
            return {}

        active_cores = min(float(self._logical_cores), dt_cpu_s / dt_wall_s)
        return {"cpu_active_cores": active_cores}

    def _aggregate_samples(
        self,
        record: StageRecord,
        window: list[SamplePoint],
    ) -> None:
        vals = [
            pt.metrics["cpu_active_cores"]
            for pt in window
            if "cpu_active_cores" in pt.metrics
        ]
        if not vals:
            return
        record.cpu_avg_active_cores = sum(vals) / len(vals)
        max_v = max(vals)
        record.cpu_max_active_cores = int(math.ceil(max_v)) if max_v > 0 else 0


# ---------------------------------------------------------------------------
# Optional Linux PMU collector (cycles, instructions, IPC via perf_event_open)
# ---------------------------------------------------------------------------

_PERF_TYPE_HARDWARE = 0
_PERF_COUNT_HW_CPU_CYCLES = 0
_PERF_COUNT_HW_INSTRUCTIONS = 1

_SYS_PERF_EVENT_OPEN: dict[str, int] = {
    "x86_64": 298,
    "amd64": 298,
    "aarch64": 241,
    "arm64": 241,
}


class _PerfEventAttr(ctypes.Structure):
    """Minimal Linux `struct perf_event_attr` prefix (size = 128 bytes)."""

    _fields_ = [
        ("type", ctypes.c_uint32),
        ("size", ctypes.c_uint32),
        ("config", ctypes.c_uint64),
        ("sample_period_or_freq", ctypes.c_uint64),
        ("sample_type", ctypes.c_uint64),
        ("read_format", ctypes.c_uint64),
        ("flags", ctypes.c_uint64),
        ("wakeup_events_or_watermark", ctypes.c_uint32),
        ("bp_type", ctypes.c_uint32),
        ("bp_addr_or_config1", ctypes.c_uint64),
        ("bp_len_or_config2", ctypes.c_uint64),
        ("branch_sample_type", ctypes.c_uint64),
        ("sample_regs_user", ctypes.c_uint64),
        ("sample_stack_user", ctypes.c_uint32),
        ("clockid", ctypes.c_int32),
        ("sample_regs_intr", ctypes.c_uint64),
        ("aux_watermark", ctypes.c_uint32),
        ("sample_max_stack", ctypes.c_uint16),
        ("__reserved_2", ctypes.c_uint16),
        ("aux_sample_size", ctypes.c_uint32),
        ("__reserved_3", ctypes.c_uint32),
        ("sig_data", ctypes.c_uint64),
    ]


@dataclass(frozen=True)
class _PmuSnap:
    cycles: int
    instructions: int


def compute_pmu_deltas(
    start_cycles: int,
    end_cycles: int,
    start_instructions: int,
    end_instructions: int,
) -> tuple[int, int, Optional[float]]:
    """Compute raw cycle/instruction deltas and derived IPC."""
    d_cycles = max(0, end_cycles - start_cycles)
    d_inst = max(0, end_instructions - start_instructions)
    ipc = (d_inst / d_cycles) if d_cycles > 0 else None
    return d_cycles, d_inst, ipc


class PerfPmuCollector(IntervalCollector):
    """Per-process Linux hardware PMU collector for CPU cycles, instructions, and IPC."""

    required: ClassVar[frozenset[Capability]] = frozenset({Capability.PMU})
    min_tier: ClassVar[Tier] = Tier.TIER_0
    name: ClassVar[str] = "perf_pmu"

    def __init__(self, ctx: RunContext) -> None:
        super().__init__(ctx)
        self._fd_cycles: Optional[int] = None
        self._fd_instructions: Optional[int] = None

    def _open_hw_counter(self, config: int) -> int:
        if platform.system() != "Linux":
            raise RuntimeError("perf_event_open is Linux-only")
        arch = platform.machine().lower()
        syscall_nr = _SYS_PERF_EVENT_OPEN.get(arch)
        if syscall_nr is None:
            raise RuntimeError(f"unsupported architecture for perf_event_open: {arch}")

        libc = ctypes.CDLL("libc.so.6", use_errno=True)
        attr = _PerfEventAttr()
        attr.type = _PERF_TYPE_HARDWARE
        attr.size = ctypes.sizeof(_PerfEventAttr)
        attr.config = config
        # flags: inherit (bit 2) | exclude_kernel (bit 5) | exclude_hv (bit 6)
        attr.flags = (1 << 2) | (1 << 5) | (1 << 6)

        fd = libc.syscall(
            ctypes.c_long(syscall_nr),
            ctypes.byref(attr),
            ctypes.c_int(0),    # pid=0 -> current process
            ctypes.c_int(-1),   # cpu=-1 -> any CPU
            ctypes.c_int(-1),   # group_fd=-1
            ctypes.c_ulong(0),  # flags=0
        )
        if fd < 0:
            err = ctypes.get_errno()
            raise OSError(err, os.strerror(err))
        return int(fd)

    def run_start(self) -> None:
        try:
            self._fd_cycles = self._open_hw_counter(_PERF_COUNT_HW_CPU_CYCLES)
            self._fd_instructions = self._open_hw_counter(_PERF_COUNT_HW_INSTRUCTIONS)
        except Exception:
            self.run_end()
            raise

    def run_end(self) -> None:
        for attr in ("_fd_cycles", "_fd_instructions"):
            fd = getattr(self, attr)
            if fd is not None:
                try:
                    os.close(fd)
                except OSError:
                    pass
                setattr(self, attr, None)

    def _read_u64(self, fd: int) -> int:
        raw = os.read(fd, 8)
        return int(struct.unpack("Q", raw)[0])

    def _snapshot(self) -> _PmuSnap:
        assert self._fd_cycles is not None and self._fd_instructions is not None
        return _PmuSnap(
            cycles=self._read_u64(self._fd_cycles),
            instructions=self._read_u64(self._fd_instructions),
        )

    def _write_delta(self, record: StageRecord, start: object, end: object) -> None:
        assert isinstance(start, _PmuSnap) and isinstance(end, _PmuSnap)
        d_cycles, d_inst, ipc = compute_pmu_deltas(
            start.cycles, end.cycles, start.instructions, end.instructions
        )
        record.cpu_cycles = d_cycles
        record.cpu_instructions = d_inst
        record.cpu_ipc = ipc
