"""Collector base classes and Tier 0/1/2 implementations."""

from .base import Collector, IntervalCollector, SamplePoint, SamplingCollector
from .cpu_sampling import CpuSamplingCollector, PerfPmuCollector
from .cupti import CuptiCollector, ingest_external_trace
from .cupti_trace import (
    TraceParseResult,
    parse_chrome_trace_events,
    parse_chrome_trace_file,
)
from .gpu_energy import AmdEnergyCollector, GpuEnergyCollector, NvidiaEnergyCollector
from .gpu_memory import AmdGpuMemoryCollector, GpuMemoryCollector, NvidiaGpuMemoryCollector
from .gpu_sampling import AmdSamplingCollector, NvmlSamplingCollector
from .ncu import (
    DEFAULT_NCU_METRICS,
    NcuCollector,
    NcuKernelMetrics,
    build_ncu_command,
    parse_ncu_csv,
    select_hot_kernels,
)
from .network import NetworkCollector, measure_net_blocked
from .proc_io import ProcIoCollector
from .psutil_process import PsutilProcessCollector
from .rapl import RaplCollector

# Full default Tier 0 collector set. Unmet capabilities disable cleanly at run_start.
DEFAULT_TIER0_COLLECTORS: list[type[Collector]] = [
    PsutilProcessCollector,
    CpuSamplingCollector,
    PerfPmuCollector,
    ProcIoCollector,
    NetworkCollector,
    RaplCollector,
    NvidiaEnergyCollector,
    AmdEnergyCollector,
    NvidiaGpuMemoryCollector,
    AmdGpuMemoryCollector,
    NvmlSamplingCollector,
    AmdSamplingCollector,
]

# Full default Tier 1 collector set (Tier 0 counters + Tier 1 CUPTI tracing).
DEFAULT_TIER1_COLLECTORS: list[type[Collector]] = [
    *DEFAULT_TIER0_COLLECTORS,
    CuptiCollector,
]

# Full default Tier 2 collector set (Tier 0 + Tier 1 + Tier 2 Nsight Compute).
DEFAULT_TIER2_COLLECTORS: list[type[Collector]] = [
    *DEFAULT_TIER1_COLLECTORS,
    NcuCollector,
]

__all__ = [
    "AmdEnergyCollector",
    "AmdGpuMemoryCollector",
    "AmdSamplingCollector",
    "Collector",
    "CpuSamplingCollector",
    "CuptiCollector",
    "DEFAULT_NCU_METRICS",
    "DEFAULT_TIER0_COLLECTORS",
    "DEFAULT_TIER1_COLLECTORS",
    "DEFAULT_TIER2_COLLECTORS",
    "GpuEnergyCollector",
    "GpuMemoryCollector",
    "IntervalCollector",
    "NcuCollector",
    "NcuKernelMetrics",
    "NetworkCollector",
    "NvidiaEnergyCollector",
    "NvidiaGpuMemoryCollector",
    "NvmlSamplingCollector",
    "PerfPmuCollector",
    "ProcIoCollector",
    "PsutilProcessCollector",
    "RaplCollector",
    "SamplePoint",
    "SamplingCollector",
    "TraceParseResult",
    "build_ncu_command",
    "ingest_external_trace",
    "measure_net_blocked",
    "parse_chrome_trace_events",
    "parse_chrome_trace_file",
    "parse_ncu_csv",
    "select_hot_kernels",
]
