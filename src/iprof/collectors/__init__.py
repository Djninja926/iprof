"""Collector base classes and Tier 0/1/2 implementations."""

from .base import Collector, IntervalCollector, SamplePoint, SamplingCollector
from .cpu_sampling import CpuSamplingCollector, PerfPmuCollector
from .gpu_energy import AmdEnergyCollector, GpuEnergyCollector, NvidiaEnergyCollector
from .gpu_memory import AmdGpuMemoryCollector, GpuMemoryCollector, NvidiaGpuMemoryCollector
from .gpu_sampling import AmdSamplingCollector, NvmlSamplingCollector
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

__all__ = [
    "AmdEnergyCollector",
    "AmdGpuMemoryCollector",
    "AmdSamplingCollector",
    "Collector",
    "CpuSamplingCollector",
    "DEFAULT_TIER0_COLLECTORS",
    "GpuEnergyCollector",
    "GpuMemoryCollector",
    "IntervalCollector",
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
    "measure_net_blocked",
]
