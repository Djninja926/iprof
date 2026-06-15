"""
Core types and vocabulary.

Every other module imports from here. Keep it small, keep it stable; changes here
propagate everywhere.

The design intent: a stage produces exactly one StageRecord regardless of which
collectors were active. Fields that a collector couldn't fill stay None. Analysis
handles missing fields explicitly rather than defaulting to zero, because zero and
"not measured" are different things and conflating them is exactly how the v1
harness produced numbers nobody could interpret.
"""

from __future__ import annotations

import enum
import time
import uuid
from dataclasses import dataclass, field
from typing import Any, Optional


class Phase(enum.Enum):
    """Whether a stage runs on the request path or off it.

    Motivation: multiplexing decisions differ by phase. Offline stages (index build,
    corpus embed) are natural background co-tenants for online serving. Distinguishing
    them at the type level makes that analysis a filter rather than a heuristic.
    """
    OFFLINE = "offline"
    ONLINE = "online"


class Vendor(enum.Enum):
    """GPU vendor a measurement came from.

    Recorded per StageRecord so downstream analysis never has to guess which
    vendor's peak numbers to normalize against. A GEMM at 60% of an A100's peak
    FLOPs and one at 60% of an MI300's peak are both "60% of peak" only if you
    know which peak; the vendor tag is how the analysis picks the right denominator.

    NONE covers CPU-only runs and the case where no GPU collector was active.
    """
    NVIDIA = "nvidia"
    AMD = "amd"
    NONE = "none"


class Tier(enum.Enum):
    """Instrumentation depth for a run.

    Fidelity vs overhead. Documented in design doc Section 7. Every StageRecord
    carries its tier so we can filter downstream and never accidentally compare
    a Tier 0 timing to a Tier 2 one.

    TIER_0: counters only (NVML energy/power, psutil CPU/RSS, /proc/pid/io).
            Target overhead <2%. This is where all headline timing/energy numbers
            come from.
    TIER_1: adds CUDA tracing (CUPTI via torch.profiler). Per-kernel attribution,
            idle-gap analysis. Moderate overhead. Explains Tier 0, doesn't replace it.
    TIER_2: adds Nsight Compute hardware counters (achieved FLOPs, DRAM bytes,
            occupancy, stall reasons). Extreme overhead due to kernel replay.
            Applied to a handful of hot kernels only.
    """
    TIER_0 = 0
    TIER_1 = 1
    TIER_2 = 2


class Capability(enum.Enum):
    """Environment capabilities a collector may require.

    Probed once at run start (see core.probe). Collectors declare their required
    capabilities; the harness disables collectors whose requirements are unmet and
    records the reason in the manifest, rather than crashing. This is what lets the
    same harness run on a rented 4090, a lab A100, and an AMD box, producing the
    richest data each environment supports.

    Capabilities are grouped: vendor presence, NVIDIA-specific mechanisms,
    AMD-specific mechanisms, and host-side features. A collector for a
    vendor-neutral quantity (say GPU energy) is written once as an interface with
    one implementation per vendor; each implementation requires that vendor's
    capabilities, and the runner activates whichever one matches the hardware.

    Adding a new capability: also add a probe function in core.probe and register
    it in _PROBES there.
    """

    # --- GPU vendor presence (mutually non-exclusive in principle) ---
    GPU_NVIDIA = "gpu_nvidia"     # an NVIDIA GPU is present and the driver responds
    GPU_AMD = "gpu_amd"           # an AMD GPU is present and the driver responds

    # --- NVIDIA-specific mechanisms ---
    NVML = "nvml"                 # nvidia-ml-py + accessible NVIDIA driver
    NVML_ENERGY = "nvml_energy"   # nvmlDeviceGetTotalEnergyConsumption present
    CUPTI = "cupti"               # torch.profiler with CUDA activities
    NSIGHT_COMPUTE = "ncu"        # ncu binary on PATH
    DCGM = "dcgm"                 # DCGM profiling fields (datacenter GPUs only)
    MIG = "mig"                   # GPU supports and has MIG configured (no AMD analog)
    MPS = "mps"                   # MPS control daemon reachable

    # --- AMD-specific mechanisms ---
    ROCM_SMI = "rocm_smi"         # rocm-smi / pyrsmi present and driver responds
    ROCM_SMI_ENERGY = "rocm_smi_energy"   # energy counter exposed (newer ROCm/GPUs)
    ROCPROFILER = "rocprofiler"   # rocprof / rocprofiler present (kernel tracing)
    OMNIPERF = "omniperf"         # omniperf present (hardware counters, MI-series)

    # --- host-side features ---
    RAPL = "rapl"                 # /sys/class/powercap/intel-rapl readable
    PMU = "pmu"                   # perf_event_paranoid permits PMU access
    EBPF = "ebpf"                 # BPF programs loadable
    PROC_IO = "proc_io"           # /proc/<pid>/io readable (near-universal on Linux)
    PSUTIL = "psutil"             # psutil importable; should always be true post-install


@dataclass
class StageRecord:
    """One stage instance. Written as one row of stages.parquet.

    Fields are grouped by resource for readability, matching the design doc's
    Section 6 subsections. Everything past the identity block is Optional because
    it may not have been measured on this run's environment.
    """

    # --- identity ---
    run_id: str
    config_id: str
    workload: str
    stage: str
    phase: Phase
    repetition: int
    tier: Tier
    start_ns: int   # monotonic ns since some fixed epoch, joinable to timeseries
    end_ns: int
    wall_time_s: float

    # --- GPU vendor (which vendor's collectors produced the GPU fields below) ---
    gpu_vendor: Vendor = Vendor.NONE  # set by whichever GPU collector ran

    # --- Workload shape (batch / tokens; workload-provided when applicable) ---
    batch_size: Optional[int] = None
    input_tokens: Optional[int] = None
    output_tokens: Optional[int] = None

    # --- GPU compute (6.1) ---
    gpu_kernel_count: Optional[int] = None
    gpu_kernel_time_s: Optional[float] = None
    gpu_achieved_flops: Optional[float] = None        # raw FLOPs delta (Tier 2 / analytical)
    gpu_achieved_flops_frac: Optional[float] = None   # populated at Tier 2 only
    gpu_avg_occupancy: Optional[float] = None

    # --- GPU memory bandwidth (6.2) ---
    gpu_dram_bytes: Optional[int] = None              # raw bytes delta
    gpu_dram_bw_bytes_per_s: Optional[float] = None   # raw achieved bandwidth
    gpu_dram_bw_frac: Optional[float] = None
    gpu_l2_hit_rate: Optional[float] = None

    # --- GPU capacity (6.3) ---
    gpu_alloc_high_water_bytes: Optional[int] = None
    gpu_alloc_delta_bytes: Optional[int] = None
    gpu_reserved_bytes: Optional[int] = None
    gpu_device_used_bytes: Optional[int] = None       # NVML device-level VRAM (non-PyTorch/co-location)
    gpu_kv_cache_bytes: Optional[int] = None          # workload-provided, harness only records

    # --- GPU fixed-function (6.4) ---
    nvdec_active_frac: Optional[float] = None
    nvenc_active_frac: Optional[float] = None
    copy_engine_bytes_h2d: Optional[int] = None
    copy_engine_bytes_d2h: Optional[int] = None

    # --- GPU idle / scheduling (6.5) ---
    gpu_idle_time_s: Optional[float] = None
    gpu_idle_attributed_launch_s: Optional[float] = None
    gpu_idle_attributed_host_s: Optional[float] = None
    gpu_idle_attributed_blocked_s: Optional[float] = None
    gpu_idle_unattributed_s: Optional[float] = None

    # --- GPU clocks / power / energy / throttling (6.6) ---
    gpu_energy_j: Optional[float] = None              # raw joules delta
    gpu_energy_window_s: Optional[float] = None       # raw snapshot window for avg power recomputation
    gpu_avg_power_w: Optional[float] = None
    gpu_sm_clock_avg_mhz: Optional[float] = None
    gpu_mem_clock_avg_mhz: Optional[float] = None
    gpu_temp_max_c: Optional[float] = None
    gpu_throttled_frac: Optional[float] = None
    gpu_throttle_reasons: Optional[str] = None        # comma-joined set of reason names
    sample_count: Optional[int] = None                # background telemetry samples inside [start_ns, end_ns]

    # --- Host CPU (6.7) ---
    cpu_user_s: Optional[float] = None
    cpu_system_s: Optional[float] = None
    cpu_avg_active_cores: Optional[float] = None
    cpu_max_active_cores: Optional[int] = None
    cpu_ctx_switches_vol: Optional[int] = None
    cpu_ctx_switches_invol: Optional[int] = None
    cpu_cycles: Optional[int] = None                  # raw PMU delta for offline IPC recomputation
    cpu_instructions: Optional[int] = None            # raw PMU delta for offline IPC recomputation
    cpu_ipc: Optional[float] = None                   # requires PMU

    # --- Host memory (6.8) ---
    rss_start_bytes: Optional[int] = None
    rss_end_bytes: Optional[int] = None
    rss_delta_bytes: Optional[int] = None
    host_pinned_bytes: Optional[int] = None
    page_faults_minor: Optional[int] = None
    page_faults_major: Optional[int] = None
    host_dram_bw_bytes_per_s: Optional[float] = None  # requires uncore PMU

    # --- Storage (6.9) ---
    io_syscall_read_bytes: Optional[int] = None
    io_syscall_write_bytes: Optional[int] = None
    io_block_read_bytes: Optional[int] = None
    io_block_write_bytes: Optional[int] = None
    io_read_count: Optional[int] = None
    io_write_count: Optional[int] = None

    # --- Network (6.10) ---
    net_bytes_sent: Optional[int] = None
    net_bytes_recv: Optional[int] = None
    net_blocked_time_s: Optional[float] = None
    net_retransmits: Optional[int] = None

    # --- PCIe (6.11) ---
    pcie_h2d_bytes: Optional[int] = None
    pcie_d2h_bytes: Optional[int] = None
    pcie_link_util_frac: Optional[float] = None

    # --- Host power / energy (6.12) ---
    cpu_energy_j: Optional[float] = None
    dram_energy_j: Optional[float] = None

    # --- Workload-provided metadata ---
    #     Used for things like KV cache footprint or model dims that only the workload
    #     knows. Free-form key/value; serialized to JSON in stages.parquet so plugins
    #     don't need to fork the type to record new things.
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass
class KernelRecord:
    """One GPU kernel launch. Written as one row of kernels.parquet."""
    run_id: str
    config_id: str
    workload: str
    stage: str
    repetition: int
    tier: Tier
    name: str
    start_ns: int
    end_ns: int
    duration_us: float
    correlation_id: Optional[int] = None
    stream: Optional[int] = None
    grid_x: Optional[int] = None
    grid_y: Optional[int] = None
    grid_z: Optional[int] = None
    block_x: Optional[int] = None
    block_y: Optional[int] = None
    block_z: Optional[int] = None
    registers_per_thread: Optional[int] = None
    shared_memory_bytes: Optional[int] = None
    launch_latency_us: Optional[float] = None
    # Tier 2 Nsight Compute counters (None on Tier 1 runs).
    achieved_flops: Optional[float] = None
    dram_bytes: Optional[int] = None
    l2_hit_rate: Optional[float] = None
    achieved_occupancy: Optional[float] = None
    stall_memory_dep_frac: Optional[float] = None
    stall_exec_dep_frac: Optional[float] = None
    stall_not_selected_frac: Optional[float] = None
    stall_other_frac: Optional[float] = None


@dataclass
class TransferRecord:
    """One GPU memcpy transfer. Written as one row of transfers.parquet."""
    run_id: str
    config_id: str
    workload: str
    stage: str
    repetition: int
    tier: Tier
    direction: str          # "h2d", "d2h", "d2d", "h2h", "unknown"
    bytes_transferred: int
    pinned: Optional[bool] = None
    start_ns: int = 0
    end_ns: int = 0
    duration_us: float = 0.0
    stream: Optional[int] = None
    correlation_id: Optional[int] = None


@dataclass
class TimeseriesSample:
    """One sampled telemetry reading in long format. Written to timeseries.parquet."""
    run_id: str
    timestamp_ns: int
    source: str             # collector name, e.g. "nvml_sampling"
    metric: str             # metric name, e.g. "gpu_power_w", "gpu_sm_clock_mhz"
    value: float
    stage: Optional[str] = None
    repetition: Optional[int] = None


@dataclass
class GapRecord:
    """One GPU idle interval above threshold within a stage. Written to gaps.parquet."""
    run_id: str
    config_id: str
    workload: str
    stage: str
    repetition: int
    start_ns: int
    end_ns: int
    duration_us: float
    cause: str              # "launch", "host_cpu", "io_or_network_blocked", "sync", "unattributed"
    concurrent_host_activity: Optional[str] = None


@dataclass
class RunContext:
    """Handed to every collector at start and shared across stages within one run.

    Central place for run identity, output paths, and the resolved capability set,
    so a collector never has to guess whether NVML is available: it asks its context.
    """
    run_id: str
    config_id: str
    workload: str
    tier: Tier
    output_dir: str
    capabilities: set[Capability]
    capability_reasons: dict[Capability, str] = field(default_factory=dict)
    config_hash: str = ""
    page_cache_state: str = "unknown"
    sharing_mode: str = "solo"
    extra_manifest: dict[str, Any] = field(default_factory=dict)
    # Monotonic ns clock at run start, used as the timeseries epoch so that samples
    # from different collectors are joinable to stage boundaries.
    epoch_ns: int = field(default_factory=lambda: time.monotonic_ns())

    @classmethod
    def new(
        cls,
        workload: str,
        tier: Tier,
        output_dir: str,
        capabilities: set[Capability],
        config_id: str = "default",
        capability_reasons: Optional[dict[Capability, str]] = None,
        config_hash: str = "",
        page_cache_state: str = "unknown",
        sharing_mode: str = "solo",
        extra_manifest: Optional[dict[str, Any]] = None,
    ) -> "RunContext":
        """Create a fresh RunContext with a generated run_id."""
        return cls(
            run_id=uuid.uuid4().hex[:12],
            config_id=config_id,
            workload=workload,
            tier=tier,
            output_dir=output_dir,
            capabilities=set(capabilities),
            capability_reasons=dict(capability_reasons or {}),
            config_hash=config_hash,
            page_cache_state=page_cache_state,
            sharing_mode=sharing_mode,
            extra_manifest=dict(extra_manifest or {}),
        )
