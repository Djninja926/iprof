# iprof

Stage-level GPU profiling harness for multiplexed ML inference serving (UT-SysML Lab, UT Austin). Reduces every offline and online stage of every workload to a fixed-shape 8-axis resource vector (GPU compute, GPU memory bandwidth, VRAM, CPU, storage, network, PCIe, energy) so GPU co-location and multiplexing decisions become computable rather than heuristic.

## Architecture & Current Status

- **Core & Capability Probe (`iprof.core`)**:
  - Fail-soft environment probe across 18 capabilities (NVIDIA NVML/CUPTI/ncu/DCGM/MIG/MPS, AMD ROCm SMI/rocprofiler/omniperf, Linux `/proc/<pid>/io`, RAPL, PMU, eBPF, `psutil`).
  - Three fidelity tiers (`TIER_0` counters only, `TIER_1` CUPTI kernel/memcpy/idle-gap tracing, `TIER_2` targeted Nsight Compute replay) enforced via two-gate activation (`min_tier` + `required` capabilities).
  - TOML config loader, hash-verified resumable grid sweep runner (`iprof.core.sweep`), and CLI (`iprof probe`, `iprof plugins`, `iprof run`, `iprof analyze`, `iprof validate`).
- **Schema & Manifest (`iprof.schema`)**:
  - Explicit PyArrow schemas and Parquet readers/writers for `stages.parquet`, `kernels.parquet`, `transfers.parquet`, `timeseries.parquet`, and `gaps.parquet`, preserving `None` vs. `0` across CPU and GPU runs.
  - Fail-soft `manifest.json` capture (git commit, config hash, host CPU/NUMA/kernel, library versions, GPU driver/CUDA/PCIe link gen & width/power cap/clocks/MIG, page cache state, sharing mode, capability probe reasons, active/disabled collectors).
- **Collectors (`iprof.collectors`)**:
  - **Tier 0**: `PsutilProcessCollector`, `CpuSamplingCollector`, `PerfPmuCollector`, `ProcIoCollector`, `NetworkCollector` (+ `measure_net_blocked`), `RaplCollector` (with 32-bit rollover math), `NvidiaEnergyCollector` / `AmdEnergyCollector`, `NvidiaGpuMemoryCollector` / `AmdGpuMemoryCollector`, `NvmlSamplingCollector` / `AmdSamplingCollector`.
  - **Tier 1**: `CuptiCollector` (`torch.profiler` + `record_function` stage spans + `Correlation` ID joins + multi-stream idle-gap attribution + external `.json`/`.json.gz` vLLM trace ingestion).
  - **Tier 2**: `NcuCollector` (hot-kernel selection, `ncu --csv` command builder, FLOPs/DRAM/L2/occupancy/warp-stall parser).
- **Offline Analysis (`iprof.analysis`)**:
  - Hardware peak registry (T4, RTX 4090, A100, H100, MI250X, MI300X, PCIe Gen3/4/5).
  - CUDA/ROCm kernel classifier (`gemm`, `gemv`, `attention`, `norm`, `elementwise`, `copy`, `other`).
  - Measured + analytical transformer roofline placement (with discrepancy flagging).
  - Mechanistic bottleneck corroboration, per-stage headroom, 8-axis resource vectors, and coverage-aware complementarity scoring with linear slowdown prediction.
- **Workload Plugins (`iprof.workloads`)**:
  - Single-file plugin interface (`WorkloadPlugin`, `StageSpec`, `KnobSpec`) with automatic `pkgutil` discovery and `module:Class` loading (zero harness edits required).
  - Built-in plugins: `base_llm` (Phi-2 via vLLM / PyTorch HF / synthetic), `rag` (15 offline + online stages covering all 4 RAGO paradigms via TOML configs), and `multimodal` (single-file NVDEC + pinned/pageable H2D plugin).
- **Validation & Co-location (`iprof.validation`, `iprof.core.colocate`)**:
  - Self-calibrating Section 10 validation suite (`iprof validate`: CPU baseline, FP16 GEMM compute, D2D bandwidth, roofline separation, NVML/ROCm energy vs. integrated power, CUDA event timing, Tier 0/1 overhead).
  - Dual-process synchronized co-location runner (`iprof colocate`: solo vs. `time_slicing` / `mps` / `mig`, p50/p95/p99 tail latency inflation, aggregate throughput gain, and predicted vs. actual slowdown).

## Documentation

- [Plugin Authoring Guide](docs/PLUGIN_GUIDE.md): add a new workload in one file with zero harness edits.
- [Hardware Experiment Runbook](docs/RUNBOOK.md): copy-paste commands for Google Colab Pro (NVIDIA T4 / A100) and Hot Aisle (AMD MI300X / ROCm).
- [Progress Tracker](docs/PROGRESS.md), [Decisions Log](docs/DECISIONS.md), and [Learning Log](docs/LEARNING.md).

## Install

```bash
# CPU-only dev machine (Windows or Linux)
pip install -e ".[dev]"

# NVIDIA GPU node
pip install -e ".[standard]"

# AMD ROCm GPU node
pip install -e ".[standard-amd]"
```

## Quick Start

### CLI

```bash
iprof probe
iprof plugins
iprof validate
iprof run configs/phi2_hf_t4.toml
iprof analyze runs/phi2_hf_t4
iprof colocate configs/colocate_demo.toml
```

### Python API

```python
from iprof.collectors import DEFAULT_TIER0_COLLECTORS
from iprof.core.probe import probe_environment
from iprof.core.runner import make_run
from iprof.core.types import Phase, Tier

probe = probe_environment()
run = make_run(
    workload="rag",
    tier=Tier.TIER_0,
    output_dir="runs/demo",
    probe=probe,
    collectors=DEFAULT_TIER0_COLLECTORS,
)
with run:
    with run.stage("embed", phase=Phase.ONLINE) as rec:
        rec.batch_size = 32
        do_embedding()
    with run.stage("decode", phase=Phase.ONLINE) as rec:
        rec.batch_size = 32
        rec.output_tokens = 128
        generate_tokens()
```

## Adding a Workload Plugin

Create one Python file under `src/iprof/workloads/` (or pass `my_module:MyPlugin` in TOML) subclassing `WorkloadPlugin`:

1. Declare `name`, `declare_stages()`, and `config_space()`.
2. Implement `setup(config, run)` and `run(request_batch, run)` wrapping each stage in `with run.stage("name", phase=...)`.
3. Zero edits to `iprof.core`, `iprof.collectors`, `iprof.schema`, or `iprof.analysis` are required.
