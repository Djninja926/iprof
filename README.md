# iprof

Stage-level GPU profiling harness for multiplexed ML inference serving, built in the UT-SysML Lab at UT Austin. The goal is to reduce every offline and online stage of an inference pipeline to the same fixed-shape 8-axis resource vector (GPU compute, GPU memory bandwidth, VRAM, CPU, storage, network, PCIe, energy) so GPU co-location decisions become computable from real measurements rather than utilization percentages.

The core harness, all three fidelity tiers, offline roofline and complementarity analysis, three workload plugins (`base_llm`, `rag`, `multimodal`), and the dual-process co-location runner are complete. I validated and measured them on an NVIDIA Tesla T4 (Google Colab). Next up are AMD MI300X (ROCm) and NVIDIA A100 runs.

| Component | What it does |
| --- | --- |
| Tier 0 collectors | Counters only: NVML/ROCm joules and 20 ms sampling, PyTorch + device VRAM, `/proc/<pid>/io`, network, RAPL, per-process CPU/PMU |
| Tier 1 (`CuptiCollector`) | `torch.profiler` + `record_function` stage spans, `Correlation` ID kernel/memcpy joins, multi-stream GPU idle-gap attribution |
| Tier 2 (`NcuCollector`) | Targeted Nsight Compute (`ncu --csv`) hot-kernel parser for FLOPs, DRAM bytes, L2 hit rate, occupancy, and warp stall reasons |
| `iprof.analysis` | Hardware peak registry (T4, 4090, A100, H100, MI250X, MI300X), CUDA kernel classifier, measured + analytical roofline, complementarity scorer |
| Workloads & co-location | Auto-discovered single-file plugins (`base_llm`, `rag` across 4 RAGO paradigms, `multimodal` NVDEC) + `spawn`-isolated `iprof colocate` runner |

Every unmeasured metric stays `None` (never `0`) in explicit PyArrow Parquet schemas (`stages.parquet`, `kernels.parquet`, `transfers.parquet`, `timeseries.parquet`, `gaps.parquet`) alongside a hardware `manifest.json`.

## Results

All numbers below were measured on an NVIDIA Tesla T4 (16 GB GDDR6, 70 W power cap, PCIe Gen3 x16, CUDA 13.0, driver 580.82.07). All 64 unit tests pass on both Windows (CPU-only) and Linux (T4).

### Hardware validation (`iprof validate` on Tesla T4)

Before profiling real models, the harness checks itself against synthetic kernels with known FLOPs, bytes, and energy.

| Check | Measured | Reference / Expected | Result |
| --- | --- | --- | --- |
| FP16 GEMM (4096x4096) | 25.03 TFLOP/s | 38.5% of 65 TF peak (70 W cap) | PASS |
| D2D copy (256 MB) | 236.7 GB/s | 74.0% of 320 GB/s GDDR6 peak | PASS |
| Roofline separation | GEMM AI = 1365.3, D2D AI = 0.250 | T4 ridge = 203.1 FLOPs/byte | PASS |
| NVML energy vs. watt integral | 505.65 J vs. 497.88 J | 1.5% difference (<= 15%) | PASS |
| Stage timing vs. CUDA events | 164.75 ms vs. 164.57 ms | 0.11% difference (<= 10%) | PASS |

### Phi-2 (2.7B, FP16) Prefill vs. Decode on Tesla T4

Measured with `microsoft/phi-2` (`batch_size=1`, `prompt_len=512`, `decode_tokens=64`, single-process PyTorch/HF). Tier 0 supplies timing and energy; Tier 1 CUPTI supplies kernel and idle-gap attribution across 141,186 CUDA kernels, 459 transfers, and 100,748 idle gaps.

| Stage (Backend) | Tier 0 Wall (ms) | Energy / Token | Roofline Placement | Dominant Kernels (Tier 1) |
| --- | --- | --- | --- | --- |
| `prefill` (HF, 512 tok) | 184.3 (warm) / 623.2 (cold rep 0) | 0.043 J/tok | `compute_bound` (AI = 512.0, 19.23 TF) | 68.8% GEMM (`turing_fp16_s1688gemm`), 19.2% elementwise, 6.0% FMHA |
| `decode` (HF, 64 tok) | 2119.2 (33.1 ms/tok) | 2.183 J/tok | `memory_bound` (AI = 1.00, 162.8 GB/s, 50.9% peak) | 82.8% GEMV (`internal::gemvx::kernel`), 6.5% copy, 5.5% FMHA |
| `prefill` (vLLM 0.36 eager, 512 tok) | 701.6 (1.37 ms/tok) | 0.054 J/tok | `compute_bound` (AI = 512.0) | `TRITON_ATTN` + fused `qkv_proj` (no FA2 on SM 7.5) |
| `decode` (vLLM 0.36 eager, 64 tok) | 3669.9 net / 4371.5 gross (57.3 ms/tok) | 3.922 J/tok | `memory_bound` (AI = 1.00) | 41.8x per-token latency gap, 72.7x energy/token gap |

Two things stood out immediately in the raw data:

- Decode costs **50.9x more energy per token** than prefill (`2.183 J/tok` vs. `0.043 J/tok`) and runs **~92x slower per token** once rep 0 cold cuBLAS JIT is warmed up (`33.1 ms/tok` vs. `0.36 ms/tok` warm prefill).
- Turning on Tier 1 CUPTI tracing inflated PyTorch HF decode **2.07x** (`2119 ms` at Tier 0 vs. `4385 ms` at Tier 1, adding `2740 ms` of GPU idle time across 138,978 small kernel launches). That is why `iprof` enforces a `min_tier` gate so headline timings only ever come from Tier 0.

### Dual-Process CUDA MPS Co-location on Tesla T4

Tested co-locating online `phi2_decode` (GPU memory-bandwidth-bound) with `rag_host_index` (`vector_search` on CPU) using synchronized `spawn` workers under CUDA MPS (`iprof colocate configs/colocate_rag_decode_index.toml`).

| Tenant (Stage) | Solo Mean (ms) | Solo p99 (ms) | MPS Mean (ms) | MPS p99 (ms) | Mean Slowdown | p99 Inflation |
| --- | --- | --- | --- | --- | --- | --- |
| `phi2_decode` (`decode`) | 2193.2 | 2603.0 | 2502.9 | 3992.8 | 1.14x | 1.53x |
| `rag_host_index` (`vector_search`) | 28.4 | 33.8 | 38.2 | 60.2 | 1.34x | 1.78x |

- **Aggregate throughput gain**: **1.62x** (where `1.00x` is serialized solo execution and `2.00x` is ideal zero-interference overlap).
- **Pre-run vector prediction vs. actual**: From solo 8-axis vectors alone, `iprof` predicted a `1.44x` slowdown before co-location started; actual max slowdown was `1.34x` (`-0.09x` gap, at 62% counter coverage because RAPL and PMU are restricted in Colab VMs).
- Mean slowdown on `phi2_decode` looked mild (`1.14x`), but **p99 tail latency jumped 1.53x** (`2.60 s` to `3.99 s`). Reporting tail latency alongside aggregate throughput is essential for interactive serving.

## Things that broke on real hardware (and what changed)

- **PyArrow Hive partition collision**: Naming sweep folders `batch_size=1__prompt_len=512` caused `pq.read_table()` on Linux to parse `batch_size` as a string Hive partition column, colliding with `batch_size: int32` inside `stages.parquet`. Switched to `pq.ParquetFile(path).read()` and `batch_size-1` folder names.
- **Container seccomp vs. `perf_event_paranoid`**: On Colab, `/proc/sys/kernel/perf_event_paranoid` is readable and `<= 2`, but seccomp still blocks `perf_event_open` with `EPERM`. `_probe_pmu()` now tests the syscall directly so `iprof probe` disables `perf_pmu` cleanly at startup.
- **Cold T4 boost clocks & cuBLAS JIT**: Only 5 warmup GEMMs in `iprof validate` left the T4 mid-ramp, making raw runs look slower than Tier 0. Raising warmup to 25 matmuls and adding `warmup_reps = 1` to `BaseLlmPlugin` fixed it.
- **vLLM V1 multiprocessing + prefix caching**: vLLM V1 forks `EngineCore` by default (crashing if the parent already touched CUDA) and enables `enable_prefix_caching=True` (skipping repeat prefills). `BaseLlmPlugin` now forces `VLLM_WORKER_MULTIPROC_METHOD=spawn` and `enable_prefix_caching=False`.

[docs/LEARNING.md](docs/LEARNING.md) logs all of these empirical notes and v1 mistakes. [docs/DECISIONS.md](docs/DECISIONS.md) tracks every architecture decision.

## Install and run

Runs on CPU-only Windows/Linux for development and tests, and on Linux NVIDIA (CUDA) or AMD (ROCm) GPU nodes for full hardware profiling.

```bash
# CPU-only dev machine
pip install -e ".[dev]"
pytest -q

# NVIDIA GPU node (or reuse Colab's preinstalled torch with `.[dev,nvidia]`)
pip install -e ".[dev,standard]"

# AMD ROCm GPU node (e.g. MI300X)
pip install -e ".[dev,standard-amd]"
```

```bash
iprof probe                                      # check 18 hardware/OS capabilities
iprof plugins                                    # list auto-discovered workload plugins
iprof validate --output-dir runs/validate        # run synthetic hardware calibration
iprof run configs/phi2_hf_t4.toml                # resumable Tier 0 + Tier 1 sweep
iprof analyze runs/phi2_hf_t4                    # roofline, bottlenecks, complementarity
iprof colocate configs/colocate_demo.toml        # dual-process solo vs. co-located run
```

See [docs/RUNBOOK.md](docs/RUNBOOK.md) for copy-paste Google Colab (T4/A100) and Hot Aisle (MI300X) setups, and [docs/PLUGIN_GUIDE.md](docs/PLUGIN_GUIDE.md) to add a new workload in one file with zero harness edits.

## Next: AMD MI300X and NVIDIA A100

- Run `iprof validate` and `base_llm` on an **AMD Instinct MI300X** (Hot Aisle) to verify `amdsmi` energy/VRAM/clock collectors against the `1307 TF` / `5300 GB/s` MI300X roofline.
- Run the 64-cell M5 RAG characterization sweep (`configs/rag_sweep_m5.toml`), Tier 2 Nsight Compute (`ncu`) warp-stall corroboration, and time-slicing vs. CUDA MPS vs. MIG co-location on an **NVIDIA A100**.

## License

MIT
