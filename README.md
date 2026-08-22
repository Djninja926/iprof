# iprof

Stage-level GPU profiling harness for multiplexed ML inference serving, built in the UT-SysML Lab at UT Austin. The goal is to reduce every offline and online stage of an inference pipeline to the same fixed-shape 8-axis resource vector (GPU compute, GPU memory bandwidth, VRAM, CPU, storage, network, PCIe, energy) so GPU co-location decisions become computable from real measurements rather than utilization percentages.

The core harness, all three fidelity tiers, offline roofline and complementarity analysis, three workload plugins (`base_llm`, `rag`, `multimodal`), and the dual-process co-location runner are complete. I validated and measured them on both an **NVIDIA Tesla T4** (Google Colab) and an **AMD Instinct MI300X** (Hot Aisle, ROCm 10.2). Next up is an NVIDIA A100 run for MIG partitioning and Tier 2 Nsight Compute warp-stall corroboration.

| Component | What it does |
| --- | --- |
| Tier 0 collectors | Counters only: NVML/ROCm joules and 20 ms sampling, PyTorch + device VRAM, `/proc/<pid>/io`, network, RAPL, per-process CPU/PMU |
| Tier 1 (`CuptiCollector`) | `torch.profiler` + `record_function` stage spans, `Correlation` ID kernel/memcpy joins, `O(N log M)` multi-stream GPU idle-gap attribution |
| Tier 2 (`NcuCollector`) | Targeted Nsight Compute (`ncu --csv`) hot-kernel parser for FLOPs, DRAM bytes, L2 hit rate, occupancy, and warp stall reasons |
| `iprof.analysis` | Hardware peak registry (T4, 4090, A100, H100, MI250X, MI300X), CUDA/ROCm kernel classifier, measured + analytical roofline, complementarity scorer |
| Workloads & co-location | Auto-discovered single-file plugins (`base_llm`, `rag` across 4 RAGO paradigms, `multimodal` NVDEC) + `spawn`-isolated `iprof colocate` runner |

Every unmeasured metric stays `None` (never `0`) in explicit PyArrow Parquet schemas (`stages.parquet`, `kernels.parquet`, `transfers.parquet`, `timeseries.parquet`, `gaps.parquet`) alongside a hardware `manifest.json`.

## Results

All 65 unit tests pass on Windows (CPU-only), Linux NVIDIA (Tesla T4, CUDA 13.0), and Linux AMD (Instinct MI300X, ROCm 10.2).

### Hardware validation (`iprof validate`: NVIDIA T4 vs. AMD MI300X)

Before profiling real models, the harness checks itself against synthetic kernels with known FLOPs, bytes, and energy. All 7 Section 10 gates pass on both vendors.

| Check | NVIDIA Tesla T4 (70 W cap, 320 GB/s) | AMD Instinct MI300X (750 W cap, 5300 GB/s) | Result |
| --- | --- | --- | --- |
| FP16 GEMM | 25.03 TFLOP/s (38.5% of 65 TF, 4K) | 569.8 TF (4K) / 605.1 TF (46.3% of 1307 TF, 8K) | PASS |
| D2D copy bandwidth | 236.7 GB/s (74.0% peak) | 3,910 GB/s (73.8% peak) | PASS |
| Roofline separation | GEMM AI = 1365.3 vs D2D 0.250 (ridge 203.1) | GEMM AI = 2730.7 vs D2D 0.250 (ridge 246.6) | PASS |
| Energy counter vs. watt integral | 505.65 J vs 497.88 J (**1.5% diff**) | 3857.68 J vs 3828.25 J (**0.8% diff**) | PASS |
| Stage timing vs. GPU events | 164.75 ms vs 164.57 ms (**0.11% diff**) | 166.44 ms vs 166.23 ms (**0.12% diff**) | PASS |
| Tier 0 overhead | < 2% target (clock-boost noise on short T4 warmup) | **+1.72%** (`163.62 ms` raw vs `166.44 ms` Tier 0) | PASS |

### Phi-2 (2.7B, FP16) Prefill vs. Decode: NVIDIA T4 vs. AMD MI300X

Measured with `microsoft/phi-2` (`batch_size=1`, `prompt_len=512`, `decode_tokens=64`). Tier 0 supplies headline timing and energy; Tier 1 traces 135k to 141k GPU kernels via `Correlation` IDs.

| GPU & Backend | Stage | Tier 0 Wall (ms) | Energy / Token | Roofline Placement | Dominant Kernels (Tier 1) |
| --- | --- | --- | --- | --- | --- |
| T4 (HF) | `prefill` (512 tok) | 184.3 (warm) / 623.2 (cold rep 0) | 0.043 J/tok | `compute_bound` (AI = 512.0, 19.23 TF) | 68.8% GEMM (`turing_fp16_s1688gemm`), 19.2% elementwise, 6.0% FMHA |
| T4 (HF) | `decode` (64 tok) | 2119.2 (33.1 ms/tok) | 2.183 J/tok | `memory_bound` (AI = 1.00, 162.8 GB/s, 50.9% peak) | 82.8% GEMV (`internal::gemvx::kernel`), 6.5% copy, 5.5% FMHA |
| T4 (vLLM 0.36 eager) | `prefill` (512 tok) | 701.6 (1.37 ms/tok) | 0.054 J/tok | `compute_bound` (AI = 512.0) | `TRITON_ATTN` + fused `qkv_proj` (no FA2 on SM 7.5) |
| T4 (vLLM 0.36 eager) | `decode` (64 tok) | 3669.9 net (57.3 ms/tok) | 3.922 J/tok | `memory_bound` (AI = 1.00) | 41.8x latency/tok gap, 72.7x energy/tok gap |
| MI300X (HF, B=1) | `prefill` (512 tok) | 21.0 - 23.9 (0.041 ms/tok) | 0.028 J/tok | `latency_or_launch_bound` (126.5 TF, 9.7% peak) | 56.7% Tensile GEMM (`MT192x128x64`), 25.2% elementwise, 7.1% `attn_fwd` |
| MI300X (HF, B=1) | `decode` (64 tok) | 1085.6 (16.96 ms/tok) | 5.927 J/tok | `latency_or_launch_bound` (316.5 GB/s, 6.0% peak) | 35.6% skinny Tensile (`MT16x16x512`), 33.1% elementwise, 15.1% `attn_fwd` |
| MI300X (HF, B=16) | `prefill` (8192 tok) | 155.3 (0.019 ms/tok) | 0.013 J/tok | `compute_bound` (274.3 TF, 21.0% peak) | 2.16x higher tok/s than B=1; exits launch-bound regime |
| MI300X (HF, B=16) | `decode` (1024 tok) | 1098.5 (1.07 ms/tok) | 0.554 J/tok | `latency_or_launch_bound` (15.8x higher tok/s) | 16x more tokens in +1.2% wall time (10.7x lower J/tok!) |

Three concrete findings from comparing T4 and MI300X side by side:

- **Fast hardware exposes Python launch overhead (Hypothesis H2)**: The MI300X has **16.6x more memory bandwidth** than the T4 (`5300` vs. `320 GB/s`), yet eager batch-1 HF decode ran only **2.0x faster** (`16.5 - 17.0` vs. `33.1 ms/tok`), reaching just **6.0% of peak HBM3 bandwidth** (`316.5 GB/s`) and burning `5.93 J/token`. Tier 1 gap analysis explained why immediately: **81.6% of decode wall time (`1762 ms` of `2159 ms`) was GPU idle** waiting on Python CPU kernel launches across `130,914` HIP kernels. Raising batch size from `1` to `16` confirmed it directly: **16x more decode tokens (1,024 vs. 64) finished in nearly the exact same wall time (`1098.5 ms` vs. `1085.6 ms`, +1.2%)**, cutting latency/token **15.8x** and energy/token **10.7x** (`5.93` -> `0.55 J/tok`), while lifting prefill out of launch-bound into `compute_bound` (`274.3 TF`, `21.0%` peak).
- **Tier 1 CUPTI/ROCm tracing inflates launch-heavy decode ~2x on both vendors**: T4 decode jumped `2.07x` (`2119 ms` -> `4385 ms`) and MI300X decode jumped `2.04x` (`1056 ms` -> `2159 ms`) when tracing was on. That is why `iprof` enforces `min_tier` gating so headline timings never come from Tier 1.
- **T4 prefill vs. decode**: On T4 HF, decode costs **50.9x more energy/token** (`2.183` vs. `0.043 J/tok`) and runs **~92x slower per token** once rep 0 cuBLAS JIT is warmed up (`33.1` vs. `0.36 ms/tok`).

### Dual-Process Co-location (`phi2_decode` + `rag_host_index`): T4 MPS vs. MI300X Time-Slicing

Synchronized `spawn` workers (`iprof colocate configs/colocate_rag_decode_index.toml`) testing pre-run 8-axis vector predictions against measured slowdowns and tail latency (Hypotheses H5 & H6).

| Platform & Mode | Tenant (Stage) | Solo Mean (p99) | Co-loc Mean (p99) | Slowdown (p99) | Agg. Gain | Predicted vs. Actual (H6 Gap) |
| --- | --- | --- | --- | --- | --- | --- |
| T4 (CUDA MPS) | `phi2_decode` (`decode`) | 2193 ms (2603 ms) | 2503 ms (3993 ms) | 1.14x (1.53x) | **1.62x** | Pred `1.44x` vs. Act `1.34x` (`-0.09x`) |
| T4 (CUDA MPS) | `rag_host_index` (`vector_search`) | 28.4 ms (33.8 ms) | 38.2 ms (60.2 ms) | 1.34x (1.78x) | | |
| MI300X (time-slicing) | `phi2_decode` (`decode`) | 1119 ms (1204 ms) | 1058 ms (1127 ms) | **0.95x** (0.94x) | **1.51x** | Pred `1.00x` vs. Act `2.20x` (**`+1.20x`**) |
| MI300X (time-slicing) | `rag_host_index` (`vector_search`) | 6.44 ms (7.83 ms) | 14.17 ms (17.28 ms) | **2.20x** (2.21x) | | |

- On **T4 under CUDA MPS**, aggregate throughput jumped **1.62x**, but `phi2_decode`'s p99 tail latency rose **1.53x** (`2.60 s` -> `3.99 s`) even though mean slowdown looked mild (`1.14x`).
- On **MI300X**, `phi2_decode` saw **zero slowdown** (`0.95x`) because it was 82% GPU-idle, while `rag_host_index` slowed down **2.20x** (H6 gap = `+1.20x`), confirming Hypothesis H6: the linear vector model missed host CPU/cache contention caused by eager PyTorch dispatching 130k kernels/sec.

## Things that broke on real hardware (and what changed)

- **PyArrow Hive partition collision (Colab Linux)**: Sweep folders named `batch_size=1__prompt_len=512` caused `pq.read_table()` to infer `batch_size` as a string Hive partition column, colliding with `batch_size: int32` inside `stages.parquet`. Switched to `pq.ParquetFile(path).read()` and `batch_size-1` folder names.
- **Quadratic gap-attribution stall (MI300X ROCm)**: `_attribute_gap()` originally scanned all CPU/runtime ops linearly for every GPU idle gap (`O(N_gaps * N_ops)`), stalling for >10 minutes on 125k MI300X gaps. Replacing it with a sorted `bisect` + prefix-max `_IntervalIndex` (`O(N log M)`) cut parsing to <1 second.
- **`amdsmi` `"N/A"` truthiness bug (ROCm 10.2)**: `amdsmi_get_power_info()` returned `{'average_socket_power': 'N/A', 'current_socket_power': 148}`. Using `or` short-circuited on the truthy string `"N/A"` and dropped all power samples until we explicitly checked `in (None, "N/A")`.
- **Ultra-fast GPU validation scaling (MI300X)**: 30 iterations of `4096x4096` FP16 GEMM ran in `6.85 ms` on MI300X, making ~1 ms of `amdsmi` snapshot work look like 21% overhead. Auto-scaling `gemm_iters` during warmup to target >= 160 ms dropped Tier 0 overhead to `+1.72%`.
- **Container seccomp vs. `perf_event_paranoid` (Colab)**: `/proc/sys/kernel/perf_event_paranoid` was `<= 2`, yet seccomp returned `EPERM` on `perf_event_open`. `_probe_pmu()` now tests the syscall directly at probe time.
- **vLLM V1 multiprocessing + prefix caching (Colab T4)**: vLLM V1 forks `EngineCore` by default (crashing if the parent already initialized CUDA) and turns on `enable_prefix_caching=True` (skipping repeat prefills). `BaseLlmPlugin` now forces `VLLM_WORKER_MULTIPROC_METHOD=spawn` and `enable_prefix_caching=False`.

[docs/LEARNING.md](docs/LEARNING.md) logs all of these empirical findings and v1 mistakes. [docs/DECISIONS.md](docs/DECISIONS.md) tracks every architecture decision.

## Install and run

Runs on CPU-only Windows/Linux for development and tests, and on Linux NVIDIA (CUDA) or AMD (ROCm) GPU nodes for full hardware profiling.

```bash
# CPU-only dev machine
pip install -e ".[dev]"
pytest -q

# NVIDIA GPU node (or reuse Colab's preinstalled torch with `.[dev,nvidia]`)
pip install -e ".[dev,standard]"

# AMD ROCm GPU node (e.g. MI300X with matching PyTorch ROCm wheel + amdsmi)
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

## Next: NVIDIA A100

- Run the 64-cell M5 RAG characterization sweep (`configs/rag_sweep_m5.toml`) and Tier 2 Nsight Compute (`ncu`) warp-stall corroboration on a datacenter **NVIDIA A100**.
- Compare all three GPU sharing modes (**time-slicing vs. CUDA MPS vs. MIG**) side by side with `iprof colocate`.

## License

MIT
