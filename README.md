# iprof

Stage-level GPU profiling harness for multiplexed ML inference serving, built in the UT-SysML Lab at UT Austin. The goal is to reduce every offline and online stage of an inference pipeline to the same fixed-shape 8-axis resource vector (GPU compute, GPU memory bandwidth, VRAM, CPU, storage, network, PCIe, energy) so GPU co-location decisions become computable from real measurements rather than utilization percentages.

The core harness, all three fidelity tiers, offline roofline and complementarity analysis, three workload plugins (`base_llm`, `rag`, `multimodal`), and the dual-process co-location runner are complete. I validated and measured them across four GPUs spanning two vendors: **NVIDIA Tesla T4**, **NVIDIA L4**, **NVIDIA A100-SXM4-80GB** (Google Colab, CUDA 13.0), and **AMD Instinct MI300X** (Hot Aisle, ROCm 10.2).

| Component | What it does |
| --- | --- |
| Tier 0 collectors | Counters only: NVML/ROCm joules and 20 ms sampling, PyTorch + device VRAM, `/proc/<pid>/io`, network, RAPL, per-process CPU/PMU |
| Tier 1 (`CuptiCollector`) | `torch.profiler` + `record_function` stage spans, `Correlation` ID kernel/memcpy joins, `O(N log M)` multi-stream GPU idle-gap attribution |
| Tier 2 (`NcuCollector`) | Targeted Nsight Compute (`ncu --csv`) hot-kernel parser for FLOPs, DRAM bytes, L2 hit rate, occupancy, and warp stall reasons |
| `iprof.analysis` | Hardware peak registry (T4, L4, 4090, A100, H100, MI250X, MI300X), CUDA/ROCm kernel classifier, measured + analytical roofline, complementarity scorer |
| Workloads & co-location | Auto-discovered single-file plugins (`base_llm`, `rag` across 4 RAGO paradigms, `multimodal` NVDEC) + `spawn`-isolated `iprof colocate` runner |

Every unmeasured metric stays `None` (never `0`) in explicit PyArrow Parquet schemas (`stages.parquet`, `kernels.parquet`, `transfers.parquet`, `timeseries.parquet`, `gaps.parquet`) alongside a hardware `manifest.json`.

## Results

All 66 unit tests pass on Windows (CPU-only), Linux NVIDIA (T4, L4, A100, CUDA 13.0), and Linux AMD (MI300X, ROCm 10.2).

### Hardware validation (`iprof validate`) across 4 GPUs

Before profiling real models, the harness checks itself against synthetic kernels with known FLOPs, bytes, and energy. Every validation gate passes on all four GPUs.

| Check | NVIDIA Tesla T4 (70 W, 320 GB/s) | NVIDIA L4 (72 W, 300 GB/s) | NVIDIA A100-SXM4-80GB (400 W, 2039 GB/s) | AMD Instinct MI300X (750 W, 5300 GB/s) |
| --- | --- | --- | --- | --- |
| FP16 GEMM | 25.03 TF (38.5% of 65 TF) | 52.87 TF (43.7% of 121 TF) | **219.0 TF** (70.2% of 312 TF) | **605.1 TF** (46.3% of 1307 TF, 8K) |
| D2D copy BW | 236.7 GB/s (74.0% peak) | 230.1 GB/s (76.7% peak) | **1,730 GB/s** (84.8% peak) | **3,910 GB/s** (73.8% peak) |
| Energy counter vs. watt integral | 505.65 vs. 497.88 J (**1.5% diff**) | 295.46 vs. 283.75 J (**4.0% diff**) | 712.43 vs. 664.07 J (**6.8% diff**) | 3857.68 vs. 3828.25 J (**0.8% diff**) |
| Stage timing vs. GPU events | 164.75 vs. 164.57 ms (**0.11% diff**) | 207.96 vs. 207.78 ms (**0.09% diff**) | 18.83 vs. 18.64 ms (**1.00% diff**) | 166.44 vs. 166.23 ms (**0.12% diff**) |
| Tier 0 overhead | PASS (< 2% target) | PASS (-1.72% clock noise) | **+1.42%** (18.56 vs. 18.83 ms) | **+1.72%** (163.62 vs. 166.44 ms) |

### Phi-2 (2.7B, FP16) Prefill vs. Decode across 4 GPUs

Measured with `microsoft/phi-2` (`prompt_len=512`, `decode_tokens=64`). Tier 0 supplies headline timing and energy; Tier 1 traces 135k to 141k GPU kernels via `Correlation` IDs.

| GPU & Backend | Stage | Tier 0 Wall (ms) | Energy / Token | Roofline Placement | Dominant Kernels (Tier 1) |
| --- | --- | --- | --- | --- | --- |
| T4 (HF, B=1) | `prefill` (512 tok) | 184.3 warm (0.36 ms/tok) | 0.043 J/tok | `compute_bound` (19.23 TF, 29.6% peak) | 68.8% GEMM (`turing_fp16_s1688gemm`), 19.2% elementwise, 6.0% FMHA |
| T4 (HF, B=1) | `decode` (64 tok) | 2119.2 (33.1 ms/tok) | 2.183 J/tok | `memory_bound` (162.8 GB/s, 50.9% peak) | 82.8% GEMV (`internal::gemvx::kernel`), 6.5% copy, 5.5% FMHA |
| T4 (vLLM 0.36 eager) | `prefill` (512 tok) | 701.6 (1.37 ms/tok) | 0.054 J/tok | `compute_bound` (AI = 512.0) | `TRITON_ATTN` + fused `qkv_proj` (no FA2 on SM 7.5) |
| T4 (vLLM 0.36 eager) | `decode` (64 tok) | 3669.9 net (57.3 ms/tok) | 3.922 J/tok | `memory_bound` (AI = 1.00) | 41.8x latency/tok gap, 72.7x energy/tok gap |
| L4 (HF, B=1) | `prefill` (512 tok) | 61.9 (0.12 ms/tok) | 0.013 J/tok | `compute_bound` (43.93 TF, 36.3% peak) | 78.5% GEMM (`s1688`/`cutlass_80`/`s16816`), 11.0% elementwise, 7.2% copy |
| L4 (HF, B=1) | `decode` (64 tok) | 1987.1 (31.05 ms/tok) | 2.234 J/tok | `memory_bound` (169.3 GB/s, 56.4% peak) | **87.3% GEMV** (`internal::gemvx::kernel`), 5.7% copy, 2.5% `flash_fwd_splitkv` |
| L4 (vLLM 0.36 eager) | `prefill` (512 tok) | 63.9 (0.125 ms/tok) | 0.009 J/tok | `compute_bound` (41.6 TF, 34.4% peak) | `FLASH_ATTN` v2 + fused `qkv_proj` (11.0x faster prefill than T4 vLLM) |
| L4 (vLLM 0.36 eager) | `decode` (64 tok) | 2531.4 net (39.55 ms/tok) | 2.601 J/tok | `memory_bound` (132.1 GB/s, 44.0% peak) | 317.1x net latency/tok gap (325.1x raw), 298.0x net J/tok gap |
| A100-80GB (HF, B=1) | `prefill` (512 tok) | 41.5 (0.081 ms/tok) | 0.007 J/tok | `compute_bound` (73.46 TF, 23.5% peak) | 62.2% GEMM (`ampere_fp16_s16816gemm`), 18.5% elementwise, 12.4% copy |
| A100-80GB (HF, B=1) | `decode` (64 tok) | 2031.5 (31.74 ms/tok) | 2.879 J/tok | `latency_or_launch_bound` (166.9 GB/s, **8.2% peak**) | 56.7% split-K GEMM (`64x64_sliced1x2`), 19.6% elem, 13.4% copy (**83.0% GPU idle**) |
| A100-40GB (vLLM 0.36 eager) | `prefill` (512 tok) | 46.5 (0.091 ms/tok) | 0.011 J/tok | `compute_bound` (57.1 TF, 18.3% peak) | `FLASH_ATTN` v2 + fused `qkv_proj` (15.1x faster prefill than T4 vLLM) |
| A100-40GB (vLLM 0.36 eager) | `decode` (64 tok) | 2514.5 net (39.29 ms/tok) | 3.041 J/tok | `latency_or_launch_bound` (133.0 GB/s, **8.6% peak**) | 432.2x net latency/tok gap (440.2x raw), 274.4x net J/tok gap |
| MI300X (HF, B=1) | `prefill` (512 tok) | 21.0 (0.041 ms/tok) | 0.028 J/tok | `latency_or_launch_bound` (126.5 TF, 9.7% peak) | 56.7% Tensile GEMM (`MT192x128x64`), 25.2% elementwise, 7.1% `attn_fwd` |
| MI300X (HF, B=1) | `decode` (64 tok) | 1085.6 (16.96 ms/tok) | 5.927 J/tok | `latency_or_launch_bound` (316.5 GB/s, **6.0% peak**) | 35.6% skinny Tensile (`MT16x16x512`), 33.1% elem, 15.1% `attn_fwd` (**81.6% GPU idle**) |
| MI300X (HF, B=16) | `prefill` (8192 tok) | 155.3 (0.019 ms/tok) | 0.013 J/tok | `compute_bound` (274.3 TF, 21.0% peak) | 2.16x higher tok/s than B=1; exits launch-bound regime |
| MI300X (HF, B=16) | `decode` (1024 tok) | 1098.5 (1.07 ms/tok) | 0.554 J/tok | `latency_or_launch_bound` (15.8x higher tok/s) | 16x more tokens in +1.2% wall time (10.7x lower J/tok) |

Four concrete findings from comparing all four GPUs side by side:

- **Faster GPUs hit a Python kernel-launch wall at batch size 1 (Hypothesis H2)**: Going from T4 (`320 GB/s`) to L4 (`300 GB/s`) to A100 (`2,039 GB/s`, 6.8x more HBM bandwidth) leaves batch-1 eager HF decode at almost the exact same latency (`33.1` -> `31.05` -> `31.74 ms/tok`), while A100 bandwidth utilization collapses from `56.4%` (L4) down to **`8.2%`** (`166.9 GB/s`). The exact same launch wall shows up in eager vLLM (`enforce_eager=True`, no CUDA graphs): net decode is identical on L4 (`39.55 ms/tok`, `44.0%` BW) and A100-40GB (`39.29 ms/tok`, **`8.6%` BW**) despite A100 having 5.2x more HBM bandwidth. Even the MI300X (`5,300 GB/s`, 16.6x T4) only hits `6.0%` peak bandwidth (`16.96 ms/tok`). Tier 1 gap analysis pinned down the exact cause on both high-end chips: **83.0% of A100 decode wall time (`2,920` of `3,519 ms`) and 81.6% of MI300X decode wall time (`1,762` of `2,159 ms`) was GPU idle** waiting on Python CPU kernel launches across ~135k kernels. Raising MI300X batch size from `1` to `16` proved it directly: **16x more output tokens (1,024 vs. 64) finished in +1.2% wall time (`1098.5` vs. `1085.6 ms`)**, cutting latency/token **15.8x** and energy/token **10.7x** (`5.93` -> `0.55 J/tok`).
- **Prefill scales cleanly while decode stalls, widening the per-token gap**: Prefill drops monotonically with compute speed (`184.3 ms` T4 -> `61.9 ms` L4 -> `41.5 ms` A100 -> `21.0 ms` MI300X), pushing the batch-1 per-token latency gap from **~92x** (T4) to **256.8x** (L4, `173.6x` J/tok) and **391.5x** (A100, `406.7x` J/tok).
- **cuBLAS changes its decode kernel family across architectures**: On T4 and L4, batch-1 decode dispatches `internal::gemvx::kernel` (`82.8%` on T4, `87.3%` on L4). On A100 SXM, cuBLAS instead dispatches split-K tensor-core GEMMs (`ampere_fp16_s16816gemm_fp16_64x64_sliced1x2`, `40.7%`) for the same skinny-M matrix multiplies.
- **Tier 1 tracing inflates launch-heavy decode `1.7x` to `2.1x` on every GPU**: Decode wall time jumped `2.07x` (T4), `1.71x` (L4), `1.73x` (A100), and `2.04x` (MI300X) when CUPTI/ROCm tracing was on. That is why `iprof` enforces `min_tier` gating so headline timings never come from Tier 1.

### Dual-Process Co-location (`phi2_decode` + `rag_host_index`) across 4 GPUs

Synchronized `spawn` workers (`iprof colocate configs/colocate_rag_decode_index.toml`) testing pre-run 8-axis vector predictions against measured slowdowns and tail latency (Hypotheses H5 & H6).

| Platform & Mode | `phi2_decode` Solo -> Co-loc (Slowdown, p99) | `rag_host_index` Solo -> Co-loc (Slowdown) | Agg. Gain | Predicted vs. Actual (H6 Gap) |
| --- | --- | --- | --- | --- |
| T4 (CUDA MPS) | 2193 -> 2503 ms (`1.14x` mean, **`1.53x` p99**) | 28.4 -> 38.2 ms (`1.34x`) | **1.62x** | Pred `1.44x` vs. Act `1.34x` (`-0.09x`) |
| L4 (CUDA MPS) | 1979 -> 1966 ms (**`0.99x` mean, `1.00x` p99**) | 8.29 -> 9.12 ms (`1.10x`) | **1.92x** | Pred `1.00x` vs. Act `1.10x` (`+0.10x`) |
| A100 (CUDA MPS) | 1959 -> 1991 ms (**`1.02x` mean, `1.02x` p99**) | 6.94 -> 10.21 ms (`1.47x`) | **1.66x** | Pred `1.00x` vs. Act `1.47x` (`+0.47x`) |
| MI300X (time-slicing) | 1119 -> 1058 ms (**`0.95x` mean, `0.94x` p99**) | 6.44 -> 14.17 ms (**`2.20x`**) | **1.51x** | Pred `1.00x` vs. Act `2.20x` (**`+1.20x`**) |

- Every GPU gained **`1.51x` to `1.92x`** aggregate throughput when co-locating online Phi-2 decode with host-side RAG vector search (confirming Hypothesis H5).
- On **L4 under CUDA MPS**, co-location reached **`1.92x`** of the `2.00x` ideal with zero decode tail-latency regression (`p99 = 2040 ms` vs. `2041 ms` solo).
- On **A100 (`+0.47x` H6 gap)** and **MI300X (`+1.20x` H6 gap)**, `phi2_decode` saw virtually zero slowdown (`0.95x - 1.02x`) because the GPU was >80% idle, while `rag_host_index` slowed down `1.47x - 2.20x` from unmodeled host CPU/cache contention caused by eager PyTorch dispatching 135k kernels/sec. On **T4**, decode p99 jumped `1.53x` (`2.60 s` -> `3.99 s`) even though mean slowdown was `1.14x`.

### Multimodal Pinned vs. Pageable H2D Transfers (`multimodal_nvdec`)

At `batch_size=4`, switching `use_pinned_memory` from `false` to `true` cut Tier 1 `preprocess` H2D transfer time **`1.73x`** on L4 (`1.70` -> `0.98 ms`) and **`1.65x`** on A100 (`1.77` -> `1.07 ms`).

## Things that broke on real hardware (and what changed)

- **PyArrow Hive partition collision (Colab Linux)**: Sweep folders named `batch_size=1__prompt_len=512` caused `pq.read_table()` to infer `batch_size` as a string Hive partition column, colliding with `batch_size: int32` inside `stages.parquet`. Switched to `pq.ParquetFile(path).read()` and `batch_size-1` folder names.
- **Quadratic gap-attribution stall (MI300X ROCm)**: `_attribute_gap()` originally scanned all CPU/runtime ops linearly for every GPU idle gap (`O(N_gaps * N_ops)`), stalling for >10 minutes on 125k MI300X gaps. Replacing it with a sorted `bisect` + prefix-max `_IntervalIndex` (`O(N log M)`) cut parsing to <1 second.
- **`amdsmi` `"N/A"` truthiness bug (ROCm 10.2)**: `amdsmi_get_power_info()` returned `{'average_socket_power': 'N/A', 'current_socket_power': 148}`. Using `or` short-circuited on the truthy string `"N/A"` and dropped all power samples until we explicitly checked `in (None, "N/A")`.
- **Ultra-fast GPU validation scaling (MI300X)**: 30 iterations of `4096x4096` FP16 GEMM ran in `6.85 ms` on MI300X, making ~1 ms of `amdsmi` snapshot work look like 21% overhead. Auto-scaling `gemm_iters` during warmup to target >= 160 ms dropped Tier 0 overhead to `+1.72%`.
- **Unregistered GPU spec (Colab L4)**: Running on L4 initially produced `spec=none` and `coverage=38%` in co-location reports because `NVIDIA L4` (`121 TF` dense FP16, `300 GB/s`, `24 GiB`, `72 W`) was missing from `GPU_SPECS`. Added `"l4"` to `src/iprof/analysis/hardware.py`.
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

See [docs/RUNBOOK.md](docs/RUNBOOK.md) for copy-paste Google Colab (T4/L4/A100) and Hot Aisle (MI300X) setups, and [docs/PLUGIN_GUIDE.md](docs/PLUGIN_GUIDE.md) to add a new workload in one file with zero harness edits.

## Next

- Run the 64-cell M5 RAG characterization sweep (`configs/rag_sweep_m5.toml`) and Tier 2 Nsight Compute (`ncu`) warp-stall corroboration on a bare-metal lab A100 node (where `nvidia-smi -mig 1` and `ncu` hardware counters are unlocked).
- Compare all three GPU sharing modes (**time-slicing vs. CUDA MPS vs. MIG**) side by side with `iprof colocate`.

## License

MIT
