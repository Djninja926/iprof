# Learning Log

Notes on what I am learning as we build `iprof`, plus hardware quirks and mistakes from v1 that we are trying not to repeat.

---

## Things that tripped us up in v1 (and why the new design fixes them)

### 1. Reserved VRAM is not the working set
In v1, VRAM usage always showed up as ~13.95 GB no matter what the pipeline was doing. That happened because `nvidia-smi` and PyTorch's caching allocator report reserved memory (the big pool the framework grabs up front), not the bytes actually allocated by tensors.
- Example: a model might allocate 5.2 GB for weights and 0.6 GB for KV cache, while vLLM or PyTorch reserves 14 GB from the driver. If you feed 14 GB into a co-location check on a 16 GB T4, you will conclude nothing else fits, even though 8+ GB is actually unused inside that pool.
- Takeaway: record `memory_allocated` (high-water mark and delta), `memory_reserved` (so we can see fragmentation), KV cache bytes separately, and NVML device totals for allocations made outside PyTorch (like FAISS or NVDEC).

### 2. System-wide host RAM measures your neighbors, not your job
On shared rental boxes, v1 reported ~100 GB of RAM usage. That was the whole machine, including other tenants. Every host metric (CPU time, RSS, page faults, disk I/O) has to come from per-process counters (`psutil.Process(pid)`, `/proc/<pid>/stat`, `/proc/<pid>/io`).

### 3. Integrating GPU utilization % is not energy
NVML's GPU utilization number only tells you what fraction of recent sample windows had at least one kernel running. A single tiny kernel keeping 2 SMs busy can register as 100% utilization while drawing 70 W instead of 350 W. Integrating that percentage over time has no physical units.
- Fix: read `nvmlDeviceGetTotalEnergyConsumption` (cumulative millijoules since driver load) at stage start and end and subtract. On consumer AMD GPUs that lack an accumulator, fall back to trapezoidal integration of sampled watts and tag the row so we know it was integrated.

### 4. Batch size 1 hides everything under kernel launch overhead
In v1 RAG runs at batch size 1, all four RAGO paradigms looked almost identical at ~16% GPU utilization. The kernels were so tiny that the GPU spent most of its time sitting idle waiting for the CPU to launch the next kernel.
- Fix: sweep batch size, and in Tier 1 (CUPTI) explicitly measure GPU idle gaps between kernels so we can tell "waiting on CPU launch" apart from "blocked on an external vector DB call."

### 5. Linux page cache makes warm storage runs look free
If you read a 4 GB model file twice, the first run hits disk and the second run reads straight from Linux page cache in RAM. Reading only syscall bytes (`rchar` in `/proc/<pid>/io`) makes both runs look like 4 GB of disk I/O; reading only block bytes (`read_bytes`) makes the second run look like 0 bytes.
- Fix: record both `rchar`/`wchar` and `read_bytes`/`write_bytes`. Their ratio gives the page cache hit rate, and the manifest records whether the cache was cold or warm.

---

## Hardware and OS details to keep in mind

- **Consumer GPUs vs. datacenter GPUs**: An RTX 4090 is fast, but GeForce drivers lock down DCGM profiling fields and full Nsight Compute metric sets, and consumer cards do not support MIG. Rental VMs also hide RAPL (CPU/DRAM energy), CPU PMU counters (IPC), uncore memory bandwidth, and eBPF. That is why `iprof` probes capabilities at startup and logs what was missing instead of crashing.
- **PCIe link speed lies unless you check it**: Rental hosts often wire a Gen4 x16 card into a Gen3 x8 slot. Moving 1 GB over Gen4 x16 (~31.5 GB/s peak) looks cheap; over Gen3 x8 (~7.9 GB/s peak) it takes 4x longer. Always log the negotiated link generation and width in `manifest.json`.
- **Windows dev vs. Linux nodes**: Local development happens on Windows, where `/proc/<pid>/io`, `/proc/<pid>/stat`, RAPL, and `os.geteuid()` do not exist. Keeping hardware and Linux dependencies optional and fail-soft lets us write and test the core harness, schema, and analysis code locally before running on T4/4090/A100 Linux nodes.
- **Baseline sanity check (Phi-2 on T4 via vLLM)**: Earlier lab measurements saw roughly a 62x per-token gap between compute-bound prefill (~86% GEMM) and memory-bound decode (~93% GEMV). Reproducing that result is our end-to-end check that the new profiler actually works.

---

## Phase 1 notes (Schema, Manifest & Core Polish)

### 6. Why Parquet needs an explicit schema instead of type inference
When `stages.parquet` is written on a CPU-only machine, every GPU column (`gpu_energy_j`, `gpu_dram_bytes`, `gpu_device_used_bytes`) is `None` in every row.
- Example: if you hand those Python dicts directly to `pyarrow.Table.from_pylist(rows)` with no schema, PyArrow looks at `[None, None, None]` and assigns column type `null`. Later, when you combine that file with a T4 run where `gpu_energy_j` is `float64`, the table merge fails with a schema mismatch.
- Fix: define explicit PyArrow schemas (`STAGES_SCHEMA`, `KERNELS_SCHEMA`, `TRANSFERS_SCHEMA`, `TIMESERIES_SCHEMA`, `GAPS_SCHEMA`) where every optional metric has its real physical type (`float64`, `int64`, `int32`) and `nullable=True`. Also default `gpu_vendor` to `Vendor.NONE` (stored as `"none"`), so the vendor column is never null.
- Another small catch: `0.0` and `None` mean completely different things. In a short 2 ms tokenization stage, `cpu_system_s = 0.0` means zero kernel CPU time was measured, while `gpu_energy_j = None` means no GPU energy collector ran. Explicit nullable columns keep both distinct all the way through Parquet round-trips.

### 7. Why `manifest.json` captures hardware state at run time
Two runs of the exact same model script can give different throughput numbers for reasons that never show up in `stages.parquet`:
- Example: a rental box puts an RTX 4090 in a PCIe Gen3 x8 slot instead of Gen4 x16, or caps the GPU power limit at 300 W instead of 450 W, or leaves model weights warm in the Linux page cache from a previous run.
- Fix: `Run.__exit__` writes `manifest.json` beside the Parquet files with the git commit, config hash, host CPU/NUMA layout, GPU model, driver/CUDA versions, negotiated PCIe link gen/width, enforced power limit, starting SM/memory clocks, page cache state, sharing mode, capability probe reasons, and active/disabled collectors.

### 8. Two-gate collector activation (tier gate before capability gate)
Checking only capabilities is not enough. On a Linux GPU box where `torch` + CUDA are installed, `Capability.CUPTI` is present even during a Tier 0 run. If a caller passes the full collector list into a Tier 0 run, a missing tier check would turn on `torch.profiler` and inflate launch-bound timings. Putting `min_tier` on `Collector` and checking `cls.min_tier.value > self.ctx.tier.value` first guarantees Tier 0 stays counters-only.

---

## Phase 2 notes (Tier 0 Collectors & Sampling Framework)

### 9. Why short stages get `None` from a background sampler
A background thread polling NVML every 20 ms takes readings at t = 0 ms, 20 ms, 40 ms. If a tokenization stage runs from t = 5 ms to t = 7 ms (2 ms long), zero samples land inside its `[start_ns, end_ns]` window.
- If you write `0` for `gpu_sm_clock_avg_mhz` or `gpu_temp_max_c`, downstream analysis thinks the GPU froze at 0 MHz and 0 C.
- Instead, `SamplingCollector` checks `len(window) == 0`, skips `_aggregate_samples`, leaves all sampled fields as `None`, and sets `sample_count = 0` so analysis knows no samples landed in that stage.

### 10. Two NVML quirks that quietly corrupt profiles if missed
- **Idle bit in throttle reasons**: `nvmlDeviceGetCurrentClocksThrottleReasons` sets bit `0x1` (`gpu_idle`) whenever the GPU has no active work. Counting any nonzero mask as throttling would flag every CPU-only stage as 100% throttled. We only count real slowdown bits (`sw_power_cap`, `hw_slowdown`, `sw_thermal_slowdown`, `hw_thermal_slowdown`, `hw_power_brake_slowdown`, `sync_boost`).
- **PCIe RX vs. TX direction**: NVML reports PCIe throughput from the GPU's perspective, not the host's. `NVML_PCIE_UTIL_RX_BYTES` is bytes received by the GPU (Host-to-Device, H2D). `NVML_PCIE_UTIL_TX_BYTES` is bytes transmitted by the GPU (Device-to-Host, D2H). Swapping those flips model-loading H2D traffic into D2H.

### 11. RAPL microjoule wraparound math
Intel and AMD RAPL sysfs counters (`energy_uj`) are 32-bit accumulators that roll back to 0 once they pass `max_energy_range_uj` (often every 1 to 5 minutes under heavy load).
- Example: `max_energy_range_uj = 1,000,000`, stage starts at `950,000` uJ, counter rolls past 1,000,000, and stage ends at `150,000` uJ.
- Naive subtraction gives `-800,000` uJ. With rollover math `(max_range - start) + end = (1,000,000 - 950,000) + 150,000 = 200,000` uJ (0.2 J).

### 12. PyTorch allocator stats + NVML device VRAM together
During a prefill stage, PyTorch might have `4.5 GB` allocated by tensors, `5.2 GB` high-water mark during attention activations, and `7.0 GB` reserved in its caching pool. Meanwhile NVML reports `9.5 GB` used on the device because a 2.5 GB FAISS index or NVDEC surface lives outside PyTorch. Recording all four numbers (`gpu_alloc_high_water_bytes`, `gpu_alloc_delta_bytes`, `gpu_reserved_bytes`, `gpu_device_used_bytes`) lets us see working set, pool fragmentation, and non-PyTorch allocations at the same time.

---

## Phase 3 notes (Tier 1 CUPTI Tracer & Idle-Gap Analyzer)

### 13. Why CUDA async execution breaks raw timestamp joins
CUDA kernel launches are asynchronous. The CPU calls `cudaLaunchKernel`, drops a command into the stream queue in 10 us, and immediately moves on to Python code.
- Example: suppose `prefill` runs on the CPU from `ts = 900 us` to `1200 us` and launches a GEMM at `ts = 1000 us` (`correlation = 101`). Because earlier work is still on the GPU, that GEMM actually runs on the GPU from `ts = 1300 us` to `1500 us`, after the CPU has already entered `decode` (`ts = 1250 us` to `1600 us`).
- If you match kernels to stages by checking whether the GPU timestamp falls inside the CPU stage window, that GEMM gets blamed on `decode`.
- Fix: wrap each stage in `torch.profiler.record_function("iprof::stage::<name>::<rep>")`, match the CPU `cudaLaunchKernel` call to the enclosing stage span on the CPU timeline, and then join the GPU kernel to that CPU call by its exact `correlation` integer (`101`). That also gives exact launch latency: `1300 - 1000 = 300 us`.

### 14. Merging overlapping CUDA streams before measuring idle gaps
Suppose Stream 7 runs a kernel from `100 us` to `300 us` (200 us) and Stream 8 runs a second kernel from `200 us` to `400 us` (200 us) inside a 500 us stage.
- Total kernel time (`gpu_kernel_time_s`) is `400 us`, because two kernels each ran for 200 us.
- Actual GPU busy time is only `300 us` (`[100, 400]`), because the two streams overlapped from `200` to `300 us`.
- So real GPU idle time is `500 - 300 = 200 us`, not `500 - 400 = 100 us`. Merging intervals first keeps multi-stream overlap from undercounting idle gaps.

### 15. Pinned vs. pageable transfers and honest unattributed gaps
When `torch` copies a tensor from pageable host RAM (`Memcpy HtoD (Pageable -> Device)`), the CUDA driver has to copy it into an internal pinned staging buffer first before DMA can move it across PCIe, roughly halving throughput and blocking async overlap. Recording `pinned` on every row in `transfers.parquet` exposes that bottleneck immediately. On the gap side, if an idle window has no overlapping CUDA sync, blocked marker, launch call, or CPU op, we label it `unattributed` instead of guessing so we can audit how much of a trace is actually explained.

---

## Phase 4 notes (Tier 2 Nsight Compute, Plugin Contract, Sweep Runner & CLI)

### 16. Why `ncu` replays kernels and how warp stall reasons prove the bottleneck
A GPU only has a limited number of physical performance counter registers on each SM. To collect FLOPs, DRAM bytes, L2 hit rate, occupancy, and 10 warp stall reasons for one kernel, Nsight Compute (`ncu`) saves GPU memory state and replays that same kernel 10 to 50 times in a row, reading a different subset of counters on each pass. That makes wall time 10x to 100x slower, so we only run Tier 2 on the top-K hot kernels picked from Tier 1.
- Example from a T4 / Phi-2 style comparison:
  - A compute-bound prefill GEMM shows `long_scoreboard` (waiting on DRAM/L2 loads) at ~8%, while `math_pipe_throttle` (execution pipes busy) + `not_selected` (warps ready to issue) account for ~82% of warp cycles.
  - A memory-bound decode GEMV shows `long_scoreboard` at ~78% of warp cycles, proving warps are sitting idle waiting for weights and KV cache rows to arrive from HBM/GDDR.
- That mechanistic warp-stall split is what turns a timing guess into a real bottleneck diagnosis.

### 17. Hash-verified resumability for grid sweeps
A RAG sweep over 4 batch sizes x 3 context lengths x 3 index sizes x 2 tiers is 72 runs. If a rented GPU node disconnects at run 51, re-running from scratch wastes hours. Writing each cell to `<output_dir>/<config_id>/tier_<n>/` and checking that both `stages.parquet` and `manifest.json` exist with the exact `config_hash` and `tier` lets `iprof run` skip runs 1 to 50 safely and pick up at run 51, while still re-running a cell if you edit a parameter in the TOML file.

---

## Phase 5 notes (Offline Analysis Engine)

### 18. Roofline ridge point math: why Phi-2 prefill is >200x higher intensity than decode
Every GPU has a roofline ridge point equal to `peak FLOP/s / peak memory bandwidth`.
- Example on an NVIDIA T4 (65 TFLOP/s FP16 dense, 320 GB/s GDDR6):
  `ridge point = 65e12 / 320e9 = 203.1 FLOPs/byte`.
- Now plug in Phi-2 (2.52B transformer-layer params, ~5.03 GB of FP16 weights) at `batch_size = 1`, `seq_len = 512`:
  - **Prefill** reads the 5.03 GB weights once and multiplies them by all 512 prompt tokens at once: ~2.66 TFLOPs over ~5.20 GB -> `512 FLOPs/byte`. That sits well to the right of `203.1`, so prefill is compute-bound (mostly dense GEMMs).
  - **Decode** generates 1 token per step, so it streams the same 5.03 GB weights plus the 0.17 GB KV cache from memory just to do ~5.20 GFLOPs -> `1.0 FLOP/byte`. That sits 200x below the ridge point, so decode is deeply memory-bandwidth-bound (mostly GEMVs).
- If a stage sits far below BOTH the compute ceiling and the bandwidth ceiling (efficiency < 15%), it is neither compute-bound nor memory-bound; it is launch-bound or latency-bound and gets sent straight to Tier 1 gap analysis.

### 19. How complementarity scoring ranks co-location pairs without getting fooled by missing data
To score whether Stage A and Stage B can share a node:
1. Check hard capacity first: if `VRAM_A + VRAM_B > 16 GiB` on a T4, the pair is inadmissible and scores `0.0` right away.
2. Intersect only the axes measured for BOTH stages (`shared_dims`). If a VM lacks RAPL and storage counters, `coverage = 4/8 = 0.50` and `missing_dims` lists every absent counter explicitly.
3. Compute orthogonality (`1 - cosine_similarity`) and penalize overlap/overflow on hard-contended resources (weighting `gpu_mem_bw` highest, because two stages each pulling 80% of HBM bandwidth produce a `1.6x` linear slowdown).
4. Rank using `confidence_weighted_score = complementarity_score * (0.5 + 0.5 * coverage)` so an incomplete VM measurement never outranks a fully measured orthogonal pair like offline `index_build` + online `decode`.

---

## Phase 6 notes (Validation Suite & Phi-2 Control Workload)

### 20. Calibrating a profiler before trusting it (M2 validation gates)
Before running a real LLM on a new GPU (like a Google Colab T4/A100 or a Hot Aisle MI300X), we run `iprof validate` against synthetic kernels whose exact FLOPs, bytes, and energy we know on paper:
- **4096x4096 FP16 GEMM** does `2 * 4096^3 = 137.4 GFLOPs` per matmul while touching only `3 * 4096^2 * 2 = 100.7 MB`, giving `1365 FLOPs/byte`. That sits far to the right of any GPU's ridge point (`compute_bound`).
- **256 MB D2D tensor copy** reads 256 MB and writes 256 MB (`512 MB` total) with near-zero arithmetic (`~0.25 FLOPs/byte`), sitting far to the left of the ridge point (`memory_bound`).
- **Steady power check** runs GEMMs for ~1.2 s and checks that the hardware energy counter (`nvmlDeviceGetTotalEnergyConsumption` or `amdsmi`) matches the trapezoidal integral of 20 ms sampled watts (`0.5 * (P0 + P1) * dt`). If one is off by 1000x, you immediately catch a millijoule vs. joule bug before publishing bad J/token numbers.

### 21. Why `enable_chunked_prefill=False` matters for vLLM prefill vs. decode profiling
Modern vLLM enables chunked prefill by default, which slices long prompts and packs prefill chunks into the same GPU batch as ongoing decode steps. That improves serving latency in production, but it mixes GEMM prefill kernels and GEMV decode kernels inside the same trace window so you cannot isolate the ~62x per-token gap. Setting `enable_chunked_prefill=False` and running an explicit `max_tokens=1` prefill pass separately from a `max_tokens=decode_tokens+1` decode pass (or using the single-process `hf` backend with `use_cache=True`) keeps prefill and decode cleanly separated.

---

## Phase 7 notes (RAG & Multimodal Plugins)

### 22. How one RAG pipeline turns into four RAGO paradigms via config alone
All four RAGO paradigms reuse the same 15-stage RAG plugin (`src/iprof/workloads/rag.py`), just toggling stage switches and knobs in TOML:
- **Hyperscale**: big index (`100k+` vectors), external vector DB retrieval (`measure_net_blocked` leaves the GPU idle during network RTT), no rewrite or rerank.
- **Long-context**: skips rewrite and rerank, pulls `top_k = 32` passages into an `8192`-token prompt so GPU prefill GEMMs dominate wall time.
- **Iterative**: runs 3 multi-hop loops of `query_rewrite -> query_embed -> vector_search -> retrieve_external`, interleaving short GPU bursts with network stalls.
- **Rewrite + rerank**: pulls 50 candidates and runs a cross-encoder `rerank` pass over all `batch_size * 50` query-passage pairs before shrinking to `top_k = 5`.

### 23. Why Multimodal NVDEC + pinned memory expose hidden complementarity
In `src/iprof/workloads/multimodal.py`, `media_decode` can run on the GPU's fixed-function NVDEC decoder hardware, which is physically separate from the SMs used by a text LLM's prefill or decode. Right after decode, `preprocess` transfers frames over PCIe. Switching `use_pinned_memory` between `true` and `false` lets Tier 1 `transfers.parquet` measure how much pageable staging slows down H2D copies and blocks compute overlap. And because `discover_plugins()` scans `iprof.workloads.*` dynamically, dropping `multimodal.py` into the folder made `iprof plugins` and `iprof run` pick it up with zero edits to any core harness file.

---

## Phase 8 notes (Co-location Experiment Runner & Handoff)

### 24. Time-slicing vs. CUDA MPS vs. MIG, and why p99 tail latency matters
Sharing a GPU across two processes behaves very differently depending on the mechanism:
- **Time-slicing (default)**: the GPU driver context-switches between processes one slice at a time. Kernels from Tenant A and Tenant B never execute on SMs at the same instant, so you pay context-switch latency without true spatial overlap.
- **CUDA MPS**: routes CUDA streams from both processes through one MPS server so kernels from Tenant A and Tenant B can occupy SMs concurrently. Throughput improves when resources are complementary, but both tenants still share the L2 cache and DRAM memory controllers.
- **MIG (A100/H100 only)**: hardware-partitions SMs, L2 cache slices, and memory controllers so one tenant cannot blow up the other's tail latency.
- Example of Hypothesis H6: suppose Tenant A (online decode, 20 ms solo, p99 = 24 ms) and Tenant B (offline index build, 100 ms solo) have a linear vector model `predicted_slowdown = 1.00x`. Under MPS, suppose decode actually runs at `25 ms` mean (`1.25x` slowdown) and `36 ms` p99 (`1.50x` tail inflation), while index build runs at `110 ms` (`1.10x`). Aggregate throughput is still a big win (`0.80 + 0.91 = 1.71x` vs `1.00x` solo), and the `+0.25x` H6 gap (`1.25x - 1.00x`) measures exactly how much unmodeled L2/memory-controller queuing adds beyond linear resource vectors.

---

## First Real GPU Run Notes (Google Colab NVIDIA Tesla T4)

### 25. First M2 hardware validation results on Tesla T4 (70 W cap, PCIe Gen3 x16, CUDA 13.0)
All 7 validation gates passed on the first run:
- **FP16 GEMM**: `26.17 TFLOP/s` (`40.3%` of 65 TFLOP/s peak under the T4's 70 W power limit).
- **D2D Copy**: `233.9 GB/s` (`73.1%` of 320 GB/s GDDR6 peak).
- **Roofline separation**: GEMM landed `compute_bound` (`AI = 1365.3 FLOP/B`), D2D landed `memory_bound` (`AI = 0.250 FLOP/B`) against the T4 ridge point of `203.1 FLOP/B`.
- **Energy cross-check**: NVML cumulative counter measured `497.000 J` vs. `482.944 J` from trapezoidal integration of 20 ms sampled watts (`2.8%` agreement).
- **Timing accuracy**: `iprof` measured `157.56 ms` vs. manual CUDA events at `157.33 ms` (`0.15%` error, `0.23 ms` difference).
- **Warmup quirk caught**: With only 5 warmup GEMMs, the T4 had not finished boosting its SM clock yet, making the raw baseline (`195.1 ms`) slower than the Tier 0 pass (`157.6 ms`). Raising warmup to 25 matmuls stabilizes P-state clocks before measuring overhead.

### 26. Two real Linux/Colab bugs caught immediately on hardware
- **PyArrow Hive partition collision**: `pq.read_table(path)` delegates to `ParquetDataset(partitioning="hive")`. Because our sweep directories were named `batch_size=1__prompt_len=512`, PyArrow treated `batch_size` as a string Hive partition column and crashed with `Field batch_size has incompatible types: int32 vs dictionary<values=string>`. Fix: read single files via `pq.ParquetFile(path).read()` AND use `-` instead of `=` in sweep `config_id` directory names so external tools like DuckDB/pandas never misparse them either.
- **Container seccomp vs. `perf_event_paranoid`**: Inside Colab's root container, `/proc/sys/kernel/perf_event_paranoid` is readable and <= 2, yet seccomp still returns `EPERM` on `perf_event_open`. Probing `perf_event_open` directly inside `_probe_pmu()` catches container seccomp blocks cleanly at startup.

### 27. Empirical Tesla T4 results: Phi-2 (HF), Tier 1 launch overhead, and CUDA MPS co-location
- **Re-validated M2 gates on T4**: all 64 tests passed on Linux+T4; NVML energy vs. 20 ms watt integral agreed to `1.5%` (`505.6 J` vs. `497.9 J`) and `iprof` vs. CUDA event timing agreed to `0.11%` (`164.75 ms` vs. `164.57 ms`).
- **Phi-2 (HF, FP16, `prompt_len=512`, `decode_tokens=64`) on T4**:
  - Tier 1 CUPTI parsed `141,186` CUDA kernels, `459` transfers, and `100,748` idle gaps via `Correlation` IDs:
    - Prefill kernels: `68.8%` GEMM (`turing_fp16_s1688gemm`), `19.2%` elementwise, `6.0%` Flash/FMHA attention, `5.3%` copy, `0.7%` norm. Roofline: `compute_bound` (`AI = 512.0 FLOP/B`, `19.23 TF`).
    - Decode kernels: `82.8%` GEMV (`internal::gemvx::kernel`), `6.5%` copy, `5.5%` attention, `4.4%` elementwise, `0.8%` norm. Roofline: `memory_bound` (`AI = 1.00 FLOP/B`, `162.8 GB/s`, `50.9%` of T4 peak BW).
  - Energy per token: `0.043 J/token` (prefill) vs. `2.183 J/token` (decode), a `50.9x` energy-per-token gap.
  - **Why Tier 0 and Tier 1 must stay separate**: on Tier 0, HF decode took `2119 ms`; on Tier 1 with CUPTI tracing `138,978` kernels, decode inflated `2.07x` to `4385 ms` (`2740 ms` GPU idle). Never report headline latency from a Tier 1 trace.
  - **Warmup matters**: without a warmup forward pass in `setup()`, Tier 0 prefill rep 0 paid cold cuBLAS JIT cost (`623 ms` mean vs. `184 ms` warm -> `0.36 ms/tok` warm prefill vs. `33.1 ms/tok` decode = `92x` per-token gap). Added `warmup_reps = 1` to `BaseLlmPlugin`.
- **Real CUDA MPS co-location on T4 (`phi2_decode` + `rag_host_index`)**:
  - Aggregate throughput gain: `1.62x` (vs. `1.00x` solo; `2.00x` ideal).
  - `phi2_decode`: `2193 ms` solo -> `2503 ms` co-located (`1.14x` mean slowdown), while p99 tail latency jumped `1.53x` (`2603 ms` -> `3993 ms`).
  - `rag_host_index`: `28.44 ms` -> `38.16 ms` (`1.34x` slowdown).
  - Pre-run linear prediction (`1.44x`) vs. actual max slowdown (`1.34x`): H6 gap = `-0.09x`.
- **vLLM V1 pitfalls caught on Colab**:
  - vLLM V1 forks `EngineCore` by default, which crashes with `Cannot re-initialize CUDA in forked subprocess` if the parent already initialized CUDA during capability/memory probing. Setting `VLLM_WORKER_MULTIPROC_METHOD=spawn` fixes it.
  - vLLM V1 enables `enable_prefix_caching=True` by default, which skips prefill on repeated identical prompts; setting `enable_prefix_caching=False` keeps prefill measurements honest.
  - On T4 (Turing SM 7.5), leaving `enforce_eager=False` caused vLLM 0.36.0 to spend 22 minutes (`1366.5 s`, `13,983 J`) running `torch.compile` and capturing 51 CUDA graphs during `model_load`. With `enforce_eager=True`, vLLM loaded in `78.4 s` and completed cleanly (`prefill = 701.6 ms` = `1.37 ms/tok` at `0.054 J/tok`; net `decode = 3669.9 ms` = `57.3 ms/tok` at `3.922 J/tok`, giving a `41.8x` per-token latency gap and `72.7x` energy/token gap). Note that on SM 7.5, vLLM falls back from FlashAttention-2 to `TRITON_ATTN`, making eager vLLM slower per token than PyTorch HF (`57.3` vs. `33.1 ms/tok`).

---

## Second Real GPU Run Notes (Hot Aisle AMD Instinct MI300X, ROCm 10.2)

### 28. Empirical AMD MI300X validation, Phi-2 launch-overhead discovery, and Hypothesis H6 confirmation
- **M2 hardware validation (all 7/7 gates passed, 65/65 tests passed on ROCm 10.2)**:
  - FP16 GEMM: `569.8 TFLOP/s` (4K, auto-scaled iterations) and `605.1 TFLOP/s` (8K, `46.3%` of 1307 TF peak).
  - D2D copy: `3,877` to `3,910 GB/s` (`73.8%` of 5300 GB/s HBM3 peak).
  - Energy agreement: `amdsmi` accumulator `3857.68 J` vs. trapezoidal 20 ms watt integral `3828.25 J` (`0.8%` error).
  - Timing accuracy: `166.44 ms` vs. `166.23 ms` GPU events (`0.12%` error).
  - Tier 0 overhead: `+1.72%` (`163.62 ms` raw vs. `166.44 ms` Tier 0, hitting the `< 2%` design target).
- **Why batch-1 HF Phi-2 decode on MI300X landed `latency_or_launch_bound` (confirming Hypothesis H2)**:
  - Even though MI300X has `16.6x` more HBM bandwidth than a T4 (`5300` vs. `320 GB/s`), batch-1 eager HF decode only ran `2.0x` faster (`16.5` vs. `33.1 ms/tok`), achieving just `6.0%` of peak bandwidth (`316.5 GB/s`) and burning `5.647 J/tok` (`190.3x` more energy/token than prefill's `0.030 J/tok`, with a `353.6x` per-token latency gap).
  - Tier 1 ROCm tracing (`135,168` kernels, `125,510` idle gaps) explained why: `1762 ms` of `2159 ms` (**81.6%**) of decode wall time was GPU idle waiting on Python CPU kernel launches.
  - **Batch-size scaling proof (`batch_size = 1` vs. `16` on MI300X)**: raising batch size 16x kept decode wall time essentially flat (`1085.6 ms` -> `1098.5 ms`, `+1.2%`) for 16x more output tokens (`64` -> `1024`), cutting per-token decode latency **15.8x** (`16.96` -> `1.07 ms/tok`) and energy/token **10.7x** (`5.93` -> `0.55 J/tok`) as all 16 batch items fit inside the existing GPU launch-idle slack. Meanwhile prefill jumped from `126.5 TF` (`9.7%`, launch-bound) to `274.3 TF` (`21.0%`, `compute_bound`, `2.16x` higher tok/s).
  - Real MI300X kernel names observed: Tensile fat tiles (`Cijk_..._MT192x128x64`) in prefill, skinny `N=16` Tensile tiles (`Cijk_..._MT16x16x512`) in decode, and AOTriton `attn_fwd.kd` (`7.1%` prefill, `15.1%` decode).
- **MI300X dual-process co-location (`phi2_decode` + `rag_host_index`, time-slicing) confirms Hypothesis H6**:
  - Aggregate throughput gain: `1.51x`.
  - `phi2_decode` saw zero slowdown (`1119 ms` -> `1058 ms`, `0.95x`), while `rag_host_index` slowed `2.20x` (`6.44 ms` -> `14.17 ms`).
  - Linear vector model predicted `1.00x` slowdown vs. `2.20x` actual max slowdown (H6 gap = `+1.20x`), exposing unmodeled host CPU/cache contention from eager PyTorch dispatching 130k kernels/sec.
- **ROCm 10.2 bugs caught and fixed**:
  - `amdsmi_get_power_info()` returned `average_socket_power = 'N/A'` alongside `current_socket_power = 148`; Python's `or` short-circuited on truthy `'N/A'` until fixed with an explicit `in (None, 'N/A')` check.
  - Quadratic `O(N_gaps * N_cpu_ops)` gap attribution stalled >10 minutes on 125k MI300X gaps; replaced with a sorted `bisect` + prefix-max `_IntervalIndex` (`O(N log M)`), cutting parse time to <1 second.
  - Default `30 x 4096^3` GEMM finished in `6.85 ms` on MI300X, making ~1 ms of `amdsmi` snapshots look like 21% overhead; auto-scaling `gemm_iters` to target >= 160 ms fixed it across all GPU speed tiers.

---

## Third and Fourth GPU Run Notes (Google Colab NVIDIA L4 & NVIDIA A100-SXM4-80GB)

### 29. NVIDIA L4 (Ada Lovelace, 24 GB GDDR6, 72 W, 300 GB/s): clean memory-bound decode and 1.92x MPS co-location
- **M2 hardware validation (66/66 tests passed, all gates passed)**:
  - FP16 GEMM: `52.87 TFLOP/s` (`43.7%` of 121 TF dense peak under 72 W cap).
  - D2D copy: `230.1 GB/s` (`76.7%` of 300 GB/s GDDR6 peak).
  - Energy agreement: `295.46 J` counter vs. `283.75 J` watt integral (`4.0%` error).
  - Timing accuracy: `207.96 ms` vs. `207.78 ms` CUDA events (`0.09%` error).
  - **Bug caught**: `NVIDIA L4` was missing from `GPU_SPECS` (`spec=none`), which dropped co-location vector coverage to `38%` until we added `"l4"` to `src/iprof/analysis/hardware.py`.
- **Phi-2 (HF, `B=1, prompt_len=512, decode_tokens=64`) on L4**:
  - Prefill: `61.91 ms` (`0.1209 ms/tok`, `0.01287 J/tok`, `43.93 TF` = `36.3%` of L4 peak, `compute_bound`), with `78.5%` GEMM kernels (`ampere_fp16_s1688gemm`, `cutlass_80_tensorop`, `ampere_fp16_s16816gemm`).
  - Decode: `1987.12 ms` (`31.05 ms/tok`, `2.234 J/tok`, `169.3 GB/s` = `56.4%` of L4 peak, `memory_bound`), with `87.3%` `internal::gemvx::kernel` GEMV across `134,946` kernels.
  - Per-token gap: `256.8x` latency/tok and `173.6x` energy/tok.
  - Tier 1 CUPTI inflated decode `1.71x` (`1987` -> `3406 ms`, `1873 ms` GPU idle).
- **Phi-2 (vLLM 0.36.0 eager, `enable_chunked_prefill=False`) on L4**:
  - Unlike T4 (SM 7.5, `TRITON_ATTN`, `701.6 ms` prefill), L4 (SM 8.9) activates native FlashAttention-2 (`FLASH_ATTN`) + fused `qkv_proj`: prefill dropped **11.0x** to `63.86 ms` (`0.1247 ms/tok`, `0.00873 J/tok`, matching HF's `61.91 ms`).
  - Decode took `2595.23 ms` raw (`2531.37 ms` net = `39.55 ms/tok`, `2.601 J/tok` net, `132.1 GB/s` = `44.0%` of L4 peak BW), giving a `317.1x` net (`325.1x` raw) per-token latency gap and `298.0x` net (`306.0x` raw) energy/token gap. With `enforce_eager=True` (no CUDA graphs), vLLM V1's EngineCore loop adds ~8.5 ms/token over HF eager decode (`39.55` vs. `31.05 ms/tok`).
- **L4 CUDA MPS co-location (`phi2_decode` + `rag_host_index`)**:
  - Best co-location result across all four GPUs: **`1.92x`** aggregate throughput gain (`2.00x` ideal), `0.99x` decode slowdown (`1979` -> `1966 ms`, p99 unchanged at `2040 ms`), and `1.10x` RAG slowdown (`8.29` -> `9.12 ms`), giving a tiny `+0.10x` H6 gap.

### 30. NVIDIA A100-SXM4-80GB (Ampere, 80 GB HBM2e, 400 W, 2039 GB/s): A100 mirrors MI300X on launch overhead
- **M2 hardware validation (all 7/7 gates passed)**:
  - FP16 GEMM: `219.0 TFLOP/s` (`70.2%` of 312 TF peak).
  - D2D copy: `1,730 GB/s` (`84.8%` of 2039 GB/s HBM2e peak).
  - Roofline separation PASS (ridge = `153.0 FLOP/B`); energy agreement `6.8%` (`712.43` vs. `664.07 J`); timing accuracy `1.00%` (`18.83` vs. `18.64 ms`); Tier 0 overhead **`+1.42%`** (`18.56 ms` raw vs. `18.83 ms` Tier 0).
- **Phi-2 (HF, `B=1, prompt_len=512, decode_tokens=64`) on A100**:
  - Prefill dropped to `41.51 ms` (`0.0811 ms/tok`, `0.00708 J/tok`, `73.46 TF` = `23.5%` peak, `compute_bound`, `62.2%` `ampere_fp16_s16816gemm`).
  - Decode stayed at `2031.53 ms` (`31.74 ms/tok`, `2.879 J/tok`) despite A100 having `6.8x` more memory bandwidth than L4 (`2039` vs. `300 GB/s`). Achieved bandwidth was only `166.9 GB/s` (`8.2%` of peak, `latency_or_launch_bound`), widening the per-token gap to `391.5x` latency/tok and `406.7x` energy/tok.
  - Tier 1 CUPTI (`139,232` kernels, `129,417` gaps) confirmed the exact same H2 launch wall seen on MI300X: **`2,919.9 ms` of `3,518.6 ms` (`83.0%`) of decode wall time was GPU idle** waiting on Python CPU kernel launches.
  - **cuBLAS kernel dispatch quirk on Ampere SXM**: unlike T4 (`82.8%`) and L4 (`87.3%`), which used `internal::gemvx::kernel` for batch-1 decode, A100 cuBLAS dispatched split-K tensor-core GEMMs (`ampere_fp16_s16816gemm_fp16_64x64_sliced1x2` at `40.7%` and `128x64` at `14.4%`, `56.7%` total) with `0.0%` `gemvx`.
- **Phi-2 (vLLM 0.36.0 eager, `enable_chunked_prefill=False`) on A100-40GB**:
  - Prefill with FlashAttention-2 + fused `qkv_proj` took `46.54 ms` (`0.0909 ms/tok`, `0.01108 J/tok`, `57.1 TF` = `18.3%` peak, `compute_bound`), `15.1x` faster than T4 vLLM (`701.6 ms`) and `1.37x` faster than L4 vLLM (`63.86 ms`).
  - Decode took `2561.07 ms` raw (`2514.53 ms` net = `39.29 ms/tok`, `3.041 J/tok` net, `133.0 GB/s` = `8.6%` of A100-40GB `1,555 GB/s` HBM2 peak, `latency_or_launch_bound`), giving a `432.2x` net (`440.2x` raw) per-token latency gap and `274.4x` net (`282.4x` raw) energy/token gap. Notably, eager vLLM decode latency was almost identical on A100 (`39.29 ms/tok`) and L4 (`39.55 ms/tok`) despite A100 having `5.2x` more HBM bandwidth, confirming the H2 host-dispatch bottleneck in vLLM when CUDA graphs are disabled.
- **A100 CUDA MPS co-location (`phi2_decode` + `rag_host_index`)**:
  - Aggregate throughput gain: `1.66x`. `phi2_decode` barely moved (`1959` -> `1991 ms`, `1.02x` mean and `1.02x` p99), while `rag_host_index` slowed `1.47x` (`6.94` -> `10.21 ms`), giving an H6 gap of `+0.47x` from host CPU dispatch contention.
- **Multimodal pinned memory speedup confirmed on both L4 and A100**:
  - At `batch_size=4`, enabling `use_pinned_memory=True` sped up Tier 1 `preprocess` H2D copies by `1.73x` on L4 (`1.70` -> `0.98 ms`) and `1.65x` on A100 (`1.77` -> `1.07 ms`).
