# Decisions Log

Dated record of architectural, methodological, and engineering decisions for `iprof` and why each was made.

---

## 2026-07 (Design Phase, v0.1)

### 1. Fixed-shape stage resource vector (`StageRecord`) with `None` for unmeasured fields
- **Decision**: Every stage of every workload emits one row of a fixed-shape `StageRecord` covering compute, memory bandwidth, VRAM, fixed-function engines, idle gaps, CPU, host memory, storage, network, PCIe, energy, and throttling. Unmeasured fields stay `None`, never `0`.
- **Why**: Conflating `0` with "not measured" produced uninterpretable numbers in the v1 harness. A uniform vector lets complementarity scoring and roofline analysis run over any new workload without modifying analysis code.

### 2. Physical quantities over vendor utilization percentages
- **Decision**: Measure physical quantities (exact joules from NVML energy counter, bytes, FLOPs, per-kernel microseconds, and ratios to hardware peak specifications recorded in `manifest.json`) rather than utilization % or utilization integrals.
- **Why**: Utilization % only reports the fraction of intervals a unit was non-idle (a kernel can show 100% GPU util at 3% peak FLOPs). The v1 "energy proxy" (integral of utilization %) had no physical units and is discarded.

### 3. Three fidelity tiers run as separate passes
- **Decision**: Split instrumentation into Tier 0 (counters only, target <2% overhead), Tier 1 (CUPTI / `torch.profiler` kernel + memcpy tracing), and Tier 2 (Nsight Compute hardware counters on selected hot kernels). Run tiers as separate passes over identical configs.
- **Why**: CUPTI tracing distorts launch-bound stages, and Nsight Compute replays kernels many times, inflating wall time by orders of magnitude. Separating passes guarantees headline timing/energy numbers (Tier 0) are never contaminated by attribution overhead (Tier 1/2).

### 4. Strict separation of collection and analysis
- **Decision**: Collectors and the runner write raw records (`manifest.json`, Parquet tables, `raw/` traces) and perform no inline roofline placement, bottleneck labeling, or complementarity scoring.
- **Why**: In v1, inline derived metrics contained bugs that forced re-running entire experiments to fix. Offline analysis over raw Parquet lets derivations be corrected and re-run in seconds.

### 5. Single-file workload plugin contract
- **Decision**: Workloads plug into the harness through one context manager call per stage (`with run.stage("name", phase=...)`) and four plugin methods (`declare_stages`, `setup`, `run`, `config_space`). Adding a new workload must require creating one file with zero harness edits.
- **Why**: The primary deliverable is reusable lab infrastructure; keeping the instrumentation surface minimal is what makes collaborators actually adopt it.

### 6. Per-process host attribution
- **Decision**: Measure host CPU, RSS, page faults, and storage I/O per-process (`psutil.Process(pid)`, `/proc/<pid>/stat`, `/proc/<pid>/io`) rather than system-wide totals.
- **Why**: Shared rental nodes have unobservable neighbor activity; v1 reported ~100 GB system RAM that belonged to the host rather than the workload.

---

## 2026-08-06 (Initial Implementation, M1 Skeleton)

### 7. Capability-probing and fail-soft collector activation
- **Decision**: Probe all environment capabilities once at startup (`iprof.core.probe.probe_environment`), catching all exceptions and recording absent capabilities plus reasons into `manifest.json`. The runner disables any collector whose `required` capability set is not met rather than failing startup.
- **Why**: The same codebase must run cleanly on Windows/CPU-only dev boxes, rented consumer GPUs (missing DCGM, RAPL, PMU, eBPF, MIG), AMD ROCm machines, and datacenter A100/H100 lab nodes. The disabled-collector list in `manifest.json` also acts as a machine-generated hardware requirements artifact.

### 8. Vendor-neutral GPU collector interfaces and optional extras
- **Decision**: Define vendor-neutral base collectors (starting with `GpuEnergyCollector` with `NvidiaEnergyCollector` and `AmdEnergyCollector` subclasses) and tag every GPU `StageRecord` with `gpu_vendor`. Keep `nvidia-ml-py`, `amdsmi`, and `torch` as optional dependency extras in `pyproject.toml`.
- **Why**: Lets the harness install and run unit tests on any machine without CUDA/ROCm, and lets analysis select the right hardware peak denominator per vendor.

---

## 2026-12-31 (Repo Alignment & Documentation Setup)

### 9. Rename repository folder to `iprof` and establish `docs/` workspace files
- **Decision**: Rename the local project directory from `ML-Inference-Profiling-Infrastructure` to `iprof` to match the renamed GitHub repo (`Djninja926/iprof`), and maintain `docs/AGENTS.md`, `docs/DECISIONS.md`, `docs/LEARNING.md`, and `docs/PROGRESS.md` alongside `docs/InferenceProfilingHarness_Design.md`.
- **Why**: Keeps local paths, package name (`iprof`), and GitHub remote consistent, and gives every session a durable record of architecture, decisions, empirical lessons, and milestone progress.

### 10. Gitignore local design/agent docs and enforce single-contributor GitHub history
- **Decision**: Add `docs/InferenceProfilingHarness_Design.md` and `docs/AGENTS.md` to `.gitignore`, keep `docs/DECISIONS.md`, `docs/LEARNING.md`, and `docs/PROGRESS.md` trackable, and require all git commits/pushes to be authored solely by Apia with no AI/agent co-author trailers.
- **Why**: Keeps working design/agent instructions local while keeping public repo history clean and attributed solely to the project owner.

### 11. 8-phase build plan with CUPTI stage annotations, analytical roofline fallback, and coverage-aware complementarity
- **Decision**: Structure implementation into 8 phases (M1a-M1d -> offline analysis -> M2/M3 validation & Phi-2 -> M4/M5/M6 RAG & multimodal -> M7/M8 co-location & handoff). Specifically: (a) add `min_tier` gating to collectors, (b) use `torch.profiler.record_function` + `Correlation` IDs for CUPTI stage alignment, (c) pair measured Tier 2 counters with an analytical transformer FLOP/byte roofline model for T4/4090 GPUs, and (d) report `coverage` + `missing_dims` alongside complementarity scores when counters are absent.
- **Why**: Prevents Tier 1 overhead from contaminating Tier 0 runs, avoids monotonic-vs-CUPTI clock drift, keeps roofline analysis usable on T4 and consumer GPUs where DCGM/ncu are restricted, and prevents missing counters from inflating co-location scores.

### 12. Explicit PyArrow schemas and conditional child-table emission (Phase 1 / M1a)
- **Decision**: Define explicit PyArrow schemas (`STAGES_SCHEMA`, `KERNELS_SCHEMA`, `TRANSFERS_SCHEMA`, `TIMESERIES_SCHEMA`, `GAPS_SCHEMA`) in `src/iprof/schema/parquet.py`, serialize `StageRecord.metadata` as a JSON string (`metadata_json`), default `gpu_vendor` to `Vendor.NONE`, and have `Run.__exit__` always emit `manifest.json`, `stages.parquet`, and `raw/` while writing child Parquet tables (`kernels`, `transfers`, `timeseries`, `gaps`) only when populated.
- **Why**: Without explicit schemas, PyArrow infers all-`None` GPU columns on CPU-only runs as `null` type, which breaks merging CPU and GPU runs later. Storing free-form workload metadata in `metadata_json` keeps plugin experiments flexible without migrating Parquet schemas, while enforcing every typed metric column strictly.

### 13. Short-stage sampling guard, exact-energy precedence, and Linux-native PMU/RAPL (Phase 2 / M1b)
- **Decision**: (a) When a `SamplingCollector` sees zero samples inside a stage's `[start_ns, end_ns]`, skip aggregation so sampled fields stay `None` and record `sample_count = 0` plus per-collector counts in `metadata`; (b) let exact cumulative `NvidiaEnergyCollector` average power take precedence over `NvmlSamplingCollector` sampled power; (c) filter benign NVML bits (`gpu_idle`, `applications_clocks_setting`) out of throttle calculations; and (d) access Linux PMU counters directly via `ctypes` `perf_event_open` so no extra C/Python dependency is required.
- **Why**: Prevents short stages (like 2 ms tokenization) from emitting fake zero clocks/power, keeps exact energy numbers from being overwritten by coarser 20 ms samples, avoids misclassifying idle GPUs as throttled, and keeps the core package lightweight.

### 14. Correlation ID stage joins, post-run Tier 1 backfill, and external vLLM trace ingestion (Phase 3 / M1c)
- **Decision**: Wrap every Tier 1 stage in `torch.profiler.record_function("iprof::stage::<name>::<rep>")`, join GPU kernels and memcpys back to stages via CUPTI `Correlation` IDs in `cupti_trace.py`, backfill `StageRecord` rows inside `CuptiCollector.run_end()` before `Run._flush_artifacts()` writes Parquet, and expose `ingest_external_trace()` supporting `.json` and `.json.gz` traces without `iprof` markers.
- **Why**: Avoids comparing Python monotonic clocks against Kineto/CUPTI clocks, handles asynchronous GPU kernels that finish after the CPU exits a stage, and lets the exact same parser process vLLM `VLLM_TORCH_PROFILER_DIR` worker traces.

### 15. Targeted Tier 2 Nsight Compute ingestion, pkgutil plugin auto-discovery, and hash-verified sweep resumability (Phase 4 / M1d)
- **Decision**: (a) Separate Tier 2 hot-kernel selection (`select_hot_kernels`) and `ncu --csv` invocation (`build_ncu_command`) from `NcuCollector` CSV ingestion so `ncu` kernel replay never touches Tier 0/1 runs; (b) discover `WorkloadPlugin` subclasses dynamically via `pkgutil.iter_modules` (plus `module:Class` specs) so adding a new workload requires zero edits to harness core files; and (c) verify `manifest.json` `config_hash` + `tier` alongside `stages.parquet` before skipping completed sweep cells.
- **Why**: Keeps Nsight Compute replay overhead isolated to top-K hot kernels, enforces the Design Doc Section 8.2 modularity gate by construction, and prevents stale or partially crashed cells from being mistakenly treated as completed during long sweeps.

### 16. Analytical transformer roofline cross-check and coverage-weighted complementarity scoring (Phase 5 / M7 core)
- **Decision**: (a) Compute roofline placement from Tier 2 hardware counters when present and fall back to an analytical transformer FLOP/byte model (`TransformerDims`) on GPUs where DCGM/ncu counters are restricted, flagging discrepancies above 25% rather than averaging them; (b) enforce mechanistic corroboration (warp stalls, roofline regime, idle gaps, or kernel dominance) before asserting a bottleneck label, reporting `unresolved` otherwise; and (c) compute complementarity only over `shared_dims`, emitting `coverage`, `missing_dims`, `complementarity_score`, `confidence_weighted_score`, and linear `predicted_slowdown`.
- **Why**: Keeps roofline analysis accurate on T4 and RTX 4090 GPUs, prevents speculative bottleneck claims, and ensures VM runs with missing counters (like RAPL or storage) never outrank well-observed co-location candidates.

### 17. Dual-backend Base LLM plugin (vLLM + single-process HF) and Section 10 self-calibrating validation suite (Phase 6 / M2 + M3)
- **Decision**: (a) Implement `run_validation_suite()` covering CPU baseline, FP16 GEMM, D2D copy, roofline ridge separation, energy counter vs. integrated power agreement, CUDA event timing, and Tier 0/1 overhead, wired directly into `iprof validate`; and (b) build `BaseLlmPlugin` with three backends (`vllm` with `enable_chunked_prefill=False` + `VLLM_TORCH_PROFILER_DIR` ingestion, `hf` single-process KV-cache PyTorch for clean in-process Tier 1 CUPTI tracing, and `synthetic` for CPU CI).
- **Why**: Lets us calibrate `iprof` against known ground truth whenever moving onto Google Colab T4/A100 or Hot Aisle AMD MI300X nodes, and lets us run both production vLLM serving and single-process PyTorch CUPTI tracing through the exact same plugin interface.

### 18. Configuration-driven RAGO paradigms and single-file Multimodal modularity gate (Phase 7 / M4-M6)
- **Decision**: Express all four RAGO paradigms (`hyperscale`, `long_context`, `iterative`, `rewrite_rerank`) as TOML configurations over one 15-stage `RagWorkloadPlugin`, and implement `MultimodalLlmPlugin` as a single self-contained file (`src/iprof/workloads/multimodal.py`) with zero edits to any harness core file.
- **Why**: Directly tests Hypothesis H4 (that RAGO paradigms differ by stage composition and time share rather than requiring separate codebases) and passes Design Doc Section 8.2's modularity acceptance gate in practice.

### 19. Spawn-isolated dual-process co-location with pre-run prediction lock-in (Phase 8 / M7 + M8)
- **Decision**: Use `multiprocessing.get_context("spawn")` with a `Barrier(2)` in `src/iprof/core/colocate.py`, run both tenants solo first to compute and lock in `score_pair()`'s `predicted_slowdown` before co-location begins, and report per-tenant mean/p95/p99 slowdown, normalized aggregate throughput gain (`throughput_ratio_a + throughput_ratio_b`), and the H6 prediction gap (`actual_max_slowdown - predicted_slowdown`).
- **Why**: `fork` crashes CUDA contexts, locking the prediction before co-location guarantees honest Hypothesis H6 testing, and p95/p99 tail latency alongside aggregate throughput answers the real serving objection to GPU multiplexing.

### 20. Direct `ParquetFile.read()` and Hive-safe sweep directory naming (Colab T4 hardware fix)
- **Decision**: Read single Parquet files via `pyarrow.parquet.ParquetFile(path).read()` instead of `pq.read_table(path)`, change `make_config_id` directory separators from `key=val` to `key-val`, increase M2 GPU warmup to 25 matmuls, and verify `perf_event_open` directly inside `_probe_pmu()`.
- **Why**: Caught on the first Google Colab Linux T4 run: `pq.read_table` triggered `ParquetDataset(partitioning="hive")` on parent directories containing `batch_size=1`, colliding string partition columns with the typed `int32` `batch_size` column. Direct `ParquetFile.read()` also reads already-recorded `batch_size=1` directories cleanly without re-running experiments.
