# Progress Tracker

Current status against the design doc milestones (Section 14 of `docs/InferenceProfilingHarness_Design.md`) and the 8-phase build plan.

Last updated: 2027-01-01

---

## Overall Milestone Summary

| Milestone | Scope | Status |
|---|---|---|
| **M1** | Instrumentation core (collectors, probe, runner, schema, manifest, sweep, CLI) | Complete (Phases 1-4 / M1a-M1d done; 66/66 tests passing across Windows, CUDA 13.0, ROCm 10.2) |
| **M2** | Synthetic validation suite (compute, bandwidth, energy, roofline, timing, overhead) | Complete & validated on 4 GPUs (NVIDIA T4, L4, A100-80GB; AMD MI300X) |
| **M3** | Base LLM workload plugin (Phi-2 via vLLM / PyTorch, prefill/decode gap + H2 launch wall) | Complete & validated on 4 GPUs (T4 HF + vLLM, L4 HF, A100 HF, MI300X B=1 & B=16) |
| **M4** | RAG workload plugin (full stage decomposition + 4 RAGO paradigm configs) | Complete & verified on T4, L4, A100, and MI300X |
| **M5** | RAG characterization sweep (batch, index, context, candidate grids) | Config ready (`configs/rag_sweep_m5.toml`, 64 cells x 2 tiers; ready for bare-metal A100 sweep) |
| **M6** | Multimodal LLM workload plugin (single-file modularity gate + NVDEC + pinned H2D) | Complete & verified on T4, L4 (`1.73x` pinned H2D), A100 (`1.65x` pinned H2D), MI300X |
| **M7** | Offline analysis suite (roofline, gaps, headroom, complementarity) & co-location experiment | Complete & validated on 4 GPUs (`1.51x - 1.92x` aggregate gain; H5 & H6 confirmed) |
| **M8** | Documentation, results write-up, and lab handoff | Complete (`README.md`, `PLUGIN_GUIDE.md`, `RUNBOOK.md`, `LEARNING.md`, `DECISIONS.md`) |

---

## What Is Already Built

- `src/iprof/core/types.py`: `Phase`, `Vendor`, `Tier`, `Capability` (18 capabilities), `StageRecord`, `RunContext`.
- `src/iprof/core/probe.py`: fail-soft environment capability probe + `to_manifest_dict()`.
- `src/iprof/core/runner.py`: `Run` and `stage()` context manager, LIFO teardown, capability gating.
- `src/iprof/collectors/base.py`: `Collector`, `IntervalCollector`.
- `src/iprof/collectors/psutil_process.py`: user/sys CPU, context switches, RSS, minor/major page faults.
- `src/iprof/collectors/gpu_energy.py` (+ `nvml_energy.py` shim): `GpuEnergyCollector`, `NvidiaEnergyCollector`, `AmdEnergyCollector`.
- `tests/test_smoke.py`: 5 CPU-only smoke tests.
- `.gitignore`: ignores `docs/InferenceProfilingHarness_Design.md` and `docs/AGENTS.md`.
- Git `origin`: updated to `https://github.com/Djninja926/iprof.git`.

---

## Known Gaps and Fixes Identified Before Phase 1

1. **`StageRecord` gaps (`src/iprof/core/types.py`)**:
   - Add `gpu_device_used_bytes` (NVML device VRAM), `gpu_sm_clock_avg_mhz`, `gpu_mem_clock_avg_mhz`, `gpu_temp_max_c`, `host_pinned_bytes`, `batch_size`, `input_tokens`, `output_tokens`, `sample_count`, and raw counter deltas so derived metrics can be recomputed offline.
   - Fix `gpu_vendor` default from `None` to `Vendor.NONE`.
   - Add typed child record dataclasses: `KernelRecord`, `TransferRecord`, `TimeseriesSample`, `GapRecord`.
2. **Tier gating (`src/iprof/collectors/base.py`)**:
   - Add `min_tier: ClassVar[Tier] = Tier.TIER_0` to `Collector` so Tier 0 runs never activate Tier 1/2 tracing collectors.
3. **Run artifact writing (`src/iprof/core/runner.py`)**:
   - Pass full `ProbeResult` (including absent `reasons`) into `RunContext`/`Run`.
   - Collect child records from collectors (`kernels`, `transfers`, `timeseries`, `gaps`) and flush `manifest.json` + Parquet tables on `Run.__exit__`.
4. **Short-stage sampling edge case**:
   - When `SamplingCollector` captures 0 samples inside a short stage (`[start_ns, end_ns]`), leave sampled fields as `None` (never `0`) and record `sample_count`.
5. **CUPTI clock alignment & vLLM profiling**:
   - Annotate stages with `torch.profiler.record_function("iprof::stage::<name>::<rep>")` and join CPU launch ops to GPU kernels/memcpys via `Correlation` IDs instead of comparing raw monotonic vs. CUPTI timestamps.
   - Support both vLLM mode (`enable_chunked_prefill=False`, explicit prefill/decode passes, ingesting `VLLM_TORCH_PROFILER_DIR` traces) and single-process PyTorch/HF KV-cache mode, plus a CUDA kernel classifier (`GEMM`, `GEMV`, `attention`, `norm`, `elementwise`, `copy`).
6. **Hardware peak registry & analytical roofline**:
   - Add a hardware peak table (T4, RTX 4090, A100, H100, MI250X, MI300X, PCIe Gen3/4/5) plus analytical transformer FLOP/byte calculations so roofline analysis works even on T4/4090 GPUs where DCGM/ncu counters are restricted.
7. **Complementarity missing-dimension policy**:
   - Compute cosine similarity and bandwidth contention only across dimensions observed for both stages; always report `coverage` and `missing_dims`.
8. **Small cleanups**:
   - Guard `os.geteuid()` in `src/iprof/core/probe.py` (`_probe_ebpf`) for Windows.
   - Update `README.md` capability count (12 -> 18) and docs references.

---

## 8-Phase Implementation Roadmap

### Phase 1: Schema, Manifest & Core Polish (M1a) - COMPLETE
- [x] Clean up leftover `docs/agent.md` and fix NTFS uppercase casing on `DECISIONS.md`, `LEARNING.md`, `PROGRESS.md` (verified clean on disk)
- [x] Set up local `.venv` and `pip install -e ".[dev]"`; verify existing `tests/test_smoke.py` passes
- [x] Fix `_probe_ebpf` Windows guard in `src/iprof/core/probe.py`
- [x] Extend `src/iprof/core/types.py` (`StageRecord` additions, `Vendor.NONE` default, `KernelRecord`, `TransferRecord`, `TimeseriesSample`, `GapRecord`)
- [x] Add `min_tier` gating to `Collector` (`src/iprof/collectors/base.py`) and `Run` (`src/iprof/core/runner.py`)
- [x] Build `src/iprof/schema/` (`manifest.py` + `parquet.py` writers and readers for `stages`, `kernels`, `transfers`, `timeseries`, `gaps`)
- [x] Wire `Run.__exit__` to emit `manifest.json` and Parquet tables into `output_dir`, with full unit tests (`tests/test_schema_and_core.py`, 13/13 passing)

### Phase 2: Tier 0 Collectors & Sampling Framework (M1b) - COMPLETE
- [x] Implement `SamplingCollector` base class in `src/iprof/collectors/base.py` (background thread, `[start_ns, end_ns]` slicing, 0-sample `None` preservation, `sample_count`)
- [x] `ProcIoCollector` (`src/iprof/collectors/proc_io.py`: `/proc/<pid>/io` syscall vs. block bytes and counts)
- [x] `NetworkCollector` (`src/iprof/collectors/network.py`: `psutil` bytes sent/recv, `/proc/net/snmp` TCP retransmits, `measure_net_blocked` helper)
- [x] `NvidiaGpuMemoryCollector` / `AmdGpuMemoryCollector` (`src/iprof/collectors/gpu_memory.py`: PyTorch allocator HWM/delta/reserved + NVML/amdsmi device VRAM)
- [x] `NvmlSamplingCollector` / `AmdSamplingCollector` (`src/iprof/collectors/gpu_sampling.py`: power, SM/mem clocks, temp, throttle bitmask filtering, NVDEC/NVENC, PCIe H2D/D2H)
- [x] `RaplCollector` (`src/iprof/collectors/rapl.py`: multi-socket CPU package + DRAM joules with counter wraparound handling)
- [x] `CpuSamplingCollector` & `PerfPmuCollector` (`src/iprof/collectors/cpu_sampling.py`: process active cores + Linux `perf_event_open` cycles/instructions/IPC)
- [x] Unit tests (`tests/test_tier0_collectors.py`, 27/27 total tests passing on Windows)

### Phase 3: Tier 1 CUPTI Tracer & Idle-Gap Analyzer (M1c) - COMPLETE
- [x] `CuptiCollector` (`src/iprof/collectors/cupti.py`: `min_tier=TIER_1`, `torch.profiler` + `record_function("iprof::stage::<name>::<rep>")`, Chrome trace dump to `raw/cupti_trace.json`, plus `ingest_external_trace` for vLLM `.json`/`.json.gz` traces)
- [x] Chrome trace parser (`src/iprof/collectors/cupti_trace.py`: Correlation ID joins for `kernels.parquet` and `transfers.parquet` with H2D/D2H direction and pinned vs. pageable flags)
- [x] Idle-gap analyzer emitting `gaps.parquet` (multi-stream busy interval merging; attributes gaps to `launch`, `host_cpu`, `io_or_network_blocked`, `sync`, or `unattributed`)
- [x] Unit tests (`tests/test_tier1_cupti.py`, 34/34 total tests passing)

### Phase 4: Tier 2 Nsight Compute, Plugin Contract, Sweep Runner & CLI (M1d) - COMPLETE
- [x] `NcuCollector` (`src/iprof/collectors/ncu.py`: `min_tier=TIER_2`, `select_hot_kernels`, `build_ncu_command`, `parse_ncu_csv` for FLOPs, DRAM bytes, L2 hit rate, occupancy, and warp stall breakdown)
- [x] `WorkloadPlugin` base class & zero-harness-edit discovery (`src/iprof/workloads/base.py`: `StageSpec`, `KnobSpec`, `discover_plugins`, `load_plugin`)
- [x] TOML config loader + resumable grid sweep runner (`src/iprof/core/config.py`, `src/iprof/core/sweep.py`)
- [x] `iprof` CLI (`src/iprof/core/cli.py`: `probe`, `plugins`, `run`, `analyze`, `validate`)
- [x] Unit tests (`tests/test_tier2_sweep_cli.py`, 41/41 total tests passing)

### Phase 5: Offline Analysis Engine (M7 core) - COMPLETE
- [x] Hardware specs registry (`src/iprof/analysis/hardware.py`: T4, RTX 4090, A100 40/80GB, H100 PCIe/SXM, MI250X, MI300X, PCIe Gen1-6 peak BW, `spec_from_manifest`)
- [x] CUDA/ROCm kernel classifier (`src/iprof/analysis/kernels.py`: `gemm`, `gemv`, `attention`, `norm`, `elementwise`, `copy`, `other` + per-stage shares)
- [x] Roofline placement (`src/iprof/analysis/roofline.py`: measured + analytical transformer FLOP/byte model with `PHI2_DIMS`/`LLAMA3_8B_DIMS` and >25% discrepancy flagging)
- [x] Mechanistic bottleneck corroboration & per-stage headroom (`src/iprof/analysis/bottleneck.py`: asserts only corroborated claims, else `unresolved`)
- [x] 8-axis resource vector normalization & coverage-aware complementarity scorer (`src/iprof/analysis/complementarity.py`: VRAM/RAM admissibility, cosine orthogonality on `shared_dims`, weighted bandwidth contention penalty, `coverage`, `missing_dims`, linear `predicted_slowdown`)
- [x] Wired into `iprof analyze` CLI, updated `README.md`, and added unit tests (`tests/test_analysis.py`, 49/49 total tests passing)

### Phase 6: Validation Suite & Phi-2 Control Workload (M2 + M3) - COMPLETE
- [x] Synthetic validation suite (`src/iprof/validation/suite.py`: CPU baseline, FP16 GEMM compute, D2D copy bandwidth, roofline ridge separation, NVML/ROCm energy vs. trapezoidal power integral, CUDA event timing accuracy, Tier 0/1 overhead report, wired into `iprof validate`)
- [x] `BaseLlmPlugin` (`src/iprof/workloads/base_llm.py`: auto-discovered `base_llm` plugin supporting `vllm` with `enable_chunked_prefill=False` + external Chrome trace ingestion, single-process `hf` KV-cache mode, and CPU-safe `synthetic` mode, plus `summarize_prefill_vs_decode`)
- [x] Ready-to-run configs (`configs/phi2_vllm_t4.toml`, `configs/phi2_hf_t4.toml`, `configs/phi2_synthetic.toml`)
- [x] Unit tests (`tests/test_validation_and_base_llm.py`, 55/55 total tests passing)

### Phase 7: RAG & Multimodal Plugins (M4 + M5 + M6) - COMPLETE
- [x] `RagWorkloadPlugin` (`src/iprof/workloads/rag.py`: 5 offline + 10 online stages, CPU/GPU index placement, `measure_net_blocked` external retrieval, `torch` + `synthetic` backends)
- [x] All 4 RAGO paradigm TOMLs + M5 64-cell sweep config (`configs/rag_hyperscale.toml`, `configs/rag_long_context.toml`, `configs/rag_iterative.toml`, `configs/rag_rewrite_rerank.toml`, `configs/rag_sweep_m5.toml`)
- [x] `MultimodalLlmPlugin` (`src/iprof/workloads/multimodal.py`: single-file plugin passing the zero-harness-edit modularity gate, NVDEC media decode + pinned vs. pageable H2D transfer, `configs/multimodal_nvdec.toml`)
- [x] Unit tests (`tests/test_rag_and_multimodal.py`, 59/59 total tests passing)

### Phase 8: Co-location Experiment Runner & Handoff (M7 + M8) - COMPLETE
- [x] Dual-process synchronized co-location runner (`src/iprof/core/colocate.py`: `spawn` workers + `Barrier(2)`, `time_slicing`/`mps`/`mig`, p50/p95/p99 tail latency, aggregate throughput gain, pre-run `score_pair` prediction vs. actual slowdown H6 gap)
- [x] Wired `iprof colocate <config.toml> [--json]` into `src/iprof/core/cli.py` + `configs/colocate_demo.toml` and `configs/colocate_rag_decode_index.toml`
- [x] Handoff docs: `docs/PLUGIN_GUIDE.md`, `docs/RUNBOOK.md` (Colab Pro T4/A100 + Hot Aisle MI300X), and updated `README.md`
- [x] Unit tests (`tests/test_colocation.py`, 63/63 total tests passing)
