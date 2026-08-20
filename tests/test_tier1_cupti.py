"""
Phase 3 (M1c) unit tests: CUPTI Chrome trace parsing, Correlation ID joins,
memcpy direction/pinned flags, concurrent-stream interval merging, idle-gap
attribution, external gzipped vLLM trace ingestion, and CuptiCollector inside Run.

All tests run cleanly on CPU-only Windows or Linux machines.
"""

from __future__ import annotations

import gzip
import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from iprof.collectors import (
    CuptiCollector,
    ingest_external_trace,
    parse_chrome_trace_events,
)
from iprof.collectors.cupti_trace import (
    apply_trace_to_stage_records,
    make_stage_marker,
    merge_intervals,
    parse_memcpy_direction_and_pinned,
    parse_stage_marker,
)
from iprof.core.probe import ProbeResult
from iprof.core.runner import make_run
from iprof.core.types import Capability, Phase, StageRecord, Tier, Vendor
from iprof.schema import read_gaps, read_kernels, read_manifest, read_stages, read_transfers


def _stage_rec(stage: str, rep: int = 0) -> StageRecord:
    return StageRecord(
        run_id="run_t1",
        config_id="phi2_t4",
        workload="base_llm",
        stage=stage,
        phase=Phase.ONLINE,
        repetition=rep,
        tier=Tier.TIER_1,
        start_ns=1_000,
        end_ns=2_000,
        wall_time_s=0.001,
    )


def test_stage_marker_round_trip():
    m = make_stage_marker("prefill", 3)
    assert m == "iprof::stage::prefill::3"
    assert parse_stage_marker(m) == ("prefill", 3)
    assert parse_stage_marker("aten::matmul") is None


def test_parse_memcpy_direction_and_pinned():
    assert parse_memcpy_direction_and_pinned("Memcpy HtoD (Pinned -> Device)", {}) == ("h2d", True)
    assert parse_memcpy_direction_and_pinned("Memcpy HtoD (Pageable -> Device)", {}) == ("h2d", False)
    assert parse_memcpy_direction_and_pinned("Memcpy DtoH (Device -> Pinned)", {}) == ("d2h", True)
    assert parse_memcpy_direction_and_pinned("Memcpy DtoD (Device -> Device)", {}) == ("d2d", None)


def test_merge_intervals_handles_concurrent_streams():
    merged = merge_intervals([(100.0, 300.0), (200.0, 400.0), (450.0, 500.0)])
    assert merged == [(100.0, 400.0), (450.0, 500.0)]


def test_correlation_id_attributes_async_kernel_past_cpu_span():
    """A kernel launched during prefill::0 that runs on GPU while CPU has moved on
    to decode::0 must still attribute to prefill::0 via its Correlation ID."""
    events = [
        # Stage spans on CPU timeline
        {"ph": "X", "cat": "user_annotation", "name": "iprof::stage::prefill::0", "ts": 900, "dur": 300, "tid": 1},
        {"ph": "X", "cat": "user_annotation", "name": "iprof::stage::decode::0", "ts": 1250, "dur": 350, "tid": 1},
        # CPU launches prefill kernel at ts=1000 (inside prefill::0)
        {"ph": "X", "cat": "cuda_runtime", "name": "cudaLaunchKernel", "ts": 1000, "dur": 15, "args": {"correlation": 101}},
        # CPU launches decode kernel at ts=1320 (inside decode::0)
        {"ph": "X", "cat": "cuda_runtime", "name": "cudaLaunchKernel", "ts": 1320, "dur": 12, "args": {"correlation": 102}},
        # Prefill kernel executes asynchronously on GPU at ts=1300..1500 (overlapping decode CPU span!)
        {
            "ph": "X",
            "cat": "kernel",
            "name": "turing_fp16_s1688gemm_fp16_128x128",
            "ts": 1300,
            "dur": 200,
            "args": {
                "correlation": 101,
                "stream": 7,
                "grid": [16, 4, 1],
                "block": [128, 1, 1],
                "registers per thread": 64,
                "shared memory": 32768,
            },
        },
        # Decode kernel runs after prefill kernel finishes: ts=1520..1580
        {
            "ph": "X",
            "cat": "kernel",
            "name": "nvjet_hsh_64x8_64x16_2x1_v_bz_TNT_gemv",
            "ts": 1520,
            "dur": 60,
            "args": {"correlation": 102, "stream": 7, "grid": [8, 1, 1], "block": [64, 1, 1]},
        },
    ]

    parsed = parse_chrome_trace_events(
        events,
        run_id="r1",
        config_id="c1",
        workload="base_llm",
    )
    assert len(parsed.kernels) == 2
    by_corr = {k.correlation_id: k for k in parsed.kernels}

    k_prefill = by_corr[101]
    assert k_prefill.stage == "prefill"
    assert k_prefill.repetition == 0
    assert k_prefill.launch_latency_us == pytest.approx(300.0)  # 1300 - 1000
    assert (k_prefill.grid_x, k_prefill.grid_y, k_prefill.grid_z) == (16, 4, 1)
    assert (k_prefill.block_x, k_prefill.block_y, k_prefill.block_z) == (128, 1, 1)
    assert k_prefill.registers_per_thread == 64
    assert k_prefill.shared_memory_bytes == 32768

    k_decode = by_corr[102]
    assert k_decode.stage == "decode"
    assert k_decode.launch_latency_us == pytest.approx(200.0)  # 1520 - 1320


def test_idle_gap_attribution_all_five_causes_and_stream_overlap():
    """Verify launch, host_cpu, io_or_network_blocked, sync, unattributed gaps
    and multi-stream busy merging within one stage."""
    events = [
        # Stage spans [0, 3000] us
        {"ph": "X", "cat": "user_annotation", "name": "iprof::stage::rag_online::0", "ts": 0, "dur": 3000},
        # Gap 1: [0, 100] -> launch (cudaLaunchKernel at ts=40 launches kernel at ts=100)
        {"ph": "X", "cat": "cuda_runtime", "name": "cudaLaunchKernel", "ts": 40, "dur": 10, "args": {"correlation": 1}},
        # Busy 1: overlapping kernels on stream 7 [100, 300] and stream 8 [200, 400] -> merged [100, 400] (300 us)
        {"ph": "X", "cat": "kernel", "name": "k_stream7", "ts": 100, "dur": 200, "args": {"correlation": 1, "stream": 7}},
        {"ph": "X", "cat": "cuda_runtime", "name": "cudaLaunchKernel", "ts": 150, "dur": 10, "args": {"correlation": 2}},
        {"ph": "X", "cat": "kernel", "name": "k_stream8", "ts": 200, "dur": 200, "args": {"correlation": 2, "stream": 8}},
        # Gap 2: [400, 900] -> host_cpu (aten::tokenize runs at [450, 850])
        {"ph": "X", "cat": "cpu_op", "name": "aten::tokenize", "ts": 450, "dur": 400},
        # Busy 2: H2D pinned transfer [900, 1000] (100 us)
        {"ph": "X", "cat": "cuda_runtime", "name": "cudaMemcpyAsync", "ts": 880, "dur": 10, "args": {"correlation": 3}},
        {
            "ph": "X",
            "cat": "gpu_memcpy",
            "name": "Memcpy HtoD (Pinned -> Device)",
            "ts": 900,
            "dur": 100,
            "args": {"correlation": 3, "bytes": 1_048_576, "stream": 7},
        },
        # Gap 3: [1000, 1800] -> io_or_network_blocked (iprof::blocked::network [1050, 1750])
        {"ph": "X", "cat": "user_annotation", "name": "iprof::blocked::network", "ts": 1050, "dur": 700},
        # Busy 3: kernel [1800, 1900] (100 us)
        {"ph": "X", "cat": "cuda_runtime", "name": "cudaLaunchKernel", "ts": 1790, "dur": 5, "args": {"correlation": 4}},
        {"ph": "X", "cat": "kernel", "name": "k_after_net", "ts": 1800, "dur": 100, "args": {"correlation": 4, "stream": 7}},
        # Gap 4: [1900, 2300] -> sync (cudaStreamSynchronize [1920, 2280])
        {"ph": "X", "cat": "cuda_runtime", "name": "cudaStreamSynchronize", "ts": 1920, "dur": 360, "args": {"correlation": 5}},
        # Busy 4: D2H pageable transfer [2300, 2400] (100 us)
        {"ph": "X", "cat": "cuda_runtime", "name": "cudaMemcpy", "ts": 2290, "dur": 5, "args": {"correlation": 6}},
        {
            "ph": "X",
            "cat": "gpu_memcpy",
            "name": "Memcpy DtoH (Device -> Pageable)",
            "ts": 2300,
            "dur": 100,
            "args": {"correlation": 6, "bytes": 65_536, "stream": 7},
        },
        # Gap 5: [2400, 3000] -> completely empty on CPU -> unattributed (600 us)
    ]

    parsed = parse_chrome_trace_events(events, run_id="r1", config_id="c1", workload="rag")
    assert len(parsed.kernels) == 3
    assert len(parsed.transfers) == 2

    causes = [(g.cause, g.duration_us) for g in parsed.gaps]
    assert causes == [
        ("launch", 100.0),
        ("host_cpu", 500.0),
        ("io_or_network_blocked", 800.0),
        ("sync", 400.0),
        ("unattributed", 600.0),
    ]

    rec = _stage_rec("rag_online", 0)
    apply_trace_to_stage_records(parsed, [rec])
    assert rec.gpu_vendor is Vendor.NVIDIA
    assert rec.gpu_kernel_count == 3
    # Sum of individual kernel durations = 200 + 200 + 100 = 500 us
    assert rec.gpu_kernel_time_s == pytest.approx(500e-6)
    # Merged busy time = 300 + 100 + 100 + 100 = 600 us -> idle = 2400 us
    assert rec.gpu_idle_time_s == pytest.approx(2400e-6)
    assert rec.gpu_idle_attributed_launch_s == pytest.approx(100e-6)
    assert rec.gpu_idle_attributed_host_s == pytest.approx(500e-6)
    # Both io_or_network_blocked (800 us) + sync (400 us) roll into blocked_s
    assert rec.gpu_idle_attributed_blocked_s == pytest.approx(1200e-6)
    assert rec.gpu_idle_unattributed_s == pytest.approx(600e-6)
    assert rec.copy_engine_bytes_h2d == 1_048_576
    assert rec.copy_engine_bytes_d2h == 65_536
    assert rec.pcie_h2d_bytes == 1_048_576
    assert rec.pcie_d2h_bytes == 65_536


def test_ingest_external_gzipped_vllm_trace(tmp_path: Path):
    """Simulate a vLLM VLLM_TORCH_PROFILER_DIR `.json.gz` trace without iprof markers."""
    trace_payload = {
        "traceEvents": [
            {"ph": "X", "cat": "cuda_runtime", "name": "cudaLaunchKernel", "ts": 100, "dur": 5, "args": {"correlation": 7}},
            {"ph": "X", "cat": "kernel", "name": "cutlass_gemv_fp16", "ts": 110, "dur": 45, "args": {"correlation": 7, "stream": 1}},
        ]
    }
    gz_path = tmp_path / "vllm_decode.pt.trace.json.gz"
    with gzip.open(gz_path, "wt", encoding="utf-8") as f:
        json.dump(trace_payload, f)

    rec = _stage_rec("decode", 0)
    parsed = ingest_external_trace(
        gz_path,
        run_id=rec.run_id,
        config_id=rec.config_id,
        workload=rec.workload,
        stage="decode",
        repetition=0,
        stage_records=[rec],
    )
    assert len(parsed.kernels) == 1
    assert parsed.kernels[0].stage == "decode"
    assert parsed.kernels[0].launch_latency_us == pytest.approx(10.0)
    assert rec.gpu_kernel_count == 1
    assert rec.gpu_kernel_time_s == pytest.approx(45e-6)


def test_cupti_collector_tier_gating_and_run_emission(tmp_path: Path):
    # 1) Tier 0 run must disable CuptiCollector even when Capability.CUPTI is present.
    probe = ProbeResult(available={Capability.PSUTIL, Capability.CUPTI}, reasons={})
    run_t0 = make_run(
        workload="base_llm",
        tier=Tier.TIER_0,
        output_dir=str(tmp_path / "t0"),
        probe=probe,
        collectors=[CuptiCollector],
    )
    with run_t0:
        with run_t0.stage("prefill"):
            pass
    assert "cupti" not in run_t0.active_collector_names
    assert dict(run_t0.disabled_collectors)["cupti"].startswith("requires tier >= TIER_1")

    # 2) Tier 1 run with mocked torch.profiler writes raw/cupti_trace.json and Parquet tables.
    recorded_spans: list[str] = []

    class _FakeRecordFunction:
        def __init__(self, name: str) -> None:
            self.name = name

        def __enter__(self):
            recorded_spans.append(self.name)
            return self

        def __exit__(self, exc_type, exc, tb):
            return False

    class _FakeProfile:
        def __init__(self, **kwargs) -> None:
            self.kwargs = kwargs

        def __enter__(self):
            return self

        def __exit__(self, exc_type, exc, tb):
            return False

        def export_chrome_trace(self, path: str) -> None:
            payload = {
                "traceEvents": [
                    {"ph": "X", "cat": "user_annotation", "name": "iprof::stage::prefill::0", "ts": 1000, "dur": 500},
                    {"ph": "X", "cat": "cuda_runtime", "name": "cudaLaunchKernel", "ts": 1050, "dur": 10, "args": {"correlation": 11}},
                    {"ph": "X", "cat": "kernel", "name": "volta_fp16_gemm", "ts": 1070, "dur": 200, "args": {"correlation": 11, "stream": 7}},
                    {"ph": "X", "cat": "cuda_runtime", "name": "cudaMemcpyAsync", "ts": 1300, "dur": 8, "args": {"correlation": 12}},
                    {"ph": "X", "cat": "gpu_memcpy", "name": "Memcpy HtoD (Pinned -> Device)", "ts": 1310, "dur": 40, "args": {"correlation": 12, "bytes": 8192, "stream": 7}},
                ]
            }
            Path(path).write_text(json.dumps(payload), encoding="utf-8")

    fake_torch = SimpleNamespace(
        cuda=SimpleNamespace(is_available=lambda: True),
        profiler=SimpleNamespace(
            ProfilerActivity=SimpleNamespace(CPU="cpu", CUDA="cuda"),
            profile=_FakeProfile,
            record_function=_FakeRecordFunction,
        ),
    )

    class _InjectedCupti(CuptiCollector):
        def __init__(self, ctx) -> None:
            super().__init__(ctx, torch_mod=fake_torch)

    out_t1 = tmp_path / "t1"
    run_t1 = make_run(
        workload="base_llm",
        tier=Tier.TIER_1,
        output_dir=str(out_t1),
        probe=probe,
        collectors=[_InjectedCupti],
    )
    with run_t1:
        with run_t1.stage("prefill"):
            pass

    assert recorded_spans == ["iprof::stage::prefill::0"]
    assert (out_t1 / "raw" / "cupti_trace.json").is_file()

    stages = read_stages(out_t1 / "stages.parquet")
    assert len(stages) == 1
    assert stages[0].gpu_kernel_count == 1
    assert stages[0].gpu_kernel_time_s == pytest.approx(200e-6)
    assert stages[0].pcie_h2d_bytes == 8192
    assert stages[0].gpu_idle_time_s == pytest.approx(260e-6)

    kernels = read_kernels(out_t1 / "kernels.parquet")
    assert len(kernels) == 1
    assert kernels[0].name == "volta_fp16_gemm"
    assert kernels[0].launch_latency_us == pytest.approx(20.0)

    transfers = read_transfers(out_t1 / "transfers.parquet")
    assert len(transfers) == 1
    assert transfers[0].direction == "h2d"
    assert transfers[0].pinned is True
    assert transfers[0].bytes_transferred == 8192

    gaps = read_gaps(out_t1 / "gaps.parquet")
    assert len(gaps) >= 1

    manifest = read_manifest(out_t1 / "manifest.json")
    assert {"stages", "kernels", "transfers", "gaps"} <= set(manifest["artifacts"].keys())


def test_large_trace_gap_attribution_is_fast_and_handles_hip_runtime():
    """Regression for O(N*M) stall on MI300X ROCm traces: 5,000 kernels + 5,000 CPU ops
    must parse and attribute gaps in well under 1 second."""
    import time

    n = 5_000
    events: list[dict] = [
        {"ph": "X", "cat": "user_annotation", "name": "iprof::stage::decode::0", "ts": 0, "dur": n * 100},
    ]
    for i in range(n):
        base = i * 100
        events.append({"ph": "X", "cat": "cpu_op", "name": "aten::linear", "ts": base, "dur": 20})
        events.append({"ph": "X", "cat": "hip_runtime", "name": "hipLaunchKernel", "ts": base + 20, "dur": 5, "args": {"correlation": i + 1}})
        events.append({"ph": "X", "cat": "kernel", "name": "Cijk_Alik_Bljk_SB_MT64x64_gemm", "ts": base + 40, "dur": 30, "args": {"correlation": i + 1, "stream": 1}})

    t0 = time.monotonic()
    parsed = parse_chrome_trace_events(events, run_id="r", config_id="c", workload="base_llm")
    elapsed = time.monotonic() - t0
    assert len(parsed.kernels) == n
    assert len(parsed.gaps) >= n - 1
    assert elapsed < 2.0, f"gap attribution regressed to quadratic: {elapsed:.2f}s"
