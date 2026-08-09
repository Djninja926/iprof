"""
Phase 1 (M1a) unit tests: schema, manifest, tier gating, probe guards, and Run emission.

All tests run cleanly on CPU-only Windows or Linux machines.
"""

from __future__ import annotations

import dataclasses
from pathlib import Path
from typing import ClassVar

import pyarrow as pa
import pyarrow.parquet as pq

from iprof.collectors.base import Collector
from iprof.collectors.psutil_process import PsutilProcessCollector
from iprof.core.probe import ProbeResult, probe_environment
from iprof.core.runner import make_run
from iprof.core.types import (
    Capability,
    GapRecord,
    KernelRecord,
    Phase,
    StageRecord,
    Tier,
    TimeseriesSample,
    TransferRecord,
    Vendor,
)
from iprof.schema import (
    GAPS_SCHEMA,
    KERNELS_SCHEMA,
    STAGES_SCHEMA,
    TIMESERIES_SCHEMA,
    TRANSFERS_SCHEMA,
    read_gaps,
    read_kernels,
    read_manifest,
    read_stages,
    read_timeseries,
    read_transfers,
    write_gaps,
    write_kernels,
    write_stages,
    write_timeseries,
    write_transfers,
)


def test_probe_ebpf_clean_reason_without_exception():
    result = probe_environment()
    if Capability.EBPF not in result.available:
        reason = result.reasons[Capability.EBPF]
        assert not reason.startswith("probe raised:"), f"unexpected probe exception: {reason}"


def test_stage_record_default_vendor_is_none_enum():
    rec = StageRecord(
        run_id="r1",
        config_id="c1",
        workload="test",
        stage="tokenize",
        phase=Phase.ONLINE,
        repetition=0,
        tier=Tier.TIER_0,
        start_ns=100,
        end_ns=200,
        wall_time_s=1e-7,
    )
    assert rec.gpu_vendor is Vendor.NONE


def test_pyarrow_schemas_match_dataclass_fields():
    stage_dc_fields = {
        ("metadata_json" if f.name == "metadata" else f.name)
        for f in dataclasses.fields(StageRecord)
    }
    assert set(STAGES_SCHEMA.names) == stage_dc_fields

    assert set(KERNELS_SCHEMA.names) == {f.name for f in dataclasses.fields(KernelRecord)}
    assert set(TRANSFERS_SCHEMA.names) == {f.name for f in dataclasses.fields(TransferRecord)}
    assert set(TIMESERIES_SCHEMA.names) == {f.name for f in dataclasses.fields(TimeseriesSample)}
    assert set(GAPS_SCHEMA.names) == {f.name for f in dataclasses.fields(GapRecord)}


def test_stages_parquet_preserves_none_vs_zero_and_explicit_types(tmp_path: Path):
    # Row 0: CPU-only stage where GPU fields are all None and cpu_system_s is genuinely 0.0.
    r0 = StageRecord(
        run_id="run1",
        config_id="cfg1",
        workload="rag",
        stage="tokenize",
        phase=Phase.ONLINE,
        repetition=0,
        tier=Tier.TIER_0,
        start_ns=1_000,
        end_ns=3_000_000,
        wall_time_s=0.002999,
        batch_size=1,
        input_tokens=128,
        output_tokens=0,
        sample_count=0,
        cpu_user_s=0.002,
        cpu_system_s=0.0,
        metadata={"tokenizer": "phi-2"},
    )
    path = tmp_path / "stages.parquet"
    write_stages([r0], path)

    # Verify Parquet schema keeps explicit float64/int64 types even when all GPU cells are null.
    table = pq.read_table(path)
    assert table.schema.field("gpu_energy_j").type == pa.float64()
    assert table.schema.field("gpu_device_used_bytes").type == pa.int64()
    assert table.schema.field("gpu_vendor").type == pa.string()

    loaded = read_stages(path)
    assert len(loaded) == 1
    out = loaded[0]
    assert out.gpu_vendor is Vendor.NONE
    assert out.gpu_energy_j is None
    assert out.gpu_avg_power_w is None
    assert out.gpu_sm_clock_avg_mhz is None
    assert out.output_tokens == 0
    assert out.sample_count == 0
    assert out.cpu_system_s == 0.0
    assert out.metadata == {"tokenizer": "phi-2"}


def test_read_stages_immune_to_hive_key_value_ancestor_dirs(tmp_path: Path):
    """Regression test for Colab Linux PyArrow Hive partition collision:
    an ancestor directory named `batch_size=1__prompt_len=512` must never
    collide with the int32 `batch_size` column inside `stages.parquet`."""
    nested = tmp_path / "batch_size=1__prompt_len=512" / "tier_0" / "stages.parquet"
    rec = StageRecord(
        run_id="r1",
        config_id="c1",
        workload="base_llm",
        stage="prefill",
        phase=Phase.ONLINE,
        repetition=0,
        tier=Tier.TIER_0,
        start_ns=10,
        end_ns=20,
        wall_time_s=1e-8,
        batch_size=1,
        input_tokens=512,
    )
    write_stages([rec], nested)
    loaded = read_stages(nested)
    assert len(loaded) == 1
    assert loaded[0].batch_size == 1
    assert loaded[0].input_tokens == 512


def test_empty_tables_preserve_explicit_schema(tmp_path: Path):
    stages_path = write_stages([], tmp_path / "stages.parquet")
    kernels_path = write_kernels([], tmp_path / "kernels.parquet")
    transfers_path = write_transfers([], tmp_path / "transfers.parquet")
    ts_path = write_timeseries([], tmp_path / "timeseries.parquet")
    gaps_path = write_gaps([], tmp_path / "gaps.parquet")

    assert pq.read_table(stages_path).schema == STAGES_SCHEMA
    assert pq.read_table(kernels_path).schema == KERNELS_SCHEMA
    assert pq.read_table(transfers_path).schema == TRANSFERS_SCHEMA
    assert pq.read_table(ts_path).schema == TIMESERIES_SCHEMA
    assert pq.read_table(gaps_path).schema == GAPS_SCHEMA
    assert read_stages(stages_path) == []
    assert read_kernels(kernels_path) == []
    assert read_transfers(transfers_path) == []
    assert read_timeseries(ts_path) == []
    assert read_gaps(gaps_path) == []


def test_child_tables_round_trip(tmp_path: Path):
    k = KernelRecord(
        run_id="r1",
        config_id="c1",
        workload="base_llm",
        stage="prefill",
        repetition=0,
        tier=Tier.TIER_1,
        name="ampere_fp16_s16816gemm_fp16_128x128",
        start_ns=10_000,
        end_ns=150_000,
        duration_us=140.0,
        correlation_id=42,
        stream=7,
        grid_x=32,
        grid_y=4,
        grid_z=1,
        block_x=128,
        block_y=1,
        block_z=1,
        registers_per_thread=64,
        shared_memory_bytes=49152,
        launch_latency_us=4.5,
    )
    t = TransferRecord(
        run_id="r1",
        config_id="c1",
        workload="base_llm",
        stage="prefill",
        repetition=0,
        tier=Tier.TIER_1,
        direction="h2d",
        bytes_transferred=1048576,
        pinned=True,
        start_ns=5_000,
        end_ns=9_000,
        duration_us=4.0,
        stream=7,
        correlation_id=41,
    )
    s = TimeseriesSample(
        run_id="r1",
        timestamp_ns=12_000,
        source="nvml_sampling",
        metric="gpu_power_w",
        value=68.5,
        stage="prefill",
        repetition=0,
    )
    g = GapRecord(
        run_id="r1",
        config_id="c1",
        workload="base_llm",
        stage="prefill",
        repetition=0,
        start_ns=150_000,
        end_ns=165_000,
        duration_us=15.0,
        cause="launch",
        concurrent_host_activity="cudaLaunchKernel",
    )

    assert read_kernels(write_kernels([k], tmp_path / "k.parquet")) == [k]
    assert read_transfers(write_transfers([t], tmp_path / "t.parquet")) == [t]
    assert read_timeseries(write_timeseries([s], tmp_path / "s.parquet")) == [s]
    assert read_gaps(write_gaps([g], tmp_path / "g.parquet")) == [g]


class _Tier1DummyCollector(Collector):
    required: ClassVar[frozenset[Capability]] = frozenset({Capability.PSUTIL})
    min_tier: ClassVar[Tier] = Tier.TIER_1
    name: ClassVar[str] = "dummy_tier1"

    def __init__(self, ctx) -> None:
        super().__init__(ctx)
        self._kernels: list[KernelRecord] = []
        self._transfers: list[TransferRecord] = []
        self._timeseries: list[TimeseriesSample] = []
        self._gaps: list[GapRecord] = []

    def stage_end(self, stage: str, record: StageRecord) -> None:
        record.gpu_kernel_count = 1
        self._kernels.append(
            KernelRecord(
                run_id=record.run_id,
                config_id=record.config_id,
                workload=record.workload,
                stage=stage,
                repetition=record.repetition,
                tier=record.tier,
                name="dummy_gemm",
                start_ns=record.start_ns,
                end_ns=record.end_ns,
                duration_us=record.wall_time_s * 1e6,
            )
        )
        self._transfers.append(
            TransferRecord(
                run_id=record.run_id,
                config_id=record.config_id,
                workload=record.workload,
                stage=stage,
                repetition=record.repetition,
                tier=record.tier,
                direction="h2d",
                bytes_transferred=4096,
                pinned=False,
                start_ns=record.start_ns,
                end_ns=record.start_ns + 1000,
                duration_us=1.0,
            )
        )
        self._timeseries.append(
            TimeseriesSample(
                run_id=record.run_id,
                timestamp_ns=record.start_ns,
                source=self.name,
                metric="dummy_metric",
                value=1.5,
                stage=stage,
                repetition=record.repetition,
            )
        )
        self._gaps.append(
            GapRecord(
                run_id=record.run_id,
                config_id=record.config_id,
                workload=record.workload,
                stage=stage,
                repetition=record.repetition,
                start_ns=record.start_ns,
                end_ns=record.start_ns + 5000,
                duration_us=5.0,
                cause="launch",
            )
        )

    def collect_kernels(self) -> list[KernelRecord]:
        return self._kernels

    def collect_transfers(self) -> list[TransferRecord]:
        return self._transfers

    def collect_timeseries(self) -> list[TimeseriesSample]:
        return self._timeseries

    def collect_gaps(self) -> list[GapRecord]:
        return self._gaps


def test_tier_gating_blocks_tier1_collector_during_tier0_run(tmp_path: Path):
    probe = ProbeResult(
        available={Capability.PSUTIL},
        reasons={Capability.NVML: "no nvidia gpu"},
    )
    run = make_run(
        workload="synthetic",
        tier=Tier.TIER_0,
        output_dir=str(tmp_path / "run_t0"),
        probe=probe,
        collectors=[PsutilProcessCollector, _Tier1DummyCollector],
    )
    with run:
        with run.stage("work", phase=Phase.ONLINE):
            _ = sum(range(10_000))

    assert run.active_collector_names == ["psutil_process"]
    disabled = dict(run.disabled_collectors)
    assert "dummy_tier1" in disabled
    assert "TIER_1" in disabled["dummy_tier1"]

    # Tier 0 run emits manifest.json, stages.parquet, raw/, and no empty child tables.
    out_dir = tmp_path / "run_t0"
    assert (out_dir / "manifest.json").is_file()
    assert (out_dir / "stages.parquet").is_file()
    assert (out_dir / "raw").is_dir()
    assert not (out_dir / "kernels.parquet").exists()

    manifest = read_manifest(out_dir / "manifest.json")
    assert manifest["tier"]["name"] == "TIER_0"
    assert manifest["capabilities"]["unavailable"]["nvml"] == "no nvidia gpu"
    assert manifest["collectors"]["active"] == ["psutil_process"]
    assert any(d["name"] == "dummy_tier1" for d in manifest["collectors"]["disabled"])
    assert manifest["stage_count"] == 1


def test_run_emits_all_tables_when_collectors_produce_child_records(tmp_path: Path):
    probe = probe_environment()
    out_dir = tmp_path / "run_t1"
    run = make_run(
        workload="base_llm",
        tier=Tier.TIER_1,
        output_dir=str(out_dir),
        probe=probe,
        collectors=[PsutilProcessCollector, _Tier1DummyCollector],
        config_id="phi2_b1",
        config_hash="abc123",
        page_cache_state="warm",
        sharing_mode="solo",
    )
    with run:
        with run.stage("prefill", phase=Phase.ONLINE) as rec:
            rec.batch_size = 1
            rec.input_tokens = 512
            rec.output_tokens = 1
            _ = sum(range(50_000))

    assert "dummy_tier1" in run.active_collector_names
    assert len(read_stages(out_dir / "stages.parquet")) == 1
    assert len(read_kernels(out_dir / "kernels.parquet")) == 1
    assert len(read_transfers(out_dir / "transfers.parquet")) == 1
    assert len(read_timeseries(out_dir / "timeseries.parquet")) == 1
    assert len(read_gaps(out_dir / "gaps.parquet")) == 1

    manifest = read_manifest(out_dir / "manifest.json")
    assert manifest["config_id"] == "phi2_b1"
    assert manifest["config_hash"] == "abc123"
    assert manifest["environment_state"] == {
        "page_cache_state": "warm",
        "sharing_mode": "solo",
    }
    assert set(manifest["artifacts"].keys()) == {
        "stages",
        "kernels",
        "transfers",
        "timeseries",
        "gaps",
    }
