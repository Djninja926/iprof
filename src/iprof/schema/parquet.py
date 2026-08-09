"""
Explicit PyArrow schemas and Parquet readers/writers for iprof tables.

Every table has a fixed PyArrow schema rather than relying on PyArrow's
dictionary/type inference. Why: on a CPU-only run, every GPU column in
`stages.parquet` is None. Without an explicit schema, PyArrow infers those
columns as `null` type, which breaks merging or concatenating CPU runs with
GPU runs downstream. Explicit schemas also guarantee `None` stays null and
never collapses to `0` or an empty string.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Sequence

import pyarrow as pa
import pyarrow.parquet as pq

from ..core.types import (
    GapRecord,
    KernelRecord,
    Phase,
    StageRecord,
    Tier,
    TimeseriesSample,
    TransferRecord,
    Vendor,
)

# ---------------------------------------------------------------------------
# Explicit PyArrow schemas (Design Doc Section 9)
# ---------------------------------------------------------------------------

STAGES_SCHEMA = pa.schema([
    # Identity
    pa.field("run_id", pa.string(), nullable=False),
    pa.field("config_id", pa.string(), nullable=False),
    pa.field("workload", pa.string(), nullable=False),
    pa.field("stage", pa.string(), nullable=False),
    pa.field("phase", pa.string(), nullable=False),
    pa.field("repetition", pa.int32(), nullable=False),
    pa.field("tier", pa.int8(), nullable=False),
    pa.field("start_ns", pa.int64(), nullable=False),
    pa.field("end_ns", pa.int64(), nullable=False),
    pa.field("wall_time_s", pa.float64(), nullable=False),
    # GPU vendor
    pa.field("gpu_vendor", pa.string(), nullable=False),
    # Workload shape
    pa.field("batch_size", pa.int32(), nullable=True),
    pa.field("input_tokens", pa.int32(), nullable=True),
    pa.field("output_tokens", pa.int32(), nullable=True),
    # GPU compute (6.1)
    pa.field("gpu_kernel_count", pa.int64(), nullable=True),
    pa.field("gpu_kernel_time_s", pa.float64(), nullable=True),
    pa.field("gpu_achieved_flops", pa.float64(), nullable=True),
    pa.field("gpu_achieved_flops_frac", pa.float64(), nullable=True),
    pa.field("gpu_avg_occupancy", pa.float64(), nullable=True),
    # GPU memory bandwidth (6.2)
    pa.field("gpu_dram_bytes", pa.int64(), nullable=True),
    pa.field("gpu_dram_bw_bytes_per_s", pa.float64(), nullable=True),
    pa.field("gpu_dram_bw_frac", pa.float64(), nullable=True),
    pa.field("gpu_l2_hit_rate", pa.float64(), nullable=True),
    # GPU capacity (6.3)
    pa.field("gpu_alloc_high_water_bytes", pa.int64(), nullable=True),
    pa.field("gpu_alloc_delta_bytes", pa.int64(), nullable=True),
    pa.field("gpu_reserved_bytes", pa.int64(), nullable=True),
    pa.field("gpu_device_used_bytes", pa.int64(), nullable=True),
    pa.field("gpu_kv_cache_bytes", pa.int64(), nullable=True),
    # GPU fixed-function (6.4)
    pa.field("nvdec_active_frac", pa.float64(), nullable=True),
    pa.field("nvenc_active_frac", pa.float64(), nullable=True),
    pa.field("copy_engine_bytes_h2d", pa.int64(), nullable=True),
    pa.field("copy_engine_bytes_d2h", pa.int64(), nullable=True),
    # GPU idle / scheduling (6.5)
    pa.field("gpu_idle_time_s", pa.float64(), nullable=True),
    pa.field("gpu_idle_attributed_launch_s", pa.float64(), nullable=True),
    pa.field("gpu_idle_attributed_host_s", pa.float64(), nullable=True),
    pa.field("gpu_idle_attributed_blocked_s", pa.float64(), nullable=True),
    pa.field("gpu_idle_unattributed_s", pa.float64(), nullable=True),
    # GPU clocks / power / energy / throttling (6.6)
    pa.field("gpu_energy_j", pa.float64(), nullable=True),
    pa.field("gpu_energy_window_s", pa.float64(), nullable=True),
    pa.field("gpu_avg_power_w", pa.float64(), nullable=True),
    pa.field("gpu_sm_clock_avg_mhz", pa.float64(), nullable=True),
    pa.field("gpu_mem_clock_avg_mhz", pa.float64(), nullable=True),
    pa.field("gpu_temp_max_c", pa.float64(), nullable=True),
    pa.field("gpu_throttled_frac", pa.float64(), nullable=True),
    pa.field("gpu_throttle_reasons", pa.string(), nullable=True),
    pa.field("sample_count", pa.int32(), nullable=True),
    # Host CPU (6.7)
    pa.field("cpu_user_s", pa.float64(), nullable=True),
    pa.field("cpu_system_s", pa.float64(), nullable=True),
    pa.field("cpu_avg_active_cores", pa.float64(), nullable=True),
    pa.field("cpu_max_active_cores", pa.int32(), nullable=True),
    pa.field("cpu_ctx_switches_vol", pa.int64(), nullable=True),
    pa.field("cpu_ctx_switches_invol", pa.int64(), nullable=True),
    pa.field("cpu_cycles", pa.int64(), nullable=True),
    pa.field("cpu_instructions", pa.int64(), nullable=True),
    pa.field("cpu_ipc", pa.float64(), nullable=True),
    # Host memory (6.8)
    pa.field("rss_start_bytes", pa.int64(), nullable=True),
    pa.field("rss_end_bytes", pa.int64(), nullable=True),
    pa.field("rss_delta_bytes", pa.int64(), nullable=True),
    pa.field("host_pinned_bytes", pa.int64(), nullable=True),
    pa.field("page_faults_minor", pa.int64(), nullable=True),
    pa.field("page_faults_major", pa.int64(), nullable=True),
    pa.field("host_dram_bw_bytes_per_s", pa.float64(), nullable=True),
    # Storage (6.9)
    pa.field("io_syscall_read_bytes", pa.int64(), nullable=True),
    pa.field("io_syscall_write_bytes", pa.int64(), nullable=True),
    pa.field("io_block_read_bytes", pa.int64(), nullable=True),
    pa.field("io_block_write_bytes", pa.int64(), nullable=True),
    pa.field("io_read_count", pa.int64(), nullable=True),
    pa.field("io_write_count", pa.int64(), nullable=True),
    # Network (6.10)
    pa.field("net_bytes_sent", pa.int64(), nullable=True),
    pa.field("net_bytes_recv", pa.int64(), nullable=True),
    pa.field("net_blocked_time_s", pa.float64(), nullable=True),
    pa.field("net_retransmits", pa.int64(), nullable=True),
    # PCIe (6.11)
    pa.field("pcie_h2d_bytes", pa.int64(), nullable=True),
    pa.field("pcie_d2h_bytes", pa.int64(), nullable=True),
    pa.field("pcie_link_util_frac", pa.float64(), nullable=True),
    # Host energy (6.12)
    pa.field("cpu_energy_j", pa.float64(), nullable=True),
    pa.field("dram_energy_j", pa.float64(), nullable=True),
    # Free-form workload metadata encoded as JSON
    pa.field("metadata_json", pa.string(), nullable=False),
])

KERNELS_SCHEMA = pa.schema([
    pa.field("run_id", pa.string(), nullable=False),
    pa.field("config_id", pa.string(), nullable=False),
    pa.field("workload", pa.string(), nullable=False),
    pa.field("stage", pa.string(), nullable=False),
    pa.field("repetition", pa.int32(), nullable=False),
    pa.field("tier", pa.int8(), nullable=False),
    pa.field("name", pa.string(), nullable=False),
    pa.field("start_ns", pa.int64(), nullable=False),
    pa.field("end_ns", pa.int64(), nullable=False),
    pa.field("duration_us", pa.float64(), nullable=False),
    pa.field("correlation_id", pa.int64(), nullable=True),
    pa.field("stream", pa.int32(), nullable=True),
    pa.field("grid_x", pa.int32(), nullable=True),
    pa.field("grid_y", pa.int32(), nullable=True),
    pa.field("grid_z", pa.int32(), nullable=True),
    pa.field("block_x", pa.int32(), nullable=True),
    pa.field("block_y", pa.int32(), nullable=True),
    pa.field("block_z", pa.int32(), nullable=True),
    pa.field("registers_per_thread", pa.int32(), nullable=True),
    pa.field("shared_memory_bytes", pa.int64(), nullable=True),
    pa.field("launch_latency_us", pa.float64(), nullable=True),
    pa.field("achieved_flops", pa.float64(), nullable=True),
    pa.field("dram_bytes", pa.int64(), nullable=True),
    pa.field("l2_hit_rate", pa.float64(), nullable=True),
    pa.field("achieved_occupancy", pa.float64(), nullable=True),
    pa.field("stall_memory_dep_frac", pa.float64(), nullable=True),
    pa.field("stall_exec_dep_frac", pa.float64(), nullable=True),
    pa.field("stall_not_selected_frac", pa.float64(), nullable=True),
    pa.field("stall_other_frac", pa.float64(), nullable=True),
])

TRANSFERS_SCHEMA = pa.schema([
    pa.field("run_id", pa.string(), nullable=False),
    pa.field("config_id", pa.string(), nullable=False),
    pa.field("workload", pa.string(), nullable=False),
    pa.field("stage", pa.string(), nullable=False),
    pa.field("repetition", pa.int32(), nullable=False),
    pa.field("tier", pa.int8(), nullable=False),
    pa.field("direction", pa.string(), nullable=False),
    pa.field("bytes_transferred", pa.int64(), nullable=False),
    pa.field("pinned", pa.bool_(), nullable=True),
    pa.field("start_ns", pa.int64(), nullable=False),
    pa.field("end_ns", pa.int64(), nullable=False),
    pa.field("duration_us", pa.float64(), nullable=False),
    pa.field("stream", pa.int32(), nullable=True),
    pa.field("correlation_id", pa.int64(), nullable=True),
])

TIMESERIES_SCHEMA = pa.schema([
    pa.field("run_id", pa.string(), nullable=False),
    pa.field("timestamp_ns", pa.int64(), nullable=False),
    pa.field("source", pa.string(), nullable=False),
    pa.field("metric", pa.string(), nullable=False),
    pa.field("value", pa.float64(), nullable=False),
    pa.field("stage", pa.string(), nullable=True),
    pa.field("repetition", pa.int32(), nullable=True),
])

GAPS_SCHEMA = pa.schema([
    pa.field("run_id", pa.string(), nullable=False),
    pa.field("config_id", pa.string(), nullable=False),
    pa.field("workload", pa.string(), nullable=False),
    pa.field("stage", pa.string(), nullable=False),
    pa.field("repetition", pa.int32(), nullable=False),
    pa.field("start_ns", pa.int64(), nullable=False),
    pa.field("end_ns", pa.int64(), nullable=False),
    pa.field("duration_us", pa.float64(), nullable=False),
    pa.field("cause", pa.string(), nullable=False),
    pa.field("concurrent_host_activity", pa.string(), nullable=True),
])


# ---------------------------------------------------------------------------
# Row serializers / deserializers
# ---------------------------------------------------------------------------

def _stage_to_row(rec: StageRecord) -> dict[str, Any]:
    row: dict[str, Any] = {}
    for field in STAGES_SCHEMA:
        name = field.name
        if name == "phase":
            row[name] = rec.phase.value
        elif name == "tier":
            row[name] = rec.tier.value
        elif name == "gpu_vendor":
            vendor = rec.gpu_vendor if rec.gpu_vendor is not None else Vendor.NONE
            row[name] = vendor.value
        elif name == "metadata_json":
            row[name] = json.dumps(rec.metadata, sort_keys=True, default=str)
        else:
            row[name] = getattr(rec, name)
    return row


def _row_to_stage(row: dict[str, Any]) -> StageRecord:
    kwargs: dict[str, Any] = {}
    for key, val in row.items():
        if key == "phase":
            kwargs[key] = Phase(val)
        elif key == "tier":
            kwargs[key] = Tier(val)
        elif key == "gpu_vendor":
            kwargs[key] = Vendor(val) if val is not None else Vendor.NONE
        elif key == "metadata_json":
            kwargs["metadata"] = json.loads(val) if val else {}
        else:
            kwargs[key] = val
    return StageRecord(**kwargs)


def _kernel_to_row(rec: KernelRecord) -> dict[str, Any]:
    row: dict[str, Any] = {}
    for field in KERNELS_SCHEMA:
        name = field.name
        row[name] = rec.tier.value if name == "tier" else getattr(rec, name)
    return row


def _row_to_kernel(row: dict[str, Any]) -> KernelRecord:
    kwargs = dict(row)
    kwargs["tier"] = Tier(kwargs["tier"])
    return KernelRecord(**kwargs)


def _transfer_to_row(rec: TransferRecord) -> dict[str, Any]:
    row: dict[str, Any] = {}
    for field in TRANSFERS_SCHEMA:
        name = field.name
        row[name] = rec.tier.value if name == "tier" else getattr(rec, name)
    return row


def _row_to_transfer(row: dict[str, Any]) -> TransferRecord:
    kwargs = dict(row)
    kwargs["tier"] = Tier(kwargs["tier"])
    return TransferRecord(**kwargs)


def _timeseries_to_row(rec: TimeseriesSample) -> dict[str, Any]:
    return {field.name: getattr(rec, field.name) for field in TIMESERIES_SCHEMA}


def _row_to_timeseries(row: dict[str, Any]) -> TimeseriesSample:
    return TimeseriesSample(**row)


def _gap_to_row(rec: GapRecord) -> dict[str, Any]:
    return {field.name: getattr(rec, field.name) for field in GAPS_SCHEMA}


def _row_to_gap(row: dict[str, Any]) -> GapRecord:
    return GapRecord(**row)


# ---------------------------------------------------------------------------
# Generic table writer helper
# ---------------------------------------------------------------------------

def _write_table(rows: list[dict[str, Any]], schema: pa.Schema, path: Path | str) -> Path:
    dest = Path(path)
    dest.parent.mkdir(parents=True, exist_ok=True)
    if rows:
        table = pa.Table.from_pylist(rows, schema=schema)
    else:
        columns = [pa.array([], type=field.type) for field in schema]
        table = pa.Table.from_arrays(columns, schema=schema)
    pq.write_table(table, dest)
    return dest


def _read_table(path: Path | str) -> pa.Table:
    """Read a single Parquet file directly without Dataset Hive-partition inference.

    `pq.read_table(path)` delegates to `ParquetDataset(partitioning='hive')`, which
    parses any `key=value` segment in ancestor directory names as string dictionary
    partition columns and fails if a key collides with a typed column (such as
    `batch_size: int32`). `ParquetFile.read()` reads only the file itself.
    """
    return pq.ParquetFile(Path(path)).read()


# ---------------------------------------------------------------------------
# Public table writers & readers
# ---------------------------------------------------------------------------

def write_stages(records: Sequence[StageRecord], path: Path | str) -> Path:
    return _write_table([_stage_to_row(r) for r in records], STAGES_SCHEMA, path)


def read_stages(path: Path | str) -> list[StageRecord]:
    table = _read_table(path)
    return [_row_to_stage(row) for row in table.to_pylist()]


def write_kernels(records: Sequence[KernelRecord], path: Path | str) -> Path:
    return _write_table([_kernel_to_row(r) for r in records], KERNELS_SCHEMA, path)


def read_kernels(path: Path | str) -> list[KernelRecord]:
    table = _read_table(path)
    return [_row_to_kernel(row) for row in table.to_pylist()]


def write_transfers(records: Sequence[TransferRecord], path: Path | str) -> Path:
    return _write_table([_transfer_to_row(r) for r in records], TRANSFERS_SCHEMA, path)


def read_transfers(path: Path | str) -> list[TransferRecord]:
    table = _read_table(path)
    return [_row_to_transfer(row) for row in table.to_pylist()]


def write_timeseries(records: Sequence[TimeseriesSample], path: Path | str) -> Path:
    return _write_table([_timeseries_to_row(r) for r in records], TIMESERIES_SCHEMA, path)


def read_timeseries(path: Path | str) -> list[TimeseriesSample]:
    table = _read_table(path)
    return [_row_to_timeseries(row) for row in table.to_pylist()]


def write_gaps(records: Sequence[GapRecord], path: Path | str) -> Path:
    return _write_table([_gap_to_row(r) for r in records], GAPS_SCHEMA, path)


def read_gaps(path: Path | str) -> list[GapRecord]:
    table = _read_table(path)
    return [_row_to_gap(row) for row in table.to_pylist()]
