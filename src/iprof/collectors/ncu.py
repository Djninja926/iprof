"""
Tier 2 Nsight Compute (`ncu`) collector and CSV report parser.

Why Tier 2 works differently from Tier 0 and Tier 1:
  Nsight Compute replays every profiled kernel 10 to 50 times across multiple
  passes to gather FLOPs, DRAM traffic, L2 hit rates, occupancy, and warp stall
  reasons. That inflates wall time by orders of magnitude, so Tier 2 is NEVER
  run on an entire sweep or used for headline timing. Instead:
    1. Run Tier 1 (CUPTI) to identify the top-K hot kernels (`select_hot_kernels`).
    2. Invoke `ncu --csv` targeting only those kernel names (`build_ncu_command`),
       writing raw output to `<output_dir>/raw/ncu_report.csv`.
    3. Parse the CSV (`parse_ncu_csv`) into `KernelRecord` rows and backfill
       Tier 2 hardware-counter aggregates onto `StageRecord`.
"""

from __future__ import annotations

import csv
import io
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import ClassVar, Optional, Sequence

from ..core.types import Capability, KernelRecord, RunContext, StageRecord, Tier, Vendor
from .base import Collector

# Default Nsight Compute metric set covering Design Doc Sections 6.1 and 6.2.
DEFAULT_NCU_METRICS: tuple[str, ...] = (
    # Kernel duration
    "gpu__time_duration.sum",
    # Floating-point instruction counts (FP32 + FP16 + Tensor Core)
    "smsp__sass_thread_inst_executed_op_fadd_pred_on.sum",
    "smsp__sass_thread_inst_executed_op_fmul_pred_on.sum",
    "smsp__sass_thread_inst_executed_op_ffma_pred_on.sum",
    "smsp__sass_thread_inst_executed_op_hadd_pred_on.sum",
    "smsp__sass_thread_inst_executed_op_hmul_pred_on.sum",
    "smsp__sass_thread_inst_executed_op_hfma_pred_on.sum",
    "sm__inst_executed_pipe_tensor.sum",
    # DRAM traffic & L2 cache
    "dram__bytes.sum",
    "dram__bytes_read.sum",
    "dram__bytes_write.sum",
    "lts__t_sector_hit_rate.pct",
    # Achieved occupancy
    "sm__warps_active.avg.pct_of_peak_sustained_active",
    # Warp stall reasons (per active warp or pct)
    "smsp__warp_issue_stalled_long_scoreboard_per_warp_active.pct",
    "smsp__warp_issue_stalled_short_scoreboard_per_warp_active.pct",
    "smsp__warp_issue_stalled_lg_throttle_per_warp_active.pct",
    "smsp__warp_issue_stalled_drain_per_warp_active.pct",
    "smsp__warp_issue_stalled_math_pipe_throttle_per_warp_active.pct",
    "smsp__warp_issue_stalled_wait_per_warp_active.pct",
    "smsp__warp_issue_stalled_not_selected_per_warp_active.pct",
    "smsp__warp_issue_stalled_barrier_per_warp_active.pct",
    "smsp__warp_issue_stalled_mio_throttle_per_warp_active.pct",
    "smsp__warp_issue_stalled_misc_per_warp_active.pct",
)

# Unit scaling tables for ncu CSV values.
_BYTE_UNIT_SCALE: dict[str, float] = {
    "byte": 1.0,
    "bytes": 1.0,
    "kbyte": 1e3,
    "kbytes": 1e3,
    "mbyte": 1e6,
    "mbytes": 1e6,
    "gbyte": 1e9,
    "gbytes": 1e9,
    "tbyte": 1e12,
    "tbytes": 1e12,
}

_TIME_UNIT_TO_US: dict[str, float] = {
    "nsecond": 1e-3,
    "ns": 1e-3,
    "usecond": 1.0,
    "us": 1.0,
    "msecond": 1e3,
    "ms": 1e3,
    "second": 1e6,
    "s": 1e6,
}

# Approximate FLOPs per warp-level tensor core instruction (fp16 mma.sync m16n8k16 = 4096 FLOPs/warp-inst).
DEFAULT_TENSOR_OPS_PER_INST = 2048.0


@dataclass
class NcuKernelMetrics:
    """Raw parsed metrics for one profiled kernel launch ID from `ncu --csv`."""
    launch_id: int
    kernel_name: str
    duration_us: float = 0.0
    achieved_flops: Optional[float] = None
    dram_bytes: Optional[int] = None
    l2_hit_rate: Optional[float] = None
    achieved_occupancy: Optional[float] = None
    stall_memory_dep_frac: Optional[float] = None
    stall_exec_dep_frac: Optional[float] = None
    stall_not_selected_frac: Optional[float] = None
    stall_other_frac: Optional[float] = None
    raw_metrics: dict[str, float] = field(default_factory=dict)


def select_hot_kernels(
    kernels: Sequence[KernelRecord],
    *,
    top_k: int = 5,
    min_share: float = 0.01,
) -> list[str]:
    """Select the top-K kernel names accounting for the most GPU duration in Tier 1."""
    totals: dict[str, float] = {}
    grand_total = 0.0
    for k in kernels:
        dur = max(0.0, float(k.duration_us))
        totals[k.name] = totals.get(k.name, 0.0) + dur
        grand_total += dur
    if grand_total <= 0:
        return []

    ranked = sorted(totals.items(), key=lambda kv: kv[1], reverse=True)
    selected: list[str] = []
    for name, dur in ranked:
        if len(selected) >= top_k:
            break
        if (dur / grand_total) >= min_share:
            selected.append(name)
    return selected


def build_ncu_command(
    target_cmd: Sequence[str],
    *,
    csv_out_path: str | Path,
    kernel_names: Sequence[str] = (),
    metrics: Sequence[str] = DEFAULT_NCU_METRICS,
    launch_count: Optional[int] = 10,
    launch_skip: int = 0,
    ncu_bin: str = "ncu",
) -> list[str]:
    """Build a reproducible `ncu --csv` invocation targeting selected hot kernels."""
    cmd = [
        ncu_bin,
        "--csv",
        "--kernel-name-base",
        "demangled",
        "--log-file",
        str(csv_out_path),
        "--metrics",
        ",".join(metrics),
    ]
    if kernel_names:
        escaped = [re.escape(n) for n in kernel_names]
        cmd.extend(["--kernel-name", "regex:" + "|".join(escaped)])
    if launch_skip > 0:
        cmd.extend(["--launch-skip", str(launch_skip)])
    if launch_count is not None and launch_count > 0:
        cmd.extend(["--launch-count", str(launch_count)])
    cmd.append("--")
    cmd.extend(target_cmd)
    return cmd


def _parse_numeric(raw: str) -> Optional[float]:
    cleaned = raw.strip().replace(",", "")
    if not cleaned or cleaned.lower() in ("n/a", "nan", "none"):
        return None
    try:
        return float(cleaned)
    except ValueError:
        return None


def _scale_bytes(val: float, unit: str) -> float:
    return val * _BYTE_UNIT_SCALE.get(unit.strip().lower(), 1.0)


def _scale_time_us(val: float, unit: str) -> float:
    return val * _TIME_UNIT_TO_US.get(unit.strip().lower(), 1.0)


def parse_ncu_csv(
    csv_text: str,
    *,
    tensor_ops_per_inst: float = DEFAULT_TENSOR_OPS_PER_INST,
) -> list[NcuKernelMetrics]:
    """Parse `ncu --csv` output (long format) into per-launch `NcuKernelMetrics`."""
    # Strip `==PROF==` or `==ERROR==` log preamble lines before the CSV header.
    lines = [
        ln for ln in csv_text.splitlines()
        if ln.strip() and not ln.lstrip().startswith("==")
    ]
    if not lines:
        return []

    reader = csv.DictReader(io.StringIO("\n".join(lines)))
    if not reader.fieldnames:
        return []

    # Group rows by (launch_id, kernel_name).
    grouped: dict[tuple[int, str], dict[str, tuple[float, str]]] = {}
    for row in reader:
        raw_id = row.get("ID") or row.get("id")
        kname = row.get("Kernel Name") or row.get("kernel_name")
        mname = row.get("Metric Name") or row.get("metric_name")
        munit = row.get("Metric Unit") or row.get("metric_unit") or ""
        mval_raw = row.get("Metric Value") or row.get("metric_value") or ""
        if raw_id is None or not kname or not mname:
            continue
        try:
            launch_id = int(raw_id.strip())
        except ValueError:
            continue
        mval = _parse_numeric(mval_raw)
        if mval is None:
            continue
        grouped.setdefault((launch_id, kname.strip()), {})[mname.strip()] = (
            mval,
            munit.strip(),
        )

    out: list[NcuKernelMetrics] = []
    for (launch_id, kname), metrics in sorted(grouped.items(), key=lambda kv: kv[0][0]):
        km = NcuKernelMetrics(launch_id=launch_id, kernel_name=kname)
        km.raw_metrics = {k: v for k, (v, _) in metrics.items()}

        # Duration
        if "gpu__time_duration.sum" in metrics:
            v, u = metrics["gpu__time_duration.sum"]
            km.duration_us = _scale_time_us(v, u)

        # Achieved FLOPs (FP32 + FP16 + Tensor Core)
        flop_keys = {
            "smsp__sass_thread_inst_executed_op_fadd_pred_on.sum": 1.0,
            "smsp__sass_thread_inst_executed_op_fmul_pred_on.sum": 1.0,
            "smsp__sass_thread_inst_executed_op_ffma_pred_on.sum": 2.0,
            "smsp__sass_thread_inst_executed_op_hadd_pred_on.sum": 1.0,
            "smsp__sass_thread_inst_executed_op_hmul_pred_on.sum": 1.0,
            "smsp__sass_thread_inst_executed_op_hfma_pred_on.sum": 2.0,
            "sm__inst_executed_pipe_tensor.sum": tensor_ops_per_inst,
        }
        has_flop = any(k in metrics for k in flop_keys)
        if has_flop:
            km.achieved_flops = sum(
                metrics[k][0] * weight for k, weight in flop_keys.items() if k in metrics
            )

        # DRAM bytes
        if "dram__bytes.sum" in metrics:
            v, u = metrics["dram__bytes.sum"]
            km.dram_bytes = int(round(_scale_bytes(v, u)))
        elif "dram__bytes_read.sum" in metrics or "dram__bytes_write.sum" in metrics:
            total_b = 0.0
            for dk in ("dram__bytes_read.sum", "dram__bytes_write.sum"):
                if dk in metrics:
                    v, u = metrics[dk]
                    total_b += _scale_bytes(v, u)
            km.dram_bytes = int(round(total_b))

        # L2 hit rate & achieved occupancy (pct -> [0, 1])
        if "lts__t_sector_hit_rate.pct" in metrics:
            km.l2_hit_rate = metrics["lts__t_sector_hit_rate.pct"][0] / 100.0
        if "sm__warps_active.avg.pct_of_peak_sustained_active" in metrics:
            km.achieved_occupancy = (
                metrics["sm__warps_active.avg.pct_of_peak_sustained_active"][0] / 100.0
            )

        # Warp stall breakdown
        mem_keys = (
            "smsp__warp_issue_stalled_long_scoreboard_per_warp_active.pct",
            "smsp__warp_issue_stalled_short_scoreboard_per_warp_active.pct",
            "smsp__warp_issue_stalled_lg_throttle_per_warp_active.pct",
            "smsp__warp_issue_stalled_drain_per_warp_active.pct",
        )
        exec_keys = (
            "smsp__warp_issue_stalled_math_pipe_throttle_per_warp_active.pct",
            "smsp__warp_issue_stalled_wait_per_warp_active.pct",
        )
        not_sel_keys = (
            "smsp__warp_issue_stalled_not_selected_per_warp_active.pct",
        )
        other_keys = (
            "smsp__warp_issue_stalled_barrier_per_warp_active.pct",
            "smsp__warp_issue_stalled_mio_throttle_per_warp_active.pct",
            "smsp__warp_issue_stalled_misc_per_warp_active.pct",
        )
        all_stall_keys = mem_keys + exec_keys + not_sel_keys + other_keys
        if any(k in metrics for k in all_stall_keys):
            mem_pct = sum(metrics[k][0] for k in mem_keys if k in metrics)
            exec_pct = sum(metrics[k][0] for k in exec_keys if k in metrics)
            nsel_pct = sum(metrics[k][0] for k in not_sel_keys if k in metrics)
            other_pct = sum(metrics[k][0] for k in other_keys if k in metrics)
            km.stall_memory_dep_frac = mem_pct / 100.0
            km.stall_exec_dep_frac = exec_pct / 100.0
            km.stall_not_selected_frac = nsel_pct / 100.0
            km.stall_other_frac = other_pct / 100.0

        out.append(km)

    return out


def ncu_metrics_to_kernel_records(
    parsed: Sequence[NcuKernelMetrics],
    *,
    run_id: str,
    config_id: str,
    workload: str,
    stage: str = "ncu_target",
    repetition: int = 0,
) -> list[KernelRecord]:
    """Convert parsed Nsight Compute launches into typed `KernelRecord` rows."""
    records: list[KernelRecord] = []
    for km in parsed:
        records.append(
            KernelRecord(
                run_id=run_id,
                config_id=config_id,
                workload=workload,
                stage=stage,
                repetition=repetition,
                tier=Tier.TIER_2,
                name=km.kernel_name,
                start_ns=0,
                end_ns=int(round(km.duration_us * 1000.0)),
                duration_us=km.duration_us,
                achieved_flops=km.achieved_flops,
                dram_bytes=km.dram_bytes,
                l2_hit_rate=km.l2_hit_rate,
                achieved_occupancy=km.achieved_occupancy,
                stall_memory_dep_frac=km.stall_memory_dep_frac,
                stall_exec_dep_frac=km.stall_exec_dep_frac,
                stall_not_selected_frac=km.stall_not_selected_frac,
                stall_other_frac=km.stall_other_frac,
            )
        )
    return records


def apply_ncu_to_stage_record(
    parsed: Sequence[NcuKernelMetrics],
    record: StageRecord,
    *,
    vendor: Vendor = Vendor.NVIDIA,
) -> None:
    """Aggregate Tier 2 Nsight Compute kernel metrics onto a `StageRecord`."""
    if not parsed:
        return
    record.gpu_vendor = vendor
    record.gpu_kernel_count = len(parsed)
    total_dur_us = sum(km.duration_us for km in parsed)
    if total_dur_us > 0:
        record.gpu_kernel_time_s = total_dur_us / 1e6

    flops_vals = [km.achieved_flops for km in parsed if km.achieved_flops is not None]
    if flops_vals:
        record.gpu_achieved_flops = sum(flops_vals)

    dram_vals = [km.dram_bytes for km in parsed if km.dram_bytes is not None]
    if dram_vals:
        total_bytes = sum(dram_vals)
        record.gpu_dram_bytes = total_bytes
        if total_dur_us > 0:
            record.gpu_dram_bw_bytes_per_s = total_bytes / (total_dur_us / 1e6)

    # Duration-weighted averages for occupancy and L2 hit rate when durations exist.
    occ_pairs = [
        (km.achieved_occupancy, km.duration_us if km.duration_us > 0 else 1.0)
        for km in parsed
        if km.achieved_occupancy is not None
    ]
    if occ_pairs:
        w_sum = sum(w for _, w in occ_pairs)
        record.gpu_avg_occupancy = sum(v * w for v, w in occ_pairs) / w_sum

    l2_pairs = [
        (km.l2_hit_rate, km.duration_us if km.duration_us > 0 else 1.0)
        for km in parsed
        if km.l2_hit_rate is not None
    ]
    if l2_pairs:
        w_sum = sum(w for _, w in l2_pairs)
        record.gpu_l2_hit_rate = sum(v * w for v, w in l2_pairs) / w_sum


class NcuCollector(Collector):
    """Tier 2 collector that ingests an Nsight Compute CSV report for a run.

    Because `ncu` wraps the Python process externally, `NcuCollector` looks for
    an `ncu_report.csv` file (either passed explicitly via `csv_path` or placed
    at `<output_dir>/raw/ncu_report.csv`) during `run_end()`, parses it, emits
    Tier 2 `KernelRecord` rows, and backfills the target `StageRecord`.
    """

    required: ClassVar[frozenset[Capability]] = frozenset({Capability.NSIGHT_COMPUTE})
    min_tier: ClassVar[Tier] = Tier.TIER_2
    name: ClassVar[str] = "ncu"

    def __init__(
        self,
        ctx: RunContext,
        *,
        csv_path: str | Path | None = None,
        target_stage: Optional[str] = None,
    ) -> None:
        super().__init__(ctx)
        self._csv_path = Path(csv_path) if csv_path is not None else None
        self._target_stage = target_stage
        self._stage_records: list[StageRecord] = []
        self._kernels: list[KernelRecord] = []

    def stage_end(self, stage: str, record: StageRecord) -> None:
        self._stage_records.append(record)

    def run_end(self) -> None:
        csv_file = self._csv_path or (Path(self.ctx.output_dir) / "raw" / "ncu_report.csv")
        if not csv_file.is_file():
            return
        parsed = parse_ncu_csv(csv_file.read_text(encoding="utf-8"))
        if not parsed:
            return

        target_rec: Optional[StageRecord] = None
        if self._target_stage is not None:
            for r in self._stage_records:
                if r.stage == self._target_stage:
                    target_rec = r
                    break
        elif self._stage_records:
            target_rec = self._stage_records[0]

        stage_name = target_rec.stage if target_rec is not None else (self._target_stage or "ncu_target")
        rep = target_rec.repetition if target_rec is not None else 0

        self._kernels = ncu_metrics_to_kernel_records(
            parsed,
            run_id=self.ctx.run_id,
            config_id=self.ctx.config_id,
            workload=self.ctx.workload,
            stage=stage_name,
            repetition=rep,
        )
        if target_rec is not None:
            apply_ncu_to_stage_record(parsed, target_rec)

    def collect_kernels(self) -> list[KernelRecord]:
        return list(self._kernels)
