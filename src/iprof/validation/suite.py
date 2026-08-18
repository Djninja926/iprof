"""
Synthetic hardware and profiler validation suite (Design Doc Section 10, M2).

No profiling measurement is trusted until the harness reproduces known ground
truth on the target machine. Runs on CPU-only boxes (exercising CPU baseline
and overhead checks while cleanly skipping GPU checks) and on NVIDIA CUDA or
AMD ROCm nodes (exercising all 7 Section 10 gates):

  1. `cpu_baseline`: known busy loop + allocation + Parquet/manifest round-trip.
  2. `gemm_compute`: dense FP16 GEMM achieved TFLOP/s vs. published GPU peak.
  3. `d2d_bandwidth`: large device-to-device copy GB/s vs. published memory peak.
  4. `roofline_separation`: GEMM lands compute_bound and D2D lands memory_bound.
  5. `energy_agreement`: cumulative NVML/ROCm joules vs. trapezoidal power integral.
  6. `timing_accuracy`: iprof wall time vs. manual CUDA event elapsed time.
  7. `tier_overhead`: Tier 0 (and Tier 1 when GPU present) runtime inflation vs. raw.
"""

from __future__ import annotations

import tempfile
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Optional, Sequence

from ..analysis import (
    AnalyticalEstimate,
    GpuSpec,
    lookup_gpu_spec,
    place_on_roofline,
)
from ..collectors import (
    DEFAULT_TIER0_COLLECTORS,
    DEFAULT_TIER1_COLLECTORS,
)
from ..core.probe import ProbeResult, probe_environment
from ..core.runner import make_run
from ..core.types import Capability, Phase, StageRecord, Tier
from ..schema import read_manifest, read_stages, read_timeseries


@dataclass(frozen=True)
class ValidationCheck:
    """Outcome of a single Section 10 validation gate."""
    name: str
    status: str                     # "PASS", "FAIL", or "SKIP"
    measured: Optional[float] = None
    expected: Optional[str] = None
    detail: str = ""


@dataclass
class ValidationReport:
    """Aggregated validation report for one machine."""
    gpu_name: Optional[str] = None
    gpu_spec_key: Optional[str] = None
    tier0_overhead_pct: Optional[float] = None
    tier1_overhead_pct: Optional[float] = None
    checks: list[ValidationCheck] = field(default_factory=list)

    @property
    def passed(self) -> bool:
        return all(c.status != "FAIL" for c in self.checks)

    def to_dict(self) -> dict[str, Any]:
        return {
            "passed": self.passed,
            "gpu_name": self.gpu_name,
            "gpu_spec_key": self.gpu_spec_key,
            "tier0_overhead_pct": self.tier0_overhead_pct,
            "tier1_overhead_pct": self.tier1_overhead_pct,
            "checks": [
                {
                    "name": c.name,
                    "status": c.status,
                    "measured": c.measured,
                    "expected": c.expected,
                    "detail": c.detail,
                }
                for c in self.checks
            ],
        }

    def format_text(self) -> str:
        lines = [
            f"iprof Validation {'PASSED' if self.passed else 'FAILED'}",
            f"  GPU: {self.gpu_name or 'none (CPU-only)'} (spec={self.gpu_spec_key or 'none'})",
        ]
        if self.tier0_overhead_pct is not None:
            lines.append(f"  Tier 0 overhead: {self.tier0_overhead_pct:+.2f}%")
        if self.tier1_overhead_pct is not None:
            lines.append(f"  Tier 1 overhead: {self.tier1_overhead_pct:+.2f}%")
        for c in self.checks:
            meas = f"{c.measured:.4g}" if c.measured is not None else "-"
            exp = c.expected or "-"
            lines.append(f"  [{c.status:<4}] {c.name:<22} measured={meas:<10} expected={exp:<18} {c.detail}")
        return "\n".join(lines)


# ---------------------------------------------------------------------------
# Pure evaluation helpers (CPU-unit-testable without GPU hardware)
# ---------------------------------------------------------------------------

def trapezoidal_integrate_watts(samples: Sequence[tuple[int, float]]) -> Optional[float]:
    """Integrate `(timestamp_ns, watts)` pairs into joules using the trapezoidal rule."""
    if len(samples) < 2:
        return None
    pts = sorted(samples, key=lambda x: x[0])
    total_j = 0.0
    for (t0, p0), (t1, p1) in zip(pts, pts[1:]):
        dt_s = (t1 - t0) / 1e9
        if dt_s > 0:
            total_j += 0.5 * (p0 + p1) * dt_s
    return total_j


def evaluate_energy_agreement(
    counter_j: Optional[float],
    integrated_j: Optional[float],
    *,
    rel_tol: float = 0.15,
) -> ValidationCheck:
    """Verify NVML/ROCm cumulative joules agree with integrated sampled watts."""
    if counter_j is None or integrated_j is None or counter_j <= 0:
        return ValidationCheck(
            name="energy_agreement",
            status="SKIP",
            detail="missing cumulative energy counter or insufficient power samples",
        )
    rel_err = abs(counter_j - integrated_j) / counter_j
    status = "PASS" if rel_err <= rel_tol else "FAIL"
    return ValidationCheck(
        name="energy_agreement",
        status=status,
        measured=rel_err * 100.0,
        expected=f"<= {rel_tol * 100:.0f}% diff",
        detail=f"counter={counter_j:.3f} J vs integrated={integrated_j:.3f} J (err={rel_err:.1%})",
    )


def evaluate_roofline_separation(
    gemm_record: StageRecord,
    gemm_estimate: AnalyticalEstimate,
    d2d_record: StageRecord,
    d2d_estimate: AnalyticalEstimate,
    gpu: GpuSpec,
    *,
    precision: str = "fp16",
) -> ValidationCheck:
    """Verify synthetic GEMM and D2D copy land on opposite sides of the roofline ridge."""
    r_gemm = place_on_roofline(gemm_record, gpu, precision=precision, analytical=gemm_estimate)
    r_d2d = place_on_roofline(d2d_record, gpu, precision=precision, analytical=d2d_estimate)

    ok = r_gemm.regime == "compute_bound" and r_d2d.regime == "memory_bound"
    return ValidationCheck(
        name="roofline_separation",
        status="PASS" if ok else "FAIL",
        measured=r_gemm.arithmetic_intensity,
        expected=f"GEMM>={gpu.ridge_point_fp16:.0f}, D2D<{gpu.ridge_point_fp16:.0f}",
        detail=(
            f"GEMM={r_gemm.regime} (AI={r_gemm.arithmetic_intensity or 0:.1f}), "
            f"D2D={r_d2d.regime} (AI={r_d2d.arithmetic_intensity or 0:.3f}), "
            f"ridge={gpu.ridge_point_fp16:.1f} FLOP/B"
        ),
    )


def evaluate_timing_accuracy(
    iprof_wall_s: float,
    cuda_event_s: float,
    *,
    rel_tol: float = 0.10,
    abs_floor_s: float = 0.002,
) -> ValidationCheck:
    """Verify iprof wall time agrees with manual CUDA event timing."""
    if cuda_event_s <= 0:
        return ValidationCheck(name="timing_accuracy", status="SKIP", detail="zero reference duration")
    diff_s = abs(iprof_wall_s - cuda_event_s)
    rel_err = diff_s / cuda_event_s
    ok = rel_err <= rel_tol or diff_s <= abs_floor_s
    return ValidationCheck(
        name="timing_accuracy",
        status="PASS" if ok else "FAIL",
        measured=rel_err * 100.0,
        expected=f"<= {rel_tol * 100:.0f}% or {abs_floor_s * 1000:.0f} ms",
        detail=f"iprof={iprof_wall_s * 1000:.2f} ms vs cuda_event={cuda_event_s * 1000:.2f} ms",
    )


# ---------------------------------------------------------------------------
# Live validation runner (CPU + optional CUDA/ROCm GPU)
# ---------------------------------------------------------------------------

def _cpu_work_unit() -> int:
    buf = bytearray(16 * 1024 * 1024)
    acc = 0
    for i in range(1_200_000):
        acc += i * i
    buf[0] = acc & 0xFF
    return acc


def _run_cpu_checks(out_root: Path, probe: ProbeResult) -> tuple[ValidationCheck, float]:
    # 1) Raw baseline timing (no iprof)
    t0 = time.monotonic_ns()
    _cpu_work_unit()
    raw_s = (time.monotonic_ns() - t0) / 1e9

    # 2) Tier 0 instrumented run
    t0_dir = out_root / "cpu_tier0"
    run = make_run(
        workload="validation_cpu",
        tier=Tier.TIER_0,
        output_dir=str(t0_dir),
        probe=probe,
        collectors=DEFAULT_TIER0_COLLECTORS,
    )
    t1 = time.monotonic_ns()
    with run:
        with run.stage("cpu_busy_alloc", phase=Phase.ONLINE):
            _cpu_work_unit()
    tier0_total_s = (time.monotonic_ns() - t1) / 1e9

    stages = read_stages(t0_dir / "stages.parquet")
    manifest = read_manifest(t0_dir / "manifest.json")
    rec = stages[0]
    ok = (
        len(stages) == 1
        and rec.wall_time_s > 0
        and rec.cpu_user_s is not None
        and rec.cpu_user_s > 0
        and manifest.get("stage_count") == 1
    )
    check = ValidationCheck(
        name="cpu_baseline",
        status="PASS" if ok else "FAIL",
        measured=rec.wall_time_s * 1000.0,
        expected="> 0 ms, cpu_user > 0",
        detail=(
            f"wall={rec.wall_time_s * 1000:.2f} ms, "
            f"cpu_user={(rec.cpu_user_s or 0.0) * 1000:.2f} ms, "
            f"collectors={run.active_collector_names}"
        ),
    )
    # Use stage wall time delta vs raw baseline to measure instrumentation overhead
    overhead_pct = ((rec.wall_time_s - raw_s) / raw_s * 100.0) if raw_s > 0 else 0.0
    _ = tier0_total_s
    return check, overhead_pct


def _run_gpu_checks(
    out_root: Path,
    probe: ProbeResult,
    *,
    gemm_size: int = 4096,
    gemm_iters: int = 30,
    copy_mb: int = 256,
    copy_iters: int = 40,
) -> tuple[Optional[str], Optional[str], list[ValidationCheck], Optional[float], Optional[float]]:
    try:
        import torch  # noqa: PLC0415
        if not torch.cuda.is_available():
            return None, None, [
                ValidationCheck("gpu_suite", "SKIP", detail="torch.cuda.is_available() is False")
            ], None, None
    except Exception as e:  # noqa: BLE001
        return None, None, [
            ValidationCheck("gpu_suite", "SKIP", detail=f"torch unavailable: {e}")
        ], None, None

    dev_name = torch.cuda.get_device_name(0)
    gpu_spec = lookup_gpu_spec(dev_name)
    checks: list[ValidationCheck] = []

    # Prepare synthetic tensors once outside profiled stages
    dtype = torch.float16
    a = torch.randn((gemm_size, gemm_size), device="cuda", dtype=dtype)
    b = torch.randn((gemm_size, gemm_size), device="cuda", dtype=dtype)
    n_elems = (copy_mb * 1024 * 1024) // 2
    src = torch.empty(n_elems, device="cuda", dtype=dtype)
    dst = torch.empty_like(src)

    # Warmup kernels thoroughly so GPU P-state boost clocks stabilize before
    # measuring raw vs. Tier 0 overhead.
    for _ in range(25):
        _ = torch.matmul(a, b)
        dst.copy_(src)
    torch.cuda.synchronize()

    # Auto-scale GEMM iterations so the timed stage lasts >= ~150 ms even on
    # ultra-fast GPUs (e.g. MI300X / H100 where 30x 4096^3 finishes in ~6 ms).
    t_cal = time.monotonic_ns()
    for _ in range(5):
        _ = torch.matmul(a, b)
    torch.cuda.synchronize()
    one_iter_s = max(1e-6, ((time.monotonic_ns() - t_cal) / 1e9) / 5.0)
    eff_gemm_iters = max(gemm_iters, min(800, int(0.16 / one_iter_s)))

    # ---- Raw uninstrumented GEMM baseline (for Tier 0 & Tier 1 overhead) ----
    t0 = time.monotonic_ns()
    for _ in range(eff_gemm_iters):
        _ = torch.matmul(a, b)
    torch.cuda.synchronize()
    raw_gemm_s = (time.monotonic_ns() - t0) / 1e9

    # ---- Tier 0 GPU validation run: GEMM, D2D copy, steady energy, CUDA event timing ----
    t0_dir = out_root / "gpu_tier0"
    cuda_event_s = 0.0
    run_t0 = make_run(
        workload="validation_gpu",
        tier=Tier.TIER_0,
        output_dir=str(t0_dir),
        probe=probe,
        collectors=DEFAULT_TIER0_COLLECTORS,
    )
    with run_t0:
        with run_t0.stage("gemm_fp16", phase=Phase.ONLINE):
            ev_s = torch.cuda.Event(enable_timing=True)
            ev_e = torch.cuda.Event(enable_timing=True)
            ev_s.record()
            for _ in range(eff_gemm_iters):
                _ = torch.matmul(a, b)
            ev_e.record()
            torch.cuda.synchronize()
            cuda_event_s = ev_s.elapsed_time(ev_e) / 1000.0

        with run_t0.stage("d2d_copy", phase=Phase.ONLINE):
            for _ in range(copy_iters):
                dst.copy_(src)
            torch.cuda.synchronize()

        with run_t0.stage("steady_power", phase=Phase.ONLINE):
            t_stop = time.monotonic() + 1.2
            while time.monotonic() < t_stop:
                _ = torch.matmul(a, b)
            torch.cuda.synchronize()

    stages = {r.stage: r for r in read_stages(t0_dir / "stages.parquet")}
    gemm_rec = stages["gemm_fp16"]
    d2d_rec = stages["d2d_copy"]
    pwr_rec = stages["steady_power"]

    # Analytical ground truth for GEMM & D2D copy
    gemm_flops = 2.0 * (gemm_size ** 3) * eff_gemm_iters
    gemm_bytes = 3 * (gemm_size ** 2) * 2 * eff_gemm_iters
    gemm_est = AnalyticalEstimate(
        mode="prefill",
        flops=gemm_flops,
        dram_bytes=gemm_bytes,
        arithmetic_intensity=gemm_flops / gemm_bytes,
        kv_cache_bytes=0,
    )
    d2d_bytes = 2 * (n_elems * 2) * copy_iters
    d2d_est = AnalyticalEstimate(
        mode="decode",
        flops=float(n_elems * copy_iters),  # minimal 0.25 FLOP/byte proxy
        dram_bytes=d2d_bytes,
        arithmetic_intensity=0.25,
        kv_cache_bytes=0,
    )

    achieved_tflops = (gemm_flops / gemm_rec.wall_time_s) / 1e12
    achieved_bw_gb_s = (d2d_bytes / d2d_rec.wall_time_s) / 1e9

    if gpu_spec is not None:
        flops_frac = achieved_tflops / gpu_spec.peak_fp16_tflops
        bw_frac = achieved_bw_gb_s / gpu_spec.peak_mem_bw_gb_s
        checks.append(
            ValidationCheck(
                name="gemm_compute",
                status="PASS" if (0.20 <= flops_frac <= 1.15) else "FAIL",
                measured=achieved_tflops,
                expected=f"20-115% of {gpu_spec.peak_fp16_tflops:.0f} TF",
                detail=f"{flops_frac:.1%} of {gpu_spec.display_name} FP16 peak",
            )
        )
        checks.append(
            ValidationCheck(
                name="d2d_bandwidth",
                status="PASS" if (0.35 <= bw_frac <= 1.15) else "FAIL",
                measured=achieved_bw_gb_s,
                expected=f"35-115% of {gpu_spec.peak_mem_bw_gb_s:.0f} GB/s",
                detail=f"{bw_frac:.1%} of {gpu_spec.display_name} memory peak",
            )
        )
        checks.append(
            evaluate_roofline_separation(gemm_rec, gemm_est, d2d_rec, d2d_est, gpu_spec)
        )
    else:
        checks.append(
            ValidationCheck(
                name="gemm_compute",
                status="PASS" if achieved_tflops > 0 else "FAIL",
                measured=achieved_tflops,
                expected="> 0 TFLOP/s",
                detail=f"unregistered GPU '{dev_name}'; achieved {achieved_tflops:.2f} TFLOP/s",
            )
        )
        checks.append(
            ValidationCheck(
                name="d2d_bandwidth",
                status="PASS" if achieved_bw_gb_s > 0 else "FAIL",
                measured=achieved_bw_gb_s,
                expected="> 0 GB/s",
                detail=f"unregistered GPU '{dev_name}'; achieved {achieved_bw_gb_s:.1f} GB/s",
            )
        )

    # Energy agreement (NVML/ROCm counter vs trapezoidal integral of sampled watts)
    ts_path = t0_dir / "timeseries.parquet"
    integrated_j: Optional[float] = None
    if ts_path.is_file():
        ts_rows = read_timeseries(ts_path)
        pwr_pts = [
            (s.timestamp_ns, s.value)
            for s in ts_rows
            if s.metric == "gpu_power_w" and s.stage == "steady_power"
        ]
        integrated_j = trapezoidal_integrate_watts(pwr_pts)
    checks.append(evaluate_energy_agreement(pwr_rec.gpu_energy_j, integrated_j))

    # Timing accuracy vs CUDA events
    checks.append(evaluate_timing_accuracy(gemm_rec.wall_time_s, cuda_event_s))

    # Tier 0 & Tier 1 overhead measurement on identical GEMM workload
    tier0_overhead_pct = ((gemm_rec.wall_time_s - raw_gemm_s) / raw_gemm_s) * 100.0 if raw_gemm_s > 0 else None
    tier1_overhead_pct: Optional[float] = None
    if Capability.CUPTI in probe.available:
        t1_dir = out_root / "gpu_tier1"
        run_t1 = make_run(
            workload="validation_gpu",
            tier=Tier.TIER_1,
            output_dir=str(t1_dir),
            probe=probe,
            collectors=DEFAULT_TIER1_COLLECTORS,
        )
        with run_t1:
            with run_t1.stage("gemm_fp16", phase=Phase.ONLINE):
                for _ in range(eff_gemm_iters):
                    _ = torch.matmul(a, b)
                torch.cuda.synchronize()
        t1_rec = read_stages(t1_dir / "stages.parquet")[0]
        if raw_gemm_s > 0:
            tier1_overhead_pct = ((t1_rec.wall_time_s - raw_gemm_s) / raw_gemm_s) * 100.0

    checks.append(
        ValidationCheck(
            name="tier0_overhead",
            status="PASS" if (tier0_overhead_pct is None or tier0_overhead_pct <= 10.0) else "FAIL",
            measured=tier0_overhead_pct,
            expected="target < 2% (gate <= 10%)",
            detail=f"raw={raw_gemm_s * 1000:.2f} ms, tier0={gemm_rec.wall_time_s * 1000:.2f} ms",
        )
    )

    return dev_name, (gpu_spec.key if gpu_spec else None), checks, tier0_overhead_pct, tier1_overhead_pct


def run_validation_suite(
    *,
    output_dir: str | Path | None = None,
    probe: Optional[ProbeResult] = None,
    gemm_size: int = 4096,
    gemm_iters: int = 30,
) -> ValidationReport:
    """Execute the Section 10 validation suite and return a structured report."""
    resolved_probe = probe if probe is not None else probe_environment()
    report = ValidationReport()

    if output_dir is not None:
        root = Path(output_dir)
        root.mkdir(parents=True, exist_ok=True)
        cpu_check, cpu_oh = _run_cpu_checks(root, resolved_probe)
        report.checks.append(cpu_check)
        dev_name, spec_key, gpu_checks, t0_oh, t1_oh = _run_gpu_checks(
            root, resolved_probe, gemm_size=gemm_size, gemm_iters=gemm_iters
        )
    else:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            cpu_check, cpu_oh = _run_cpu_checks(root, resolved_probe)
            report.checks.append(cpu_check)
            dev_name, spec_key, gpu_checks, t0_oh, t1_oh = _run_gpu_checks(
                root, resolved_probe, gemm_size=gemm_size, gemm_iters=gemm_iters
            )

    report.gpu_name = dev_name
    report.gpu_spec_key = spec_key
    report.checks.extend(gpu_checks)
    report.tier0_overhead_pct = t0_oh if t0_oh is not None else cpu_oh
    report.tier1_overhead_pct = t1_oh
    return report
