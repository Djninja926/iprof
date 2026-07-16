"""
Mechanistic bottleneck corroboration and per-stage resource headroom.

Design Doc Section 12:
  "For each stage, the resource with the highest normalized utilization is the
  candidate bottleneck. The claim is accepted only when it is corroborated
  mechanistically: a memory-bound claim requires warp stall reasons dominated
  by memory dependency, a launch-bound claim requires idle gaps dominated by
  launch latency, a host-bound claim requires GPU idle time concurrent with CPU
  saturation. A candidate bottleneck without corroboration is reported as
  unresolved, not asserted."

Headroom reports the unconsumed fraction (`1.0 - utilization`) on every
observed resource along with why that headroom exists (the direct answer to
"what is not being stressed and why").
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Sequence

from ..core.types import KernelRecord, StageRecord
from .kernels import KernelClassBreakdown, summarize_kernels
from .roofline import RooflineResult


@dataclass(frozen=True)
class BottleneckAttribution:
    """Mechanistically verified bottleneck label for one stage."""
    stage: str
    candidate: str              # highest normalized demand axis or "none"
    label: str                  # corroborated bottleneck label, or "unresolved"
    corroborated: bool
    evidence: str               # concrete mechanistic evidence (or why unresolved)
    candidate_score: float


@dataclass(frozen=True)
class ResourceHeadroom:
    """Unconsumed capacity fraction on one observed resource axis."""
    resource: str
    utilization: float          # [0.0, 1.0]
    headroom: float             # 1.0 - utilization
    reason: str


def _weighted_stall_means(
    kernels: Sequence[KernelRecord],
) -> tuple[Optional[float], Optional[float]]:
    """Return duration-weighted `(mem_stall_frac, exec_or_ready_frac)` from Tier 2 kernels."""
    mem_pairs = [
        (k.stall_memory_dep_frac, k.duration_us if k.duration_us > 0 else 1.0)
        for k in kernels
        if k.stall_memory_dep_frac is not None
    ]
    exec_pairs = [
        (
            (k.stall_exec_dep_frac or 0.0) + (k.stall_not_selected_frac or 0.0),
            k.duration_us if k.duration_us > 0 else 1.0,
        )
        for k in kernels
        if k.stall_exec_dep_frac is not None or k.stall_not_selected_frac is not None
    ]
    mem_avg = (
        sum(v * w for v, w in mem_pairs) / sum(w for _, w in mem_pairs)
        if mem_pairs
        else None
    )
    exec_avg = (
        sum(v * w for v, w in exec_pairs) / sum(w for _, w in exec_pairs)
        if exec_pairs
        else None
    )
    return mem_avg, exec_avg


def attribute_bottleneck(
    record: StageRecord,
    *,
    resource_scores: dict[str, Optional[float]],
    roofline: Optional[RooflineResult] = None,
    kernels: Sequence[KernelRecord] = (),
    kernel_breakdown: Optional[KernelClassBreakdown] = None,
) -> BottleneckAttribution:
    """Pick the highest-demand candidate bottleneck and check mechanistic corroboration."""
    kb = kernel_breakdown if kernel_breakdown is not None else (
        summarize_kernels(kernels) if kernels else None
    )
    mem_stall, exec_ready_stall = _weighted_stall_means(kernels)

    # Consider launch overhead and blocked wait alongside resource utilization scores.
    candidates: dict[str, float] = {
        k: float(v) for k, v in resource_scores.items() if v is not None and v > 0.0
    }
    wall = record.wall_time_s
    launch_frac = (
        (record.gpu_idle_attributed_launch_s / wall)
        if (wall > 0 and record.gpu_idle_attributed_launch_s is not None)
        else None
    )
    host_idle_frac = (
        (record.gpu_idle_attributed_host_s / wall)
        if (wall > 0 and record.gpu_idle_attributed_host_s is not None)
        else None
    )
    blocked_frac = (
        (record.gpu_idle_attributed_blocked_s / wall)
        if (wall > 0 and record.gpu_idle_attributed_blocked_s is not None)
        else None
    )
    net_blocked_frac = (
        (record.net_blocked_time_s / wall)
        if (wall > 0 and record.net_blocked_time_s is not None)
        else None
    )

    if launch_frac is not None and launch_frac > 0:
        candidates["launch_overhead"] = min(1.0, launch_frac)
    if net_blocked_frac is not None and net_blocked_frac > 0:
        candidates["network"] = max(candidates.get("network", 0.0), min(1.0, net_blocked_frac))
    elif blocked_frac is not None and blocked_frac > 0:
        candidates["network"] = max(candidates.get("network", 0.0), min(1.0, blocked_frac))
    if record.nvdec_active_frac is not None and record.nvdec_active_frac > 0:
        candidates["gpu_fixed_fn"] = min(1.0, record.nvdec_active_frac)
    if record.nvenc_active_frac is not None and record.nvenc_active_frac > 0:
        candidates["gpu_fixed_fn"] = max(
            candidates.get("gpu_fixed_fn", 0.0), min(1.0, record.nvenc_active_frac)
        )

    if not candidates:
        return BottleneckAttribution(
            stage=record.stage,
            candidate="none",
            label="unresolved",
            corroborated=False,
            evidence="no observed resource metrics above zero",
            candidate_score=0.0,
        )

    cand, score = max(candidates.items(), key=lambda kv: kv[1])

    # ---- Mechanistic corroboration checks per candidate ----
    if cand == "gpu_mem_bw":
        if mem_stall is not None and mem_stall >= 0.40:
            return BottleneckAttribution(
                stage=record.stage,
                candidate=cand,
                label="gpu_mem_bw",
                corroborated=True,
                evidence=f"Tier 2 memory-dependency warp stalls = {mem_stall:.0%}",
                candidate_score=score,
            )
        if roofline is not None and roofline.regime == "memory_bound":
            return BottleneckAttribution(
                stage=record.stage,
                candidate=cand,
                label="gpu_mem_bw",
                corroborated=True,
                evidence=(
                    f"roofline memory_bound ({roofline.source}, "
                    f"AI={roofline.arithmetic_intensity:.1f} < ridge={roofline.ridge_point:.1f})"
                ),
                candidate_score=score,
            )
        if kb is not None and kb.share_by_class.get("gemv", 0.0) >= 0.50:
            return BottleneckAttribution(
                stage=record.stage,
                candidate=cand,
                label="gpu_mem_bw",
                corroborated=True,
                evidence=f"Tier 1 kernels dominated by GEMV ({kb.share_by_class['gemv']:.0%})",
                candidate_score=score,
            )
        return BottleneckAttribution(
            stage=record.stage,
            candidate=cand,
            label="unresolved",
            corroborated=False,
            evidence="no Tier 2 memory stall counters, roofline memory_bound placement, or GEMV kernel dominance",
            candidate_score=score,
        )

    if cand == "gpu_compute":
        if exec_ready_stall is not None and exec_ready_stall >= 0.40:
            return BottleneckAttribution(
                stage=record.stage,
                candidate=cand,
                label="gpu_compute",
                corroborated=True,
                evidence=f"Tier 2 exec/not-selected warp cycles = {exec_ready_stall:.0%}",
                candidate_score=score,
            )
        if roofline is not None and roofline.regime == "compute_bound":
            return BottleneckAttribution(
                stage=record.stage,
                candidate=cand,
                label="gpu_compute",
                corroborated=True,
                evidence=(
                    f"roofline compute_bound ({roofline.source}, "
                    f"AI={roofline.arithmetic_intensity:.1f} >= ridge={roofline.ridge_point:.1f})"
                ),
                candidate_score=score,
            )
        if kb is not None and kb.share_by_class.get("gemm", 0.0) >= 0.50:
            return BottleneckAttribution(
                stage=record.stage,
                candidate=cand,
                label="gpu_compute",
                corroborated=True,
                evidence=f"Tier 1 kernels dominated by GEMM ({kb.share_by_class['gemm']:.0%})",
                candidate_score=score,
            )
        return BottleneckAttribution(
            stage=record.stage,
            candidate=cand,
            label="unresolved",
            corroborated=False,
            evidence="no Tier 2 compute warp-stall, roofline compute_bound, or GEMM dominance corroboration",
            candidate_score=score,
        )

    if cand == "launch_overhead":
        idle_s = record.gpu_idle_time_s
        launch_share_of_idle = (
            (record.gpu_idle_attributed_launch_s / idle_s)
            if (idle_s and idle_s > 0 and record.gpu_idle_attributed_launch_s is not None)
            else 0.0
        )
        if (launch_frac is not None and launch_frac >= 0.25) or launch_share_of_idle >= 0.40:
            return BottleneckAttribution(
                stage=record.stage,
                candidate=cand,
                label="launch_overhead",
                corroborated=True,
                evidence=(
                    f"launch gaps = {(launch_frac or 0.0):.0%} of wall time "
                    f"({launch_share_of_idle:.0%} of GPU idle)"
                ),
                candidate_score=score,
            )
        return BottleneckAttribution(
            stage=record.stage,
            candidate=cand,
            label="unresolved",
            corroborated=False,
            evidence="launch idle gaps below corroboration threshold",
            candidate_score=score,
        )

    if cand == "cpu":
        no_gpu_work = record.gpu_kernel_count in (None, 0)
        if (host_idle_frac is not None and host_idle_frac >= 0.25) or (no_gpu_work and score >= 0.05):
            ev = (
                f"GPU idle on host CPU = {host_idle_frac:.0%} of wall time"
                if host_idle_frac is not None and host_idle_frac >= 0.25
                else f"CPU-only stage with normalized CPU demand = {score:.0%}"
            )
            return BottleneckAttribution(
                stage=record.stage,
                candidate=cand,
                label="cpu",
                corroborated=True,
                evidence=ev,
                candidate_score=score,
            )
        return BottleneckAttribution(
            stage=record.stage,
            candidate=cand,
            label="unresolved",
            corroborated=False,
            evidence="CPU demand lacks concurrent GPU host-idle corroboration",
            candidate_score=score,
        )

    if cand == "network":
        if (net_blocked_frac is not None and net_blocked_frac >= 0.25) or (
            blocked_frac is not None and blocked_frac >= 0.25
        ):
            frac = max(net_blocked_frac or 0.0, blocked_frac or 0.0)
            return BottleneckAttribution(
                stage=record.stage,
                candidate=cand,
                label="network",
                corroborated=True,
                evidence=f"blocked on network/external call for {frac:.0%} of stage wall time",
                candidate_score=score,
            )
        return BottleneckAttribution(
            stage=record.stage,
            candidate=cand,
            label="unresolved",
            corroborated=False,
            evidence="network traffic observed without corroborating blocked wait time",
            candidate_score=score,
        )

    if cand == "storage":
        block_bytes = (record.io_block_read_bytes or 0) + (record.io_block_write_bytes or 0)
        maj_faults = record.page_faults_major or 0
        if block_bytes > 0 or maj_faults > 0:
            return BottleneckAttribution(
                stage=record.stage,
                candidate=cand,
                label="storage",
                corroborated=True,
                evidence=f"block I/O = {block_bytes / 1e6:.1f} MB, major page faults = {maj_faults}",
                candidate_score=score,
            )
        return BottleneckAttribution(
            stage=record.stage,
            candidate=cand,
            label="unresolved",
            corroborated=False,
            evidence="storage candidate lacked block-layer bytes or major page faults",
            candidate_score=score,
        )

    if cand == "gpu_fixed_fn":
        if score >= 0.20:
            return BottleneckAttribution(
                stage=record.stage,
                candidate=cand,
                label="gpu_fixed_fn",
                corroborated=True,
                evidence=f"NVDEC/NVENC active fraction = {score:.0%}",
                candidate_score=score,
            )

    if cand == "pcie":
        if (record.pcie_h2d_bytes or 0) + (record.pcie_d2h_bytes or 0) > 0 and score >= 0.25:
            return BottleneckAttribution(
                stage=record.stage,
                candidate=cand,
                label="pcie",
                corroborated=True,
                evidence=f"PCIe transfer utilization = {score:.0%} of negotiated link peak",
                candidate_score=score,
            )

    return BottleneckAttribution(
        stage=record.stage,
        candidate=cand,
        label="unresolved",
        corroborated=False,
        evidence=f"candidate '{cand}' (score={score:.2f}) lacks mechanistic corroboration",
        candidate_score=score,
    )


def compute_headroom(
    record: StageRecord,
    *,
    resource_scores: dict[str, Optional[float]],
    bottleneck: BottleneckAttribution,
) -> list[ResourceHeadroom]:
    """Compute per-resource unconsumed headroom and explain why it is free."""
    out: list[ResourceHeadroom] = []
    wall = record.wall_time_s
    idle_frac = (
        (record.gpu_idle_time_s / wall)
        if (wall > 0 and record.gpu_idle_time_s is not None)
        else None
    )

    for axis, val in resource_scores.items():
        if val is None:
            continue
        util = max(0.0, min(1.0, float(val)))
        free = 1.0 - util

        if axis == bottleneck.label and bottleneck.corroborated:
            reason = f"primary bottleneck ({bottleneck.evidence})"
        elif axis in ("gpu_compute", "gpu_mem_bw") and record.gpu_kernel_count == 0:
            reason = "no GPU kernels executed in this stage"
        elif axis in ("gpu_compute", "gpu_mem_bw") and idle_frac is not None and idle_frac >= 0.40:
            reason = f"GPU idle {idle_frac:.0%} of stage (reclaimable via multiplexing)"
        elif bottleneck.corroborated:
            reason = f"unconstrained because stage is bound by {bottleneck.label}"
        else:
            reason = "unconstrained (bottleneck unresolved)"

        out.append(
            ResourceHeadroom(
                resource=axis,
                utilization=util,
                headroom=free,
                reason=reason,
            )
        )
    return out
