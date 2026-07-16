"""
8-axis normalized stage resource vectors and coverage-aware complementarity scoring.

Design Doc Sections 4, 11 (H5/H6), and 12:
  1. Every stage maps to the same 8-axis normalized resource vector:
     `(gpu_compute, gpu_mem_bw, gpu_vram, cpu, storage, network, pcie, energy)`
     where each observed axis lies in `[0.0, 1.0]` and any unmeasured axis stays
     `None` (never `0.0`).
  2. Co-location scoring for a pair `(A, B)`:
     - **Hard capacity admissibility**: sum of VRAM demands <= device VRAM AND
       sum of host RAM demands <= host RAM. Inadmissible pairs score `0.0`.
     - **Coverage & missing dimensions**: cosine similarity and bandwidth
       contention are computed ONLY across `shared_dims` (axes observed for both
       stages). `coverage = len(shared_dims) / 8` and `missing_dims` are always
       reported so missing counters (e.g. RAPL/storage in a VM) never disguise
       low observability as a high score.
     - **Orthogonality**: `1.0 - cosine_similarity(A_shared, B_shared)`.
     - **Hard-contended bandwidth penalty**: overlap and overflow (>1.0) on
       shared bandwidth/compute axes, weighted most heavily on `gpu_mem_bw`
       and `pcie`.
     - **Predicted slowdown**: linear vector-model slowdown prediction
       `max(1.0, max_{d in contended} (A[d] + B[d]))`, which Phase 8 compares
       against measured co-location slowdown to test Hypothesis H6.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Optional, Sequence

from ..core.types import Phase, StageRecord
from .hardware import GpuSpec
from .roofline import RooflineResult

RESOURCE_AXES: tuple[str, ...] = (
    "gpu_compute",
    "gpu_mem_bw",
    "gpu_vram",
    "cpu",
    "storage",
    "network",
    "pcie",
    "energy",
)

# Contention weights per axis (Section 12: GPU DRAM BW weighted most heavily).
CONTENTION_WEIGHTS: dict[str, float] = {
    "gpu_mem_bw": 1.0,
    "gpu_compute": 0.6,
    "pcie": 0.5,
    "cpu": 0.4,
    "storage": 0.4,
    "network": 0.3,
}

# Reasonable fallback denominators when manifest doesn't state NVMe/NIC peaks.
DEFAULT_STORAGE_PEAK_BYTES_PER_S = 3.5e9     # ~3.5 GB/s NVMe Gen3 x4
DEFAULT_NETWORK_PEAK_BYTES_PER_S = 1.25e9    # 10 GbE = 1.25 GB/s
DEFAULT_HOST_TDP_W = 150.0


def _clamp01(x: float) -> float:
    return max(0.0, min(1.0, float(x)))


@dataclass(frozen=True)
class ResourceVector:
    """Fixed-shape 8-axis normalized resource fingerprint for one stage."""
    workload: str
    stage: str
    phase: Phase
    values: dict[str, Optional[float]]          # keys == RESOURCE_AXES; None = unmeasured
    vram_demand_bytes: Optional[int] = None
    host_ram_demand_bytes: Optional[int] = None
    nvdec_active_frac: Optional[float] = None
    nvenc_active_frac: Optional[float] = None
    gpu_idle_frac: Optional[float] = None

    @property
    def label(self) -> str:
        return f"{self.workload}:{self.stage}"

    @property
    def observed_axes(self) -> list[str]:
        return [ax for ax in RESOURCE_AXES if self.values.get(ax) is not None]

    @property
    def missing_axes(self) -> list[str]:
        return [ax for ax in RESOURCE_AXES if self.values.get(ax) is None]


def build_resource_vector(
    record: StageRecord,
    *,
    gpu: Optional[GpuSpec] = None,
    roofline: Optional[RooflineResult] = None,
    host_logical_cores: int = 8,
    pcie_peak_gb_s: Optional[float] = None,
    storage_peak_bytes_per_s: float = DEFAULT_STORAGE_PEAK_BYTES_PER_S,
    network_peak_bytes_per_s: float = DEFAULT_NETWORK_PEAK_BYTES_PER_S,
    host_tdp_w: float = DEFAULT_HOST_TDP_W,
) -> ResourceVector:
    """Normalize a `StageRecord` into the 8-axis `ResourceVector`."""
    wall = record.wall_time_s

    # 1. gpu_compute
    gpu_compute: Optional[float] = None
    if record.gpu_achieved_flops_frac is not None:
        gpu_compute = _clamp01(record.gpu_achieved_flops_frac)
    elif roofline is not None and roofline.flops_frac is not None:
        gpu_compute = _clamp01(roofline.flops_frac)
    elif record.gpu_kernel_count == 0:
        gpu_compute = 0.0

    # 2. gpu_mem_bw
    gpu_mem_bw: Optional[float] = None
    if record.gpu_dram_bw_frac is not None:
        gpu_mem_bw = _clamp01(record.gpu_dram_bw_frac)
    elif roofline is not None and roofline.bw_frac is not None:
        gpu_mem_bw = _clamp01(roofline.bw_frac)
    elif record.gpu_dram_bw_bytes_per_s is not None and gpu is not None:
        gpu_mem_bw = _clamp01(record.gpu_dram_bw_bytes_per_s / gpu.peak_mem_bw_bytes_per_s)
    elif record.gpu_kernel_count == 0:
        gpu_mem_bw = 0.0

    # 3. gpu_vram (working set HWM or device-level used bytes)
    vram_candidates = [
        b
        for b in (record.gpu_alloc_high_water_bytes, record.gpu_device_used_bytes)
        if b is not None
    ]
    vram_demand = max(vram_candidates) if vram_candidates else None
    gpu_vram: Optional[float] = None
    if vram_demand is not None and gpu is not None and gpu.vram_bytes > 0:
        gpu_vram = _clamp01(vram_demand / gpu.vram_bytes)

    # 4. cpu (active cores / logical cores)
    cpu_norm: Optional[float] = None
    if record.cpu_avg_active_cores is not None and host_logical_cores > 0:
        cpu_norm = _clamp01(record.cpu_avg_active_cores / host_logical_cores)
    elif (
        (record.cpu_user_s is not None or record.cpu_system_s is not None)
        and wall > 0
        and host_logical_cores > 0
    ):
        active = ((record.cpu_user_s or 0.0) + (record.cpu_system_s or 0.0)) / wall
        cpu_norm = _clamp01(active / host_logical_cores)

    # 5. storage (block-layer bytes/s normalized by NVMe peak)
    storage_norm: Optional[float] = None
    if record.io_block_read_bytes is not None or record.io_block_write_bytes is not None:
        if wall > 0 and storage_peak_bytes_per_s > 0:
            blk = (record.io_block_read_bytes or 0) + (record.io_block_write_bytes or 0)
            storage_norm = _clamp01((blk / wall) / storage_peak_bytes_per_s)

    # 6. network (max of blocked-time fraction and throughput fraction)
    net_norm: Optional[float] = None
    net_terms: list[float] = []
    if record.net_blocked_time_s is not None and wall > 0:
        net_terms.append(_clamp01(record.net_blocked_time_s / wall))
    if (
        (record.net_bytes_sent is not None or record.net_bytes_recv is not None)
        and wall > 0
        and network_peak_bytes_per_s > 0
    ):
        nbytes = (record.net_bytes_sent or 0) + (record.net_bytes_recv or 0)
        net_terms.append(_clamp01((nbytes / wall) / network_peak_bytes_per_s))
    if net_terms:
        net_norm = max(net_terms)

    # 7. pcie (link utilization fraction or bytes/s vs negotiated link peak)
    pcie_norm: Optional[float] = None
    if record.pcie_link_util_frac is not None:
        pcie_norm = _clamp01(record.pcie_link_util_frac)
    elif (
        (record.pcie_h2d_bytes is not None or record.pcie_d2h_bytes is not None)
        and wall > 0
        and pcie_peak_gb_s is not None
        and pcie_peak_gb_s > 0
    ):
        pbytes = (record.pcie_h2d_bytes or 0) + (record.pcie_d2h_bytes or 0)
        pcie_norm = _clamp01((pbytes / wall) / (pcie_peak_gb_s * 1e9))

    # 8. energy (power draw / total TDP across observed domains)
    energy_norm: Optional[float] = None
    power_w = 0.0
    denom_w = 0.0
    if record.gpu_avg_power_w is not None and gpu is not None and gpu.tdp_w > 0:
        power_w += record.gpu_avg_power_w
        denom_w += gpu.tdp_w
    elif record.gpu_energy_j is not None and wall > 0 and gpu is not None and gpu.tdp_w > 0:
        power_w += record.gpu_energy_j / wall
        denom_w += gpu.tdp_w
    if (record.cpu_energy_j is not None or record.dram_energy_j is not None) and wall > 0:
        power_w += ((record.cpu_energy_j or 0.0) + (record.dram_energy_j or 0.0)) / wall
        denom_w += host_tdp_w
    if denom_w > 0:
        energy_norm = _clamp01(power_w / denom_w)

    host_ram_candidates = [
        b for b in (record.rss_end_bytes, record.rss_start_bytes) if b is not None
    ]
    host_ram_demand = max(host_ram_candidates) if host_ram_candidates else None
    gpu_idle_frac = (
        _clamp01(record.gpu_idle_time_s / wall)
        if (wall > 0 and record.gpu_idle_time_s is not None)
        else None
    )

    return ResourceVector(
        workload=record.workload,
        stage=record.stage,
        phase=record.phase,
        values={
            "gpu_compute": gpu_compute,
            "gpu_mem_bw": gpu_mem_bw,
            "gpu_vram": gpu_vram,
            "cpu": cpu_norm,
            "storage": storage_norm,
            "network": net_norm,
            "pcie": pcie_norm,
            "energy": energy_norm,
        },
        vram_demand_bytes=vram_demand,
        host_ram_demand_bytes=host_ram_demand,
        nvdec_active_frac=record.nvdec_active_frac,
        nvenc_active_frac=record.nvenc_active_frac,
        gpu_idle_frac=gpu_idle_frac,
    )


@dataclass(frozen=True)
class PairScore:
    """Complementarity score and co-location prediction for two stages."""
    stage_a: str
    stage_b: str
    admissible: bool
    admissibility_reason: str
    shared_dims: tuple[str, ...]
    missing_dims: tuple[str, ...]
    coverage: float                         # len(shared_dims) / len(RESOURCE_AXES)
    cosine_similarity: Optional[float]      # over shared_dims only
    orthogonality: Optional[float]          # 1.0 - cosine_similarity
    contention_penalty: float               # [0.0, 1.0]
    complementarity_score: float            # pure score in [0.0, 1.0] (0 if inadmissible)
    confidence_weighted_score: float        # complementarity_score * (0.5 + 0.5 * coverage)
    predicted_slowdown: Optional[float]     # linear vector model slowdown >= 1.0


def score_pair(
    a: ResourceVector,
    b: ResourceVector,
    *,
    vram_capacity_bytes: Optional[int] = None,
    host_ram_capacity_bytes: Optional[int] = None,
) -> PairScore:
    """Score co-location complementarity for `(a, b)` with explicit missing-dim tracking."""
    # 1. Capacity admissibility (hard filter)
    reasons: list[str] = []
    if (
        vram_capacity_bytes is not None
        and a.vram_demand_bytes is not None
        and b.vram_demand_bytes is not None
        and (a.vram_demand_bytes + b.vram_demand_bytes) > vram_capacity_bytes
    ):
        total_gb = (a.vram_demand_bytes + b.vram_demand_bytes) / (1024 ** 3)
        cap_gb = vram_capacity_bytes / (1024 ** 3)
        reasons.append(f"VRAM demand {total_gb:.2f} GiB exceeds capacity {cap_gb:.2f} GiB")

    if (
        host_ram_capacity_bytes is not None
        and a.host_ram_demand_bytes is not None
        and b.host_ram_demand_bytes is not None
        and (a.host_ram_demand_bytes + b.host_ram_demand_bytes) > host_ram_capacity_bytes
    ):
        total_gb = (a.host_ram_demand_bytes + b.host_ram_demand_bytes) / (1024 ** 3)
        cap_gb = host_ram_capacity_bytes / (1024 ** 3)
        reasons.append(f"Host RAM demand {total_gb:.2f} GiB exceeds capacity {cap_gb:.2f} GiB")

    admissible = len(reasons) == 0
    admissibility_reason = "ok" if admissible else "; ".join(reasons)

    # 2. Shared observed dimensions & coverage
    shared = tuple(
        ax for ax in RESOURCE_AXES if a.values.get(ax) is not None and b.values.get(ax) is not None
    )
    missing = tuple(ax for ax in RESOURCE_AXES if ax not in shared)
    coverage = len(shared) / len(RESOURCE_AXES)

    if not shared:
        return PairScore(
            stage_a=a.label,
            stage_b=b.label,
            admissible=admissible,
            admissibility_reason=admissibility_reason,
            shared_dims=shared,
            missing_dims=missing,
            coverage=0.0,
            cosine_similarity=None,
            orthogonality=None,
            contention_penalty=0.0,
            complementarity_score=0.0,
            confidence_weighted_score=0.0,
            predicted_slowdown=None,
        )

    # 3. Cosine similarity & orthogonality on shared observed dimensions only
    va = [float(a.values[ax]) for ax in shared]  # type: ignore[arg-type]
    vb = [float(b.values[ax]) for ax in shared]  # type: ignore[arg-type]
    dot = sum(x * y for x, y in zip(va, vb))
    norm_a = math.sqrt(sum(x * x for x in va))
    norm_b = math.sqrt(sum(y * y for y in vb))
    if norm_a == 0.0 or norm_b == 0.0:
        cosine_sim = 0.0
    else:
        cosine_sim = _clamp01(dot / (norm_a * norm_b))
    orthogonality = 1.0 - cosine_sim

    # 4. Contention penalty weighted heavily toward GPU DRAM BW & PCIe
    penalty_num = 0.0
    weight_den = 0.0
    contended_sums: list[float] = []
    for ax in shared:
        w = CONTENTION_WEIGHTS.get(ax)
        if w is None:
            continue
        xa = float(a.values[ax])  # type: ignore[arg-type]
        xb = float(b.values[ax])  # type: ignore[arg-type]
        overflow = max(0.0, xa + xb - 1.0)
        overlap = min(xa, xb)
        penalty_num += w * (0.7 * overflow + 0.3 * overlap)
        weight_den += w
        contended_sums.append(xa + xb)

    contention_penalty = _clamp01(penalty_num / weight_den) if weight_den > 0 else 0.0
    predicted_slowdown = max([1.0, *contended_sums]) if contended_sums else 1.0

    if not admissible:
        raw_score = 0.0
    else:
        raw_score = _clamp01(orthogonality * (1.0 - contention_penalty))

    # Confidence weighting prevents missing counters from beating well-measured pairs.
    conf_score = raw_score * (0.5 + 0.5 * coverage)

    return PairScore(
        stage_a=a.label,
        stage_b=b.label,
        admissible=admissible,
        admissibility_reason=admissibility_reason,
        shared_dims=shared,
        missing_dims=missing,
        coverage=coverage,
        cosine_similarity=cosine_sim,
        orthogonality=orthogonality,
        contention_penalty=contention_penalty,
        complementarity_score=raw_score,
        confidence_weighted_score=conf_score,
        predicted_slowdown=predicted_slowdown,
    )


def rank_co_location_pairs(
    vectors: Sequence[ResourceVector],
    *,
    vram_capacity_bytes: Optional[int] = None,
    host_ram_capacity_bytes: Optional[int] = None,
    include_self_pairs: bool = False,
    min_coverage: float = 0.0,
) -> list[PairScore]:
    """Score and rank all candidate pairs from highest to lowest co-location quality."""
    pairs: list[PairScore] = []
    n = len(vectors)
    for i in range(n):
        start_j = i if include_self_pairs else i + 1
        for j in range(start_j, n):
            ps = score_pair(
                vectors[i],
                vectors[j],
                vram_capacity_bytes=vram_capacity_bytes,
                host_ram_capacity_bytes=host_ram_capacity_bytes,
            )
            if ps.coverage >= min_coverage:
                pairs.append(ps)
    pairs.sort(
        key=lambda p: (p.admissible, p.confidence_weighted_score, p.complementarity_score),
        reverse=True,
    )
    return pairs
