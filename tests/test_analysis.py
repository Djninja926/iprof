"""
Phase 5 (M7 core) unit tests: hardware peak registry, CUDA kernel classifier,
measured + analytical roofline placement, mechanistic bottleneck corroboration,
headroom, 8-axis resource vectors, and coverage-aware complementarity scoring.

All tests run cleanly on CPU-only Windows or Linux machines.
"""

from __future__ import annotations

import pytest

from iprof.analysis import (
    GPU_SPECS,
    PHI2_DIMS,
    RESOURCE_AXES,
    ResourceVector,
    attribute_bottleneck,
    build_resource_vector,
    classify_kernel_name,
    compute_headroom,
    estimate_transformer_decode,
    estimate_transformer_prefill,
    lookup_gpu_spec,
    pcie_peak_bw_gb_s,
    place_on_roofline,
    rank_co_location_pairs,
    score_pair,
    spec_from_manifest,
    summarize_kernels_by_stage,
)
from iprof.core.types import KernelRecord, Phase, StageRecord, Tier, Vendor


def _stage(
    stage: str,
    *,
    workload: str = "base_llm",
    phase: Phase = Phase.ONLINE,
    wall_time_s: float = 0.05,
    **kwargs,
) -> StageRecord:
    return StageRecord(
        run_id="r1",
        config_id="c1",
        workload=workload,
        stage=stage,
        phase=phase,
        repetition=0,
        tier=Tier.TIER_1,
        start_ns=0,
        end_ns=int(wall_time_s * 1e9),
        wall_time_s=wall_time_s,
        **kwargs,
    )


# ---------------------------------------------------------------------------
# 1. Hardware registry & PCIe link bandwidth
# ---------------------------------------------------------------------------

def test_hardware_registry_lookup_and_ridge_points():
    t4 = lookup_gpu_spec("Tesla T4")
    assert t4 is not None and t4.key == "t4"
    assert t4.ridge_point_fp16 == pytest.approx(65e12 / 320e9)

    l4 = lookup_gpu_spec("NVIDIA L4")
    assert l4 is not None and l4.key == "l4"
    assert l4.ridge_point_fp16 == pytest.approx(121e12 / 300e9)

    rtx = lookup_gpu_spec("NVIDIA GeForce RTX 4090")
    assert rtx is not None and rtx.key == "rtx_4090"

    a100 = lookup_gpu_spec("NVIDIA A100-SXM4-80GB")
    assert a100 is not None and a100.key == "a100_80gb"

    h100_p = lookup_gpu_spec("NVIDIA H100 PCIe")
    assert h100_p is not None and h100_p.key == "h100_pcie"

    mi300 = lookup_gpu_spec("AMD Instinct MI300X")
    assert mi300 is not None and mi300.key == "mi300x" and mi300.vendor is Vendor.AMD

    # Gen3 x8 vs Gen4 x16 should be an exact 4x ratio.
    bw_3x8 = pcie_peak_bw_gb_s(3, 8)
    bw_4x16 = pcie_peak_bw_gb_s(4, 16)
    assert bw_3x8 is not None and bw_4x16 is not None
    assert bw_4x16 / bw_3x8 == pytest.approx(4.0, rel=1e-3)

    manifest = {
        "gpu": {
            "devices": [{"name": "Tesla T4", "pcie_gen": 3, "pcie_width": 16}]
        }
    }
    spec, pcie_bw = spec_from_manifest(manifest)
    assert spec is not None and spec.key == "t4"
    assert pcie_bw == pytest.approx(15.7536, rel=1e-3)


# ---------------------------------------------------------------------------
# 2. CUDA kernel classifier (Phi-2 ~86% GEMM prefill vs ~93% GEMV decode)
# ---------------------------------------------------------------------------

def test_kernel_classifier_and_prefill_vs_decode_breakdown():
    assert classify_kernel_name("turing_fp16_s1688gemm_fp16_128x128_ldg8_nn") == "gemm"
    assert classify_kernel_name("nvjet_hsh_64x8_64x16_2x1_v_bz_TNT_gemv") == "gemv"
    assert classify_kernel_name("vllm::paged_attention_v1_kernel") == "attention"
    assert classify_kernel_name("vllm::rms_norm_kernel") == "norm"
    assert classify_kernel_name("vllm::reshape_and_cache_kernel") == "copy"
    assert classify_kernel_name("vectorized_elementwise_kernel_gelu") == "elementwise"
    # Real AMD MI300X ROCm/Tensile + AOTriton kernel names
    assert classify_kernel_name("Cijk_Alik_Bljk_HHS_BH_Bias_HA_S_SAV_UserArgs_MT128x80x128_MI16x16x1") == "gemm"
    assert classify_kernel_name("Cijk_Alik_Bljk_HHS_BH_Bias_HA_S_SAV_UserArgs_MT16x16x512_MI16x16x1") == "gemv"
    assert classify_kernel_name("attn_fwd.kd") == "attention"

    kernels = [
        # Prefill: 860 us GEMM, 80 us attention, 40 us elementwise, 20 us norm -> 86% GEMM
        KernelRecord("r", "c", "base_llm", "prefill", 0, Tier.TIER_1, "turing_fp16_s1688gemm", 0, 1, 860.0),
        KernelRecord("r", "c", "base_llm", "prefill", 0, Tier.TIER_1, "flash_fwd_kernel", 0, 1, 80.0),
        KernelRecord("r", "c", "base_llm", "prefill", 0, Tier.TIER_1, "vectorized_elementwise_gelu", 0, 1, 40.0),
        KernelRecord("r", "c", "base_llm", "prefill", 0, Tier.TIER_1, "layer_norm_kernel", 0, 1, 20.0),
        # Decode: 930 us GEMV, 50 us paged_attention, 20 us reshape_and_cache -> 93% GEMV
        KernelRecord("r", "c", "base_llm", "decode", 0, Tier.TIER_1, "cutlass_gemv_fp16", 0, 1, 930.0),
        KernelRecord("r", "c", "base_llm", "decode", 0, Tier.TIER_1, "paged_attention_v2", 0, 1, 50.0),
        KernelRecord("r", "c", "base_llm", "decode", 0, Tier.TIER_1, "reshape_and_cache_kernel", 0, 1, 20.0),
    ]
    by_stage = summarize_kernels_by_stage(kernels)
    assert by_stage["prefill"].dominant_class == "gemm"
    assert by_stage["prefill"].share_by_class["gemm"] == pytest.approx(0.86)
    assert by_stage["decode"].dominant_class == "gemv"
    assert by_stage["decode"].share_by_class["gemv"] == pytest.approx(0.93)


# ---------------------------------------------------------------------------
# 3. Roofline placement & analytical cross-check
# ---------------------------------------------------------------------------

def test_analytical_phi2_roofline_separates_prefill_and_decode_on_t4():
    t4 = GPU_SPECS["t4"]

    est_pre = estimate_transformer_prefill(PHI2_DIMS, batch_size=1, seq_len=512)
    est_dec = estimate_transformer_decode(PHI2_DIMS, batch_size=1, context_len=512, output_tokens=1)

    # Prefill AI (~512 FLOPs/byte) is well above T4 ridge (~203); decode AI (~1.0) is far below.
    assert est_pre.arithmetic_intensity > t4.ridge_point_fp16
    assert est_dec.arithmetic_intensity < 5.0

    # Prefill taking ~65 ms (~41 TFLOP/s = 63% of T4 peak) -> compute_bound
    rec_pre = _stage("prefill", wall_time_s=0.065, gpu_kernel_time_s=0.065)
    roof_pre = place_on_roofline(rec_pre, t4, analytical=est_pre)
    assert roof_pre.source == "analytical"
    assert roof_pre.regime == "compute_bound"
    assert roof_pre.flops_frac is not None and 0.50 <= roof_pre.flops_frac <= 0.80

    # Decode taking ~20 ms (~260 GB/s = 81% of T4 peak BW) -> memory_bound
    rec_dec = _stage("decode", wall_time_s=0.020, gpu_kernel_time_s=0.020)
    roof_dec = place_on_roofline(rec_dec, t4, analytical=est_dec)
    assert roof_dec.source == "analytical"
    assert roof_dec.regime == "memory_bound"
    assert roof_dec.bw_frac is not None and 0.70 <= roof_dec.bw_frac <= 0.95

    # Launch-bound stage taking 500 ms for 1 decode token (far below roofline) -> latency_or_launch_bound
    rec_slow = _stage("decode_b1_launch", wall_time_s=0.500, gpu_kernel_time_s=0.500)
    roof_slow = place_on_roofline(rec_slow, t4, analytical=est_dec)
    assert roof_slow.regime == "latency_or_launch_bound"


def test_roofline_flags_measured_vs_analytical_discrepancy():
    t4 = GPU_SPECS["t4"]
    est_dec = estimate_transformer_decode(PHI2_DIMS, batch_size=1, context_len=512, output_tokens=1)
    # Measured DRAM bytes is 2x analytical (e.g. uncoalesced reads or weight re-fetches)
    rec = _stage(
        "decode",
        wall_time_s=0.030,
        gpu_kernel_time_s=0.030,
        gpu_achieved_flops=est_dec.flops,
        gpu_dram_bytes=est_dec.dram_bytes * 2,
    )
    roof = place_on_roofline(rec, t4, analytical=est_dec, discrepancy_threshold=0.25)
    assert roof.source == "measured"
    assert roof.discrepancy_flagged is True
    assert roof.discrepancy_detail is not None and "bytes_err=" in roof.discrepancy_detail


# ---------------------------------------------------------------------------
# 4. Mechanistic bottleneck corroboration & headroom
# ---------------------------------------------------------------------------

def test_bottleneck_requires_mechanistic_corroboration():
    # Case A: high gpu_mem_bw WITH Tier 2 long_scoreboard warp stalls -> corroborated
    rec_dec = _stage("decode", wall_time_s=0.020, gpu_dram_bw_frac=0.82)
    t2_kernel = KernelRecord(
        "r", "c", "base_llm", "decode", 0, Tier.TIER_2, "gemv", 0, 1, 200.0,
        stall_memory_dep_frac=0.78, stall_exec_dep_frac=0.10,
    )
    b_ok = attribute_bottleneck(
        rec_dec,
        resource_scores={"gpu_compute": 0.04, "gpu_mem_bw": 0.82},
        kernels=[t2_kernel],
    )
    assert b_ok.corroborated is True
    assert b_ok.label == "gpu_mem_bw"

    # Case B: high gpu_mem_bw with NO Tier 2 stalls, NO roofline, NO GEMV kernels -> unresolved
    b_unres = attribute_bottleneck(
        rec_dec,
        resource_scores={"gpu_compute": 0.04, "gpu_mem_bw": 0.82},
    )
    assert b_unres.corroborated is False
    assert b_unres.label == "unresolved"
    assert b_unres.candidate == "gpu_mem_bw"

    # Case C: launch-overhead stage corroborated by launch gaps
    rec_launch = _stage(
        "embed_b1",
        wall_time_s=0.010,
        gpu_idle_time_s=0.008,
        gpu_idle_attributed_launch_s=0.006,
    )
    b_launch = attribute_bottleneck(rec_launch, resource_scores={"gpu_compute": 0.10})
    assert b_launch.corroborated is True
    assert b_launch.label == "launch_overhead"

    # Headroom explains unconsumed GPU compute when launch-bound
    hr = compute_headroom(
        rec_launch,
        resource_scores={"gpu_compute": 0.10, "gpu_mem_bw": 0.05},
        bottleneck=b_launch,
    )
    assert len(hr) == 2
    assert hr[0].headroom == pytest.approx(0.90)
    assert "idle" in hr[0].reason.lower() or "launch" in hr[0].reason.lower()


# ---------------------------------------------------------------------------
# 5. 8-axis resource vectors & coverage-aware complementarity scoring
# ---------------------------------------------------------------------------

def test_resource_vector_preserves_none_for_missing_counters():
    t4 = GPU_SPECS["t4"]
    rec = _stage(
        "tokenize",
        workload="rag",
        wall_time_s=0.010,
        cpu_avg_active_cores=1.0,
        gpu_kernel_count=0,
    )
    vec = build_resource_vector(rec, gpu=t4, host_logical_cores=8)
    assert set(vec.values.keys()) == set(RESOURCE_AXES)
    assert vec.values["cpu"] == pytest.approx(1.0 / 8.0)
    assert vec.values["gpu_compute"] == 0.0
    assert vec.values["gpu_mem_bw"] == 0.0
    # Unmeasured storage, network, pcie, energy stay None (never 0.0).
    assert vec.values["storage"] is None
    assert vec.values["network"] is None
    assert vec.values["pcie"] is None
    assert vec.values["energy"] is None


def test_complementarity_ranks_orthogonal_pair_above_contended_and_checks_vram():
    gib = 1024 ** 3
    t4_vram = 16 * gib

    # Online decode: heavy GPU DRAM BW (0.80), 6 GiB VRAM, light CPU (0.10)
    v_decode = ResourceVector(
        workload="rag",
        stage="decode",
        phase=Phase.ONLINE,
        values={
            "gpu_compute": 0.05,
            "gpu_mem_bw": 0.80,
            "gpu_vram": 0.375,
            "cpu": 0.10,
            "storage": 0.0,
            "network": 0.0,
            "pcie": 0.02,
            "energy": 0.65,
        },
        vram_demand_bytes=6 * gib,
        host_ram_demand_bytes=4 * gib,
    )
    # Offline index build (H5): heavy CPU (0.85) + storage (0.70), zero GPU
    v_index = ResourceVector(
        workload="rag",
        stage="index_build",
        phase=Phase.OFFLINE,
        values={
            "gpu_compute": 0.0,
            "gpu_mem_bw": 0.0,
            "gpu_vram": 0.0,
            "cpu": 0.85,
            "storage": 0.70,
            "network": 0.0,
            "pcie": 0.0,
            "energy": 0.25,
        },
        vram_demand_bytes=0,
        host_ram_demand_bytes=12 * gib,
    )
    # Second large decode (12 GiB VRAM) -> exceeds 16 GiB T4 when paired with v_decode (18 GiB > 16 GiB)
    v_big_decode = ResourceVector(
        workload="base_llm",
        stage="decode_large",
        phase=Phase.ONLINE,
        values=dict(v_decode.values),
        vram_demand_bytes=12 * gib,
        host_ram_demand_bytes=4 * gib,
    )

    # Orthogonal pair (decode + index_build) vs self-contended (decode + decode)
    p_ortho = score_pair(v_decode, v_index, vram_capacity_bytes=t4_vram)
    p_contended = score_pair(v_decode, v_decode, vram_capacity_bytes=t4_vram)
    p_oom = score_pair(v_decode, v_big_decode, vram_capacity_bytes=t4_vram)

    assert p_ortho.admissible is True
    assert p_ortho.coverage == pytest.approx(1.0)
    assert p_ortho.missing_dims == ()
    assert p_ortho.complementarity_score > 0.75
    assert p_ortho.predicted_slowdown == pytest.approx(1.0)

    assert p_contended.admissible is True
    assert p_contended.complementarity_score < 0.10
    assert p_contended.predicted_slowdown == pytest.approx(1.60)

    assert p_oom.admissible is False
    assert p_oom.complementarity_score == 0.0
    assert "VRAM" in p_oom.admissibility_reason

    ranked = rank_co_location_pairs(
        [v_decode, v_index, v_big_decode],
        vram_capacity_bytes=t4_vram,
        include_self_pairs=True,
    )
    # Highest-ranked pair must be decode + index_build (validating H5 logic)
    assert {ranked[0].stage_a, ranked[0].stage_b} == {"rag:decode", "rag:index_build"}


def test_complementarity_missing_dimensions_report_coverage_and_penalize_rank():
    # Identical orthogonality on observed axes, but pair B is missing 4 of 8 counters (VM run)
    full_a = ResourceVector(
        "w", "a", Phase.ONLINE,
        {"gpu_compute": 0.9, "gpu_mem_bw": 0.1, "gpu_vram": 0.2, "cpu": 0.05,
         "storage": 0.0, "network": 0.0, "pcie": 0.0, "energy": 0.7},
    )
    full_b = ResourceVector(
        "w", "b", Phase.OFFLINE,
        {"gpu_compute": 0.0, "gpu_mem_bw": 0.0, "gpu_vram": 0.0, "cpu": 0.9,
         "storage": 0.8, "network": 0.0, "pcie": 0.0, "energy": 0.0},
    )
    partial_a = ResourceVector(
        "w", "a_vm", Phase.ONLINE,
        {"gpu_compute": 0.9, "gpu_mem_bw": 0.1, "gpu_vram": 0.2, "cpu": 0.05,
         "storage": None, "network": None, "pcie": None, "energy": None},
    )
    partial_b = ResourceVector(
        "w", "b_vm", Phase.OFFLINE,
        {"gpu_compute": 0.0, "gpu_mem_bw": 0.0, "gpu_vram": 0.0, "cpu": 0.9,
         "storage": None, "network": None, "pcie": None, "energy": None},
    )

    p_full = score_pair(full_a, full_b)
    p_partial = score_pair(partial_a, partial_b)

    assert p_full.coverage == pytest.approx(1.0)
    assert p_partial.coverage == pytest.approx(0.5)
    assert set(p_partial.missing_dims) == {"storage", "network", "pcie", "energy"}
    assert p_full.confidence_weighted_score > p_partial.confidence_weighted_score
