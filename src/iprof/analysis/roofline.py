"""
Roofline placement and analytical transformer FLOP/byte cross-check.

Design Doc Sections 6.2, 10, and 12:
  - Places each stage by arithmetic intensity (FLOPs / byte) against the GPU's
    ridge point (`peak_flops / peak_mem_bw`), classifying it as `compute_bound`,
    `memory_bound`, `latency_or_launch_bound`, or `unmeasured`.
  - On NVIDIA T4 (Turing) and consumer RTX 4090 GPUs where DCGM profiling fields
    and full Nsight Compute metrics are restricted, an analytical transformer
    FLOP/byte model computes expected FLOPs and DRAM bytes directly from model
    dimensions (`d_model`, `n_layers`, `d_ff`, `n_heads`, `n_kv_heads`,
    `seq_len`, `batch_size`, `dtype_bytes`).
  - Whenever both Tier 2 measured counters and analytical estimates are present,
    discrepancies above `discrepancy_threshold` (default 25%) are explicitly
    flagged as a finding rather than averaged away (Design Doc Section 15).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

from ..core.types import StageRecord
from .hardware import GpuSpec


@dataclass(frozen=True)
class TransformerDims:
    """Architectural dimensions of a decoder-only transformer for analytical roofline."""
    d_model: int
    n_layers: int
    d_ff: int
    n_heads: int
    n_kv_heads: Optional[int] = None
    vocab_size: int = 51200
    dtype_bytes: int = 2
    mlp_matrices: int = 2  # 2 for standard GELU FFN (Phi-2/GPT-2), 3 for SwiGLU (Llama/Mistral)

    @property
    def kv_heads(self) -> int:
        return self.n_kv_heads if self.n_kv_heads is not None else self.n_heads

    @property
    def d_kv(self) -> int:
        return int(self.d_model * self.kv_heads // self.n_heads)

    @property
    def params_per_layer(self) -> int:
        # Q + O projections + K + V projections + MLP projections
        attn = 2 * self.d_model * self.d_model + 2 * self.d_model * self.d_kv
        mlp = self.mlp_matrices * self.d_model * self.d_ff
        return attn + mlp

    @property
    def total_layer_params(self) -> int:
        return self.n_layers * self.params_per_layer

    @property
    def weight_bytes(self) -> int:
        return self.total_layer_params * self.dtype_bytes


# Exact architectural presets for lab control models.
PHI2_DIMS = TransformerDims(
    d_model=2560,
    n_layers=32,
    d_ff=10240,
    n_heads=32,
    n_kv_heads=32,
    vocab_size=51200,
    dtype_bytes=2,
    mlp_matrices=2,
)

LLAMA3_8B_DIMS = TransformerDims(
    d_model=4096,
    n_layers=32,
    d_ff=14336,
    n_heads=32,
    n_kv_heads=8,
    vocab_size=128256,
    dtype_bytes=2,
    mlp_matrices=3,
)


@dataclass(frozen=True)
class AnalyticalEstimate:
    """Analytical FLOP and DRAM byte estimate for a prefill or decode stage."""
    mode: str                    # "prefill" or "decode"
    flops: float
    dram_bytes: int
    arithmetic_intensity: float  # FLOPs / byte
    kv_cache_bytes: int


def estimate_transformer_prefill(
    dims: TransformerDims,
    *,
    batch_size: int,
    seq_len: int,
) -> AnalyticalEstimate:
    """Estimate FLOPs and DRAM bytes for one prefill pass over `batch_size x seq_len`."""
    b = max(1, int(batch_size))
    s = max(1, int(seq_len))

    # Linear projections + MLP: 2 FLOPs per MAC across all tokens.
    linear_flops = 2.0 * b * s * dims.total_layer_params
    # Self-attention (Q*K^T and Attn*V): 4 * n_layers * B * S^2 * d_model.
    attn_flops = 4.0 * dims.n_layers * b * s * s * dims.d_model
    total_flops = linear_flops + attn_flops

    # Weights read once + KV cache written (2 tensors K, V per layer).
    kv_bytes = 2 * dims.n_layers * b * s * dims.d_kv * dims.dtype_bytes
    dram_bytes = dims.weight_bytes + kv_bytes
    ai = total_flops / dram_bytes if dram_bytes > 0 else 0.0
    return AnalyticalEstimate(
        mode="prefill",
        flops=total_flops,
        dram_bytes=dram_bytes,
        arithmetic_intensity=ai,
        kv_cache_bytes=kv_bytes,
    )


def estimate_transformer_decode(
    dims: TransformerDims,
    *,
    batch_size: int,
    context_len: int,
    output_tokens: int = 1,
) -> AnalyticalEstimate:
    """Estimate FLOPs and DRAM bytes for autoregressive decode steps.

    Each generated token streams the entire weight matrix plus the current KV
    cache from DRAM to perform O(B) arithmetic per weight element, yielding
    arithmetic intensity ~B FLOPs/byte (deeply memory-bandwidth-bound at small B).
    """
    b = max(1, int(batch_size))
    n_out = max(1, int(output_tokens))
    s_start = max(1, int(context_len))

    total_flops = 0.0
    total_bytes = 0
    final_kv = 0
    for step in range(n_out):
        s_cur = s_start + step
        linear_flops = 2.0 * b * dims.total_layer_params
        attn_flops = 4.0 * dims.n_layers * b * s_cur * dims.d_model
        kv_bytes = 2 * dims.n_layers * b * s_cur * dims.d_kv * dims.dtype_bytes
        total_flops += linear_flops + attn_flops
        total_bytes += dims.weight_bytes + kv_bytes
        final_kv = kv_bytes

    ai = total_flops / total_bytes if total_bytes > 0 else 0.0
    return AnalyticalEstimate(
        mode="decode",
        flops=total_flops,
        dram_bytes=total_bytes,
        arithmetic_intensity=ai,
        kv_cache_bytes=final_kv,
    )


@dataclass(frozen=True)
class RooflineResult:
    """Roofline placement for one stage against a concrete `GpuSpec`."""
    stage: str
    gpu_key: str
    precision: str                      # "fp16" or "fp32"
    source: str                         # "measured", "analytical", or "none"
    ridge_point: float                  # FLOPs / byte
    arithmetic_intensity: Optional[float]
    achieved_tflops: Optional[float]
    achieved_bw_gb_s: Optional[float]
    flops_frac: Optional[float]         # fraction of peak compute
    bw_frac: Optional[float]            # fraction of peak memory bandwidth
    roofline_efficiency: Optional[float]  # achieved / attainable ceiling at this AI
    regime: str                         # "compute_bound", "memory_bound", "latency_or_launch_bound", "unmeasured"
    discrepancy_flagged: bool = False
    discrepancy_detail: Optional[str] = None


def place_on_roofline(
    record: StageRecord,
    gpu: GpuSpec,
    *,
    precision: str = "fp16",
    analytical: Optional[AnalyticalEstimate] = None,
    latency_floor: float = 0.15,
    discrepancy_threshold: float = 0.25,
) -> RooflineResult:
    """Place a `StageRecord` on `gpu`'s roofline with optional analytical cross-check."""
    peak_flops = gpu.peak_fp16_flops if precision == "fp16" else gpu.peak_fp32_flops
    peak_bw = gpu.peak_mem_bw_bytes_per_s
    ridge = peak_flops / peak_bw

    # Prefer kernel execution time when available (Tier 1/2), else stage wall time.
    time_s = (
        record.gpu_kernel_time_s
        if (record.gpu_kernel_time_s is not None and record.gpu_kernel_time_s > 0)
        else record.wall_time_s
    )

    measured_flops = record.gpu_achieved_flops
    measured_bytes = record.gpu_dram_bytes
    has_measured = (
        measured_flops is not None
        and measured_bytes is not None
        and measured_bytes > 0
    )

    discrepancy_flagged = False
    discrepancy_detail: Optional[str] = None

    if has_measured and analytical is not None and analytical.flops > 0 and analytical.dram_bytes > 0:
        flop_err = abs(measured_flops - analytical.flops) / analytical.flops
        byte_err = abs(measured_bytes - analytical.dram_bytes) / analytical.dram_bytes
        if flop_err > discrepancy_threshold or byte_err > discrepancy_threshold:
            discrepancy_flagged = True
            discrepancy_detail = (
                f"measured vs analytical diverge: "
                f"flops_err={flop_err:.1%}, bytes_err={byte_err:.1%}"
            )

    if has_measured:
        source = "measured"
        flops = float(measured_flops)
        nbytes = float(measured_bytes)
    elif analytical is not None and analytical.dram_bytes > 0:
        source = "analytical"
        flops = float(analytical.flops)
        nbytes = float(analytical.dram_bytes)
    else:
        return RooflineResult(
            stage=record.stage,
            gpu_key=gpu.key,
            precision=precision,
            source="none",
            ridge_point=ridge,
            arithmetic_intensity=None,
            achieved_tflops=None,
            achieved_bw_gb_s=None,
            flops_frac=None,
            bw_frac=None,
            roofline_efficiency=None,
            regime="unmeasured",
        )

    ai = flops / nbytes
    if time_s <= 0:
        return RooflineResult(
            stage=record.stage,
            gpu_key=gpu.key,
            precision=precision,
            source=source,
            ridge_point=ridge,
            arithmetic_intensity=ai,
            achieved_tflops=None,
            achieved_bw_gb_s=None,
            flops_frac=None,
            bw_frac=None,
            roofline_efficiency=None,
            regime="unmeasured",
            discrepancy_flagged=discrepancy_flagged,
            discrepancy_detail=discrepancy_detail,
        )

    achieved_flops_s = flops / time_s
    achieved_bw_s = nbytes / time_s
    flops_frac = achieved_flops_s / peak_flops
    bw_frac = achieved_bw_s / peak_bw
    ceiling_flops_s = min(peak_flops, ai * peak_bw)
    efficiency = achieved_flops_s / ceiling_flops_s if ceiling_flops_s > 0 else 0.0

    if efficiency < latency_floor:
        regime = "latency_or_launch_bound"
    elif ai >= ridge:
        regime = "compute_bound"
    else:
        regime = "memory_bound"

    return RooflineResult(
        stage=record.stage,
        gpu_key=gpu.key,
        precision=precision,
        source=source,
        ridge_point=ridge,
        arithmetic_intensity=ai,
        achieved_tflops=achieved_flops_s / 1e12,
        achieved_bw_gb_s=achieved_bw_s / 1e9,
        flops_frac=flops_frac,
        bw_frac=bw_frac,
        roofline_efficiency=efficiency,
        regime=regime,
        discrepancy_flagged=discrepancy_flagged,
        discrepancy_detail=discrepancy_detail,
    )
