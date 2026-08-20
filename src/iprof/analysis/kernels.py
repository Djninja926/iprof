"""
CUDA / ROCm kernel classifier and per-stage time-share breakdown.

Turns raw kernel names from `kernels.parquet` (CUPTI / vLLM Chrome traces) into
interpretable operator classes:
  - `gemv`: matrix-vector / skinny-M decode kernels (memory-bandwidth-bound)
  - `gemm`: dense matrix-matrix prefill/MLP/projection kernels (compute-bound)
  - `attention`: FlashAttention, FMHA, PagedAttention, SDPA
  - `norm`: LayerNorm, RMSNorm, GroupNorm
  - `elementwise`: activations (GELU, SiLU, ReLU), RoPE, residual adds, softmax
  - `copy`: memcpy/memset, transpose, permute, KV cache scatter/reshape
  - `other`: anything not matched above

Used directly to verify the Phi-2 prefill (~86% GEMM) vs. decode (~93% GEMV)
kernel breakdown from any Chrome trace without manual regex scripting.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Sequence

from ..core.types import KernelRecord

KERNEL_CATEGORIES: tuple[str, ...] = (
    "gemm",
    "gemv",
    "attention",
    "norm",
    "elementwise",
    "copy",
    "other",
)

# Order matters: GEMV patterns must run BEFORE generic GEMM/CUTLASS/nvjet patterns
# because cuBLASLt / CUTLASS decode kernels often include `nvjet` or `cutlass` too.
_GEMV_RE = re.compile(
    r"(gemv|splitk_?reduce|matmul_vec|matvec|mv_kernel|"
    r"nvjet_[a-z]+_\d+x8_|nvjet_[a-z]+_8x\d+|"
    r"cijk_.*_mt\d+x(?:1|8|16)x|"
    r"cublas.*[shdc]gemv|gemvx|gemmk1|dequantize_gemv|"
    r"marlin_gemv|awq_gemv|gptq_gemv)",
    re.IGNORECASE,
)

_ATTENTION_RE = re.compile(
    r"(flash_fwd|flash_bwd|flash_attn|attn_fwd|fmha|paged_attention|"
    r"xformers|sdpa|scaled_dot_product|attention_kernel|triton_attn)",
    re.IGNORECASE,
)

_NORM_RE = re.compile(
    r"(layernorm|layer_norm|rmsnorm|rms_norm|groupnorm|group_norm|batchnorm|fused_add_rms)",
    re.IGNORECASE,
)

_COPY_RE = re.compile(
    r"(memcpy|memset|reshape_and_cache|copy_blocks|swap_blocks|"
    r"catarray|transpose|permute|direct_copy_kernel|copy_kernel|index_select|gather|scatter)",
    re.IGNORECASE,
)

_ELEMENTWISE_RE = re.compile(
    r"(elementwise|vectorized_elementwise|unrolled_elementwise|"
    r"silu|gelu|relu|swiglu|rotary_embedding|rope|softmax|topk|argmax|sample|"
    r"add_kernel|mul_kernel|div_kernel|cast_kernel|fill_kernel|embedding_kernel)",
    re.IGNORECASE,
)

_GEMM_RE = re.compile(
    r"(gemm|cutlass|cublas|nvjet|rocblas|hipblaslt|cijk_|devicegemm|"
    r"turing_fp16|volta_fp16|ampere_fp16|ampere_bf16|hopper_fp16|ada_fp16|"
    r"sm75_xmma|sm80_xmma|sm89_xmma|sm90_xmma|xmma_gemm|sgemm|hgemm|bgemm|dgemm)",
    re.IGNORECASE,
)


def classify_kernel_name(name: str) -> str:
    """Classify a single demangled/mangled CUDA or ROCm kernel name."""
    if not name:
        return "other"
    if _GEMV_RE.search(name):
        return "gemv"
    if _ATTENTION_RE.search(name):
        return "attention"
    if _NORM_RE.search(name):
        return "norm"
    if _COPY_RE.search(name):
        return "copy"
    if _GEMM_RE.search(name):
        return "gemm"
    if _ELEMENTWISE_RE.search(name):
        return "elementwise"
    return "other"


@dataclass(frozen=True)
class KernelClassBreakdown:
    """Aggregated kernel duration and share per operator class."""
    total_duration_us: float
    total_count: int
    duration_us_by_class: dict[str, float]
    count_by_class: dict[str, int]
    share_by_class: dict[str, float]

    @property
    def dominant_class(self) -> str:
        if self.total_duration_us <= 0:
            return "other"
        return max(self.share_by_class.items(), key=lambda kv: kv[1])[0]


def summarize_kernels(kernels: Sequence[KernelRecord]) -> KernelClassBreakdown:
    """Compute time share and count across all kernel categories."""
    dur_map = {cat: 0.0 for cat in KERNEL_CATEGORIES}
    cnt_map = {cat: 0 for cat in KERNEL_CATEGORIES}
    total_dur = 0.0

    for k in kernels:
        cat = classify_kernel_name(k.name)
        dur = max(0.0, float(k.duration_us))
        dur_map[cat] += dur
        cnt_map[cat] += 1
        total_dur += dur

    share_map = {
        cat: (dur_map[cat] / total_dur if total_dur > 0 else 0.0)
        for cat in KERNEL_CATEGORIES
    }
    return KernelClassBreakdown(
        total_duration_us=total_dur,
        total_count=len(kernels),
        duration_us_by_class=dur_map,
        count_by_class=cnt_map,
        share_by_class=share_map,
    )


def summarize_kernels_by_stage(
    kernels: Sequence[KernelRecord],
) -> dict[str, KernelClassBreakdown]:
    """Group `KernelRecord` rows by stage name and compute per-stage breakdowns."""
    grouped: dict[str, list[KernelRecord]] = {}
    for k in kernels:
        grouped.setdefault(k.stage, []).append(k)
    return {stage: summarize_kernels(ks) for stage, ks in grouped.items()}
