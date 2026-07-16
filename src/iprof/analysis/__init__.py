"""Offline analysis engine for iprof run artifacts."""

from .bottleneck import (
    BottleneckAttribution,
    ResourceHeadroom,
    attribute_bottleneck,
    compute_headroom,
)
from .complementarity import (
    CONTENTION_WEIGHTS,
    RESOURCE_AXES,
    PairScore,
    ResourceVector,
    build_resource_vector,
    rank_co_location_pairs,
    score_pair,
)
from .hardware import (
    GPU_SPECS,
    GpuSpec,
    lookup_gpu_spec,
    pcie_peak_bw_gb_s,
    spec_from_manifest,
)
from .kernels import (
    KERNEL_CATEGORIES,
    KernelClassBreakdown,
    classify_kernel_name,
    summarize_kernels,
    summarize_kernels_by_stage,
)
from .roofline import (
    LLAMA3_8B_DIMS,
    PHI2_DIMS,
    AnalyticalEstimate,
    RooflineResult,
    TransformerDims,
    estimate_transformer_decode,
    estimate_transformer_prefill,
    place_on_roofline,
)

__all__ = [
    "AnalyticalEstimate",
    "BottleneckAttribution",
    "CONTENTION_WEIGHTS",
    "GPU_SPECS",
    "GpuSpec",
    "KERNEL_CATEGORIES",
    "KernelClassBreakdown",
    "LLAMA3_8B_DIMS",
    "PHI2_DIMS",
    "PairScore",
    "RESOURCE_AXES",
    "ResourceHeadroom",
    "ResourceVector",
    "RooflineResult",
    "TransformerDims",
    "attribute_bottleneck",
    "build_resource_vector",
    "classify_kernel_name",
    "compute_headroom",
    "estimate_transformer_decode",
    "estimate_transformer_prefill",
    "lookup_gpu_spec",
    "pcie_peak_bw_gb_s",
    "place_on_roofline",
    "rank_co_location_pairs",
    "score_pair",
    "spec_from_manifest",
    "summarize_kernels",
    "summarize_kernels_by_stage",
]
