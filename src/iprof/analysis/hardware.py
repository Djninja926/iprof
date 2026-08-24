"""
Hardware peak specification registry (GPUs and PCIe links).

Provides documented peak compute (FP16/BF16 Tensor Core and FP32 TFLOP/s),
HBM/GDDR memory bandwidth (GB/s), VRAM capacity, TDP, and PCIe link bandwidth
denominators so offline roofline placement and resource normalization are
always grounded in explicit, auditable hardware specs (Design Doc Sections 6.2
and 6.11).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Optional

from ..core.types import Vendor


@dataclass(frozen=True)
class GpuSpec:
    """Published hardware peak specifications for one GPU model."""
    key: str
    display_name: str
    vendor: Vendor
    peak_fp16_tflops: float      # dense FP16/BF16 Tensor/Matrix Core peak (no 2:4 sparsity)
    peak_fp32_tflops: float      # standard FP32 vector peak
    peak_mem_bw_gb_s: float      # theoretical DRAM / HBM bandwidth (GB/s)
    vram_bytes: int              # device memory capacity in bytes
    tdp_w: float                 # rated board power limit in watts
    aliases: tuple[str, ...] = ()

    @property
    def peak_fp16_flops(self) -> float:
        return self.peak_fp16_tflops * 1e12

    @property
    def peak_fp32_flops(self) -> float:
        return self.peak_fp32_tflops * 1e12

    @property
    def peak_mem_bw_bytes_per_s(self) -> float:
        return self.peak_mem_bw_gb_s * 1e9

    @property
    def ridge_point_fp16(self) -> float:
        """Roofline ridge point in FLOPs/byte for dense FP16/BF16."""
        return self.peak_fp16_flops / self.peak_mem_bw_bytes_per_s

    @property
    def ridge_point_fp32(self) -> float:
        """Roofline ridge point in FLOPs/byte for FP32."""
        return self.peak_fp32_flops / self.peak_mem_bw_bytes_per_s


_GIB = 1024 ** 3

GPU_SPECS: dict[str, GpuSpec] = {
    "t4": GpuSpec(
        key="t4",
        display_name="NVIDIA Tesla T4",
        vendor=Vendor.NVIDIA,
        peak_fp16_tflops=65.0,
        peak_fp32_tflops=8.1,
        peak_mem_bw_gb_s=320.0,
        vram_bytes=16 * _GIB,
        tdp_w=70.0,
        aliases=("tesla t4", "nvidia t4"),
    ),
    "l4": GpuSpec(
        key="l4",
        display_name="NVIDIA L4",
        vendor=Vendor.NVIDIA,
        peak_fp16_tflops=121.0,
        peak_fp32_tflops=30.3,
        peak_mem_bw_gb_s=300.0,
        vram_bytes=24 * _GIB,
        tdp_w=72.0,
        aliases=("nvidia l4", "tesla l4", "l4"),
    ),
    "rtx_4090": GpuSpec(
        key="rtx_4090",
        display_name="NVIDIA GeForce RTX 4090",
        vendor=Vendor.NVIDIA,
        peak_fp16_tflops=165.2,
        peak_fp32_tflops=82.6,
        peak_mem_bw_gb_s=1008.0,
        vram_bytes=24 * _GIB,
        tdp_w=450.0,
        aliases=("geforce rtx 4090", "rtx 4090", "4090"),
    ),
    "a100_40gb": GpuSpec(
        key="a100_40gb",
        display_name="NVIDIA A100 40GB",
        vendor=Vendor.NVIDIA,
        peak_fp16_tflops=312.0,
        peak_fp32_tflops=19.5,
        peak_mem_bw_gb_s=1555.0,
        vram_bytes=40 * _GIB,
        tdp_w=400.0,
        aliases=("a100-pcie-40gb", "a100-sxm4-40gb", "a100 40gb"),
    ),
    "a100_80gb": GpuSpec(
        key="a100_80gb",
        display_name="NVIDIA A100 80GB SXM",
        vendor=Vendor.NVIDIA,
        peak_fp16_tflops=312.0,
        peak_fp32_tflops=19.5,
        peak_mem_bw_gb_s=2039.0,
        vram_bytes=80 * _GIB,
        tdp_w=400.0,
        aliases=("a100-sxm4-80gb", "a100-pcie-80gb", "a100 80gb", "a100"),
    ),
    "h100_pcie": GpuSpec(
        key="h100_pcie",
        display_name="NVIDIA H100 PCIe 80GB",
        vendor=Vendor.NVIDIA,
        peak_fp16_tflops=756.0,
        peak_fp32_tflops=51.0,
        peak_mem_bw_gb_s=2000.0,
        vram_bytes=80 * _GIB,
        tdp_w=350.0,
        aliases=("h100 pcie", "h100-pcie"),
    ),
    "h100_sxm": GpuSpec(
        key="h100_sxm",
        display_name="NVIDIA H100 SXM 80GB",
        vendor=Vendor.NVIDIA,
        peak_fp16_tflops=989.0,
        peak_fp32_tflops=67.0,
        peak_mem_bw_gb_s=3350.0,
        vram_bytes=80 * _GIB,
        tdp_w=700.0,
        aliases=("h100 80gb hbm3", "h100 sxm", "h100-sxm", "h100"),
    ),
    "mi250x": GpuSpec(
        key="mi250x",
        display_name="AMD Instinct MI250X (per GCD)",
        vendor=Vendor.AMD,
        peak_fp16_tflops=191.5,
        peak_fp32_tflops=47.9,
        peak_mem_bw_gb_s=1638.4,
        vram_bytes=64 * _GIB,
        tdp_w=560.0,
        aliases=("instinct mi250x", "mi250x"),
    ),
    "mi300x": GpuSpec(
        key="mi300x",
        display_name="AMD Instinct MI300X",
        vendor=Vendor.AMD,
        peak_fp16_tflops=1307.0,
        peak_fp32_tflops=163.4,
        peak_mem_bw_gb_s=5300.0,
        vram_bytes=192 * _GIB,
        tdp_w=750.0,
        aliases=("instinct mi300x", "mi300x"),
    ),
}

# Unidirectional effective payload bandwidth per PCIe lane in GB/s
# (accounting for 128b/130b encoding on Gen3-5 and 242B/256B on Gen6).
_PCIE_GB_S_PER_LANE: dict[int, float] = {
    1: 0.250,
    2: 0.500,
    3: 0.9846,
    4: 1.9692,
    5: 3.9385,
    6: 7.5625,
}


def lookup_gpu_spec(name: str) -> Optional[GpuSpec]:
    """Match a canonical key or driver device string (e.g. 'Tesla T4') to a `GpuSpec`."""
    if not name:
        return None
    norm = name.strip().lower()
    if norm in GPU_SPECS:
        return GPU_SPECS[norm]

    # Prefer longer, more specific alias matches first (e.g. 'h100 pcie' before 'h100').
    candidates: list[tuple[int, GpuSpec]] = []
    for spec in GPU_SPECS.values():
        for alias in (spec.key, spec.display_name.lower(), *spec.aliases):
            if alias in norm or norm in alias:
                candidates.append((len(alias), spec))
    if not candidates:
        return None
    candidates.sort(key=lambda pair: pair[0], reverse=True)
    return candidates[0][1]


def pcie_peak_bw_gb_s(gen: Optional[int], width: Optional[int]) -> Optional[float]:
    """Theoretical unidirectional PCIe bandwidth in GB/s for `(gen, width)`."""
    if gen is None or width is None or width <= 0:
        return None
    per_lane = _PCIE_GB_S_PER_LANE.get(int(gen))
    if per_lane is None:
        return None
    return per_lane * int(width)


def spec_from_manifest(manifest: dict[str, Any]) -> tuple[Optional[GpuSpec], Optional[float]]:
    """Extract `(GpuSpec, pcie_peak_gb_s)` for device 0 from a `manifest.json` dict."""
    gpu_info = manifest.get("gpu") or {}
    devices = gpu_info.get("devices") or []
    if not devices:
        return None, None
    dev0 = devices[0]
    spec = lookup_gpu_spec(str(dev0.get("name") or ""))
    pcie_bw = pcie_peak_bw_gb_s(dev0.get("pcie_gen"), dev0.get("pcie_width"))
    return spec, pcie_bw
