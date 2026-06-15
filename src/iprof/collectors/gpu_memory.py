"""
GPU memory capacity collectors (PyTorch allocator + device-level NVML/ROCm VRAM).

Why collect both framework-level and device-level VRAM:
  - PyTorch's caching allocator reserves large pools from the CUDA driver up
    front (`memory_reserved`), which is what `nvidia-smi` shows. The actual
    tensor working set is `memory_allocated` (and its per-stage high-water mark
    `max_memory_allocated`).
  - Conversely, allocations made outside PyTorch (such as a GPU-resident FAISS
    index, NVDEC decode surfaces, or a second co-located process) are invisible
    to `torch.cuda.memory_allocated` and show up only in NVML/ROCm device VRAM
    (`gpu_device_used_bytes`).
  - Recording all four fields solves the v1 bug where every stage appeared to
    consume 13.95 GB regardless of working set.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, ClassVar, Optional

from ..core.types import Capability, RunContext, StageRecord, Tier, Vendor
from .base import Collector


@dataclass(frozen=True)
class _MemStart:
    device_used_bytes: Optional[int]
    torch_alloc_bytes: Optional[int]


def _detect_torch_cuda(torch_mod: Any = None) -> Any:
    """Return torch module if CUDA/ROCm device API is available, else None."""
    if torch_mod is not None:
        try:
            return torch_mod if torch_mod.cuda.is_available() else None
        except Exception:  # noqa: BLE001
            return None
    try:
        import torch  # noqa: PLC0415
        return torch if torch.cuda.is_available() else None
    except Exception:  # noqa: BLE001
        return None


class NvidiaGpuMemoryCollector(Collector):
    """NVIDIA VRAM collector combining NVML device memory and PyTorch allocator."""

    required: ClassVar[frozenset[Capability]] = frozenset({Capability.NVML})
    min_tier: ClassVar[Tier] = Tier.TIER_0
    name: ClassVar[str] = "nvidia_gpu_memory"

    def __init__(
        self,
        ctx: RunContext,
        device_index: int = 0,
        *,
        pynvml_mod: Any = None,
        torch_mod: Any = None,
    ) -> None:
        super().__init__(ctx)
        self._device_index = device_index
        self._injected_pynvml = pynvml_mod
        self._injected_torch = torch_mod
        self._pynvml: Any = None
        self._handle: Any = None
        self._torch: Any = None
        self._start: Optional[_MemStart] = None

    def run_start(self) -> None:
        if self._injected_pynvml is not None:
            pynvml = self._injected_pynvml
        else:
            import pynvml  # noqa: PLC0415
        pynvml.nvmlInit()
        self._pynvml = pynvml
        self._handle = pynvml.nvmlDeviceGetHandleByIndex(self._device_index)
        self._torch = _detect_torch_cuda(self._injected_torch)

    def run_end(self) -> None:
        if self._pynvml is not None:
            try:
                self._pynvml.nvmlShutdown()
            except Exception:  # noqa: BLE001
                pass
            self._pynvml = None
            self._handle = None
        self._torch = None

    def _read_nvml_used(self) -> Optional[int]:
        if self._pynvml is None or self._handle is None:
            return None
        try:
            info = self._pynvml.nvmlDeviceGetMemoryInfo(self._handle)
            return int(info.used)
        except Exception:  # noqa: BLE001
            return None

    def stage_start(self, stage: str) -> None:
        dev_used = self._read_nvml_used()
        torch_alloc: Optional[int] = None
        if self._torch is not None:
            try:
                self._torch.cuda.reset_peak_memory_stats(self._device_index)
                torch_alloc = int(self._torch.cuda.memory_allocated(self._device_index))
            except Exception:  # noqa: BLE001
                torch_alloc = None
        self._start = _MemStart(device_used_bytes=dev_used, torch_alloc_bytes=torch_alloc)

    def stage_end(self, stage: str, record: StageRecord) -> None:
        record.gpu_vendor = Vendor.NVIDIA
        start = self._start
        self._start = None

        end_used = self._read_nvml_used()
        if start is not None and start.device_used_bytes is not None and end_used is not None:
            record.gpu_device_used_bytes = max(start.device_used_bytes, end_used)
        elif end_used is not None:
            record.gpu_device_used_bytes = end_used

        if self._torch is not None:
            try:
                alloc_end = int(self._torch.cuda.memory_allocated(self._device_index))
                hwm = int(self._torch.cuda.max_memory_allocated(self._device_index))
                reserved = int(self._torch.cuda.memory_reserved(self._device_index))
                record.gpu_alloc_high_water_bytes = hwm
                record.gpu_reserved_bytes = reserved
                if start is not None and start.torch_alloc_bytes is not None:
                    record.gpu_alloc_delta_bytes = alloc_end - start.torch_alloc_bytes
            except Exception:  # noqa: BLE001
                pass


class AmdGpuMemoryCollector(Collector):
    """AMD VRAM collector combining amdsmi device VRAM and optional PyTorch ROCm."""

    required: ClassVar[frozenset[Capability]] = frozenset({Capability.ROCM_SMI})
    min_tier: ClassVar[Tier] = Tier.TIER_0
    name: ClassVar[str] = "amd_gpu_memory"

    def __init__(
        self,
        ctx: RunContext,
        device_index: int = 0,
        *,
        amdsmi_mod: Any = None,
        torch_mod: Any = None,
    ) -> None:
        super().__init__(ctx)
        self._device_index = device_index
        self._injected_amdsmi = amdsmi_mod
        self._injected_torch = torch_mod
        self._amdsmi: Any = None
        self._dev: Any = None
        self._torch: Any = None
        self._start: Optional[_MemStart] = None

    def run_start(self) -> None:
        if self._injected_amdsmi is not None:
            amdsmi = self._injected_amdsmi
        else:
            import amdsmi  # noqa: PLC0415
        amdsmi.amdsmi_init()
        handles = amdsmi.amdsmi_get_processor_handles()
        if not handles:
            raise RuntimeError("amdsmi found no processors")
        self._amdsmi = amdsmi
        self._dev = handles[self._device_index]
        self._torch = _detect_torch_cuda(self._injected_torch)

    def run_end(self) -> None:
        if self._amdsmi is not None:
            try:
                self._amdsmi.amdsmi_shut_down()
            except Exception:  # noqa: BLE001
                pass
            self._amdsmi = None
            self._dev = None
        self._torch = None

    def _read_amdsmi_used(self) -> Optional[int]:
        if self._amdsmi is None or self._dev is None:
            return None
        try:
            info = self._amdsmi.amdsmi_get_gpu_vram_usage(self._dev)
            if isinstance(info, dict) and "vram_used" in info:
                # amdsmi reports vram_used in MiB.
                return int(info["vram_used"]) * 1024 * 1024
        except Exception:  # noqa: BLE001
            return None
        return None

    def stage_start(self, stage: str) -> None:
        dev_used = self._read_amdsmi_used()
        torch_alloc: Optional[int] = None
        if self._torch is not None:
            try:
                self._torch.cuda.reset_peak_memory_stats(self._device_index)
                torch_alloc = int(self._torch.cuda.memory_allocated(self._device_index))
            except Exception:  # noqa: BLE001
                torch_alloc = None
        self._start = _MemStart(device_used_bytes=dev_used, torch_alloc_bytes=torch_alloc)

    def stage_end(self, stage: str, record: StageRecord) -> None:
        record.gpu_vendor = Vendor.AMD
        start = self._start
        self._start = None

        end_used = self._read_amdsmi_used()
        if start is not None and start.device_used_bytes is not None and end_used is not None:
            record.gpu_device_used_bytes = max(start.device_used_bytes, end_used)
        elif end_used is not None:
            record.gpu_device_used_bytes = end_used

        if self._torch is not None:
            try:
                alloc_end = int(self._torch.cuda.memory_allocated(self._device_index))
                hwm = int(self._torch.cuda.max_memory_allocated(self._device_index))
                reserved = int(self._torch.cuda.memory_reserved(self._device_index))
                record.gpu_alloc_high_water_bytes = hwm
                record.gpu_reserved_bytes = reserved
                if start is not None and start.torch_alloc_bytes is not None:
                    record.gpu_alloc_delta_bytes = alloc_end - start.torch_alloc_bytes
            except Exception:  # noqa: BLE001
                pass


# Convenient alias matching the design plan naming.
GpuMemoryCollector = NvidiaGpuMemoryCollector
