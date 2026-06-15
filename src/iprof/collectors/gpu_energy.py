"""
GPU energy and power collectors, vendor-neutral.

The quantity is the same regardless of vendor: joules consumed by the GPU during
a stage, and the average power that implies. What differs is the mechanism, so
this module defines one interface, `GpuEnergyCollector`, and two implementations:

    NvidiaEnergyCollector   NVML total-energy counter (millijoules, Volta+)
    AmdEnergyCollector      ROCm SMI energy accumulator, or power integration

Both write the same StageRecord fields (`gpu_energy_j`, `gpu_avg_power_w`,
`gpu_vendor`). Downstream analysis never has to know which vendor produced a
number except through the `gpu_vendor` tag, which it needs anyway to pick the
right hardware peak for normalization.

Design note on why energy is preferred over integrating power: an exact running
energy counter has no integration error, whereas integrating sampled power
accumulates error proportional to how much power varies within the sampling
interval. NVIDIA exposes such a counter on Volta and newer. AMD exposes one on
newer ROCm and datacenter parts but frequently not on consumer RDNA2, so the AMD
implementation falls back to power integration and records which method it used.
"""

from __future__ import annotations

import abc
import time
from dataclasses import dataclass
from typing import ClassVar

from ..core.types import Capability, StageRecord, Vendor
from .base import IntervalCollector


@dataclass(frozen=True)
class _EnergySnap:
    """One energy reading plus the wall time it was taken.

    Keeping wall time with the reading lets us compute avg power without pulling
    stage duration from elsewhere, which keeps the collector self-contained and
    testable.

    energy_j is joules if a real accumulator was read; if the implementation is
    integrating power instead, energy_j is None and the delta computation uses the
    integrated running total stored on the collector.
    """
    energy_j: float | None
    wall_ns: int


class GpuEnergyCollector(IntervalCollector):
    """Abstract base for per-vendor GPU energy collectors.

    Subclasses set `vendor`, declare their `required` capabilities, and implement
    `_read_energy_j()` returning cumulative joules or None (if unsupported, meaning
    fall back to power). Subclasses that fall back implement `_read_power_w()`.

    The base handles: snapshotting, the joules-vs-integrated-power decision, and
    writing the shared record fields including the vendor tag.
    """

    vendor: ClassVar[Vendor] = Vendor.NONE

    def __init__(self, ctx, device_index: int = 0) -> None:
        super().__init__(ctx)
        self._device_index = device_index
        # For the power-integration fallback: accumulate energy across the stage
        # by trapezoidal integration of sampled power. Only used when the device
        # has no energy accumulator.
        self._use_accumulator: bool = True
        self._integrated_j: float = 0.0
        self._last_power_w: float | None = None
        self._last_power_ns: int | None = None

    # ---- per-vendor hooks ----

    @abc.abstractmethod
    def _read_energy_j(self) -> float | None:
        """Return cumulative GPU energy in joules, or None if no accumulator."""

    def _read_power_w(self) -> float | None:
        """Return instantaneous GPU power in watts. Only needed by implementations
        that may fall back to integration. Default returns None."""
        return None

    # ---- IntervalCollector plumbing ----

    def _snapshot(self) -> _EnergySnap:
        now = time.monotonic_ns()
        if self._use_accumulator:
            e = self._read_energy_j()
            if e is not None:
                return _EnergySnap(energy_j=e, wall_ns=now)
            # Accumulator vanished mid-run; switch to integration from here on.
            self._use_accumulator = False
        # Integration path: sample power, integrate against previous sample.
        p = self._read_power_w()
        if p is not None:
            if self._last_power_w is not None and self._last_power_ns is not None:
                dt_s = (now - self._last_power_ns) / 1e9
                # Trapezoidal step.
                self._integrated_j += 0.5 * (p + self._last_power_w) * dt_s
            self._last_power_w = p
            self._last_power_ns = now
        return _EnergySnap(energy_j=self._integrated_j, wall_ns=now)

    def _write_delta(self, record: StageRecord, start: object, end: object) -> None:
        assert isinstance(start, _EnergySnap) and isinstance(end, _EnergySnap)
        record.gpu_vendor = self.vendor
        if start.energy_j is None or end.energy_j is None:
            return
        delta_j = end.energy_j - start.energy_j
        if delta_j < 0:
            # Counter wrap or reset; treat as missing rather than reporting garbage.
            return
        record.gpu_energy_j = delta_j
        duration_s = (end.wall_ns - start.wall_ns) / 1e9
        if duration_s > 0:
            record.gpu_energy_window_s = duration_s
            record.gpu_avg_power_w = delta_j / duration_s


class NvidiaEnergyCollector(GpuEnergyCollector):
    """NVIDIA implementation via NVML total-energy counter."""

    vendor: ClassVar[Vendor] = Vendor.NVIDIA
    required: ClassVar[frozenset[Capability]] = frozenset({
        Capability.NVML, Capability.NVML_ENERGY,
    })
    name: ClassVar[str] = "nvidia_energy"

    def __init__(self, ctx, device_index: int = 0) -> None:
        super().__init__(ctx, device_index)
        self._pynvml = None
        self._handle = None

    def run_start(self) -> None:
        import pynvml  # noqa: PLC0415
        pynvml.nvmlInit()
        self._pynvml = pynvml
        self._handle = pynvml.nvmlDeviceGetHandleByIndex(self._device_index)

    def run_end(self) -> None:
        if self._pynvml is not None:
            try:
                self._pynvml.nvmlShutdown()
            except Exception:  # noqa: BLE001
                pass
            self._pynvml = None
            self._handle = None

    def _read_energy_j(self) -> float | None:
        # nvmlDeviceGetTotalEnergyConsumption returns cumulative millijoules.
        assert self._pynvml is not None and self._handle is not None
        mj = self._pynvml.nvmlDeviceGetTotalEnergyConsumption(self._handle)
        return mj / 1000.0

    def _read_power_w(self) -> float | None:
        # Fallback only; NVML power is milliwatts.
        if self._pynvml is None or self._handle is None:
            return None
        try:
            mw = self._pynvml.nvmlDeviceGetPowerUsage(self._handle)
            return mw / 1000.0
        except Exception:  # noqa: BLE001
            return None


class AmdEnergyCollector(GpuEnergyCollector):
    """AMD implementation via ROCm SMI.

    Prefers the amdsmi energy accumulator (exact joules) where the device exposes
    it; falls back to integrating amdsmi/pyrsmi power samples where it does not,
    which is the common case on consumer RDNA2 (for example the RX 6600). The
    collector records which method it used in the record metadata so a reader can
    tell an exact-counter number from an integrated one.
    """

    vendor: ClassVar[Vendor] = Vendor.AMD
    required: ClassVar[frozenset[Capability]] = frozenset({Capability.ROCM_SMI})
    name: ClassVar[str] = "amd_energy"

    def __init__(self, ctx, device_index: int = 0) -> None:
        super().__init__(ctx, device_index)
        self._backend = None    # "amdsmi" or "pyrsmi"
        self._amdsmi = None
        self._pyrsmi = None
        self._dev = None        # device handle/index for the chosen backend
        self._has_energy_counter = False

    def run_start(self) -> None:
        # Try amdsmi first (current, richer API including the energy accumulator).
        try:
            import amdsmi  # noqa: PLC0415
            amdsmi.amdsmi_init()
            handles = amdsmi.amdsmi_get_processor_handles()
            if not handles:
                raise RuntimeError("amdsmi found no processors")
            self._amdsmi = amdsmi
            self._dev = handles[self._device_index]
            self._backend = "amdsmi"
            # Probe the energy accumulator once; if it works, use it.
            try:
                _ = amdsmi.amdsmi_get_energy_count(self._dev)
                self._has_energy_counter = True
            except Exception:  # noqa: BLE001
                self._has_energy_counter = False
            self._use_accumulator = self._has_energy_counter
            return
        except Exception:  # noqa: BLE001
            self._amdsmi = None

        # Fall back to pyrsmi (older binding, power only).
        try:
            from pyrsmi import rocml  # noqa: PLC0415
            rocml.smi_initialize()
            self._pyrsmi = rocml
            self._dev = self._device_index
            self._backend = "pyrsmi"
            self._has_energy_counter = False
            self._use_accumulator = False
            return
        except Exception as e:  # noqa: BLE001
            raise RuntimeError(
                f"AMD energy collector could not initialize amdsmi or pyrsmi: {e}"
            ) from e

    def run_end(self) -> None:
        try:
            if self._backend == "amdsmi" and self._amdsmi is not None:
                self._amdsmi.amdsmi_shut_down()
            elif self._backend == "pyrsmi" and self._pyrsmi is not None:
                self._pyrsmi.smi_shutdown()
        except Exception:  # noqa: BLE001
            pass
        finally:
            self._amdsmi = None
            self._pyrsmi = None
            self._dev = None

    def _read_energy_j(self) -> float | None:
        if not self._has_energy_counter:
            return None
        # amdsmi energy count returns (energy, resolution, timestamp) where energy
        # is in units of `resolution` microjoules. Joules = energy * resolution / 1e6.
        try:
            result = self._amdsmi.amdsmi_get_energy_count(self._dev)
            # amdsmi versions differ: dict vs tuple. Handle both defensively.
            if isinstance(result, dict):
                energy = result.get("energy_accumulator", result.get("power", 0))
                resolution = result.get("counter_resolution", 1.0)
            else:
                energy, resolution = result[0], result[1]
            return (energy * resolution) / 1e6
        except Exception:  # noqa: BLE001
            # Accumulator became unavailable; signal fallback.
            self._has_energy_counter = False
            return None

    def _read_power_w(self) -> float | None:
        try:
            if self._backend == "amdsmi":
                info = self._amdsmi.amdsmi_get_power_info(self._dev)
                # Field name varies by version: current_socket_power / average_socket_power.
                if isinstance(info, dict):
                    w = info.get("average_socket_power")
                    if w is None or w == "N/A":
                        w = info.get("current_socket_power")
                    return float(w) if w not in (None, "N/A") else None
                return None
            if self._backend == "pyrsmi":
                # pyrsmi returns power in microwatts or watts depending on version;
                # rocml.smi_get_device_power_ave typically returns watts.
                w = self._pyrsmi.smi_get_device_power_ave(self._dev)
                return float(w) if w is not None else None
        except Exception:  # noqa: BLE001
            return None
        return None

    def _write_delta(self, record: StageRecord, start: object, end: object) -> None:
        super()._write_delta(record, start, end)
        # Record which method produced the number, so a reader can distinguish an
        # exact-counter joule from an integrated one.
        record.metadata["amd_energy_method"] = (
            "accumulator" if self._has_energy_counter else "power_integration"
        )
        record.metadata["amd_smi_backend"] = self._backend or "none"
