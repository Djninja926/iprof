"""
Background GPU telemetry sampling collectors (NVML and AMD ROCm SMI).

Polls instantaneous power, SM/memory clocks, temperature, throttle reason flags,
fixed-function NVDEC/NVENC active fractions, and PCIe throughput at a fixed
interval (default 20 ms), writing all readings to `timeseries.parquet` and
aggregating in-window samples into `StageRecord`.

Important NVML quirks handled here:
  1. Throttle bitmask: bit 0x1 (`gpu_idle`) is set whenever the GPU is idle and
     is NOT throttling. Only real clock-reduction bits (power cap, thermal,
     hardware slowdown, power brake, sync boost) count toward `gpu_throttled_frac`.
  2. PCIe TX vs RX direction: NVML reports TX and RX from the GPU's perspective.
     `NVML_PCIE_UTIL_RX_BYTES` is bytes received BY the GPU (Host-to-Device, H2D).
     `NVML_PCIE_UTIL_TX_BYTES` is bytes transmitted BY the GPU (Device-to-Host, D2H).
  3. Exact energy takes precedence: if `NvidiaEnergyCollector` already filled
     `gpu_avg_power_w` from the exact millijoule accumulator, sampled power does
     not overwrite it.
"""

from __future__ import annotations

from typing import Any, ClassVar

from ..core.types import Capability, RunContext, StageRecord, Tier, Vendor
from .base import SamplePoint, SamplingCollector

# Standard NVML clock throttle / event reason bitmasks (excluding benign idle/app-clock bits).
NVML_ACTIVE_THROTTLE_BITS: dict[int, str] = {
    0x0000000000000004: "sw_power_cap",
    0x0000000000000008: "hw_slowdown",
    0x0000000000000010: "sync_boost",
    0x0000000000000020: "sw_thermal_slowdown",
    0x0000000000000040: "hw_thermal_slowdown",
    0x0000000000000080: "hw_power_brake_slowdown",
}


def decode_nvml_throttle_reasons(mask: int) -> list[str]:
    """Decode an NVML throttle bitmask into sorted active throttle reason names.

    Benign bits such as `0x1` (gpu_idle) and `0x2` (applications_clocks_setting)
    are intentionally ignored so idle periods are never misreported as throttling.
    """
    reasons = [
        name
        for bit, name in NVML_ACTIVE_THROTTLE_BITS.items()
        if (mask & bit) != 0
    ]
    reasons.sort()
    return reasons


def _mean_metric(window: list[SamplePoint], key: str) -> float | None:
    vals = [pt.metrics[key] for pt in window if key in pt.metrics]
    return (sum(vals) / len(vals)) if vals else None


def _max_metric(window: list[SamplePoint], key: str) -> float | None:
    vals = [pt.metrics[key] for pt in window if key in pt.metrics]
    return max(vals) if vals else None


class NvmlSamplingCollector(SamplingCollector):
    """NVIDIA NVML background telemetry sampler."""

    required: ClassVar[frozenset[Capability]] = frozenset({Capability.NVML})
    min_tier: ClassVar[Tier] = Tier.TIER_0
    name: ClassVar[str] = "nvml_sampling"
    default_interval_s: ClassVar[float] = 0.02

    def __init__(
        self,
        ctx: RunContext,
        device_index: int = 0,
        interval_s: float | None = None,
        *,
        pynvml_mod: Any = None,
        start_thread: bool = True,
    ) -> None:
        super().__init__(ctx, interval_s=interval_s)
        self._device_index = device_index
        self._injected_pynvml = pynvml_mod
        self._auto_start_thread = start_thread
        self._pynvml: Any = None
        self._handle: Any = None

    def run_start(self) -> None:
        if self._injected_pynvml is not None:
            pynvml = self._injected_pynvml
        else:
            import pynvml  # noqa: PLC0415
        pynvml.nvmlInit()
        self._pynvml = pynvml
        self._handle = pynvml.nvmlDeviceGetHandleByIndex(self._device_index)
        if self._auto_start_thread:
            self._start_thread()

    def run_end(self) -> None:
        self._stop_thread()
        if self._pynvml is not None:
            try:
                self._pynvml.nvmlShutdown()
            except Exception:  # noqa: BLE001
                pass
            self._pynvml = None
            self._handle = None

    def _sample(self) -> dict[str, float]:
        pynvml = self._pynvml
        h = self._handle
        if pynvml is None or h is None:
            return {}

        out: dict[str, float] = {}

        # Power (mW -> W)
        try:
            out["gpu_power_w"] = float(pynvml.nvmlDeviceGetPowerUsage(h)) / 1000.0
        except Exception:  # noqa: BLE001
            pass

        # SM & memory clocks (MHz)
        try:
            out["gpu_sm_clock_mhz"] = float(
                pynvml.nvmlDeviceGetClockInfo(h, pynvml.NVML_CLOCK_SM)
            )
        except Exception:  # noqa: BLE001
            pass
        try:
            out["gpu_mem_clock_mhz"] = float(
                pynvml.nvmlDeviceGetClockInfo(h, pynvml.NVML_CLOCK_MEM)
            )
        except Exception:  # noqa: BLE001
            pass

        # Die temperature (C)
        try:
            out["gpu_temp_c"] = float(
                pynvml.nvmlDeviceGetTemperature(h, pynvml.NVML_TEMPERATURE_GPU)
            )
        except Exception:  # noqa: BLE001
            pass

        # Throttle reason bitmask
        throttle_fn = getattr(
            pynvml, "nvmlDeviceGetCurrentClocksEventReasons", None
        ) or getattr(pynvml, "nvmlDeviceGetCurrentClocksThrottleReasons", None)
        if throttle_fn is not None:
            try:
                out["gpu_throttle_mask"] = float(int(throttle_fn(h)))
            except Exception:  # noqa: BLE001
                pass

        # Fixed-function video engines (returns (util_pct, sampling_period_us))
        try:
            dec_pct, _ = pynvml.nvmlDeviceGetDecoderUtilization(h)
            out["nvdec_util_frac"] = float(dec_pct) / 100.0
        except Exception:  # noqa: BLE001
            pass
        try:
            enc_pct, _ = pynvml.nvmlDeviceGetEncoderUtilization(h)
            out["nvenc_util_frac"] = float(enc_pct) / 100.0
        except Exception:  # noqa: BLE001
            pass

        # PCIe throughput in KB/s (GPU perspective: RX = H2D, TX = D2H).
        try:
            rx_kb_s = pynvml.nvmlDeviceGetPcieThroughput(
                h, pynvml.NVML_PCIE_UTIL_RX_BYTES
            )
            out["pcie_rx_kb_s"] = float(rx_kb_s)
        except Exception:  # noqa: BLE001
            pass
        try:
            tx_kb_s = pynvml.nvmlDeviceGetPcieThroughput(
                h, pynvml.NVML_PCIE_UTIL_TX_BYTES
            )
            out["pcie_tx_kb_s"] = float(tx_kb_s)
        except Exception:  # noqa: BLE001
            pass

        return out

    def _aggregate_samples(
        self,
        record: StageRecord,
        window: list[SamplePoint],
    ) -> None:
        record.gpu_vendor = Vendor.NVIDIA

        sm_avg = _mean_metric(window, "gpu_sm_clock_mhz")
        if sm_avg is not None:
            record.gpu_sm_clock_avg_mhz = sm_avg

        mem_avg = _mean_metric(window, "gpu_mem_clock_mhz")
        if mem_avg is not None:
            record.gpu_mem_clock_avg_mhz = mem_avg

        temp_max = _max_metric(window, "gpu_temp_c")
        if temp_max is not None:
            record.gpu_temp_max_c = temp_max

        # Only fill avg power from samples if exact energy collector did not set it.
        if record.gpu_avg_power_w is None:
            pwr_avg = _mean_metric(window, "gpu_power_w")
            if pwr_avg is not None:
                record.gpu_avg_power_w = pwr_avg

        nvdec_avg = _mean_metric(window, "nvdec_util_frac")
        if nvdec_avg is not None:
            record.nvdec_active_frac = nvdec_avg

        nvenc_avg = _mean_metric(window, "nvenc_util_frac")
        if nvenc_avg is not None:
            record.nvenc_active_frac = nvenc_avg

        # Throttle fraction and union of active reason names.
        masks = [
            int(pt.metrics["gpu_throttle_mask"])
            for pt in window
            if "gpu_throttle_mask" in pt.metrics
        ]
        if masks:
            active_reasons: set[str] = set()
            throttled_count = 0
            for m in masks:
                reasons = decode_nvml_throttle_reasons(m)
                if reasons:
                    throttled_count += 1
                    active_reasons.update(reasons)
            record.gpu_throttled_frac = throttled_count / len(masks)
            record.gpu_throttle_reasons = ",".join(sorted(active_reasons))

        # Estimate PCIe H2D / D2H bytes from sampled KB/s only when exact CUPTI bytes absent.
        if record.pcie_h2d_bytes is None and record.wall_time_s > 0:
            rx_avg = _mean_metric(window, "pcie_rx_kb_s")
            if rx_avg is not None:
                record.pcie_h2d_bytes = int(round(rx_avg * 1024.0 * record.wall_time_s))
        if record.pcie_d2h_bytes is None and record.wall_time_s > 0:
            tx_avg = _mean_metric(window, "pcie_tx_kb_s")
            if tx_avg is not None:
                record.pcie_d2h_bytes = int(round(tx_avg * 1024.0 * record.wall_time_s))


class AmdSamplingCollector(SamplingCollector):
    """AMD ROCm SMI background telemetry sampler (power, clocks, temperature)."""

    required: ClassVar[frozenset[Capability]] = frozenset({Capability.ROCM_SMI})
    min_tier: ClassVar[Tier] = Tier.TIER_0
    name: ClassVar[str] = "amd_sampling"
    default_interval_s: ClassVar[float] = 0.02

    def __init__(
        self,
        ctx: RunContext,
        device_index: int = 0,
        interval_s: float | None = None,
        *,
        amdsmi_mod: Any = None,
        start_thread: bool = True,
    ) -> None:
        super().__init__(ctx, interval_s=interval_s)
        self._device_index = device_index
        self._injected_amdsmi = amdsmi_mod
        self._auto_start_thread = start_thread
        self._amdsmi: Any = None
        self._dev: Any = None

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
        if self._auto_start_thread:
            self._start_thread()

    def run_end(self) -> None:
        self._stop_thread()
        if self._amdsmi is not None:
            try:
                self._amdsmi.amdsmi_shut_down()
            except Exception:  # noqa: BLE001
                pass
            self._amdsmi = None
            self._dev = None

    def _sample(self) -> dict[str, float]:
        amdsmi = self._amdsmi
        dev = self._dev
        if amdsmi is None or dev is None:
            return {}
        out: dict[str, float] = {}
        try:
            pwr = amdsmi.amdsmi_get_power_info(dev)
            if isinstance(pwr, dict):
                w = pwr.get("average_socket_power")
                if w in (None, "N/A"):
                    w = pwr.get("current_socket_power")
                if w in (None, "N/A"):
                    w = pwr.get("socket_power")
                if w not in (None, "N/A"):
                    out["gpu_power_w"] = float(w)
        except Exception:  # noqa: BLE001
            pass
        try:
            clk = amdsmi.amdsmi_get_clock_info(dev, amdsmi.AmdSmiClkType.SYS)
            if isinstance(clk, dict) and clk.get("clk") not in (None, "N/A"):
                out["gpu_sm_clock_mhz"] = float(clk["clk"])
        except Exception:  # noqa: BLE001
            pass
        try:
            mclk = amdsmi.amdsmi_get_clock_info(dev, amdsmi.AmdSmiClkType.MEM)
            if isinstance(mclk, dict) and mclk.get("clk") not in (None, "N/A"):
                out["gpu_mem_clock_mhz"] = float(mclk["clk"])
        except Exception:  # noqa: BLE001
            pass
        try:
            temp = amdsmi.amdsmi_get_temp_metric(
                dev, amdsmi.AmdSmiTemperatureType.EDGE, amdsmi.AmdSmiTemperatureMetric.CURRENT
            )
            if temp not in (None, "N/A"):
                out["gpu_temp_c"] = float(temp)
        except Exception:  # noqa: BLE001
            pass
        return out

    def _aggregate_samples(
        self,
        record: StageRecord,
        window: list[SamplePoint],
    ) -> None:
        record.gpu_vendor = Vendor.AMD

        sm_avg = _mean_metric(window, "gpu_sm_clock_mhz")
        if sm_avg is not None:
            record.gpu_sm_clock_avg_mhz = sm_avg

        mem_avg = _mean_metric(window, "gpu_mem_clock_mhz")
        if mem_avg is not None:
            record.gpu_mem_clock_avg_mhz = mem_avg

        temp_max = _max_metric(window, "gpu_temp_c")
        if temp_max is not None:
            record.gpu_temp_max_c = temp_max

        if record.gpu_avg_power_w is None:
            pwr_avg = _mean_metric(window, "gpu_power_w")
            if pwr_avg is not None:
                record.gpu_avg_power_w = pwr_avg
