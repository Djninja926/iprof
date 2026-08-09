"""
Environment capability probing.

Run once at the start of every session. Records what the environment supports and
why anything unsupported is unsupported. The result is a `ProbeResult` with a set
of Capabilities and a dict of reasons for absent ones; both go into the manifest.

Design rule: probes never raise. If a check fails for any reason at all, that
capability is marked absent with the exception message as its reason. The point
of the probe is to keep the harness running on whatever hardware it happens to
find, not to fail startup because RAPL isn't exposed inside a VM.
"""

from __future__ import annotations

import importlib.util
import os
import shutil
from dataclasses import dataclass, field

from .types import Capability


@dataclass
class ProbeResult:
    available: set[Capability] = field(default_factory=set)
    reasons: dict[Capability, str] = field(default_factory=dict)  # only for absent

    def has(self, cap: Capability) -> bool:
        return cap in self.available

    def to_manifest_dict(self) -> dict:
        return {
            "available": sorted(c.value for c in self.available),
            "unavailable": {c.value: r for c, r in self.reasons.items()},
        }


# Each probe returns (True, "") if the capability is present, or (False, reason) if not.
# Grouped into one dict below so adding a capability is one entry, not surgery in a chain.

def _probe_psutil() -> tuple[bool, str]:
    if importlib.util.find_spec("psutil") is None:
        return False, "psutil not installed (required core dependency, unexpected)"
    return True, ""


def _probe_proc_io() -> tuple[bool, str]:
    path = f"/proc/{os.getpid()}/io"
    if not os.path.exists(path):
        return False, "/proc/<pid>/io not present (non-Linux?)"
    try:
        with open(path) as f:
            f.read()
    except PermissionError as e:
        return False, f"/proc/<pid>/io unreadable: {e}"
    except OSError as e:
        return False, f"/proc/<pid>/io read failed: {e}"
    return True, ""


def _probe_nvml() -> tuple[bool, str]:
    if importlib.util.find_spec("pynvml") is None:
        return False, "pynvml not installed (install iprof[nvidia])"
    try:
        import pynvml  # noqa: PLC0415
        pynvml.nvmlInit()
        try:
            n = pynvml.nvmlDeviceGetCount()
            if n == 0:
                return False, "NVML init succeeded but no devices found"
        finally:
            pynvml.nvmlShutdown()
    except Exception as e:  # NVMLError, RuntimeError, etc.  # noqa: BLE001
        return False, f"NVML init failed: {e}"
    return True, ""


def _probe_nvml_energy() -> tuple[bool, str]:
    """Total energy counter needs Volta or newer. Check by calling it once."""
    if importlib.util.find_spec("pynvml") is None:
        return False, "pynvml not installed"
    try:
        import pynvml  # noqa: PLC0415
        pynvml.nvmlInit()
        try:
            h = pynvml.nvmlDeviceGetHandleByIndex(0)
            # Newer NVML API name; older bindings use nvmlDeviceGetTotalEnergyConsumption
            fn = getattr(pynvml, "nvmlDeviceGetTotalEnergyConsumption", None)
            if fn is None:
                return False, "pynvml binding lacks nvmlDeviceGetTotalEnergyConsumption"
            _ = fn(h)  # returns millijoules
        finally:
            pynvml.nvmlShutdown()
    except Exception as e:  # noqa: BLE001
        return False, f"NVML energy counter unavailable: {e}"
    return True, ""


def _probe_cupti() -> tuple[bool, str]:
    if importlib.util.find_spec("torch") is None:
        return False, "torch not installed (install iprof[torch])"
    try:
        import torch  # noqa: PLC0415
        if not torch.cuda.is_available():
            return False, "torch built without CUDA or no CUDA devices"
        # torch.profiler ships with torch; presence is sufficient at this stage.
    except Exception as e:  # noqa: BLE001
        return False, f"torch import failed: {e}"
    return True, ""


def _probe_gpu_nvidia() -> tuple[bool, str]:
    """NVIDIA GPU presence. Distinct from NVML the capability: this is the vendor
    flag the runner uses to decide which vendor's collectors to even consider.
    Implemented via the same NVML init path since that's the authoritative check."""
    ok, reason = _probe_nvml()
    if not ok:
        return False, f"no NVIDIA GPU: {reason}"
    return True, ""


def _probe_gpu_amd() -> tuple[bool, str]:
    """AMD GPU presence. Prefer the pyrsmi/rocm bindings; fall back to the
    rocm-smi binary; fall back to the sysfs vendor id. Any one succeeding is
    enough to say 'an AMD GPU is here and the driver is talking to us'.
    """
    # 1) Python bindings (amdsmi is the current one; pyrsmi is the older name).
    for mod in ("amdsmi", "pyrsmi"):
        if importlib.util.find_spec(mod) is not None:
            return True, ""
    # 2) rocm-smi binary on PATH.
    if shutil.which("rocm-smi") is not None:
        return True, ""
    # 3) sysfs: look for an amdgpu DRM device. Works even without ROCm installed,
    #    which is exactly the "Adrenalin shows watts but ROCm isn't set up" case.
    drm = "/sys/class/drm"
    if os.path.isdir(drm):
        try:
            for entry in os.listdir(drm):
                vendor_file = os.path.join(drm, entry, "device", "vendor")
                if os.path.exists(vendor_file):
                    with open(vendor_file) as f:
                        # 0x1002 is AMD's PCI vendor id.
                        if f.read().strip().lower() == "0x1002":
                            return True, ""
        except OSError:
            pass
    return False, "no AMD GPU found (no amdsmi/pyrsmi, no rocm-smi, no amdgpu DRM device)"


def _probe_rocm_smi() -> tuple[bool, str]:
    """ROCm SMI usable for telemetry (power, clocks, temp, VRAM). This is the AMD
    analog of NVML. Needs either the Python binding or the rocm-smi binary AND an
    AMD device present."""
    has_amd, amd_reason = _probe_gpu_amd()
    if not has_amd:
        return False, amd_reason
    if importlib.util.find_spec("amdsmi") is not None:
        return True, ""
    if importlib.util.find_spec("pyrsmi") is not None:
        return True, ""
    if shutil.which("rocm-smi") is not None:
        return True, ""
    return False, "AMD GPU present but neither amdsmi/pyrsmi nor rocm-smi available"


def _probe_rocm_smi_energy() -> tuple[bool, str]:
    """Energy counter via ROCm SMI. Not all GPUs/ROCm versions expose a running
    energy counter; where absent, the collector integrates power instead. We report
    availability conservatively: require the amdsmi binding, which is the one that
    exposes the energy accumulator API. Consumer RDNA2 often lacks it, mirroring
    the NVML-energy-on-GeForce situation."""
    ok, reason = _probe_rocm_smi()
    if not ok:
        return False, reason
    if importlib.util.find_spec("amdsmi") is None:
        return False, "amdsmi binding not installed (energy accumulator API needs it)"
    # We do not call the API here; presence of the binding plus an AMD device is
    # the probe. The collector discovers per-device support at run_start and falls
    # back to power integration if the accumulator is absent.
    return True, ""


def _probe_rocprofiler() -> tuple[bool, str]:
    if shutil.which("rocprof") is None and shutil.which("rocprofv2") is None:
        return False, "neither rocprof nor rocprofv2 on PATH"
    return True, ""


def _probe_omniperf() -> tuple[bool, str]:
    if shutil.which("omniperf") is None:
        return False, "omniperf not on PATH (hardware counters, MI-series)"
    return True, ""


def _probe_ncu() -> tuple[bool, str]:
    if shutil.which("ncu") is None:
        return False, "ncu (Nsight Compute) not on PATH"
    return True, ""


def _probe_dcgm() -> tuple[bool, str]:
    if importlib.util.find_spec("pydcgm") is None and shutil.which("dcgmi") is None:
        return False, "neither pydcgm nor dcgmi present"
    # NOTE: even when present, DCGM profiling fields are restricted on GeForce parts.
    # We only mark it available; the collector will discover per-field access errors.
    return True, ""


def _probe_rapl() -> tuple[bool, str]:
    base = "/sys/class/powercap/intel-rapl"
    if not os.path.isdir(base):
        return False, f"{base} absent (not exposed in this environment, typical inside VMs)"
    # Try to read at least one energy_uj file; presence of the dir isn't enough
    # since permissions may forbid reads.
    for entry in os.listdir(base):
        candidate = os.path.join(base, entry, "energy_uj")
        if os.path.exists(candidate):
            try:
                with open(candidate) as f:
                    f.read()
                return True, ""
            except PermissionError as e:
                return False, f"RAPL energy_uj unreadable: {e}"
            except OSError as e:
                return False, f"RAPL energy_uj read failed: {e}"
    return False, "RAPL dir present but no energy_uj file found"


def _probe_pmu() -> tuple[bool, str]:
    """perf_event_paranoid <= 2 permits per-process PMU; <= 0 permits kernel too.
    Also verifies `perf_event_open` is not blocked by container seccomp (as in Colab)."""
    path = "/proc/sys/kernel/perf_event_paranoid"
    if not os.path.exists(path):
        return False, "perf_event_paranoid absent"
    try:
        with open(path) as f:
            val = int(f.read().strip())
    except OSError as e:
        return False, f"perf_event_paranoid unreadable: {e}"
    if val > 2:
        return False, f"perf_event_paranoid={val}, need <=2 for per-process counters"
    # Verify syscall is actually permitted inside containers (seccomp often returns EPERM).
    try:
        from ..collectors.cpu_sampling import PerfPmuCollector  # noqa: PLC0415
        from .types import RunContext, Tier  # noqa: PLC0415
        tmp_ctx = RunContext.new("probe", Tier.TIER_0, "", set())
        col = PerfPmuCollector(tmp_ctx)
        col.run_start()
        col.run_end()
    except Exception as e:  # noqa: BLE001
        return False, f"perf_event_open unavailable: {e}"
    return True, ""


def _probe_ebpf() -> tuple[bool, str]:
    """Trivial check: we can't actually load a BPF program at probe time without side
    effects. Approximate by checking capabilities/root; a real load happens later."""
    if not hasattr(os, "geteuid"):
        return False, "eBPF is Linux-only (os.geteuid unavailable on this platform)"
    if os.geteuid() != 0:
        return False, "eBPF program loading typically requires root or CAP_BPF"
    return True, ""


def _probe_mig() -> tuple[bool, str]:
    if importlib.util.find_spec("pynvml") is None:
        return False, "pynvml not installed"
    try:
        import pynvml  # noqa: PLC0415
        pynvml.nvmlInit()
        try:
            h = pynvml.nvmlDeviceGetHandleByIndex(0)
            mode, _pending = pynvml.nvmlDeviceGetMigMode(h)
            if mode != pynvml.NVML_DEVICE_MIG_ENABLE:
                return False, "MIG supported by driver but not enabled on device 0"
        finally:
            pynvml.nvmlShutdown()
    except Exception as e:  # noqa: BLE001
        return False, f"MIG probe failed (likely unsupported GPU): {e}"
    return True, ""


def _probe_mps() -> tuple[bool, str]:
    """MPS control socket presence. Cheap and doesn't require starting anything."""
    pipe_dir = os.environ.get("CUDA_MPS_PIPE_DIRECTORY", "/tmp/nvidia-mps")
    if not os.path.exists(pipe_dir):
        return False, f"MPS pipe dir {pipe_dir} absent (MPS control daemon not running)"
    return True, ""


_PROBES = {
    # host-side
    Capability.PSUTIL: _probe_psutil,
    Capability.PROC_IO: _probe_proc_io,
    Capability.RAPL: _probe_rapl,
    Capability.PMU: _probe_pmu,
    Capability.EBPF: _probe_ebpf,
    # vendor presence
    Capability.GPU_NVIDIA: _probe_gpu_nvidia,
    Capability.GPU_AMD: _probe_gpu_amd,
    # NVIDIA mechanisms
    Capability.NVML: _probe_nvml,
    Capability.NVML_ENERGY: _probe_nvml_energy,
    Capability.CUPTI: _probe_cupti,
    Capability.NSIGHT_COMPUTE: _probe_ncu,
    Capability.DCGM: _probe_dcgm,
    Capability.MIG: _probe_mig,
    Capability.MPS: _probe_mps,
    # AMD mechanisms
    Capability.ROCM_SMI: _probe_rocm_smi,
    Capability.ROCM_SMI_ENERGY: _probe_rocm_smi_energy,
    Capability.ROCPROFILER: _probe_rocprofiler,
    Capability.OMNIPERF: _probe_omniperf,
}


def probe_environment() -> ProbeResult:
    """Run every registered probe and return the aggregated result.

    Never raises. Any exception inside a probe is caught and translated into an
    absence-with-reason so startup always completes.
    """
    result = ProbeResult()
    for cap, fn in _PROBES.items():
        try:
            ok, reason = fn()
        except Exception as e:  # noqa: BLE001
            ok, reason = False, f"probe raised: {e}"
        if ok:
            result.available.add(cap)
        else:
            result.reasons[cap] = reason
    return result
