"""
Run manifest capture and serialization (`manifest.json`).

Design Doc Section 9 specifies the reproducibility metadata that must sit beside
every run's Parquet tables: git commit, config hash, GPU model/driver/CUDA,
negotiated PCIe link generation and width, CPU model/core count/NUMA topology,
kernel version, library versions, starting clocks and power caps, page cache
state, sharing mode, capability probe results, and disabled collectors.

All hardware/OS queries here are strictly fail-soft: missing tools or restricted
VMs produce `None` or empty lists rather than failing run teardown.
"""

from __future__ import annotations

import importlib.metadata
import json
import os
import platform
import socket
import subprocess
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Optional

from ..core.types import Capability, RunContext

SCHEMA_VERSION = "0.1"


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def _collect_git_info() -> dict[str, Any]:
    def _git(args: list[str]) -> Optional[str]:
        try:
            proc = subprocess.run(
                ["git", *args],
                capture_output=True,
                text=True,
                timeout=3,
                check=False,
            )
            if proc.returncode == 0:
                return proc.stdout.strip()
        except Exception:  # noqa: BLE001
            pass
        return None

    commit = _git(["rev-parse", "HEAD"])
    branch = _git(["rev-parse", "--abbrev-ref", "HEAD"])
    status = _git(["status", "--porcelain"])
    return {
        "commit": commit,
        "branch": branch,
        "dirty": bool(status) if status is not None else None,
    }


def _collect_numa_nodes() -> Optional[int]:
    sysfs_node = Path("/sys/devices/system/node")
    if not sysfs_node.is_dir():
        return None
    try:
        nodes = [
            p for p in sysfs_node.iterdir()
            if p.is_dir() and p.name.startswith("node") and p.name[4:].isdigit()
        ]
        return len(nodes) if nodes else None
    except OSError:
        return None


def _collect_cpu_model() -> Optional[str]:
    if platform.system() == "Linux":
        try:
            with open("/proc/cpuinfo") as f:
                for line in f:
                    if line.lower().startswith("model name"):
                        _, val = line.split(":", 1)
                        return val.strip()
        except OSError:
            pass
    proc = platform.processor()
    return proc or None


def _collect_host_info() -> dict[str, Any]:
    logical_cores = os.cpu_count()
    physical_cores: Optional[int] = None
    try:
        import psutil  # noqa: PLC0415
        physical_cores = psutil.cpu_count(logical=False)
    except Exception:  # noqa: BLE001
        pass

    return {
        "hostname": socket.gethostname(),
        "os": platform.system(),
        "platform": platform.platform(),
        "kernel": platform.release(),
        "machine": platform.machine(),
        "python_version": platform.python_version(),
        "cpu_model": _collect_cpu_model(),
        "cpu_logical_cores": logical_cores,
        "cpu_physical_cores": physical_cores,
        "numa_nodes": _collect_numa_nodes(),
    }


def _collect_library_versions() -> dict[str, Optional[str]]:
    packages = ("iprof", "psutil", "pyarrow", "torch", "nvidia-ml-py", "amdsmi", "vllm")
    versions: dict[str, Optional[str]] = {}
    for pkg in packages:
        try:
            versions[pkg] = importlib.metadata.version(pkg)
        except importlib.metadata.PackageNotFoundError:
            versions[pkg] = None
        except Exception:  # noqa: BLE001
            versions[pkg] = None
    return versions


def _decode_str(val: Any) -> Optional[str]:
    if val is None:
        return None
    if isinstance(val, bytes):
        return val.decode("utf-8", errors="replace")
    return str(val)


def _collect_nvidia_gpus() -> Optional[dict[str, Any]]:
    try:
        import pynvml  # noqa: PLC0415
        pynvml.nvmlInit()
    except Exception:  # noqa: BLE001
        return None

    try:
        driver_version = None
        cuda_version = None
        try:
            driver_version = _decode_str(pynvml.nvmlSystemGetDriverVersion())
        except Exception:  # noqa: BLE001
            pass
        try:
            raw_cuda = pynvml.nvmlSystemGetCudaDriverVersion_v2()
            cuda_version = f"{raw_cuda // 1000}.{(raw_cuda % 1000) // 10}"
        except Exception:  # noqa: BLE001
            pass

        count = pynvml.nvmlDeviceGetCount()
        devices: list[dict[str, Any]] = []
        for idx in range(count):
            h = pynvml.nvmlDeviceGetHandleByIndex(idx)
            dev: dict[str, Any] = {"index": idx}

            def _try(fn, *args):
                try:
                    return fn(*args)
                except Exception:  # noqa: BLE001
                    return None

            dev["name"] = _decode_str(_try(pynvml.nvmlDeviceGetName, h))
            mem = _try(pynvml.nvmlDeviceGetMemoryInfo, h)
            dev["memory_total_bytes"] = int(mem.total) if mem is not None else None
            dev["pcie_gen"] = _try(pynvml.nvmlDeviceGetCurrPcieLinkGeneration, h)
            dev["pcie_width"] = _try(pynvml.nvmlDeviceGetCurrPcieLinkWidth, h)
            dev["pcie_max_gen"] = _try(pynvml.nvmlDeviceGetMaxPcieLinkGeneration, h)
            dev["pcie_max_width"] = _try(pynvml.nvmlDeviceGetMaxPcieLinkWidth, h)
            power_lim_mw = _try(pynvml.nvmlDeviceGetEnforcedPowerLimit, h)
            dev["power_limit_w"] = (power_lim_mw / 1000.0) if power_lim_mw is not None else None
            dev["sm_clock_mhz"] = _try(pynvml.nvmlDeviceGetClockInfo, h, pynvml.NVML_CLOCK_SM)
            dev["mem_clock_mhz"] = _try(pynvml.nvmlDeviceGetClockInfo, h, pynvml.NVML_CLOCK_MEM)
            mig = _try(pynvml.nvmlDeviceGetMigMode, h)
            dev["mig_enabled"] = (
                bool(mig[0] == pynvml.NVML_DEVICE_MIG_ENABLE) if mig is not None else None
            )
            devices.append(dev)

        return {
            "vendor": "nvidia",
            "driver_version": driver_version,
            "cuda_version": cuda_version,
            "devices": devices,
        }
    except Exception:  # noqa: BLE001
        return None
    finally:
        try:
            pynvml.nvmlShutdown()
        except Exception:  # noqa: BLE001
            pass


def _collect_amd_gpus() -> Optional[dict[str, Any]]:
    try:
        import amdsmi  # noqa: PLC0415
        amdsmi.amdsmi_init()
    except Exception:  # noqa: BLE001
        return None

    try:
        handles = amdsmi.amdsmi_get_processor_handles()
        devices: list[dict[str, Any]] = []
        for idx, h in enumerate(handles):
            dev: dict[str, Any] = {"index": idx}
            try:
                asic = amdsmi.amdsmi_get_gpu_asic_info(h)
                if isinstance(asic, dict):
                    dev["name"] = asic.get("market_name")
            except Exception:  # noqa: BLE001
                dev["name"] = None
            try:
                vram = amdsmi.amdsmi_get_gpu_vram_usage(h)
                if isinstance(vram, dict) and "vram_total" in vram:
                    dev["memory_total_bytes"] = int(vram["vram_total"]) * 1024 * 1024
            except Exception:  # noqa: BLE001
                dev["memory_total_bytes"] = None
            devices.append(dev)
        return {
            "vendor": "amd",
            "driver_version": None,
            "cuda_version": None,
            "devices": devices,
        }
    except Exception:  # noqa: BLE001
        return None
    finally:
        try:
            amdsmi.amdsmi_shut_down()
        except Exception:  # noqa: BLE001
            pass


def _collect_gpu_info(capabilities: set[Capability]) -> dict[str, Any]:
    if Capability.NVML in capabilities:
        info = _collect_nvidia_gpus()
        if info is not None:
            return info
    if Capability.ROCM_SMI in capabilities:
        info = _collect_amd_gpus()
        if info is not None:
            return info
    return {
        "vendor": "none",
        "driver_version": None,
        "cuda_version": None,
        "devices": [],
    }


def build_manifest(
    ctx: RunContext,
    *,
    active_collectors: list[str],
    disabled_collectors: list[tuple[str, str]],
    artifacts: dict[str, str],
    start_utc: str,
    end_utc: str,
    stage_count: int = 0,
) -> dict[str, Any]:
    """Assemble the complete manifest dictionary for one run."""
    return {
        "schema_version": SCHEMA_VERSION,
        "run_id": ctx.run_id,
        "config_id": ctx.config_id,
        "config_hash": ctx.config_hash,
        "workload": ctx.workload,
        "tier": {
            "value": ctx.tier.value,
            "name": ctx.tier.name,
        },
        "timestamps": {
            "start_utc": start_utc,
            "end_utc": end_utc,
            "epoch_ns": ctx.epoch_ns,
        },
        "stage_count": stage_count,
        "git": _collect_git_info(),
        "host": _collect_host_info(),
        "libraries": _collect_library_versions(),
        "gpu": _collect_gpu_info(ctx.capabilities),
        "environment_state": {
            "page_cache_state": ctx.page_cache_state,
            "sharing_mode": ctx.sharing_mode,
        },
        "capabilities": {
            "available": sorted(c.value for c in ctx.capabilities),
            "unavailable": {
                c.value: r for c, r in sorted(ctx.capability_reasons.items(), key=lambda kv: kv[0].value)
            },
        },
        "collectors": {
            "active": list(active_collectors),
            "disabled": [
                {"name": name, "reason": reason} for name, reason in disabled_collectors
            ],
        },
        "artifacts": dict(artifacts),
        "extra": dict(ctx.extra_manifest),
    }


def write_manifest(manifest: dict[str, Any], path: Path | str) -> Path:
    dest = Path(path)
    dest.parent.mkdir(parents=True, exist_ok=True)
    with open(dest, "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2, sort_keys=True)
        f.write("\n")
    return dest


def read_manifest(path: Path | str) -> dict[str, Any]:
    with open(Path(path), "r", encoding="utf-8") as f:
        return json.load(f)
