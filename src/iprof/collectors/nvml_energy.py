"""
Backward-compatibility shim.

The NVIDIA energy collector moved into the vendor-neutral gpu_energy module and
was renamed NvidiaEnergyCollector. This module re-exports it under the old name
so existing imports keep working. New code should import from
iprof.collectors.gpu_energy.
"""

from .gpu_energy import NvidiaEnergyCollector as NvmlEnergyCollector  # noqa: F401

__all__ = ["NvmlEnergyCollector"]
