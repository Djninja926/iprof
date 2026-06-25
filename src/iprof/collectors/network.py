"""
Network telemetry collector (`psutil.net_io_counters` + `/proc/net/snmp`).

Measures bytes sent/received across stage boundaries and, on Linux, TCP segment
retransmissions from `/proc/net/snmp`. Also provides `measure_net_blocked(record)`
for workloads to time wall seconds spent blocked on external RPCs (for example
an external vector database query in RAG) where payload bytes are tiny but the
GPU sits idle waiting on the round trip.
"""

from __future__ import annotations

import sys
import time
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import ClassVar, Iterator, Optional

from ..core.types import Capability, RunContext, StageRecord, Tier
from .base import IntervalCollector
from .cupti_trace import BLOCKED_MARKER_PREFIX


@dataclass(frozen=True)
class _NetSnap:
    bytes_sent: int
    bytes_recv: int
    retransmits: Optional[int]


def parse_proc_net_snmp_retransmits(text: str) -> Optional[int]:
    """Extract `RetransSegs` from Linux `/proc/net/snmp` `Tcp:` header/value pair."""
    lines = text.splitlines()
    for i in range(len(lines) - 1):
        hdr = lines[i]
        val = lines[i + 1]
        if hdr.startswith("Tcp:") and val.startswith("Tcp:"):
            keys = hdr.split()[1:]
            vals = val.split()[1:]
            if len(keys) == len(vals):
                mapping = dict(zip(keys, vals))
                raw = mapping.get("RetransSegs")
                if raw is not None:
                    try:
                        return int(raw)
                    except ValueError:
                        return None
    return None


@contextmanager
def measure_net_blocked(record: StageRecord, label: str = "network") -> Iterator[None]:
    """Accumulate wall seconds spent waiting on a network call into `record`.

    If PyTorch is already imported in the process, also emits a
    `record_function("iprof::blocked::<label>")` span so Tier 1 CUPTI gap
    analysis can attribute the concurrent GPU idle window directly.

    Usage inside a workload stage:
        with run.stage("retrieve_external", phase=Phase.ONLINE) as rec:
            with measure_net_blocked(rec):
                hits = db_client.search(query_vec)
    """
    span_cm = None
    torch_mod = sys.modules.get("torch")
    if torch_mod is not None:
        profiler = getattr(torch_mod, "profiler", None)
        rec_fn = getattr(profiler, "record_function", None)
        if rec_fn is not None:
            try:
                span_cm = rec_fn(f"{BLOCKED_MARKER_PREFIX}{label}")
                span_cm.__enter__()
            except Exception:  # noqa: BLE001
                span_cm = None

    t0 = time.monotonic_ns()
    try:
        yield
    finally:
        dt_s = (time.monotonic_ns() - t0) / 1e9
        prev = record.net_blocked_time_s or 0.0
        record.net_blocked_time_s = prev + dt_s
        if span_cm is not None:
            try:
                span_cm.__exit__(None, None, None)
            except Exception:  # noqa: BLE001
                pass


class NetworkCollector(IntervalCollector):
    required: ClassVar[frozenset[Capability]] = frozenset({Capability.PSUTIL})
    min_tier: ClassVar[Tier] = Tier.TIER_0
    name: ClassVar[str] = "network"

    def __init__(
        self,
        ctx: RunContext,
        snmp_path: str | Path = "/proc/net/snmp",
    ) -> None:
        super().__init__(ctx)
        self._psutil = None
        self._snmp_path = Path(snmp_path)

    def run_start(self) -> None:
        import psutil  # noqa: PLC0415
        self._psutil = psutil
        # Verify net_io_counters returns a valid object on this platform.
        counters = psutil.net_io_counters(pernic=False)
        if counters is None:
            raise RuntimeError("psutil.net_io_counters returned None")

    def _read_retransmits(self) -> Optional[int]:
        if not self._snmp_path.is_file():
            return None
        try:
            return parse_proc_net_snmp_retransmits(
                self._snmp_path.read_text(encoding="utf-8")
            )
        except OSError:
            return None

    def _snapshot(self) -> _NetSnap:
        assert self._psutil is not None
        counters = self._psutil.net_io_counters(pernic=False)
        return _NetSnap(
            bytes_sent=int(counters.bytes_sent),
            bytes_recv=int(counters.bytes_recv),
            retransmits=self._read_retransmits(),
        )

    def _write_delta(self, record: StageRecord, start: object, end: object) -> None:
        assert isinstance(start, _NetSnap) and isinstance(end, _NetSnap)
        record.net_bytes_sent = max(0, end.bytes_sent - start.bytes_sent)
        record.net_bytes_recv = max(0, end.bytes_recv - start.bytes_recv)
        if start.retransmits is not None and end.retransmits is not None:
            record.net_retransmits = max(0, end.retransmits - start.retransmits)
