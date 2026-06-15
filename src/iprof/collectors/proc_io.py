"""
Per-process Linux storage I/O collector (`/proc/<pid>/io`).

Why collect both syscall bytes and block bytes:
  - `rchar` / `wchar` count bytes passed through read()/write() syscalls,
    including hits served straight out of the Linux page cache in RAM.
  - `read_bytes` / `write_bytes` count bytes that actually crossed the block
    storage layer (NVMe/SSD/HDD).
  - Recording both raw deltas lets offline analysis compute the page cache hit
    rate `(rchar - read_bytes) / rchar` and separate cold-disk model loading
    from warm-cache runs.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path
from typing import ClassVar

from ..core.types import Capability, RunContext, StageRecord, Tier
from .base import IntervalCollector


@dataclass(frozen=True)
class ProcIoSnap:
    rchar: int
    wchar: int
    syscr: int
    syscw: int
    read_bytes: int
    write_bytes: int


def parse_proc_io(text: str) -> ProcIoSnap:
    """Parse `/proc/<pid>/io` key-value lines into a typed snapshot."""
    values: dict[str, int] = {}
    for line in text.splitlines():
        if ":" not in line:
            continue
        key, raw_val = line.split(":", 1)
        key = key.strip()
        raw_val = raw_val.strip()
        if raw_val:
            values[key] = int(raw_val)
    return ProcIoSnap(
        rchar=values.get("rchar", 0),
        wchar=values.get("wchar", 0),
        syscr=values.get("syscr", 0),
        syscw=values.get("syscw", 0),
        read_bytes=values.get("read_bytes", 0),
        write_bytes=values.get("write_bytes", 0),
    )


class ProcIoCollector(IntervalCollector):
    required: ClassVar[frozenset[Capability]] = frozenset({Capability.PROC_IO})
    min_tier: ClassVar[Tier] = Tier.TIER_0
    name: ClassVar[str] = "proc_io"

    def __init__(self, ctx: RunContext, proc_io_path: str | Path | None = None) -> None:
        super().__init__(ctx)
        self._path = (
            Path(proc_io_path)
            if proc_io_path is not None
            else Path(f"/proc/{os.getpid()}/io")
        )

    def run_start(self) -> None:
        # Verify readability once at run start so permissions failures disable cleanly.
        _ = self._snapshot()

    def _snapshot(self) -> ProcIoSnap:
        text = self._path.read_text(encoding="utf-8")
        return parse_proc_io(text)

    def _write_delta(self, record: StageRecord, start: object, end: object) -> None:
        assert isinstance(start, ProcIoSnap) and isinstance(end, ProcIoSnap)
        record.io_syscall_read_bytes = max(0, end.rchar - start.rchar)
        record.io_syscall_write_bytes = max(0, end.wchar - start.wchar)
        record.io_block_read_bytes = max(0, end.read_bytes - start.read_bytes)
        record.io_block_write_bytes = max(0, end.write_bytes - start.write_bytes)
        record.io_read_count = max(0, end.syscr - start.syscr)
        record.io_write_count = max(0, end.syscw - start.syscw)
