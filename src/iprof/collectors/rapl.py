"""
Host CPU package and DRAM energy collector via Linux RAPL powercap sysfs.

Reads `/sys/class/powercap/intel-rapl/intel-rapl:*` (which Linux also uses for
AMD RAPL on modern kernels). Each domain exposes:
  - `name` (e.g. `package-0`, `package-1`, `dram`, `core`, `uncore`)
  - `energy_uj` (cumulative microjoules)
  - `max_energy_range_uj` (counter wraparound modulus)

Why wraparound handling is mandatory:
  RAPL counters are 32-bit energy accumulators (often wrapping every ~60-300
  seconds under load depending on hardware resolution). A naive `end - start`
  produces a huge negative number whenever a stage straddles a rollover.
  Using `rapl_delta_uj(start, end, max_range)` recovers the exact delta across
  a single rollover.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import ClassVar

from ..core.types import Capability, RunContext, StageRecord, Tier
from .base import IntervalCollector


@dataclass(frozen=True)
class RaplDomain:
    """One discovered RAPL domain directory."""
    kind: str               # "package" or "dram"
    name: str               # raw sysfs name, e.g. "package-0" or "dram"
    energy_path: Path
    max_range_uj: int


def rapl_delta_uj(start_uj: int, end_uj: int, max_range_uj: int) -> int:
    """Compute microjoule delta handling a single counter rollover."""
    if end_uj >= start_uj:
        return end_uj - start_uj
    if max_range_uj > 0 and start_uj <= max_range_uj:
        return (max_range_uj - start_uj) + end_uj
    return 0


def discover_rapl_domains(base_dir: str | Path = "/sys/class/powercap/intel-rapl") -> list[RaplDomain]:
    """Scan a powercap RAPL sysfs tree for readable package and DRAM domains."""
    base = Path(base_dir)
    if not base.is_dir():
        return []

    domains: list[RaplDomain] = []
    # Top-level package directories: intel-rapl:0, intel-rapl:1, ...
    # Subdomains nested one level deeper: intel-rapl:0:0, intel-rapl:0:1, ...
    # Match prefix "intel-rapl" (rather than requiring ":") so synthetic
    # sysfs trees can also be tested on Windows NTFS where ":" is forbidden.
    candidates: list[Path] = []
    for entry in sorted(base.iterdir()):
        if entry.is_dir() and entry.name.startswith("intel-rapl"):
            candidates.append(entry)
            for sub in sorted(entry.iterdir()):
                if sub.is_dir() and sub.name.startswith("intel-rapl"):
                    candidates.append(sub)

    for d in candidates:
        name_file = d / "name"
        energy_file = d / "energy_uj"
        max_file = d / "max_energy_range_uj"
        if not (name_file.is_file() and energy_file.is_file()):
            continue
        try:
            raw_name = name_file.read_text(encoding="utf-8").strip().lower()
            _ = int(energy_file.read_text(encoding="utf-8").strip())
            max_range = (
                int(max_file.read_text(encoding="utf-8").strip())
                if max_file.is_file()
                else 0
            )
        except (OSError, ValueError):
            continue

        if raw_name.startswith("package"):
            kind = "package"
        elif raw_name == "dram":
            kind = "dram"
        else:
            continue

        domains.append(
            RaplDomain(
                kind=kind,
                name=raw_name,
                energy_path=energy_file,
                max_range_uj=max_range,
            )
        )

    return domains


class RaplCollector(IntervalCollector):
    required: ClassVar[frozenset[Capability]] = frozenset({Capability.RAPL})
    min_tier: ClassVar[Tier] = Tier.TIER_0
    name: ClassVar[str] = "rapl"

    def __init__(
        self,
        ctx: RunContext,
        base_dir: str | Path = "/sys/class/powercap/intel-rapl",
    ) -> None:
        super().__init__(ctx)
        self._base_dir = Path(base_dir)
        self._domains: list[RaplDomain] = []

    def run_start(self) -> None:
        self._domains = discover_rapl_domains(self._base_dir)
        if not self._domains:
            raise RuntimeError(f"no readable RAPL package/DRAM domains in {self._base_dir}")

    def _snapshot(self) -> dict[Path, int]:
        snap: dict[Path, int] = {}
        for dom in self._domains:
            snap[dom.energy_path] = int(dom.energy_path.read_text(encoding="utf-8").strip())
        return snap

    def _write_delta(self, record: StageRecord, start: object, end: object) -> None:
        assert isinstance(start, dict) and isinstance(end, dict)
        pkg_uj = 0
        has_pkg = False
        dram_uj = 0
        has_dram = False

        for dom in self._domains:
            s = start.get(dom.energy_path)
            e = end.get(dom.energy_path)
            if s is None or e is None:
                continue
            delta = rapl_delta_uj(s, e, dom.max_range_uj)
            if dom.kind == "package":
                pkg_uj += delta
                has_pkg = True
            elif dom.kind == "dram":
                dram_uj += delta
                has_dram = True

        if has_pkg:
            record.cpu_energy_j = pkg_uj / 1e6
        if has_dram:
            record.dram_energy_j = dram_uj / 1e6
