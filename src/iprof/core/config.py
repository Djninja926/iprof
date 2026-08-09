"""
TOML sweep configuration loader and deterministic grid expansion.

Example TOML:

    workload = "rag"
    output_dir = "runs/rag_sweep"
    tiers = ["TIER_0", "TIER_1"]
    repetitions = 3
    page_cache_state = "warm"
    sharing_mode = "solo"

    [params]
    model = "microsoft/phi-2"
    paradigm = "hyperscale"

    [sweep]
    batch_size = [1, 4, 16]
    context_len = [512, 2048]

Every expanded cell gets a canonical SHA-256 `config_hash` over `(workload, params)`
and a filesystem-safe `config_id`, so the sweep runner can skip completed cells
deterministically across restarts.
"""

from __future__ import annotations

import hashlib
import itertools
import json
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from .types import Tier

try:
    import tomllib  # Python 3.11+
except ModuleNotFoundError:  # pragma: no cover
    import tomli as tomllib  # type: ignore[no-redef]


@dataclass(frozen=True)
class SweepConfig:
    workload: str
    output_dir: str
    tiers: tuple[Tier, ...] = (Tier.TIER_0,)
    repetitions: int = 1
    page_cache_state: str = "unknown"
    sharing_mode: str = "solo"
    base_params: dict[str, Any] = field(default_factory=dict)
    sweep_axes: dict[str, list[Any]] = field(default_factory=dict)
    source_path: str = ""


@dataclass(frozen=True)
class SweepCell:
    config_id: str
    config_hash: str
    params: dict[str, Any]


def parse_tier(raw: Any) -> Tier:
    if isinstance(raw, Tier):
        return raw
    if isinstance(raw, int) and not isinstance(raw, bool):
        return Tier(raw)
    if isinstance(raw, str):
        norm = raw.strip().upper()
        if norm.isdigit():
            return Tier(int(norm))
        if norm in Tier.__members__:
            return Tier[norm]
        if f"TIER_{norm}" in Tier.__members__:
            return Tier[f"TIER_{norm}"]
    raise ValueError(f"invalid tier specification: {raw!r}")


def canonical_config_hash(workload: str, params: dict[str, Any]) -> str:
    """Stable SHA-256 digest of `(workload, params)`."""
    payload = json.dumps(
        {"workload": workload, "params": params},
        sort_keys=True,
        separators=(",", ":"),
        default=str,
    )
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:16]


def _slug_value(val: Any) -> str:
    text = str(val)
    cleaned = re.sub(r"[^A-Za-z0-9._-]+", "_", text).strip("_")
    return cleaned[:24] if cleaned else "val"


def make_config_id(
    workload: str,
    params: dict[str, Any],
    sweep_keys: list[str],
) -> tuple[str, str]:
    """Build `(config_id, config_hash)` for one sweep cell.

    Uses `-` instead of `=` between key and value so directory names never
    trigger accidental Hive partitioning in PyArrow/DuckDB/pandas readers.
    """
    cfg_hash = canonical_config_hash(workload, params)
    if not sweep_keys:
        return f"default__{cfg_hash[:8]}", cfg_hash
    parts = [f"{k}-{_slug_value(params[k])}" for k in sweep_keys]
    slug = "__".join(parts)
    if len(slug) > 80:
        slug = slug[:80].rstrip("_")
    return f"{slug}__{cfg_hash[:8]}", cfg_hash


def load_sweep_config(path: Path | str) -> SweepConfig:
    """Load and validate a TOML sweep config file."""
    p = Path(path)
    raw = tomllib.loads(p.read_text(encoding="utf-8"))
    return parse_sweep_dict(raw, source_path=str(p))


def parse_sweep_dict(raw: dict[str, Any], *, source_path: str = "") -> SweepConfig:
    """Parse an in-memory config dictionary into a validated `SweepConfig`."""
    workload = raw.get("workload")
    if not workload or not isinstance(workload, str):
        raise ValueError("config requires non-empty string 'workload'")

    output_dir = raw.get("output_dir")
    if not output_dir or not isinstance(output_dir, str):
        raise ValueError("config requires non-empty string 'output_dir'")

    raw_tiers = raw.get("tiers", [0])
    if not isinstance(raw_tiers, list) or not raw_tiers:
        raise ValueError("'tiers' must be a non-empty list")
    tiers = tuple(parse_tier(t) for t in raw_tiers)

    repetitions = int(raw.get("repetitions", 1))
    if repetitions < 1:
        raise ValueError("'repetitions' must be >= 1")

    base_params = dict(raw.get("params") or {})
    raw_sweep = dict(raw.get("sweep") or {})
    sweep_axes: dict[str, list[Any]] = {}
    for axis, values in raw_sweep.items():
        if not isinstance(values, list) or not values:
            raise ValueError(f"sweep axis {axis!r} must be a non-empty list")
        sweep_axes[str(axis)] = list(values)

    return SweepConfig(
        workload=workload,
        output_dir=output_dir,
        tiers=tiers,
        repetitions=repetitions,
        page_cache_state=str(raw.get("page_cache_state", "unknown")),
        sharing_mode=str(raw.get("sharing_mode", "solo")),
        base_params=base_params,
        sweep_axes=sweep_axes,
        source_path=source_path,
    )


def expand_sweep_cells(cfg: SweepConfig) -> list[SweepCell]:
    """Expand `cfg.sweep_axes` via Cartesian product over sorted axis names."""
    keys = sorted(cfg.sweep_axes.keys())
    if not keys:
        params = dict(cfg.base_params)
        cid, chash = make_config_id(cfg.workload, params, [])
        return [SweepCell(config_id=cid, config_hash=chash, params=params)]

    cells: list[SweepCell] = []
    value_lists = [cfg.sweep_axes[k] for k in keys]
    for combo in itertools.product(*value_lists):
        params = dict(cfg.base_params)
        for k, v in zip(keys, combo):
            params[k] = v
        cid, chash = make_config_id(cfg.workload, params, keys)
        cells.append(SweepCell(config_id=cid, config_hash=chash, params=params))
    return cells
