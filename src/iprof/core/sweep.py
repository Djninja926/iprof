"""
Resumable grid sweep runner.

Executes the Cartesian product `expand_sweep_cells(cfg) x cfg.tiers` against
any discovered `WorkloadPlugin`. Each `(cell, tier)` writes to:

    <output_dir>/<cell.config_id>/tier_<tier.value>/

Before running a cell, the runner checks `is_cell_completed()` (valid
`manifest.json` matching `config_hash` + `tier`, plus `stages.parquet`).
Completed cells are skipped automatically unless `force=True`, making long GPU
characterization sweeps safely resumable after crashes or preemption.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

from ..collectors import (
    DEFAULT_TIER0_COLLECTORS,
    DEFAULT_TIER1_COLLECTORS,
    DEFAULT_TIER2_COLLECTORS,
)
from ..collectors.base import Collector
from ..schema.manifest import read_manifest
from ..workloads.base import WorkloadPlugin, load_plugin
from .config import SweepCell, SweepConfig, expand_sweep_cells
from .probe import ProbeResult, probe_environment
from .runner import make_run
from .types import Tier

log = logging.getLogger(__name__)


@dataclass
class SweepSummary:
    total: int = 0
    executed: int = 0
    skipped: int = 0
    failed: int = 0
    cell_dirs: list[Path] = field(default_factory=list)
    errors: dict[str, str] = field(default_factory=dict)


def collectors_for_tier(tier: Tier) -> list[type[Collector]]:
    if tier == Tier.TIER_0:
        return list(DEFAULT_TIER0_COLLECTORS)
    if tier == Tier.TIER_1:
        return list(DEFAULT_TIER1_COLLECTORS)
    return list(DEFAULT_TIER2_COLLECTORS)


def cell_output_dir(root_dir: str | Path, cell: SweepCell, tier: Tier) -> Path:
    return Path(root_dir) / cell.config_id / f"tier_{tier.value}"


def is_cell_completed(cell_dir: Path, *, expected_hash: str, expected_tier: Tier) -> bool:
    """Return True if `cell_dir` already holds valid completed run artifacts."""
    manifest_path = cell_dir / "manifest.json"
    stages_path = cell_dir / "stages.parquet"
    if not (manifest_path.is_file() and stages_path.is_file()):
        return False
    try:
        manifest = read_manifest(manifest_path)
    except Exception:  # noqa: BLE001
        return False
    if manifest.get("config_hash") != expected_hash:
        return False
    tier_info = manifest.get("tier") or {}
    if tier_info.get("value") != expected_tier.value:
        return False
    return True


def run_sweep(
    cfg: SweepConfig,
    *,
    plugin: Optional[WorkloadPlugin] = None,
    probe: Optional[ProbeResult] = None,
    collectors_override: Optional[list[type[Collector]]] = None,
    force: bool = False,
    tiers_override: Optional[list[Tier]] = None,
) -> SweepSummary:
    """Execute a resumable sweep over all `(cell, tier)` combinations."""
    resolved_probe = probe if probe is not None else probe_environment()
    resolved_plugin = plugin if plugin is not None else load_plugin(cfg.workload)
    cells = expand_sweep_cells(cfg)
    tiers = tuple(tiers_override) if tiers_override else cfg.tiers

    summary = SweepSummary(total=len(cells) * len(tiers))

    for cell in cells:
        validated_params = resolved_plugin.validate_config(cell.params)
        for tier in tiers:
            out_dir = cell_output_dir(cfg.output_dir, cell, tier)
            summary.cell_dirs.append(out_dir)

            if not force and is_cell_completed(
                out_dir,
                expected_hash=cell.config_hash,
                expected_tier=tier,
            ):
                log.info("skipping completed cell %s (tier %s)", cell.config_id, tier.name)
                summary.skipped += 1
                continue

            col_list = (
                list(collectors_override)
                if collectors_override is not None
                else collectors_for_tier(tier)
            )

            run = make_run(
                workload=resolved_plugin.name or cfg.workload,
                tier=tier,
                output_dir=str(out_dir),
                probe=resolved_probe,
                collectors=col_list,
                config_id=cell.config_id,
                config_hash=cell.config_hash,
                page_cache_state=cfg.page_cache_state,
                sharing_mode=cfg.sharing_mode,
                extra_manifest={
                    "params": validated_params,
                    "repetitions": cfg.repetitions,
                    "declared_stages": [
                        {
                            "name": sp.name,
                            "phase": sp.phase.value,
                            "expected_primary_resource": sp.expected_primary_resource,
                        }
                        for sp in resolved_plugin.declare_stages()
                    ],
                },
            )

            try:
                with run:
                    resolved_plugin.setup(validated_params, run)
                    batch = resolved_plugin.make_request_batch(validated_params)
                    for _ in range(cfg.repetitions):
                        resolved_plugin.run(batch, run)
                summary.executed += 1
            except Exception as e:  # noqa: BLE001
                log.exception("sweep cell %s (tier %s) failed: %s", cell.config_id, tier.name, e)
                summary.failed += 1
                summary.errors[f"{cell.config_id}/tier_{tier.value}"] = str(e)
            finally:
                try:
                    resolved_plugin.teardown()
                except Exception as e:  # noqa: BLE001
                    log.warning("plugin teardown raised on %s: %s", cell.config_id, e)

    return summary
