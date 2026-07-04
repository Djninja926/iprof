"""
Phase 4 (M1d) unit tests: Tier 2 Nsight Compute parser & collector, WorkloadPlugin
contract & zero-harness-edit discovery, TOML config loader, resumable sweep
runner, and `iprof` CLI subcommands.

All tests run cleanly on CPU-only Windows or Linux machines.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, ClassVar

import pytest

from iprof.collectors import (
    NcuCollector,
    PsutilProcessCollector,
    build_ncu_command,
    parse_ncu_csv,
    select_hot_kernels,
)
from iprof.core.cli import main as cli_main
from iprof.core.config import expand_sweep_cells, load_sweep_config
from iprof.core.probe import ProbeResult
from iprof.core.runner import Run, make_run
from iprof.core.sweep import run_sweep
from iprof.core.types import Capability, KernelRecord, Phase, Tier
from iprof.schema import read_kernels, read_stages
from iprof.workloads import KnobSpec, StageSpec, WorkloadPlugin, load_plugin

# ---------------------------------------------------------------------------
# 1. Tier 2 Nsight Compute: hot-kernel selection, command builder, CSV parser
# ---------------------------------------------------------------------------

def test_select_hot_kernels_and_build_ncu_command():
    kernels = [
        KernelRecord("r", "c", "w", "prefill", 0, Tier.TIER_1, "gemm_fp16", 0, 1, 800.0),
        KernelRecord("r", "c", "w", "prefill", 0, Tier.TIER_1, "gemm_fp16", 0, 1, 400.0),
        KernelRecord("r", "c", "w", "prefill", 0, Tier.TIER_1, "flash_attn", 0, 1, 300.0),
        KernelRecord("r", "c", "w", "prefill", 0, Tier.TIER_1, "tiny_bias", 0, 1, 5.0),
    ]
    hot = select_hot_kernels(kernels, top_k=2, min_share=0.05)
    assert hot == ["gemm_fp16", "flash_attn"]

    cmd = build_ncu_command(
        ["python", "run.py"],
        csv_out_path="/tmp/ncu.csv",
        kernel_names=hot,
        launch_count=5,
    )
    assert cmd[0] == "ncu"
    assert "--csv" in cmd
    assert "--kernel-name" in cmd
    assert "regex:gemm_fp16|flash_attn" in cmd
    assert cmd[-3:] == ["--", "python", "run.py"]


def test_parse_ncu_csv_separates_compute_bound_gemm_from_memory_bound_gemv():
    sample_csv = (
        "==PROF== Connected to process 12345\n"
        "==PROF== Profiling \"gemm_prefill\" - 0\n"
        '"ID","Process ID","Kernel Name","Metric Name","Metric Unit","Metric Value"\n'
        # Launch 0: compute-bound GEMM (high FLOPs, high exec/not-selected, low memory stall)
        '"0","12345","turing_fp16_gemm","gpu__time_duration.sum","msecond","1.0"\n'
        '"0","12345","turing_fp16_gemm","sm__inst_executed_pipe_tensor.sum","inst","10,000,000"\n'
        '"0","12345","turing_fp16_gemm","dram__bytes.sum","Mbyte","50.0"\n'
        '"0","12345","turing_fp16_gemm","lts__t_sector_hit_rate.pct","%","72.5"\n'
        '"0","12345","turing_fp16_gemm","sm__warps_active.avg.pct_of_peak_sustained_active","%","68.0"\n'
        '"0","12345","turing_fp16_gemm","smsp__warp_issue_stalled_long_scoreboard_per_warp_active.pct","%","8.0"\n'
        '"0","12345","turing_fp16_gemm","smsp__warp_issue_stalled_math_pipe_throttle_per_warp_active.pct","%","52.0"\n'
        '"0","12345","turing_fp16_gemm","smsp__warp_issue_stalled_not_selected_per_warp_active.pct","%","30.0"\n'
        '"0","12345","turing_fp16_gemm","smsp__warp_issue_stalled_misc_per_warp_active.pct","%","10.0"\n'
        # Launch 1: memory-bound GEMV (high long_scoreboard memory stall)
        '"1","12345","cutlass_gemv_fp16","gpu__time_duration.sum","usecond","200.0"\n'
        '"1","12345","cutlass_gemv_fp16","smsp__sass_thread_inst_executed_op_hfma_pred_on.sum","inst","50,000,000"\n'
        '"1","12345","cutlass_gemv_fp16","dram__bytes.sum","Mbyte","52.0"\n'
        '"1","12345","cutlass_gemv_fp16","lts__t_sector_hit_rate.pct","%","12.0"\n'
        '"1","12345","cutlass_gemv_fp16","sm__warps_active.avg.pct_of_peak_sustained_active","%","45.0"\n'
        '"1","12345","cutlass_gemv_fp16","smsp__warp_issue_stalled_long_scoreboard_per_warp_active.pct","%","78.0"\n'
        '"1","12345","cutlass_gemv_fp16","smsp__warp_issue_stalled_wait_per_warp_active.pct","%","10.0"\n'
        '"1","12345","cutlass_gemv_fp16","smsp__warp_issue_stalled_not_selected_per_warp_active.pct","%","5.0"\n'
        '"1","12345","cutlass_gemv_fp16","smsp__warp_issue_stalled_misc_per_warp_active.pct","%","7.0"\n'
    )
    parsed = parse_ncu_csv(sample_csv)
    assert len(parsed) == 2

    gemm, gemv = parsed[0], parsed[1]
    assert gemm.duration_us == pytest.approx(1000.0)
    assert gemm.dram_bytes == 50_000_000
    assert gemm.l2_hit_rate == pytest.approx(0.725)
    assert gemm.achieved_occupancy == pytest.approx(0.68)
    assert gemm.stall_exec_dep_frac == pytest.approx(0.52)
    assert gemm.stall_memory_dep_frac == pytest.approx(0.08)

    assert gemv.duration_us == pytest.approx(200.0)
    assert gemv.achieved_flops == pytest.approx(100_000_000.0)  # 50M HFMA * 2 FLOPs
    assert gemv.dram_bytes == 52_000_000
    assert gemv.stall_memory_dep_frac == pytest.approx(0.78)
    assert gemv.stall_memory_dep_frac > gemm.stall_memory_dep_frac


def test_ncu_collector_tier_gating_and_stage_backfill(tmp_path: Path):
    probe = ProbeResult(available={Capability.PSUTIL, Capability.NSIGHT_COMPUTE}, reasons={})

    # Tier 1 run must skip NcuCollector (min_tier = TIER_2)
    run_t1 = make_run(
        workload="base_llm",
        tier=Tier.TIER_1,
        output_dir=str(tmp_path / "t1"),
        probe=probe,
        collectors=[NcuCollector],
    )
    with run_t1:
        with run_t1.stage("decode"):
            pass
    assert "ncu" not in run_t1.active_collector_names
    assert "TIER_2" in dict(run_t1.disabled_collectors)["ncu"]

    # Tier 2 run ingests raw/ncu_report.csv and populates kernels.parquet + stages.parquet
    out_t2 = tmp_path / "t2"
    raw_dir = out_t2 / "raw"
    raw_dir.mkdir(parents=True)
    (raw_dir / "ncu_report.csv").write_text(
        '"ID","Process ID","Kernel Name","Metric Name","Metric Unit","Metric Value"\n'
        '"0","1","gemv_decode","gpu__time_duration.sum","usecond","200.0"\n'
        '"0","1","gemv_decode","smsp__sass_thread_inst_executed_op_hfma_pred_on.sum","inst","50000000"\n'
        '"0","1","gemv_decode","dram__bytes.sum","Mbyte","50.0"\n'
        '"0","1","gemv_decode","lts__t_sector_hit_rate.pct","%","15.0"\n'
        '"0","1","gemv_decode","sm__warps_active.avg.pct_of_peak_sustained_active","%","50.0"\n'
        '"0","1","gemv_decode","smsp__warp_issue_stalled_long_scoreboard_per_warp_active.pct","%","80.0"\n',
        encoding="utf-8",
    )

    run_t2 = make_run(
        workload="base_llm",
        tier=Tier.TIER_2,
        output_dir=str(out_t2),
        probe=probe,
        collectors=[NcuCollector],
    )
    with run_t2:
        with run_t2.stage("decode"):
            pass

    stages = read_stages(out_t2 / "stages.parquet")
    assert len(stages) == 1
    assert stages[0].gpu_dram_bytes == 50_000_000
    assert stages[0].gpu_dram_bw_bytes_per_s == pytest.approx(50_000_000 / 200e-6)
    assert stages[0].gpu_l2_hit_rate == pytest.approx(0.15)
    assert stages[0].gpu_avg_occupancy == pytest.approx(0.50)

    kernels = read_kernels(out_t2 / "kernels.parquet")
    assert len(kernels) == 1
    assert kernels[0].tier is Tier.TIER_2
    assert kernels[0].stall_memory_dep_frac == pytest.approx(0.80)


# ---------------------------------------------------------------------------
# 2. WorkloadPlugin contract, KnobSpec validation & zero-harness-edit loading
# ---------------------------------------------------------------------------

class _ToyPlugin(WorkloadPlugin):
    name: ClassVar[str] = "toy_cpu"
    description: ClassVar[str] = "Toy CPU workload for sweep runner tests."

    def declare_stages(self) -> list[StageSpec]:
        return [
            StageSpec("load", Phase.OFFLINE, "cpu"),
            StageSpec("compute", Phase.ONLINE, "cpu"),
        ]

    def config_space(self) -> list[KnobSpec]:
        return [
            KnobSpec("batch_size", "int", default=1, min_value=1, max_value=64),
            KnobSpec("mode", "str", default="fast", choices=("fast", "accurate")),
        ]

    def setup(self, config: dict[str, Any], run: Run) -> None:
        with run.stage("load", phase=Phase.OFFLINE) as rec:
            rec.batch_size = config["batch_size"]
            _ = sum(range(1000))

    def run(self, request_batch: Any, run: Run) -> Any:
        with run.stage("compute", phase=Phase.ONLINE) as rec:
            rec.batch_size = request_batch["batch_size"]
            return sum(range(5000 * request_batch["batch_size"]))


def test_knob_spec_validation():
    plugin = _ToyPlugin()
    resolved = plugin.validate_config({"batch_size": 8})
    assert resolved == {"batch_size": 8, "mode": "fast"}

    with pytest.raises(ValueError):
        plugin.validate_config({"batch_size": 0})
    with pytest.raises(ValueError):
        plugin.validate_config({"mode": "invalid"})
    with pytest.raises(ValueError):
        plugin.validate_config({"batch_size": True})


def test_zero_harness_edit_external_plugin_module(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    """Drop one brand-new plugin file on disk and load it via `module:Class`
    with zero modifications to any harness file."""
    mod_file = tmp_path / "ext_my_workload.py"
    mod_file.write_text(
        "from iprof.core.types import Phase\n"
        "from iprof.workloads import KnobSpec, StageSpec, WorkloadPlugin\n"
        "class ExternalPlugin(WorkloadPlugin):\n"
        "    name = 'ext_demo'\n"
        "    def declare_stages(self):\n"
        "        return [StageSpec('step', Phase.ONLINE, 'cpu')]\n"
        "    def config_space(self):\n"
        "        return [KnobSpec('batch_size', 'int', default=1, min_value=1)]\n"
        "    def setup(self, config, run):\n"
        "        pass\n"
        "    def run(self, request_batch, run):\n"
        "        with run.stage('step', phase=Phase.ONLINE) as rec:\n"
        "            rec.batch_size = request_batch['batch_size']\n",
        encoding="utf-8",
    )
    monkeypatch.syspath_prepend(str(tmp_path))
    plugin = load_plugin("ext_my_workload:ExternalPlugin")
    assert plugin.name == "ext_demo"
    assert [s.name for s in plugin.declare_stages()] == ["step"]


# ---------------------------------------------------------------------------
# 3. TOML config loader, resumable sweep runner, and `iprof` CLI
# ---------------------------------------------------------------------------

def test_toml_config_grid_expansion_and_resumable_sweep(tmp_path: Path):
    sweep_out = tmp_path / "sweep_runs"
    toml_path = tmp_path / "sweep.toml"
    toml_path.write_text(
        f'workload = "toy_cpu"\n'
        f'output_dir = "{sweep_out.as_posix()}"\n'
        f'tiers = ["TIER_0", "TIER_1"]\n'
        f'repetitions = 2\n'
        f'page_cache_state = "warm"\n'
        f'\n'
        f'[params]\n'
        f'mode = "fast"\n'
        f'\n'
        f'[sweep]\n'
        f'batch_size = [1, 4]\n',
        encoding="utf-8",
    )

    cfg = load_sweep_config(toml_path)
    cells = expand_sweep_cells(cfg)
    assert len(cells) == 2
    assert [c.params["batch_size"] for c in cells] == [1, 4]
    assert cells[0].config_hash != cells[1].config_hash

    probe = ProbeResult(available={Capability.PSUTIL}, reasons={})

    # First pass executes all 2 cells x 2 tiers = 4 runs.
    s1 = run_sweep(
        cfg,
        plugin=_ToyPlugin(),
        probe=probe,
        collectors_override=[PsutilProcessCollector],
    )
    assert (s1.total, s1.executed, s1.skipped, s1.failed) == (4, 4, 0, 0)

    # Check stages written in first cell: 1 offline load + 2 online compute reps = 3 rows.
    first_stages = read_stages(s1.cell_dirs[0] / "stages.parquet")
    assert len(first_stages) == 3

    # Second pass skips all 4 completed cells (resumable by construction).
    s2 = run_sweep(
        cfg,
        plugin=_ToyPlugin(),
        probe=probe,
        collectors_override=[PsutilProcessCollector],
    )
    assert (s2.total, s2.executed, s2.skipped, s2.failed) == (4, 0, 4, 0)

    # force=True re-executes all 4 cells.
    s3 = run_sweep(
        cfg,
        plugin=_ToyPlugin(),
        probe=probe,
        collectors_override=[PsutilProcessCollector],
        force=True,
    )
    assert (s3.total, s3.executed, s3.skipped, s3.failed) == (4, 4, 0, 0)


def test_cli_probe_run_analyze_and_validate(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
):
    # 1) iprof probe --json
    assert cli_main(["probe", "--json"]) == 0
    probe_json = json.loads(capsys.readouterr().out)
    assert "psutil" in probe_json["available"]

    # 2) iprof run (using external plugin module spec) + --dry-run + analyze --json
    mod_file = tmp_path / "cli_plugin_mod.py"
    mod_file.write_text(
        "from iprof.core.types import Phase\n"
        "from iprof.workloads import KnobSpec, StageSpec, WorkloadPlugin\n"
        "class CliDemo(WorkloadPlugin):\n"
        "    name = 'cli_demo'\n"
        "    def declare_stages(self):\n"
        "        return [StageSpec('work', Phase.ONLINE, 'cpu')]\n"
        "    def config_space(self):\n"
        "        return [KnobSpec('batch_size', 'int', default=1, min_value=1)]\n"
        "    def setup(self, config, run):\n"
        "        pass\n"
        "    def run(self, request_batch, run):\n"
        "        with run.stage('work', phase=Phase.ONLINE):\n"
        "            _ = sum(range(2000))\n",
        encoding="utf-8",
    )
    monkeypatch.syspath_prepend(str(tmp_path))

    run_out = tmp_path / "cli_runs"
    toml_path = tmp_path / "cli.toml"
    toml_path.write_text(
        f'workload = "cli_plugin_mod:CliDemo"\n'
        f'output_dir = "{run_out.as_posix()}"\n'
        f'tiers = [0]\n'
        f'repetitions = 2\n',
        encoding="utf-8",
    )

    assert cli_main(["run", str(toml_path), "--dry-run"]) == 0
    dry_out = capsys.readouterr().out
    assert "1 cells x 1 tiers" in dry_out

    assert cli_main(["run", str(toml_path)]) == 0
    run_stdout = capsys.readouterr().out
    assert "executed=1 skipped=0 failed=0" in run_stdout

    assert cli_main(["analyze", str(run_out), "--json"]) == 0
    analysis = json.loads(capsys.readouterr().out)
    assert len(analysis) == 1
    assert analysis[0]["stages"][0]["stage"] == "work"
    assert analysis[0]["stages"][0]["count"] == 2

    # 3) iprof validate
    assert cli_main(["validate"]) == 0
    val_out = capsys.readouterr().out
    assert "Validation PASSED" in val_out
