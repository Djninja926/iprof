"""
Phase 8 (M7 + M8) unit tests: latency percentiles (p50/p95/p99), co-location
slowdown + Hypothesis H6 prediction gap math, TOML config loading, and real
dual-process `spawn` + `Barrier` execution via `iprof colocate`.

All tests run cleanly on CPU-only Windows or Linux machines.
"""

from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path

import pytest

from iprof.analysis import PairScore
from iprof.core.cli import main as cli_main
from iprof.core.colocate import (
    LatencyStats,
    evaluate_colocation,
    load_colocation_config,
    percentile,
    run_colocation_experiment,
    summarize_tenant_latencies,
)
from iprof.core.types import Phase, StageRecord, Tier


def test_percentile_and_tenant_latency_summary():
    vals = [10.0, 20.0, 30.0, 40.0, 100.0]
    assert percentile(vals, 50.0) == pytest.approx(30.0)
    assert percentile(vals, 95.0) == pytest.approx(88.0)
    assert percentile(vals, 99.0) == pytest.approx(97.6)

    stages = [
        StageRecord("r", "c", "w", "decode", Phase.ONLINE, 0, Tier.TIER_0, 0, 1, 0.010),
        StageRecord("r", "c", "w", "decode", Phase.ONLINE, 1, Tier.TIER_0, 0, 1, 0.020),
        StageRecord("r", "c", "w", "decode", Phase.ONLINE, 2, Tier.TIER_0, 0, 1, 0.030),
        StageRecord("r", "c", "w", "model_load", Phase.OFFLINE, 0, Tier.TIER_0, 0, 1, 0.500),
    ]
    stats = summarize_tenant_latencies(stages, focus_stage="decode")
    assert stats.count == 3
    assert stats.mean_ms == pytest.approx(20.0)
    assert stats.p50_ms == pytest.approx(20.0)
    assert stats.throughput_rps == pytest.approx(50.0)

    # Without focus_stage, offline stages are excluded and online stages sum per rep.
    online_stats = summarize_tenant_latencies(stages, focus_stage=None)
    assert online_stats.stage_label == "online_total"
    assert online_stats.mean_ms == pytest.approx(20.0)


def test_evaluate_colocation_computes_tail_inflation_and_h6_gap():
    solo_a = LatencyStats("decode", 10, mean_ms=20.0, p50_ms=19.0, p95_ms=22.0, p99_ms=24.0, throughput_rps=50.0)
    # Co-located tenant A slows by 1.25x mean and 1.50x p99 due to L2 / memory-controller queuing
    coloc_a = LatencyStats("decode", 10, mean_ms=25.0, p50_ms=23.0, p95_ms=30.0, p99_ms=36.0, throughput_rps=40.0)

    solo_b = LatencyStats("index_build", 10, mean_ms=100.0, p50_ms=98.0, p95_ms=105.0, p99_ms=110.0, throughput_rps=10.0)
    coloc_b = LatencyStats("index_build", 10, mean_ms=110.0, p50_ms=108.0, p95_ms=115.0, p99_ms=120.0, throughput_rps=9.0909)

    pred = PairScore(
        stage_a="rag:decode",
        stage_b="rag:index_build",
        admissible=True,
        admissibility_reason="ok",
        shared_dims=("gpu_compute", "gpu_mem_bw", "cpu", "storage"),
        missing_dims=("gpu_vram", "network", "pcie", "energy"),
        coverage=0.5,
        cosine_similarity=0.05,
        orthogonality=0.95,
        contention_penalty=0.02,
        complementarity_score=0.931,
        confidence_weighted_score=0.698,
        predicted_slowdown=1.0,
    )

    rep = evaluate_colocation(
        sharing_mode="mps",
        tier=Tier.TIER_0,
        tenant_a_id="decode",
        solo_a=solo_a,
        coloc_a=coloc_a,
        tenant_b_id="index",
        solo_b=solo_b,
        coloc_b=coloc_b,
        pair_prediction=pred,
    )

    assert rep.tenant_a.slowdown_mean == pytest.approx(1.25)
    assert rep.tenant_a.slowdown_p99 == pytest.approx(1.50)
    assert rep.tenant_b.slowdown_mean == pytest.approx(1.10)
    # Aggregate throughput gain: (40/50) + (9.0909/10) = 0.80 + 0.9091 = 1.71x (beats 1.0x solo!)
    assert rep.aggregate_throughput_gain == pytest.approx(1.7091, rel=1e-3)
    # H6 prediction gap: actual 1.25x - predicted 1.00x = +0.25x
    assert rep.actual_max_slowdown == pytest.approx(1.25)
    assert rep.h6_prediction_gap == pytest.approx(0.25)
    assert "H6 gap: +0.25x" in rep.format_text()


def test_load_colocation_configs_and_validate_sharing_mode(tmp_path: Path):
    c_demo = load_colocation_config("configs/colocate_demo.toml")
    assert c_demo.sharing_mode == "time_slicing"
    assert c_demo.tenant_a.workload == "base_llm"
    assert c_demo.tenant_b.workload == "rag"

    c_mps = load_colocation_config("configs/colocate_rag_decode_index.toml")
    assert c_mps.sharing_mode == "mps"

    bad = tmp_path / "bad.toml"
    bad.write_text(
        'output_dir = "x"\nsharing_mode = "invalid_mode"\n'
        '[tenant_a]\nworkload = "base_llm"\n[tenant_b]\nworkload = "rag"\n',
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="sharing_mode"):
        load_colocation_config(bad)


def test_dual_process_colocation_end_to_end_and_cli(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
):
    """Run real spawned dual-process co-location with Barrier synchronization."""
    raw = load_colocation_config("configs/colocate_demo.toml")
    out_dir = tmp_path / "coloc_e2e"
    cfg = replace(
        raw,
        output_dir=str(out_dir),
        tenant_a=replace(raw.tenant_a, repetitions=2),
        tenant_b=replace(raw.tenant_b, repetitions=2),
    )

    report = run_colocation_experiment(cfg)
    assert report.sharing_mode == "time_slicing"
    assert report.tenant_a.solo.count == 2
    assert report.tenant_a.colocated.count == 2
    assert report.tenant_b.solo.count == 2
    assert report.tenant_b.colocated.count == 2
    assert report.aggregate_throughput_gain > 0
    assert (out_dir / "solo_a" / "stages.parquet").is_file()
    assert (out_dir / "solo_b" / "stages.parquet").is_file()
    assert (out_dir / "coloc_a" / "stages.parquet").is_file()
    assert (out_dir / "coloc_b" / "stages.parquet").is_file()
    assert (out_dir / "colocation_report.json").is_file()

    # Also verify `iprof colocate <config> --json` CLI path
    cli_cfg_path = tmp_path / "cli_coloc.toml"
    cli_out = tmp_path / "cli_coloc_out"
    cli_cfg_path.write_text(
        f'output_dir = "{cli_out.as_posix()}"\n'
        'sharing_mode = "time_slicing"\n'
        'tier = 0\n'
        '[tenant_a]\n'
        'tenant_id = "a"\nworkload = "base_llm"\nrepetitions = 2\nfocus_stage = "decode"\n'
        '[tenant_a.params]\nbackend = "synthetic"\nprompt_len = 64\ndecode_tokens = 8\n'
        '[tenant_b]\n'
        'tenant_id = "b"\nworkload = "multimodal"\nrepetitions = 2\nfocus_stage = "media_decode"\n'
        '[tenant_b.params]\nbackend = "synthetic"\nnum_frames = 2\ntokens_per_frame = 8\ndecode_tokens = 8\n',
        encoding="utf-8",
    )
    assert cli_main(["colocate", str(cli_cfg_path), "--json"]) == 0
    parsed = json.loads(capsys.readouterr().out)
    assert parsed["sharing_mode"] == "time_slicing"
    assert parsed["tenant_a"]["tenant_id"] == "a"
    assert parsed["tenant_b"]["tenant_id"] == "b"
