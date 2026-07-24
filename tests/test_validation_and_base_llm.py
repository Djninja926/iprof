"""
Phase 6 (M2 + M3) unit tests: synthetic validation suite math & runner,
BaseLlmPlugin auto-discovery, Phi-2 synthetic sweep, and ~62x prefill/decode
+ ~86% GEMM / ~93% GEMV summary checks.

All tests run cleanly on CPU-only Windows or Linux machines.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from iprof.analysis import GPU_SPECS, AnalyticalEstimate
from iprof.core.cli import main as cli_main
from iprof.core.config import load_sweep_config
from iprof.core.sweep import run_sweep
from iprof.core.types import KernelRecord, Phase, StageRecord, Tier
from iprof.schema import read_stages
from iprof.validation import (
    evaluate_energy_agreement,
    evaluate_roofline_separation,
    evaluate_timing_accuracy,
    run_validation_suite,
    trapezoidal_integrate_watts,
)
from iprof.workloads import discover_plugins, load_plugin
from iprof.workloads.base_llm import summarize_prefill_vs_decode


# ---------------------------------------------------------------------------
# 1. Section 10 validation math helpers
# ---------------------------------------------------------------------------

def test_trapezoidal_watts_integration_and_energy_agreement():
    # Steady 70 W for 2.0 seconds -> exact 140.0 J
    pts = [
        (0, 70.0),
        (1_000_000_000, 70.0),
        (2_000_000_000, 70.0),
    ]
    integrated = trapezoidal_integrate_watts(pts)
    assert integrated == pytest.approx(140.0)

    c_pass = evaluate_energy_agreement(counter_j=142.0, integrated_j=integrated, rel_tol=0.10)
    assert c_pass.status == "PASS"

    c_fail = evaluate_energy_agreement(counter_j=200.0, integrated_j=integrated, rel_tol=0.10)
    assert c_fail.status == "FAIL"

    c_skip = evaluate_energy_agreement(counter_j=None, integrated_j=integrated)
    assert c_skip.status == "SKIP"


def test_roofline_separation_and_timing_accuracy_gates():
    t4 = GPU_SPECS["t4"]
    gemm_rec = StageRecord("r", "c", "val", "gemm", Phase.ONLINE, 0, Tier.TIER_0, 0, 100, 0.04)
    gemm_est = AnalyticalEstimate("prefill", flops=1.8e12, dram_bytes=3.0e9, arithmetic_intensity=600.0, kv_cache_bytes=0)

    d2d_rec = StageRecord("r", "c", "val", "d2d", Phase.ONLINE, 0, Tier.TIER_0, 0, 100, 0.04)
    d2d_est = AnalyticalEstimate("decode", flops=2.5e9, dram_bytes=1.0e10, arithmetic_intensity=0.25, kv_cache_bytes=0)

    c_sep = evaluate_roofline_separation(gemm_rec, gemm_est, d2d_rec, d2d_est, t4)
    assert c_sep.status == "PASS"

    # Timing check within 5% passes; 30% discrepancy fails
    assert evaluate_timing_accuracy(0.102, 0.100).status == "PASS"
    assert evaluate_timing_accuracy(0.130, 0.100).status == "FAIL"


def test_validation_suite_runs_cleanly_on_cpu_and_cli_json(tmp_path: Path, capsys: pytest.CaptureFixture[str]):
    report = run_validation_suite(output_dir=tmp_path / "val_out")
    assert report.passed is True
    names = {c.name: c.status for c in report.checks}
    assert names["cpu_baseline"] == "PASS"
    assert report.tier0_overhead_pct is not None

    assert cli_main(["validate", "--json"]) == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["passed"] is True


# ---------------------------------------------------------------------------
# 2. BaseLlmPlugin discovery, synthetic sweep, and ~62x prefill/decode summary
# ---------------------------------------------------------------------------

def test_base_llm_plugin_auto_discovered_and_runs_synthetic_sweep(tmp_path: Path):
    plugins = discover_plugins()
    assert "base_llm" in plugins

    plugin = load_plugin("base_llm")
    stage_names = [s.name for s in plugin.declare_stages()]
    assert stage_names == ["model_load", "tokenize", "prefill", "decode", "detokenize"]

    cfg_path = Path("configs/phi2_synthetic.toml")
    assert cfg_path.is_file()
    cfg = load_sweep_config(cfg_path)
    # Redirect output to tmp_path so tests never pollute repo workspace
    from dataclasses import replace
    cfg_tmp = replace(cfg, output_dir=str(tmp_path / "phi2_synth"))

    summary = run_sweep(cfg_tmp)
    assert summary.failed == 0
    assert summary.executed == 2

    stages = read_stages(summary.cell_dirs[0] / "stages.parquet")
    # 1 offline model_load + 2 reps x 4 online stages = 9 StageRecords
    assert len(stages) == 9
    prefill = [s for s in stages if s.stage == "prefill"][0]
    decode = [s for s in stages if s.stage == "decode"][0]
    assert prefill.input_tokens == 256
    assert decode.output_tokens == 32
    assert prefill.gpu_kv_cache_bytes is not None and prefill.gpu_kv_cache_bytes > 0
    assert decode.gpu_kv_cache_bytes is not None and decode.gpu_kv_cache_bytes > prefill.gpu_kv_cache_bytes


def test_summarize_prefill_vs_decode_computes_62x_gap_and_gemm_gemv_shares():
    # Synthetic Phi-2 T4 numbers: prefill 512 tokens in 140 ms (0.273 ms/tok),
    # decode 64 tokens in 1088 ms (17.0 ms/tok) -> 17.0 / 0.2734 = 62.2x gap!
    stages = [
        StageRecord(
            "r", "c", "base_llm", "prefill", Phase.ONLINE, 0, Tier.TIER_0,
            0, 140_000_000, 0.140,
            batch_size=1, input_tokens=512, output_tokens=1, gpu_energy_j=9.1,
        ),
        StageRecord(
            "r", "c", "base_llm", "decode", Phase.ONLINE, 0, Tier.TIER_0,
            140_000_000, 1_228_000_000, 1.088,
            batch_size=1, input_tokens=512, output_tokens=64, gpu_energy_j=54.4,
        ),
    ]
    kernels = [
        KernelRecord("r", "c", "base_llm", "prefill", 0, Tier.TIER_1, "turing_fp16_s1688gemm", 0, 1, 860.0),
        KernelRecord("r", "c", "base_llm", "prefill", 0, Tier.TIER_1, "flash_fwd_kernel", 0, 1, 140.0),
        KernelRecord("r", "c", "base_llm", "decode", 0, Tier.TIER_1, "cutlass_gemv_fp16", 0, 1, 930.0),
        KernelRecord("r", "c", "base_llm", "decode", 0, Tier.TIER_1, "paged_attention_v1", 0, 1, 70.0),
    ]
    summary = summarize_prefill_vs_decode(stages, kernels)
    assert summary.prefill_ms_per_token == pytest.approx(140.0 / 512.0)
    assert summary.decode_ms_per_token == pytest.approx(1088.0 / 64.0)
    assert summary.per_token_gap_ratio == pytest.approx(62.17, rel=0.01)
    assert summary.prefill_gemm_share == pytest.approx(0.86)
    assert summary.decode_gemv_share == pytest.approx(0.93)
    assert summary.prefill_j_per_token == pytest.approx(9.1 / 512.0)
    assert summary.decode_j_per_token == pytest.approx(54.4 / 64.0)


def test_phi2_gpu_configs_parse_cleanly():
    for path in ("configs/phi2_vllm_t4.toml", "configs/phi2_hf_t4.toml"):
        cfg = load_sweep_config(path)
        assert cfg.workload == "base_llm"
        assert cfg.base_params["model"] == "microsoft/phi-2"
