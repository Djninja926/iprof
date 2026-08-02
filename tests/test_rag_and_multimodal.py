"""
Phase 7 (M4 + M5 + M6) unit tests: RAG offline+online stage decomposition,
all 4 RAGO paradigm TOML configs, M5 sweep expansion, and the single-file
Multimodal LLM plugin passing the zero-harness-edit modularity gate.

All tests run cleanly on CPU-only Windows or Linux machines.
"""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path

from iprof.collectors import PsutilProcessCollector
from iprof.core.config import expand_sweep_cells, load_sweep_config
from iprof.core.probe import ProbeResult
from iprof.core.sweep import run_sweep
from iprof.core.types import Capability, Phase, Tier
from iprof.schema import read_stages
from iprof.workloads import discover_plugins, load_plugin


def test_all_three_workload_plugins_auto_discovered():
    plugins = discover_plugins()
    assert {"base_llm", "rag", "multimodal"} <= set(plugins.keys())


def test_rag_all_four_rago_paradigms_emit_expected_stages(tmp_path: Path):
    """Run all 4 RAGO paradigms via the single `rag` plugin using synthetic backend
    and verify each paradigm activates the right stage subset."""
    probe = ProbeResult(available={Capability.PSUTIL}, reasons={})

    paradigm_cases = [
        (
            "configs/rag_hyperscale.toml",
            {"doc_parse", "chunk", "corpus_embed", "index_build", "index_persist",
             "query_embed", "vector_search", "retrieve_external", "prompt_build",
             "prefill", "decode", "detokenize"},
            {"query_rewrite", "rerank", "retrieve_local"},
        ),
        (
            "configs/rag_long_context.toml",
            {"doc_parse", "chunk", "corpus_embed", "index_build", "index_persist",
             "query_embed", "vector_search", "retrieve_local", "prompt_build",
             "prefill", "decode", "detokenize"},
            {"query_rewrite", "rerank", "retrieve_external"},
        ),
        (
            "configs/rag_iterative.toml",
            {"doc_parse", "chunk", "corpus_embed", "index_build", "index_persist",
             "query_rewrite", "query_embed", "vector_search", "retrieve_external",
             "prompt_build", "prefill", "decode", "detokenize"},
            {"rerank", "retrieve_local"},
        ),
        (
            "configs/rag_rewrite_rerank.toml",
            {"doc_parse", "chunk", "corpus_embed", "index_build", "index_persist",
             "query_rewrite", "query_embed", "vector_search", "retrieve_local",
             "rerank", "prompt_build", "prefill", "decode", "detokenize"},
            {"retrieve_external"},
        ),
    ]

    for cfg_file, expected_present, expected_absent in paradigm_cases:
        raw_cfg = load_sweep_config(cfg_file)
        # Override to tiny CPU-fast synthetic params for CI test while preserving paradigm switches.
        small_params = dict(raw_cfg.base_params)
        small_params.update({
            "backend": "synthetic",
            "corpus_docs": 12,
            "index_size": 32,
            "embed_dim": 32,
            "external_rtt_ms": 5.0,
            "decode_tokens": 8,
            "context_len": 128,
            "candidate_count": 8,
            "top_k": 4,
        })
        cfg = replace(
            raw_cfg,
            output_dir=str(tmp_path / Path(cfg_file).stem),
            tiers=(Tier.TIER_0,),
            repetitions=1,
            base_params=small_params,
            sweep_axes={"batch_size": [1]},
        )

        summary = run_sweep(
            cfg,
            probe=probe,
            collectors_override=[PsutilProcessCollector],
        )
        assert summary.failed == 0 and summary.executed == 1

        stages = read_stages(summary.cell_dirs[0] / "stages.parquet")
        seen_names = {r.stage for r in stages}
        assert expected_present <= seen_names, f"{cfg_file} missing {expected_present - seen_names}"
        assert seen_names.isdisjoint(expected_absent), f"{cfg_file} unexpectedly ran {seen_names & expected_absent}"

        # Verify iterative paradigm executes 3 hops of query_rewrite/vector_search
        if cfg_file.endswith("rag_iterative.toml"):
            rewrite_rows = [r for r in stages if r.stage == "query_rewrite"]
            assert len(rewrite_rows) == 3

        # Verify external retrieval records positive net_blocked_time_s via measure_net_blocked
        if "retrieve_external" in expected_present:
            ext_rows = [r for r in stages if r.stage == "retrieve_external"]
            assert all(r.net_blocked_time_s is not None and r.net_blocked_time_s > 0 for r in ext_rows)


def test_rag_m5_sweep_config_expands_full_grid():
    cfg = load_sweep_config("configs/rag_sweep_m5.toml")
    cells = expand_sweep_cells(cfg)
    # 4 batch_sizes x 2 index_devices x 2 index_sizes x 2 context_lens x 2 candidate_counts = 64 cells
    assert len(cells) == 64
    assert cfg.tiers == (Tier.TIER_0, Tier.TIER_1)


def test_multimodal_single_file_plugin_modularity_gate_and_pinned_vs_pageable(tmp_path: Path):
    """Verify MultimodalLlmPlugin runs end-to-end via standard discovery & sweep runner."""
    plugin = load_plugin("multimodal")
    declared = [s.name for s in plugin.declare_stages()]
    assert declared == [
        "model_load",
        "media_decode",
        "preprocess",
        "vision_encode",
        "project",
        "prefill",
        "decode",
    ]
    assert plugin.declare_stages()[1].expected_primary_resource == "gpu_fixed_fn"

    raw_cfg = load_sweep_config("configs/multimodal_nvdec.toml")
    small_params = dict(raw_cfg.base_params)
    small_params.update({"backend": "synthetic", "num_frames": 4, "tokens_per_frame": 16, "decode_tokens": 8})
    cfg = replace(
        raw_cfg,
        output_dir=str(tmp_path / "mm_runs"),
        tiers=(Tier.TIER_0,),
        repetitions=1,
        base_params=small_params,
        sweep_axes={"batch_size": [1], "use_pinned_memory": [True, False]},
    )

    probe = ProbeResult(available={Capability.PSUTIL}, reasons={})
    summary = run_sweep(cfg, probe=probe, collectors_override=[PsutilProcessCollector])
    assert (summary.total, summary.executed, summary.failed) == (2, 2, 0)

    pinned_seen: list[int | None] = []
    for cdir in summary.cell_dirs:
        stages = read_stages(cdir / "stages.parquet")
        assert {s.stage for s in stages} == set(declared)
        offline = [s for s in stages if s.phase is Phase.OFFLINE]
        assert [s.stage for s in offline] == ["model_load"]
        prefill = [s for s in stages if s.stage == "prefill"][0]
        # 4 frames * 16 tokens_per_frame + 64 text_tokens = 128 total prompt tokens
        assert prefill.input_tokens == 128
        preproc = [s for s in stages if s.stage == "preprocess"][0]
        pinned_seen.append(preproc.host_pinned_bytes)

    # One cell used pinned memory (>0 bytes), the other used pageable (None).
    assert any(p is not None and p > 0 for p in pinned_seen)
    assert any(p is None for p in pinned_seen)
