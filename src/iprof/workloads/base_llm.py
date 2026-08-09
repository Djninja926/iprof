"""
Base LLM control workload plugin (Design Doc Section 5.1, M3).

Reproduces the ~62x per-token latency gap between compute-bound prefill
(~86% GEMM) and memory-bandwidth-bound decode (~93% GEMV) in Phi-2
(`microsoft/phi-2`) inference on NVIDIA T4s (and portable to A100 / AMD MI300X).

Supports three execution backends via the `backend` knob:
  - `vllm`: vLLM engine with `enable_chunked_prefill=False` so prefill and
    decode execute as separate passes rather than being fused together. When
    `vllm_profiler_dir` (or `VLLM_TORCH_PROFILER_DIR`) is configured, triggers
    vLLM's built-in profiler and ingests the worker Chrome trace directly into
    `iprof`'s parser (`ingest_external_trace`).
  - `hf`: Single-process PyTorch + HuggingFace `transformers` with explicit
    KV cache (`use_cache=True`). Ideal for clean in-process Tier 1 CUPTI
    tracing because `torch.profiler` runs in the exact same process as the model.
  - `synthetic`: Deterministic CPU-safe simulation backend using Phi-2 dimensions
    for local Windows/CI tests without downloading model weights.

Stages declared (Section 5.1):
  1. `model_load` (OFFLINE): storage read, PCIe H2D, host RAM
  2. `tokenize` (ONLINE): CPU single-thread
  3. `prefill` (ONLINE): GPU compute (tensor cores, GEMM)
  4. `decode` (ONLINE): GPU memory bandwidth (GEMV, KV cache reads)
  5. `detokenize` (ONLINE): CPU single-thread
"""

from __future__ import annotations

import os
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, ClassVar, Optional, Sequence

from ..analysis import PHI2_DIMS, summarize_kernels_by_stage
from ..collectors import ingest_external_trace
from ..core.runner import Run
from ..core.types import KernelRecord, Phase, StageRecord
from .base import KnobSpec, StageSpec, WorkloadPlugin


def _kv_cache_bytes_from_past(past_key_values: Any) -> Optional[int]:
    """Compute exact byte footprint of a PyTorch/HF `past_key_values` structure."""
    if past_key_values is None:
        return None
    total = 0
    seen = False
    # Support both legacy tuple[(k, v), ...] and HF DynamicCache (key_cache / value_cache).
    key_cache = getattr(past_key_values, "key_cache", None)
    val_cache = getattr(past_key_values, "value_cache", None)
    if key_cache is not None and val_cache is not None:
        for t in (*key_cache, *val_cache):
            if hasattr(t, "nelement") and hasattr(t, "element_size"):
                total += int(t.nelement()) * int(t.element_size())
                seen = True
        return total if seen else None

    try:
        for layer_pair in past_key_values:
            for t in layer_pair:
                if hasattr(t, "nelement") and hasattr(t, "element_size"):
                    total += int(t.nelement()) * int(t.element_size())
                    seen = True
    except TypeError:
        return None
    return total if seen else None


def _build_synthetic_prompt(target_tokens: int) -> str:
    """Build a deterministic prompt string roughly `target_tokens` words long."""
    unit = "The quick brown fox analyzes transformer GPU memory bandwidth and tensor cores. "
    repeats = max(1, (target_tokens // 12) + 2)
    return (unit * repeats).strip()


@dataclass(frozen=True)
class PrefillDecodeSummary:
    """Control-workload comparison between prefill and decode stages."""
    prefill_ms_per_token: Optional[float]
    decode_ms_per_token: Optional[float]
    per_token_gap_ratio: Optional[float]       # decode_ms_per_token / prefill_ms_per_token
    prefill_gemm_share: Optional[float]
    decode_gemv_share: Optional[float]
    prefill_j_per_token: Optional[float]
    decode_j_per_token: Optional[float]


def summarize_prefill_vs_decode(
    stages: Sequence[StageRecord],
    kernels: Sequence[KernelRecord] = (),
) -> PrefillDecodeSummary:
    """Compute per-token latency gap (~62x), energy/token, and GEMM vs. GEMV shares."""
    prefills = [r for r in stages if r.stage == "prefill"]
    decodes = [r for r in stages if r.stage == "decode"]

    def _ms_per_tok(recs: list[StageRecord], token_attr: str) -> Optional[float]:
        vals: list[float] = []
        for r in recs:
            b = max(1, r.batch_size or 1)
            toks = getattr(r, token_attr)
            if toks and toks > 0 and r.wall_time_s > 0:
                vals.append((r.wall_time_s * 1000.0) / (b * toks))
        return (sum(vals) / len(vals)) if vals else None

    def _j_per_tok(recs: list[StageRecord], token_attr: str) -> Optional[float]:
        vals: list[float] = []
        for r in recs:
            b = max(1, r.batch_size or 1)
            toks = getattr(r, token_attr)
            if toks and toks > 0 and r.gpu_energy_j is not None:
                vals.append(r.gpu_energy_j / (b * toks))
        return (sum(vals) / len(vals)) if vals else None

    pre_ms = _ms_per_tok(prefills, "input_tokens")
    dec_ms = _ms_per_tok(decodes, "output_tokens")
    ratio = (dec_ms / pre_ms) if (pre_ms and dec_ms and pre_ms > 0) else None

    pre_j = _j_per_tok(prefills, "input_tokens")
    dec_j = _j_per_tok(decodes, "output_tokens")

    pre_gemm: Optional[float] = None
    dec_gemv: Optional[float] = None
    if kernels:
        by_stage = summarize_kernels_by_stage(kernels)
        if "prefill" in by_stage and by_stage["prefill"].total_duration_us > 0:
            pre_gemm = by_stage["prefill"].share_by_class.get("gemm")
        if "decode" in by_stage and by_stage["decode"].total_duration_us > 0:
            dec_gemv = by_stage["decode"].share_by_class.get("gemv")

    return PrefillDecodeSummary(
        prefill_ms_per_token=pre_ms,
        decode_ms_per_token=dec_ms,
        per_token_gap_ratio=ratio,
        prefill_gemm_share=pre_gemm,
        decode_gemv_share=dec_gemv,
        prefill_j_per_token=pre_j,
        decode_j_per_token=dec_j,
    )


class BaseLlmPlugin(WorkloadPlugin):
    """Phi-2 / decoder-only LLM control workload supporting vLLM, HF, and synthetic modes."""

    name: ClassVar[str] = "base_llm"
    description: ClassVar[str] = (
        "Base LLM control workload (Phi-2 prefill vs. decode via vLLM, HF PyTorch, or synthetic)."
    )

    def __init__(self) -> None:
        self._config: dict[str, Any] = {}
        self._backend: str = "synthetic"
        self._model: Any = None
        self._tokenizer: Any = None
        self._llm: Any = None
        self._device: str = "cpu"

    def declare_stages(self) -> list[StageSpec]:
        return [
            StageSpec("model_load", Phase.OFFLINE, "storage_and_pcie", "Load weights into memory/GPU"),
            StageSpec("tokenize", Phase.ONLINE, "cpu", "Encode prompts into token IDs"),
            StageSpec("prefill", Phase.ONLINE, "gpu_compute", "Parallel prompt pass (GEMM-dominated)"),
            StageSpec("decode", Phase.ONLINE, "gpu_mem_bw", "Autoregressive KV-cache steps (GEMV-dominated)"),
            StageSpec("detokenize", Phase.ONLINE, "cpu", "Decode output token IDs to text"),
        ]

    def config_space(self) -> list[KnobSpec]:
        return [
            KnobSpec("model", "str", default="microsoft/phi-2"),
            KnobSpec("backend", "str", default="hf", choices=("vllm", "hf", "synthetic")),
            KnobSpec("dtype", "str", default="float16", choices=("float16", "bfloat16", "float32")),
            KnobSpec("batch_size", "int", default=1, min_value=1, max_value=256),
            KnobSpec("prompt_len", "int", default=512, min_value=8, max_value=32768),
            KnobSpec("decode_tokens", "int", default=64, min_value=1, max_value=4096),
            KnobSpec("gpu_memory_utilization", "float", default=0.85, min_value=0.1, max_value=0.98),
            KnobSpec("vllm_profiler_dir", "str", default=""),
            KnobSpec("trust_remote_code", "bool", default=False),
            KnobSpec("warmup_reps", "int", default=1, min_value=0, max_value=10),
            KnobSpec("enforce_eager", "bool", default=False),
            KnobSpec("max_model_len", "int", default=2048, min_value=128, max_value=32768),
        ]

    def make_request_batch(self, config: dict[str, Any]) -> dict[str, Any]:
        batch_size = int(config["batch_size"])
        prompt_len = int(config["prompt_len"])
        prompt = _build_synthetic_prompt(prompt_len)
        return {
            "prompts": [prompt for _ in range(batch_size)],
            "batch_size": batch_size,
            "prompt_len": prompt_len,
            "decode_tokens": int(config["decode_tokens"]),
        }

    # ---- setup (instrumented offline model_load stage) ----

    def setup(self, config: dict[str, Any], run: Run) -> None:
        self._config = dict(config)
        self._backend = str(config["backend"])

        if self._backend == "synthetic":
            with run.stage("model_load", phase=Phase.OFFLINE) as rec:
                rec.metadata["model"] = config["model"]
                rec.metadata["backend"] = "synthetic"
                rec.metadata["d_model"] = PHI2_DIMS.d_model
                rec.metadata["n_layers"] = PHI2_DIMS.n_layers
                _ = bytearray(4 * 1024 * 1024)
            return

        if self._backend == "hf":
            self._setup_hf(config, run)
            return

        if self._backend == "vllm":
            self._setup_vllm(config, run)
            return

        raise ValueError(f"unsupported backend: {self._backend!r}")

    def _setup_hf(self, config: dict[str, Any], run: Run) -> None:
        import torch  # noqa: PLC0415
        from transformers import AutoModelForCausalLM, AutoTokenizer  # noqa: PLC0415

        dtype_map = {
            "float16": torch.float16,
            "bfloat16": torch.bfloat16,
            "float32": torch.float32,
        }
        torch_dtype = dtype_map[config["dtype"]]
        self._device = "cuda" if torch.cuda.is_available() else "cpu"

        with run.stage("model_load", phase=Phase.OFFLINE) as rec:
            rec.metadata["model"] = config["model"]
            rec.metadata["backend"] = "hf"
            rec.metadata["dtype"] = config["dtype"]
            self._tokenizer = AutoTokenizer.from_pretrained(
                config["model"],
                trust_remote_code=bool(config["trust_remote_code"]),
            )
            if self._tokenizer.pad_token is None:
                self._tokenizer.pad_token = self._tokenizer.eos_token
            try:
                self._model = AutoModelForCausalLM.from_pretrained(
                    config["model"],
                    dtype=torch_dtype,
                    trust_remote_code=bool(config["trust_remote_code"]),
                ).to(self._device)
            except TypeError:
                self._model = AutoModelForCausalLM.from_pretrained(
                    config["model"],
                    torch_dtype=torch_dtype,
                    trust_remote_code=bool(config["trust_remote_code"]),
                ).to(self._device)
            self._model.eval()
            if self._device == "cuda":
                torch.cuda.synchronize()

        # Untimed warmup pass(es) outside profiled stages so cold cuBLAS/JIT
        # initialization never inflates rep 0 of prefill.
        warmup_reps = int(config.get("warmup_reps", 1))
        if warmup_reps > 0 and self._device == "cuda":
            warm_ids = torch.ones((1, min(32, int(config["prompt_len"]))), dtype=torch.long, device=self._device)
            with torch.no_grad():
                for _ in range(warmup_reps):
                    out = self._model(input_ids=warm_ids, use_cache=True)
                    nxt = torch.argmax(out.logits[:, -1, :], dim=-1, keepdim=True)
                    _ = self._model(input_ids=nxt, past_key_values=out.past_key_values, use_cache=True)
                torch.cuda.synchronize()

    def _setup_vllm(self, config: dict[str, Any], run: Run) -> None:
        # Force `spawn` for vLLM worker processes because iprof's capability probe
        # and memory collectors may have already initialized CUDA in the parent
        # process (where `fork` fails with "Cannot re-initialize CUDA in forked subprocess").
        os.environ.setdefault("VLLM_WORKER_MULTIPROC_METHOD", "spawn")

        # Must be set before vLLM creates its worker process if profiling is enabled.
        prof_dir = str(config.get("vllm_profiler_dir") or "").strip()
        if prof_dir:
            Path(prof_dir).mkdir(parents=True, exist_ok=True)
            os.environ["VLLM_TORCH_PROFILER_DIR"] = prof_dir

        from vllm import LLM  # noqa: PLC0415

        with run.stage("model_load", phase=Phase.OFFLINE) as rec:
            rec.metadata["model"] = config["model"]
            rec.metadata["backend"] = "vllm"
            rec.metadata["enable_chunked_prefill"] = False
            rec.metadata["enable_prefix_caching"] = False
            rec.metadata["enforce_eager"] = bool(config.get("enforce_eager", False))
            self._llm = LLM(
                model=config["model"],
                dtype=config["dtype"],
                gpu_memory_utilization=float(config["gpu_memory_utilization"]),
                enable_chunked_prefill=False,
                enable_prefix_caching=False,
                enforce_eager=bool(config.get("enforce_eager", False)),
                max_model_len=int(config.get("max_model_len", 2048)),
                trust_remote_code=bool(config["trust_remote_code"]),
            )
            self._tokenizer = self._llm.get_tokenizer()

    # ---- run (online stages) ----

    def run(self, request_batch: Any, run: Run) -> Any:
        if self._backend == "synthetic":
            return self._run_synthetic(request_batch, run)
        if self._backend == "hf":
            return self._run_hf(request_batch, run)
        if self._backend == "vllm":
            return self._run_vllm(request_batch, run)
        raise ValueError(f"unsupported backend: {self._backend!r}")

    def _run_synthetic(self, batch: dict[str, Any], run: Run) -> dict[str, Any]:
        prompts: list[str] = batch["prompts"]
        b = int(batch["batch_size"])
        prompt_len = int(batch["prompt_len"])
        decode_tokens = int(batch["decode_tokens"])

        with run.stage("tokenize", phase=Phase.ONLINE) as rec:
            rec.batch_size = b
            rec.input_tokens = prompt_len
            token_ids = [[i % 50000 for i in range(prompt_len)] for _ in prompts]

        with run.stage("prefill", phase=Phase.ONLINE) as rec:
            rec.batch_size = b
            rec.input_tokens = prompt_len
            rec.output_tokens = 1
            rec.gpu_kv_cache_bytes = (
                2 * PHI2_DIMS.n_layers * b * prompt_len * PHI2_DIMS.d_kv * PHI2_DIMS.dtype_bytes
            )
            rec.metadata["backend"] = "synthetic"
            # Brief deterministic CPU work representing prefill pass
            time.sleep(0.004)

        with run.stage("decode", phase=Phase.ONLINE) as rec:
            rec.batch_size = b
            rec.input_tokens = prompt_len
            rec.output_tokens = decode_tokens
            rec.gpu_kv_cache_bytes = (
                2
                * PHI2_DIMS.n_layers
                * b
                * (prompt_len + decode_tokens)
                * PHI2_DIMS.d_kv
                * PHI2_DIMS.dtype_bytes
            )
            rec.metadata["backend"] = "synthetic"
            # Proportionally longer simulated decode work so gap ratio is observable
            time.sleep(0.012)
            gen_ids = [[(i + 1) % 50000 for i in range(decode_tokens)] for _ in token_ids]

        with run.stage("detokenize", phase=Phase.ONLINE) as rec:
            rec.batch_size = b
            rec.output_tokens = decode_tokens
            texts = [" ".join(str(t) for t in seq[:8]) for seq in gen_ids]

        return {"texts": texts}

    def _run_hf(self, batch: dict[str, Any], run: Run) -> dict[str, Any]:
        import torch  # noqa: PLC0415

        prompts: list[str] = batch["prompts"]
        b = len(prompts)
        prompt_len = int(batch["prompt_len"])
        decode_tokens = int(batch["decode_tokens"])

        with run.stage("tokenize", phase=Phase.ONLINE) as rec:
            rec.batch_size = b
            enc = self._tokenizer(
                prompts,
                return_tensors="pt",
                padding="max_length",
                truncation=True,
                max_length=prompt_len,
            )
            input_ids = enc["input_ids"].to(self._device)
            actual_prompt_len = int(input_ids.shape[1])
            rec.input_tokens = actual_prompt_len

        with torch.no_grad():
            with run.stage("prefill", phase=Phase.ONLINE) as rec:
                rec.batch_size = b
                rec.input_tokens = actual_prompt_len
                rec.output_tokens = 1
                out = self._model(input_ids=input_ids, use_cache=True)
                past_kv = out.past_key_values
                next_token = torch.argmax(out.logits[:, -1, :], dim=-1, keepdim=True)
                if self._device == "cuda":
                    torch.cuda.synchronize()
                rec.gpu_kv_cache_bytes = _kv_cache_bytes_from_past(past_kv)

            generated = [next_token]
            with run.stage("decode", phase=Phase.ONLINE) as rec:
                rec.batch_size = b
                rec.input_tokens = actual_prompt_len
                rec.output_tokens = decode_tokens
                cur_token = next_token
                for _ in range(max(0, decode_tokens - 1)):
                    step_out = self._model(
                        input_ids=cur_token,
                        past_key_values=past_kv,
                        use_cache=True,
                    )
                    past_kv = step_out.past_key_values
                    cur_token = torch.argmax(step_out.logits[:, -1, :], dim=-1, keepdim=True)
                    generated.append(cur_token)
                if self._device == "cuda":
                    torch.cuda.synchronize()
                rec.gpu_kv_cache_bytes = _kv_cache_bytes_from_past(past_kv)

        gen_ids = torch.cat(generated, dim=-1).cpu()
        with run.stage("detokenize", phase=Phase.ONLINE) as rec:
            rec.batch_size = b
            rec.output_tokens = int(gen_ids.shape[1])
            texts = self._tokenizer.batch_decode(gen_ids, skip_special_tokens=True)

        return {"texts": texts}

    def _run_vllm(self, batch: dict[str, Any], run: Run) -> dict[str, Any]:
        from vllm import SamplingParams  # noqa: PLC0415

        prompts: list[str] = batch["prompts"]
        b = len(prompts)
        prompt_len = int(batch["prompt_len"])
        decode_tokens = int(batch["decode_tokens"])
        prof_dir = str(self._config.get("vllm_profiler_dir") or "").strip()

        with run.stage("tokenize", phase=Phase.ONLINE) as rec:
            rec.batch_size = b
            token_ids = [
                self._tokenizer.encode(p)[:prompt_len] for p in prompts
            ]
            actual_prompt_len = len(token_ids[0]) if token_ids else prompt_len
            rec.input_tokens = actual_prompt_len
            prompt_inputs = [{"prompt_token_ids": ids} for ids in token_ids]

        # Explicit prefill pass (max_tokens=1, chunked prefill disabled)
        sp_prefill = SamplingParams(temperature=0.0, max_tokens=1, ignore_eos=True)
        with run.stage("prefill", phase=Phase.ONLINE) as rec:
            rec.batch_size = b
            rec.input_tokens = actual_prompt_len
            rec.output_tokens = 1
            if prof_dir and hasattr(self._llm, "start_profile"):
                self._llm.start_profile()
            _ = self._llm.generate(prompt_inputs, sp_prefill, use_tqdm=False)
            if prof_dir and hasattr(self._llm, "stop_profile"):
                self._llm.stop_profile()
        prefill_wall_s = run.records[-1].wall_time_s

        # Explicit decode pass (max_tokens=decode_tokens + 1; subtract prefill in metadata)
        sp_decode = SamplingParams(
            temperature=0.0,
            max_tokens=decode_tokens + 1,
            ignore_eos=True,
        )
        with run.stage("decode", phase=Phase.ONLINE) as rec:
            rec.batch_size = b
            rec.input_tokens = actual_prompt_len
            rec.output_tokens = decode_tokens
            if prof_dir and hasattr(self._llm, "start_profile"):
                self._llm.start_profile()
            outputs = self._llm.generate(prompt_inputs, sp_decode, use_tqdm=False)
            if prof_dir and hasattr(self._llm, "stop_profile"):
                self._llm.stop_profile()
            rec.metadata["vllm_prefill_subtracted_s"] = prefill_wall_s

        # If vLLM wrote worker Chrome traces, ingest the latest trace into run's child tables.
        if prof_dir:
            trace_files = sorted(
                Path(prof_dir).glob("*.json*"),
                key=lambda p: p.stat().st_mtime,
            )
            if trace_files:
                parsed = ingest_external_trace(
                    trace_files[-1],
                    run_id=run.ctx.run_id,
                    config_id=run.ctx.config_id,
                    workload=run.ctx.workload,
                    stage="decode",
                    repetition=run.records[-1].repetition,
                    tier=run.ctx.tier,
                    stage_records=[run.records[-1]],
                )
                run.kernels.extend(parsed.kernels)
                run.transfers.extend(parsed.transfers)
                run.gaps.extend(parsed.gaps)

        with run.stage("detokenize", phase=Phase.ONLINE) as rec:
            rec.batch_size = b
            rec.output_tokens = decode_tokens
            texts = [o.outputs[0].text for o in outputs]

        return {"texts": texts}

    def teardown(self) -> None:
        self._model = None
        self._llm = None
        self._tokenizer = None
