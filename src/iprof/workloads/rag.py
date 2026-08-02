"""
RAG serving pipeline workload plugin (Design Doc Section 5.2, M4 & M5).

Implements the full offline + online stage decomposition:
  Offline:
    1. `doc_parse`      : read and parse raw corpus documents from disk
    2. `chunk`          : split documents into overlapping chunks
    3. `corpus_embed`   : batched dense embedding over the corpus
    4. `index_build`    : construct ANN / flat vector index (CPU or GPU)
    5. `index_persist`  : write index + chunk store to disk (storage write)
  Online (configured per RAGO paradigm):
    6. `query_rewrite`     : optional LLM rewrite (rewrite_rerank / iterative)
    7. `query_embed`       : embed incoming query batch (batch-1 launch test, H2)
    8. `vector_search`     : ANN search on CPU or GPU (crossover test, H3)
    9. `retrieve_local`    : local storage chunk read (page cache test)
   10. `retrieve_external` : external vector DB RPC wrapped in `measure_net_blocked`
   11. `rerank`            : optional cross-encoder scoring over `candidate_count`
   12. `prompt_build`      : assemble RAG prompt up to `context_len`
   13. `prefill`           : LLM prefill over retrieved context
   14. `decode`            : autoregressive LLM decode
   15. `detokenize`        : decode output token IDs

All four RAGO paradigms (hyperscale, long_context, iterative, rewrite_rerank)
are expressed purely as TOML configurations over this single plugin.
"""

from __future__ import annotations

import json
import math
import struct
import tempfile
import time
from pathlib import Path
from typing import Any, ClassVar, Optional

from ..collectors.network import measure_net_blocked
from ..core.runner import Run
from ..core.types import Phase
from .base import KnobSpec, StageSpec, WorkloadPlugin


def _deterministic_vec(seed_int: int, dim: int) -> list[float]:
    """Fast deterministic unit-ish vector without requiring numpy on CPU-only runs."""
    raw = [math.sin((seed_int + 1) * (i + 1) * 0.013) for i in range(dim)]
    norm = math.sqrt(sum(x * x for x in raw)) or 1.0
    return [x / norm for x in raw]


def _dot(a: list[float], b: list[float]) -> float:
    return sum(x * y for x, y in zip(a, b))


class RagWorkloadPlugin(WorkloadPlugin):
    """Full offline + online RAG pipeline supporting all four RAGO paradigms."""

    name: ClassVar[str] = "rag"
    description: ClassVar[str] = (
        "RAG pipeline with offline index build + online stages and all 4 RAGO paradigms."
    )

    def __init__(self) -> None:
        self._config: dict[str, Any] = {}
        self._backend: str = "synthetic"
        self._work_dir: Optional[Path] = None
        self._owned_tmp: Optional[tempfile.TemporaryDirectory[str]] = None
        self._chunks: list[str] = []
        self._index_vecs: list[list[float]] = []
        self._index_tensor: Any = None
        self._faiss_index: Any = None
        self._chunk_store_path: Optional[Path] = None
        self._index_path: Optional[Path] = None
        self._device: str = "cpu"
        # Optional GPU weights for `torch` backend
        self._embed_proj: Any = None
        self._rerank_proj: Any = None
        self._llm_w_qkv: Any = None
        self._llm_w_ff: Any = None

    def declare_stages(self) -> list[StageSpec]:
        return [
            # Offline stages
            StageSpec("doc_parse", Phase.OFFLINE, "storage", "Read and parse corpus files"),
            StageSpec("chunk", Phase.OFFLINE, "cpu", "Split documents into overlapping chunks"),
            StageSpec("corpus_embed", Phase.OFFLINE, "gpu_compute", "Batched corpus embedding"),
            StageSpec("index_build", Phase.OFFLINE, "cpu", "Build ANN/flat vector index"),
            StageSpec("index_persist", Phase.OFFLINE, "storage", "Write index and chunk store to disk"),
            # Online stages
            StageSpec("query_rewrite", Phase.ONLINE, "gpu_compute", "Optional LLM query rewrite"),
            StageSpec("query_embed", Phase.ONLINE, "gpu_compute", "Embed query batch"),
            StageSpec("vector_search", Phase.ONLINE, "host_mem_bw_or_gpu", "Vector similarity search"),
            StageSpec("retrieve_local", Phase.ONLINE, "storage", "Read retrieved passages from local disk"),
            StageSpec("retrieve_external", Phase.ONLINE, "network", "Query external DB over network"),
            StageSpec("rerank", Phase.ONLINE, "gpu_compute", "Cross-encoder reranking over candidates"),
            StageSpec("prompt_build", Phase.ONLINE, "cpu", "Assemble RAG prompt from top-k chunks"),
            StageSpec("prefill", Phase.ONLINE, "gpu_compute", "LLM prefill over retrieved context"),
            StageSpec("decode", Phase.ONLINE, "gpu_mem_bw", "Autoregressive LLM decode"),
            StageSpec("detokenize", Phase.ONLINE, "cpu", "Decode output tokens to text"),
        ]

    def config_space(self) -> list[KnobSpec]:
        return [
            KnobSpec(
                "paradigm",
                "str",
                default="hyperscale",
                choices=("hyperscale", "long_context", "iterative", "rewrite_rerank"),
            ),
            KnobSpec("backend", "str", default="synthetic", choices=("synthetic", "torch")),
            KnobSpec("batch_size", "int", default=1, min_value=1, max_value=256),
            KnobSpec("corpus_docs", "int", default=64, min_value=4, max_value=1_000_000),
            KnobSpec("index_size", "int", default=256, min_value=8, max_value=10_000_000),
            KnobSpec("embed_dim", "int", default=64, min_value=16, max_value=4096),
            KnobSpec("index_device", "str", default="cpu", choices=("cpu", "gpu")),
            KnobSpec("retrieval_mode", "str", default="local", choices=("local", "external", "both")),
            KnobSpec("external_rtt_ms", "float", default=15.0, min_value=0.0, max_value=5000.0),
            KnobSpec("enable_rewrite", "bool", default=False),
            KnobSpec("enable_rerank", "bool", default=False),
            KnobSpec("rag_iterations", "int", default=1, min_value=1, max_value=8),
            KnobSpec("candidate_count", "int", default=16, min_value=1, max_value=1000),
            KnobSpec("top_k", "int", default=4, min_value=1, max_value=256),
            KnobSpec("context_len", "int", default=1024, min_value=64, max_value=32768),
            KnobSpec("decode_tokens", "int", default=32, min_value=1, max_value=2048),
            KnobSpec("d_model", "int", default=2560, min_value=64, max_value=8192),
            KnobSpec("run_offline_stages", "bool", default=True),
            KnobSpec("work_dir", "str", default=""),
        ]

    def make_request_batch(self, config: dict[str, Any]) -> dict[str, Any]:
        b = int(config["batch_size"])
        return {
            "queries": [
                f"How does GPU memory bandwidth affect RAG decode latency for query {i}?"
                for i in range(b)
            ],
            "batch_size": b,
        }

    # ---- Offline preparation stages (instrumented!) ----

    def setup(self, config: dict[str, Any], run: Run) -> None:
        self._config = dict(config)
        self._backend = str(config["backend"])

        if config.get("work_dir"):
            self._work_dir = Path(str(config["work_dir"]))
            self._work_dir.mkdir(parents=True, exist_ok=True)
        else:
            self._owned_tmp = tempfile.TemporaryDirectory(prefix="iprof_rag_")
            self._work_dir = Path(self._owned_tmp.name)

        self._chunk_store_path = self._work_dir / "chunks.jsonl"
        self._index_path = self._work_dir / "index.bin"
        raw_corpus_path = self._work_dir / "raw_corpus.jsonl"

        # Seed a raw corpus file outside profiled stages so doc_parse reads real disk bytes.
        n_docs = int(config["corpus_docs"])
        if not raw_corpus_path.is_file():
            with open(raw_corpus_path, "w", encoding="utf-8") as f:
                for i in range(n_docs):
                    body = (
                        f"Document {i}: Multiplexed ML inference combines compute-bound prefill "
                        f"and memory-bandwidth-bound decode with host-side retrieval stages. "
                    ) * 6
                    f.write(json.dumps({"doc_id": i, "text": body}) + "\n")

        if self._backend == "torch":
            self._init_torch_modules(config)

        if not bool(config.get("run_offline_stages", True)):
            # Minimal in-memory state when skipping offline prep
            idx_n = int(config["index_size"])
            dim = int(config["embed_dim"])
            self._chunks = [f"Passage {i} about GPU inference multiplexing." for i in range(idx_n)]
            self._index_vecs = [_deterministic_vec(i, dim) for i in range(idx_n)]
            return

        # 1. Offline: doc_parse
        parsed_docs: list[str] = []
        with run.stage("doc_parse", phase=Phase.OFFLINE) as rec:
            rec.metadata["corpus_docs"] = n_docs
            with open(raw_corpus_path, "r", encoding="utf-8") as f:
                for line in f:
                    parsed_docs.append(json.loads(line)["text"])

        # 2. Offline: chunk
        target_chunks = int(config["index_size"])
        self._chunks = []
        with run.stage("chunk", phase=Phase.OFFLINE) as rec:
            rec.metadata["target_chunks"] = target_chunks
            chunk_words = 32
            for doc_i, doc in enumerate(parsed_docs):
                words = doc.split()
                for start in range(0, len(words), chunk_words // 2):
                    self._chunks.append(" ".join(words[start : start + chunk_words]))
                    if len(self._chunks) >= target_chunks:
                        break
                if len(self._chunks) >= target_chunks:
                    break
            while len(self._chunks) < target_chunks:
                idx = len(self._chunks)
                self._chunks.append(parsed_docs[idx % len(parsed_docs)][:160])

        # 3. Offline: corpus_embed
        dim = int(config["embed_dim"])
        with run.stage("corpus_embed", phase=Phase.OFFLINE) as rec:
            rec.batch_size = len(self._chunks)
            rec.metadata["embed_dim"] = dim
            if self._backend == "torch":
                import torch  # noqa: PLC0415
                with torch.no_grad():
                    x = torch.randn((len(self._chunks), dim), device=self._device, dtype=torch.float16)
                    emb = torch.matmul(x, self._embed_proj)
                    if self._device == "cuda":
                        torch.cuda.synchronize()
                    self._index_tensor = emb.float()
                    self._index_vecs = []
            else:
                self._index_vecs = [_deterministic_vec(i, dim) for i in range(len(self._chunks))]

        # 4. Offline: index_build
        index_dev = str(config["index_device"])
        with run.stage("index_build", phase=Phase.OFFLINE) as rec:
            rec.metadata["index_size"] = len(self._chunks)
            rec.metadata["index_device"] = index_dev
            if self._backend == "torch" and self._index_tensor is not None:
                import torch  # noqa: PLC0415
                target_dev = "cuda" if (index_dev == "gpu" and torch.cuda.is_available()) else "cpu"
                self._index_tensor = self._index_tensor.to(target_dev)
                # Normalize rows for cosine similarity search
                norms = self._index_tensor.norm(dim=-1, keepdim=True).clamp(min=1e-6)
                self._index_tensor = self._index_tensor / norms
                if target_dev == "cuda":
                    torch.cuda.synchronize()
            else:
                # Build an inverted-bucket structure in host RAM to exercise CPU/RAM work
                buckets: dict[int, list[int]] = {}
                for i, v in enumerate(self._index_vecs):
                    bkey = int((v[0] + 1.0) * 16)
                    buckets.setdefault(bkey, []).append(i)
                rec.metadata["bucket_count"] = len(buckets)

        # 5. Offline: index_persist
        with run.stage("index_persist", phase=Phase.OFFLINE) as rec:
            rec.metadata["index_size"] = len(self._chunks)
            with open(self._chunk_store_path, "w", encoding="utf-8") as f:
                for i, ch in enumerate(self._chunks):
                    f.write(json.dumps({"id": i, "text": ch}) + "\n")
            with open(self._index_path, "wb") as f:
                if self._index_vecs:
                    for v in self._index_vecs:
                        f.write(struct.pack(f"<{len(v)}f", *v))
                elif self._index_tensor is not None:
                    f.write(self._index_tensor.detach().cpu().numpy().tobytes())

    def _init_torch_modules(self, config: dict[str, Any]) -> None:
        import torch  # noqa: PLC0415

        self._device = "cuda" if torch.cuda.is_available() else "cpu"
        dim = int(config["embed_dim"])
        d_model = int(config["d_model"])
        dtype = torch.float16 if self._device == "cuda" else torch.float32
        self._embed_proj = torch.randn((dim, dim), device=self._device, dtype=dtype)
        self._rerank_proj = torch.randn((dim * 2, dim), device=self._device, dtype=dtype)
        self._llm_w_qkv = torch.randn((d_model, d_model), device=self._device, dtype=dtype)
        self._llm_w_ff = torch.randn((d_model, d_model * 2), device=self._device, dtype=dtype)

    # ---- Online request-path stages ----

    def run(self, request_batch: Any, run: Run) -> dict[str, Any]:
        cfg = self._config
        queries: list[str] = request_batch["queries"]
        b = len(queries)
        dim = int(cfg["embed_dim"])
        cand_k = min(int(cfg["candidate_count"]), max(1, len(self._chunks)))
        top_k = min(int(cfg["top_k"]), cand_k)
        ctx_len = int(cfg["context_len"])
        dec_toks = int(cfg["decode_tokens"])
        retrieval_mode = str(cfg["retrieval_mode"])
        n_iters = int(cfg["rag_iterations"])

        active_queries = list(queries)
        top_docs_per_query: list[list[str]] = [[] for _ in range(b)]

        for hop in range(n_iters):
            # 6. Optional query_rewrite
            if bool(cfg["enable_rewrite"]):
                with run.stage("query_rewrite", phase=Phase.ONLINE) as rec:
                    rec.batch_size = b
                    rec.input_tokens = 32
                    rec.output_tokens = 16
                    rec.metadata["paradigm"] = cfg["paradigm"]
                    rec.metadata["hop"] = hop
                    if self._backend == "torch":
                        self._torch_matmul_step(b, seq_len=32, decode_steps=4)
                    active_queries = [f"{q} expanded hop {hop}" for q in active_queries]

            # 7. query_embed
            with run.stage("query_embed", phase=Phase.ONLINE) as rec:
                rec.batch_size = b
                rec.input_tokens = 32
                rec.metadata["paradigm"] = cfg["paradigm"]
                if self._backend == "torch":
                    import torch  # noqa: PLC0415
                    with torch.no_grad():
                        qx = torch.randn((b, dim), device=self._device, dtype=self._embed_proj.dtype)
                        q_emb = torch.matmul(qx, self._embed_proj).float()
                        q_emb = q_emb / q_emb.norm(dim=-1, keepdim=True).clamp(min=1e-6)
                        if self._device == "cuda":
                            torch.cuda.synchronize()
                else:
                    q_vecs = [_deterministic_vec(hash(q) & 0xFFFF, dim) for q in active_queries]

            # 8. vector_search
            with run.stage("vector_search", phase=Phase.ONLINE) as rec:
                rec.batch_size = b
                rec.metadata["index_size"] = len(self._chunks)
                rec.metadata["index_device"] = cfg["index_device"]
                rec.metadata["candidate_count"] = cand_k
                if self._backend == "torch" and self._index_tensor is not None:
                    import torch  # noqa: PLC0415
                    with torch.no_grad():
                        q_for_idx = q_emb.to(self._index_tensor.device)
                        scores = torch.matmul(q_for_idx, self._index_tensor.T)
                        _, idx_t = torch.topk(scores, k=cand_k, dim=-1)
                        if self._index_tensor.is_cuda:
                            torch.cuda.synchronize()
                        cand_ids = idx_t.cpu().tolist()
                else:
                    cand_ids = []
                    for qv in q_vecs:
                        scored = [(_dot(qv, dv), i) for i, dv in enumerate(self._index_vecs)]
                        scored.sort(reverse=True)
                        cand_ids.append([i for _, i in scored[:cand_k]])

            # 9. retrieve_local (storage / page cache)
            retrieved_passages: list[list[str]] = [[] for _ in range(b)]
            if retrieval_mode in ("local", "both"):
                with run.stage("retrieve_local", phase=Phase.ONLINE) as rec:
                    rec.batch_size = b
                    rec.metadata["candidate_count"] = cand_k
                    wanted = {cid for row in cand_ids for cid in row}
                    loaded: dict[int, str] = {}
                    if self._chunk_store_path is not None and self._chunk_store_path.is_file():
                        with open(self._chunk_store_path, "r", encoding="utf-8") as f:
                            for line in f:
                                obj = json.loads(line)
                                if obj["id"] in wanted:
                                    loaded[obj["id"]] = obj["text"]
                    for qi, row in enumerate(cand_ids):
                        retrieved_passages[qi] = [
                            loaded.get(cid, self._chunks[cid]) for cid in row
                        ]

            # 10. retrieve_external (network latency-bound, GPU idle)
            if retrieval_mode in ("external", "both"):
                rtt_s = float(cfg["external_rtt_ms"]) / 1000.0
                with run.stage("retrieve_external", phase=Phase.ONLINE) as rec:
                    rec.batch_size = b
                    rec.metadata["candidate_count"] = cand_k
                    rec.metadata["external_rtt_ms"] = float(cfg["external_rtt_ms"])
                    with measure_net_blocked(rec, label="external_vector_db"):
                        if rtt_s > 0:
                            time.sleep(rtt_s)
                    for qi, row in enumerate(cand_ids):
                        if not retrieved_passages[qi]:
                            retrieved_passages[qi] = [self._chunks[cid] for cid in row]

            # 11. Optional rerank (cross-encoder scaling with candidate_count)
            if bool(cfg["enable_rerank"]):
                with run.stage("rerank", phase=Phase.ONLINE) as rec:
                    rec.batch_size = b * cand_k
                    rec.metadata["candidate_count"] = cand_k
                    rec.metadata["top_k"] = top_k
                    if self._backend == "torch":
                        import torch  # noqa: PLC0415
                        with torch.no_grad():
                            rx = torch.randn(
                                (b * cand_k, dim * 2),
                                device=self._device,
                                dtype=self._rerank_proj.dtype,
                            )
                            _ = torch.matmul(rx, self._rerank_proj)
                            if self._device == "cuda":
                                torch.cuda.synchronize()
                    for qi, passages in enumerate(retrieved_passages):
                        ranked = sorted(passages, key=len, reverse=True)
                        top_docs_per_query[qi] = ranked[:top_k]
            else:
                for qi, passages in enumerate(retrieved_passages):
                    top_docs_per_query[qi] = passages[:top_k]

        # 12. prompt_build (CPU single-thread)
        with run.stage("prompt_build", phase=Phase.ONLINE) as rec:
            rec.batch_size = b
            rec.input_tokens = ctx_len
            prompts = [
                f"Context: {' '.join(docs)}\nQuestion: {q}"[: ctx_len * 4]
                for docs, q in zip(top_docs_per_query, active_queries)
            ]

        # 13. prefill (GPU compute, scales with context_len)
        with run.stage("prefill", phase=Phase.ONLINE) as rec:
            rec.batch_size = b
            rec.input_tokens = ctx_len
            rec.output_tokens = 1
            rec.metadata["paradigm"] = cfg["paradigm"]
            if self._backend == "torch":
                self._torch_matmul_step(b, seq_len=ctx_len, decode_steps=0)
            else:
                _ = sum(len(p) for p in prompts)

        # 14. decode (GPU memory bandwidth)
        with run.stage("decode", phase=Phase.ONLINE) as rec:
            rec.batch_size = b
            rec.input_tokens = ctx_len
            rec.output_tokens = dec_toks
            rec.metadata["paradigm"] = cfg["paradigm"]
            if self._backend == "torch":
                self._torch_matmul_step(b, seq_len=1, decode_steps=dec_toks)
            else:
                _ = [i * i for i in range(dec_toks * b * 100)]

        # 15. detokenize (CPU single-thread)
        with run.stage("detokenize", phase=Phase.ONLINE) as rec:
            rec.batch_size = b
            rec.output_tokens = dec_toks
            outputs = [f"Answer for query {i} ({dec_toks} tokens)" for i in range(b)]

        return {"outputs": outputs, "paradigm": cfg["paradigm"]}

    def _torch_matmul_step(self, batch_size: int, seq_len: int, decode_steps: int) -> None:
        import torch  # noqa: PLC0415

        d_model = int(self._config["d_model"])
        dtype = self._llm_w_qkv.dtype
        with torch.no_grad():
            if decode_steps == 0:
                x = torch.randn((batch_size * seq_len, d_model), device=self._device, dtype=dtype)
                h = torch.matmul(x, self._llm_w_qkv)
                _ = torch.matmul(h, self._llm_w_ff)
            else:
                x = torch.randn((batch_size, d_model), device=self._device, dtype=dtype)
                for _ in range(decode_steps):
                    h = torch.matmul(x, self._llm_w_qkv)
                    _ = torch.matmul(h, self._llm_w_ff)
            if self._device == "cuda":
                torch.cuda.synchronize()

    def teardown(self) -> None:
        self._embed_proj = None
        self._rerank_proj = None
        self._llm_w_qkv = None
        self._llm_w_ff = None
        self._index_tensor = None
        if self._owned_tmp is not None:
            try:
                self._owned_tmp.cleanup()
            except OSError:
                pass
            self._owned_tmp = None
