"""
Multimodal LLM workload plugin (Design Doc Section 5.3, M6 modularity gate).

Acceptance test for modularity (Design Doc Section 8.2):
  This entire workload lives in ONE single file (`src/iprof/workloads/multimodal.py`)
  with ZERO modifications to any harness core file (`iprof.core`, `iprof.collectors`,
  `iprof.schema`, `iprof.analysis`, or `iprof.workloads.base`). It is discovered
  automatically by `iprof.workloads.discover_plugins()`.

Why multimodal matters for multiplexing:
  `media_decode` can target the GPU's fixed-function NVDEC hardware video
  decoder, which is physically separate from the Streaming Multiprocessors (SMs)
  and untouched by text-only LLMs. In addition, transferring decoded frames from
  host RAM to GPU exercises PCIe copy engines (`pinned` vs. `pageable` controlled
  via `use_pinned_memory`), exposing transfer interference directly in Tier 1
  `transfers.parquet`.

Stages declared (Section 5.3):
  1. `model_load`   (OFFLINE) : load vision encoder + projector + LM weights
  2. `media_decode` (ONLINE)  : decode video/image frames (CPU or NVDEC engine)
  3. `preprocess`   (ONLINE)  : resize, normalize, H2D transfer (pinned/pageable)
  4. `vision_encode`(ONLINE)  : ViT patch GEMMs on GPU SMs
  5. `project`      (ONLINE)  : project visual embeddings into LM hidden space
  6. `prefill`      (ONLINE)  : LLM prefill over visual + text token sequence
  7. `decode`       (ONLINE)  : autoregressive LLM decode (memory-bandwidth-bound)
"""

from __future__ import annotations

import shutil
import subprocess
from typing import Any, ClassVar, Optional

from ..core.runner import Run
from ..core.types import Phase
from .base import KnobSpec, StageSpec, WorkloadPlugin


class MultimodalLlmPlugin(WorkloadPlugin):
    """Single-file Multimodal VLM plugin testing NVDEC and zero-harness-edit modularity."""

    name: ClassVar[str] = "multimodal"
    description: ClassVar[str] = (
        "Multimodal LLM (media decode/NVDEC -> preprocess -> ViT -> project -> prefill -> decode)."
    )

    def __init__(self) -> None:
        self._config: dict[str, Any] = {}
        self._backend: str = "synthetic"
        self._device: str = "cpu"
        self._vit_w: Any = None
        self._proj_w: Any = None
        self._lm_w: Any = None

    def declare_stages(self) -> list[StageSpec]:
        return [
            StageSpec("model_load", Phase.OFFLINE, "storage_and_pcie", "Load vision + LM weights"),
            StageSpec("media_decode", Phase.ONLINE, "gpu_fixed_fn", "Decode image/video frames (CPU or NVDEC)"),
            StageSpec("preprocess", Phase.ONLINE, "pcie", "Resize, normalize, and transfer frames H2D"),
            StageSpec("vision_encode", Phase.ONLINE, "gpu_compute", "Vision Transformer (ViT) GEMMs"),
            StageSpec("project", Phase.ONLINE, "gpu_compute", "Project visual tokens into LM space"),
            StageSpec("prefill", Phase.ONLINE, "gpu_compute", "LLM prefill over visual + text tokens"),
            StageSpec("decode", Phase.ONLINE, "gpu_mem_bw", "Autoregressive LLM decode"),
        ]

    def config_space(self) -> list[KnobSpec]:
        return [
            KnobSpec("backend", "str", default="synthetic", choices=("synthetic", "torch")),
            KnobSpec("decode_engine", "str", default="nvdec", choices=("nvdec", "cpu")),
            KnobSpec("video_path", "str", default=""),
            KnobSpec("batch_size", "int", default=1, min_value=1, max_value=64),
            KnobSpec("num_frames", "int", default=8, min_value=1, max_value=256),
            KnobSpec("frame_height", "int", default=224, min_value=32, max_value=2160),
            KnobSpec("frame_width", "int", default=224, min_value=32, max_value=3840),
            KnobSpec("tokens_per_frame", "int", default=64, min_value=4, max_value=1024),
            KnobSpec("text_tokens", "int", default=64, min_value=1, max_value=8192),
            KnobSpec("decode_tokens", "int", default=32, min_value=1, max_value=2048),
            KnobSpec("vision_dim", "int", default=1024, min_value=64, max_value=4096),
            KnobSpec("lm_dim", "int", default=2560, min_value=64, max_value=8192),
            KnobSpec("use_pinned_memory", "bool", default=True),
        ]

    def make_request_batch(self, config: dict[str, Any]) -> dict[str, Any]:
        return {
            "batch_size": int(config["batch_size"]),
            "num_frames": int(config["num_frames"]),
            "video_path": str(config.get("video_path") or ""),
        }

    def setup(self, config: dict[str, Any], run: Run) -> None:
        self._config = dict(config)
        self._backend = str(config["backend"])

        with run.stage("model_load", phase=Phase.OFFLINE) as rec:
            rec.metadata["backend"] = self._backend
            rec.metadata["decode_engine"] = config["decode_engine"]
            if self._backend == "torch":
                import torch  # noqa: PLC0415
                self._device = "cuda" if torch.cuda.is_available() else "cpu"
                dtype = torch.float16 if self._device == "cuda" else torch.float32
                vdim = int(config["vision_dim"])
                ldim = int(config["lm_dim"])
                self._vit_w = torch.randn((vdim, vdim), device=self._device, dtype=dtype)
                self._proj_w = torch.randn((vdim, ldim), device=self._device, dtype=dtype)
                self._lm_w = torch.randn((ldim, ldim), device=self._device, dtype=dtype)
                if self._device == "cuda":
                    torch.cuda.synchronize()
            else:
                _ = bytearray(2 * 1024 * 1024)

    def _try_nvdec_ffmpeg(self, video_path: str, num_frames: int) -> Optional[int]:
        """Attempt hardware NVDEC decode via ffmpeg when a real video file and ffmpeg exist."""
        if not video_path or shutil.which("ffmpeg") is None:
            return None
        cmd = [
            "ffmpeg",
            "-v",
            "error",
            "-hwaccel",
            "cuda",
            "-i",
            video_path,
            "-frames:v",
            str(num_frames),
            "-f",
            "rawvideo",
            "-pix_fmt",
            "rgb24",
            "-",
        ]
        try:
            proc = subprocess.run(cmd, capture_output=True, timeout=30, check=False)
            if proc.returncode == 0 and proc.stdout:
                return len(proc.stdout)
        except Exception:  # noqa: BLE001
            return None
        return None

    def run(self, request_batch: Any, run: Run) -> dict[str, Any]:
        cfg = self._config
        b = int(request_batch["batch_size"])
        n_frames = int(request_batch["num_frames"])
        h = int(cfg["frame_height"])
        w = int(cfg["frame_width"])
        toks_per_frame = int(cfg["tokens_per_frame"])
        text_toks = int(cfg["text_tokens"])
        dec_toks = int(cfg["decode_tokens"])
        visual_tokens = n_frames * toks_per_frame
        total_prompt_tokens = visual_tokens + text_toks
        vdim = int(cfg["vision_dim"])
        pinned = bool(cfg["use_pinned_memory"])
        engine = str(cfg["decode_engine"])
        video_path = str(request_batch.get("video_path") or "")

        # 1. media_decode (NVDEC fixed-function engine or CPU decode)
        frame_bytes = b * n_frames * h * w * 3
        with run.stage("media_decode", phase=Phase.ONLINE) as rec:
            rec.batch_size = b
            rec.metadata["decode_engine"] = engine
            rec.metadata["num_frames"] = n_frames
            rec.metadata["decoded_bytes"] = frame_bytes
            nvdec_bytes = (
                self._try_nvdec_ffmpeg(video_path, n_frames)
                if engine == "nvdec" and video_path
                else None
            )
            if nvdec_bytes is not None:
                rec.metadata["nvdec_hw_decoded_bytes"] = nvdec_bytes
            raw_host_buf = bytearray(min(frame_bytes, 4 * 1024 * 1024))
            if raw_host_buf:
                raw_host_buf[0] = 1

        # 2. preprocess (resize, normalize, H2D transfer with pinned vs. pageable control)
        with run.stage("preprocess", phase=Phase.ONLINE) as rec:
            rec.batch_size = b
            rec.metadata["use_pinned_memory"] = pinned
            rec.metadata["frame_bytes"] = frame_bytes
            if self._backend == "torch":
                import torch  # noqa: PLC0415
                cpu_t = torch.empty((b * visual_tokens, vdim), dtype=torch.float16)
                if pinned and self._device == "cuda":
                    cpu_t = cpu_t.pin_memory()
                    rec.host_pinned_bytes = cpu_t.nelement() * cpu_t.element_size()
                gpu_patches = cpu_t.to(self._device, non_blocking=pinned)
                if self._device == "cuda":
                    torch.cuda.synchronize()
            else:
                if pinned:
                    rec.host_pinned_bytes = frame_bytes
                gpu_patches = None

        # 3. vision_encode (ViT GEMMs)
        with run.stage("vision_encode", phase=Phase.ONLINE) as rec:
            rec.batch_size = b
            rec.input_tokens = visual_tokens
            if self._backend == "torch":
                import torch  # noqa: PLC0415
                with torch.no_grad():
                    vis_out = torch.matmul(gpu_patches, self._vit_w)
                    if self._device == "cuda":
                        torch.cuda.synchronize()
            else:
                vis_out = None
                _ = sum(range(visual_tokens * 20))

        # 4. project (visual embeddings -> LM hidden space)
        with run.stage("project", phase=Phase.ONLINE) as rec:
            rec.batch_size = b
            rec.input_tokens = visual_tokens
            if self._backend == "torch":
                import torch  # noqa: PLC0415
                with torch.no_grad():
                    proj_out = torch.matmul(vis_out, self._proj_w)
                    if self._device == "cuda":
                        torch.cuda.synchronize()
            else:
                proj_out = None

        # 5. prefill (long combined visual + text token sequence)
        with run.stage("prefill", phase=Phase.ONLINE) as rec:
            rec.batch_size = b
            rec.input_tokens = total_prompt_tokens
            rec.output_tokens = 1
            rec.metadata["visual_tokens"] = visual_tokens
            rec.metadata["text_tokens"] = text_toks
            if self._backend == "torch":
                import torch  # noqa: PLC0415
                with torch.no_grad():
                    text_emb = torch.randn(
                        (b * text_toks, self._lm_w.shape[0]),
                        device=self._device,
                        dtype=self._lm_w.dtype,
                    )
                    seq_emb = torch.cat([proj_out, text_emb], dim=0)
                    _ = torch.matmul(seq_emb, self._lm_w)
                    if self._device == "cuda":
                        torch.cuda.synchronize()
            else:
                _ = sum(range(total_prompt_tokens * 10))

        # 6. decode (autoregressive KV-cache steps)
        with run.stage("decode", phase=Phase.ONLINE) as rec:
            rec.batch_size = b
            rec.input_tokens = total_prompt_tokens
            rec.output_tokens = dec_toks
            if self._backend == "torch":
                import torch  # noqa: PLC0415
                with torch.no_grad():
                    step_x = torch.randn(
                        (b, self._lm_w.shape[0]),
                        device=self._device,
                        dtype=self._lm_w.dtype,
                    )
                    for _ in range(dec_toks):
                        step_x = torch.matmul(step_x, self._lm_w)
                    if self._device == "cuda":
                        torch.cuda.synchronize()
            else:
                _ = sum(range(dec_toks * b * 50))

        return {
            "visual_tokens": visual_tokens,
            "total_prompt_tokens": total_prompt_tokens,
            "decode_tokens": dec_toks,
        }

    def teardown(self) -> None:
        self._vit_w = None
        self._proj_w = None
        self._lm_w = None
