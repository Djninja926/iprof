"""
Tier 1 CUPTI collector backed by `torch.profiler` and Chrome trace parsing.

`CuptiCollector` declares `min_tier = Tier.TIER_1`, so it is automatically
skipped on Tier 0 runs even when PyTorch + CUDA are installed. On Tier 1 runs:
  1. `run_start()` enters a `torch.profiler.profile(activities=[CPU, CUDA])`
     session.
  2. `stage_start(stage)` enters `torch.profiler.record_function("iprof::stage::<name>::<rep>")`
     so every CUDA runtime call launched during the stage lands inside that exact
     profiler span.
  3. `stage_end(stage, record)` exits the `record_function` span and records a
     reference to `record`.
  4. `run_end()` closes the profiler, writes `<output_dir>/raw/cupti_trace.json`,
     parses kernels, memcpys, and idle gaps via `Correlation` IDs, and backfills
     the `StageRecord` instances before `Run` flushes Parquet artifacts.

Also exposes `ingest_external_trace()` so multi-process workloads like vLLM
(writing traces into `VLLM_TORCH_PROFILER_DIR`) can feed their Chrome traces
through the exact same parser into `kernels.parquet`, `transfers.parquet`, and
`gaps.parquet`.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any, Callable, ClassVar, Optional

from ..core.types import (
    Capability,
    GapRecord,
    KernelRecord,
    RunContext,
    StageRecord,
    Tier,
    TransferRecord,
    Vendor,
)
from .base import Collector
from .cupti_trace import (
    TraceParseResult,
    apply_trace_to_stage_records,
    make_stage_marker,
    parse_chrome_trace_file,
)

log = logging.getLogger(__name__)


class CuptiCollector(Collector):
    """Tier 1 CUDA kernel, memcpy, and idle-gap collector via torch.profiler."""

    required: ClassVar[frozenset[Capability]] = frozenset({Capability.CUPTI})
    min_tier: ClassVar[Tier] = Tier.TIER_1
    name: ClassVar[str] = "cupti"

    def __init__(
        self,
        ctx: RunContext,
        *,
        min_gap_us: float = 10.0,
        torch_mod: Any = None,
    ) -> None:
        super().__init__(ctx)
        self._min_gap_us = min_gap_us
        self._injected_torch = torch_mod
        self._torch: Any = None
        self._profiler: Any = None
        self._span_stack: list[Any] = []
        self._stage_reps: dict[str, int] = {}
        self._stage_records: list[StageRecord] = []
        self._parsed: TraceParseResult = TraceParseResult()
        self.trace_path: Optional[Path] = None

    def run_start(self) -> None:
        if self._injected_torch is not None:
            torch = self._injected_torch
        else:
            import torch  # noqa: PLC0415
        if not torch.cuda.is_available():
            raise RuntimeError("torch.cuda.is_available() is False")
        self._torch = torch

        activities = [
            torch.profiler.ProfilerActivity.CPU,
            torch.profiler.ProfilerActivity.CUDA,
        ]
        self._profiler = torch.profiler.profile(
            activities=activities,
            record_shapes=False,
            with_stack=False,
        )
        self._profiler.__enter__()

    def stage_start(self, stage: str) -> None:
        if self._torch is None:
            return
        rep = self._stage_reps.get(stage, 0)
        self._stage_reps[stage] = rep + 1
        marker = make_stage_marker(stage, rep)
        span_cm = self._torch.profiler.record_function(marker)
        span_cm.__enter__()
        self._span_stack.append(span_cm)

    def stage_end(self, stage: str, record: StageRecord) -> None:
        if self._span_stack:
            span_cm = self._span_stack.pop()
            try:
                span_cm.__exit__(None, None, None)
            except Exception as e:  # noqa: BLE001
                log.warning("cupti record_function exit raised on %s: %s", stage, e)
        self._stage_records.append(record)

    def run_end(self) -> None:
        # Clean up any unclosed spans defensively.
        while self._span_stack:
            span_cm = self._span_stack.pop()
            try:
                span_cm.__exit__(None, None, None)
            except Exception:  # noqa: BLE001
                pass

        if self._profiler is None:
            return

        prof = self._profiler
        self._profiler = None
        try:
            prof.__exit__(None, None, None)
            raw_dir = Path(self.ctx.output_dir) / "raw"
            raw_dir.mkdir(parents=True, exist_ok=True)
            trace_file = raw_dir / "cupti_trace.json"
            prof.export_chrome_trace(str(trace_file))
            self.trace_path = trace_file
        except Exception as e:  # noqa: BLE001
            log.warning("cupti export_chrome_trace failed: %s", e)
            return

        self._parsed = parse_chrome_trace_file(
            trace_file,
            run_id=self.ctx.run_id,
            config_id=self.ctx.config_id,
            workload=self.ctx.workload,
            tier=self.ctx.tier,
            min_gap_us=self._min_gap_us,
        )
        detected_vendor = (
            Vendor.AMD
            if (
                Capability.GPU_AMD in self.ctx.capabilities
                and Capability.GPU_NVIDIA not in self.ctx.capabilities
            )
            else Vendor.NVIDIA
        )
        apply_trace_to_stage_records(
            self._parsed,
            self._stage_records,
            vendor=detected_vendor,
        )

    def collect_kernels(self) -> list[KernelRecord]:
        return list(self._parsed.kernels)

    def collect_transfers(self) -> list[TransferRecord]:
        return list(self._parsed.transfers)

    def collect_gaps(self) -> list[GapRecord]:
        return list(self._parsed.gaps)


def ingest_external_trace(
    trace_path: Path | str,
    *,
    run_id: str,
    config_id: str,
    workload: str,
    stage: str = "unscoped",
    repetition: int = 0,
    tier: Tier = Tier.TIER_1,
    min_gap_us: float = 10.0,
    stage_classifier: Optional[Callable[[dict[str, Any]], Optional[tuple[str, int]]]] = None,
    stage_records: Optional[list[StageRecord]] = None,
    vendor: Vendor = Vendor.NVIDIA,
) -> TraceParseResult:
    """Parse an external Chrome trace (for example vLLM `VLLM_TORCH_PROFILER_DIR`).

    Optionally backfills matching `stage_records` in place.
    """
    parsed = parse_chrome_trace_file(
        trace_path,
        run_id=run_id,
        config_id=config_id,
        workload=workload,
        tier=tier,
        default_stage=stage,
        default_repetition=repetition,
        min_gap_us=min_gap_us,
        stage_classifier=stage_classifier,
    )
    if stage_records:
        apply_trace_to_stage_records(parsed, stage_records, vendor=vendor)
    return parsed
