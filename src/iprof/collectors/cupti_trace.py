"""
Chrome trace parser (CUPTI / Kineto / vLLM) and GPU idle-gap attribution.

Why we never join StageRecord monotonic timestamps directly to Chrome trace
events:
  `StageRecord` uses Python's `time.monotonic_ns()`. PyTorch Profiler (Kineto /
  CUPTI) writes microsecond timestamps (`ts`, `dur`) using a different clock
  origin. Comparing raw timestamps across those two clocks breaks silently.

How this parser solves it:
  1. `CuptiCollector` wraps every stage in
     `torch.profiler.record_function("iprof::stage::<name>::<rep>")`.
  2. That annotation lands inside the Chrome trace on the EXACT same profiler
     clock as CPU CUDA runtime calls (`cudaLaunchKernel`, `cudaMemcpyAsync`).
  3. Every CPU CUDA launch event carries an integer `args["correlation"]` ID
     that matches the exact GPU kernel or GPU memcpy event executed on the
     device stream.
  4. Joining `stage span -> CPU runtime call -> Correlation ID -> GPU event`
     gives exact per-stage kernel/transfer attribution and exact per-kernel
     launch latency (`kernel_start_us - cpu_launch_start_us`) with zero clock
     drift.

The parser also supports external traces without `iprof::stage::` markers (such
as vLLM's `VLLM_TORCH_PROFILER_DIR` `.json` or `.json.gz` traces) by assigning
unscoped events to `default_stage` (or a caller-supplied stage classifier).
"""

from __future__ import annotations

import bisect
import gzip
import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Optional

from ..core.types import GapRecord, KernelRecord, StageRecord, Tier, TransferRecord, Vendor

STAGE_MARKER_PREFIX = "iprof::stage::"
BLOCKED_MARKER_PREFIX = "iprof::blocked::"

_RUNTIME_CATS = frozenset({"cuda_runtime", "cuda_driver", "hip_runtime", "hsa_runtime", "runtime"})
_KERNEL_CATS = frozenset({"kernel", "gpu_kernel"})
_MEMCPY_CATS = frozenset({"gpu_memcpy", "memcpy", "cuda_memcpy", "hip_memcpy"})
_CPU_OP_CATS = frozenset({"cpu_op", "user_annotation", "python_function"})

_SYNC_CALL_SUBSTRINGS = (
    "cudadevicesynchronize",
    "cudastreamsynchronize",
    "cudaeventsynchronize",
    "cudactxsynchronize",
    "hipdevicesynchronize",
    "hipstreamsynchronize",
    "hipeventsynchronize",
)


@dataclass(frozen=True)
class _Span:
    stage: str
    repetition: int
    start_us: float
    end_us: float
    tid: Any = None


@dataclass(frozen=True)
class _RuntimeCall:
    name: str
    start_us: float
    end_us: float
    correlation_id: Optional[int]
    stage: str
    repetition: int


@dataclass
class TraceParseResult:
    """Structured output parsed from a single Chrome trace file."""
    kernels: list[KernelRecord] = field(default_factory=list)
    transfers: list[TransferRecord] = field(default_factory=list)
    gaps: list[GapRecord] = field(default_factory=list)
    stage_windows_us: dict[tuple[str, int], tuple[float, float]] = field(default_factory=dict)
    stage_busy_us: dict[tuple[str, int], float] = field(default_factory=dict)


def make_stage_marker(stage: str, repetition: int) -> str:
    return f"{STAGE_MARKER_PREFIX}{stage}::{repetition}"


def parse_stage_marker(name: str) -> Optional[tuple[str, int]]:
    """Parse `iprof::stage::<stage>::<rep>` into `(stage, rep)`, or None."""
    if not name.startswith(STAGE_MARKER_PREFIX):
        return None
    rest = name[len(STAGE_MARKER_PREFIX):]
    if "::" not in rest:
        return None
    stage_part, rep_part = rest.rsplit("::", 1)
    try:
        return stage_part, int(rep_part)
    except ValueError:
        return None


def _get_correlation_id(args: dict[str, Any]) -> Optional[int]:
    for key in ("correlation", "Correlation", "correlation_id", "External id"):
        if key in args and args[key] is not None:
            try:
                return int(args[key])
            except (TypeError, ValueError):
                return None
    return None


def _parse_int(val: Any) -> Optional[int]:
    if val is None:
        return None
    try:
        return int(val)
    except (TypeError, ValueError):
        return None


def _parse_dim3(val: Any) -> tuple[Optional[int], Optional[int], Optional[int]]:
    if isinstance(val, (list, tuple)) and len(val) >= 3:
        return _parse_int(val[0]), _parse_int(val[1]), _parse_int(val[2])
    if isinstance(val, (list, tuple)) and len(val) == 2:
        return _parse_int(val[0]), _parse_int(val[1]), 1
    if isinstance(val, (list, tuple)) and len(val) == 1:
        return _parse_int(val[0]), 1, 1
    return None, None, None


def parse_memcpy_direction_and_pinned(
    name: str,
    args: dict[str, Any],
) -> tuple[str, Optional[bool]]:
    """Extract transfer direction (`h2d`, `d2h`, `d2d`, `h2h`, `unknown`) and pinned flag."""
    lower = name.lower()
    kind_str = str(args.get("kind", "")).lower()
    combined = f"{lower} {kind_str}"

    if "htod" in combined or "host to device" in combined or "host->device" in combined:
        direction = "h2d"
    elif "dtoh" in combined or "device to host" in combined or "device->host" in combined:
        direction = "d2h"
    elif "dtod" in combined or "device to device" in combined or "device->device" in combined:
        direction = "d2d"
    elif "htoh" in combined or "host to host" in combined or "host->host" in combined:
        direction = "h2h"
    else:
        direction = "unknown"

    pinned: Optional[bool] = None
    if "pinned" in args and isinstance(args["pinned"], bool):
        pinned = args["pinned"]
    elif "pageable" in combined:
        pinned = False
    elif "pinned" in combined:
        pinned = True

    return direction, pinned


def load_chrome_trace(path: Path | str) -> list[dict[str, Any]]:
    """Load Chrome trace events from a `.json` or `.json.gz` file."""
    p = Path(path)
    if p.suffix == ".gz":
        with gzip.open(p, "rt", encoding="utf-8") as f:
            payload = json.load(f)
    else:
        with open(p, "r", encoding="utf-8") as f:
            payload = json.load(f)

    if isinstance(payload, dict):
        events = payload.get("traceEvents", [])
    elif isinstance(payload, list):
        events = payload
    else:
        events = []
    return [ev for ev in events if isinstance(ev, dict)]


def merge_intervals(intervals: list[tuple[float, float]]) -> list[tuple[float, float]]:
    """Merge overlapping `[start, end]` intervals and return sorted disjoint spans."""
    valid = sorted((s, e) for s, e in intervals if e > s)
    if not valid:
        return []
    merged: list[tuple[float, float]] = [valid[0]]
    for s, e in valid[1:]:
        prev_s, prev_e = merged[-1]
        if s <= prev_e:
            merged[-1] = (prev_s, max(prev_e, e))
        else:
            merged.append((s, e))
    return merged


def _find_enclosing_span(
    ts_us: float,
    end_us: float,
    spans: list[_Span],
) -> Optional[_Span]:
    """Return the narrowest stage span containing `[ts_us, end_us]` (or its midpoint)."""
    mid = 0.5 * (ts_us + end_us)
    candidates = [sp for sp in spans if sp.start_us <= mid <= sp.end_us]
    if not candidates:
        return None
    return min(candidates, key=lambda sp: sp.end_us - sp.start_us)


class _IntervalIndex:
    """Sorted interval index with prefix-max ends for O(log N + k) overlap queries.

    Avoids O(N_gaps * N_cpu_ops) quadratic scans on large Tier 1 traces (e.g.
    100k+ gaps and 200k+ CPU/runtime ops on MI300X / T4 LLM decode).
    """

    def __init__(self, intervals: list[tuple[float, float, str]]) -> None:
        ordered = sorted(intervals, key=lambda x: x[0])
        self._items = ordered
        self._starts = [x[0] for x in ordered]
        self._prefix_max_end: list[float] = []
        cur_max = float("-inf")
        for _, e, _ in ordered:
            if e > cur_max:
                cur_max = e
            self._prefix_max_end.append(cur_max)

    def first_overlap(self, g_start: float, g_end: float) -> Optional[str]:
        idx = bisect.bisect_left(self._starts, g_end) - 1
        while idx >= 0 and self._prefix_max_end[idx] > g_start:
            s, e, name = self._items[idx]
            if s < g_end and g_start < e:
                return name
            idx -= 1
        return None

    def max_overlap(self, g_start: float, g_end: float) -> Optional[str]:
        idx = bisect.bisect_left(self._starts, g_end) - 1
        best_dur = 0.0
        best_name: Optional[str] = None
        while idx >= 0 and self._prefix_max_end[idx] > g_start:
            s, e, name = self._items[idx]
            if s < g_end and g_start < e:
                ov = min(g_end, e) - max(g_start, s)
                if ov > best_dur:
                    best_dur = ov
                    best_name = name
            idx -= 1
        return best_name


def _attribute_gap(
    g_start: float,
    g_end: float,
    *,
    sync_index: _IntervalIndex,
    blocked_index: _IntervalIndex,
    launch_index: _IntervalIndex,
    cpu_op_index: _IntervalIndex,
    next_kernel_launch_us: Optional[float],
    launch_gap_threshold_us: float = 200.0,
) -> tuple[str, Optional[str]]:
    """Attribute one GPU idle window `[g_start, g_end]` to a concrete mechanism."""
    # 1. Explicit CUDA/HIP sync overlapping the gap
    sync_name = sync_index.first_overlap(g_start, g_end)
    if sync_name is not None:
        return "sync", sync_name

    # 2. Explicit I/O or network blocked span overlapping the gap
    blk_name = blocked_index.first_overlap(g_start, g_end)
    if blk_name is not None:
        return "io_or_network_blocked", blk_name

    gap_dur = g_end - g_start

    # 3. Launch latency: CPU launch call issued during the gap (or driving the next kernel)
    launch_name = launch_index.first_overlap(g_start, g_end)
    if launch_name is not None and gap_dur <= launch_gap_threshold_us:
        return "launch", launch_name
    if (
        next_kernel_launch_us is not None
        and g_start <= next_kernel_launch_us <= g_end
        and gap_dur <= launch_gap_threshold_us
    ):
        return "launch", "cudaLaunchKernel"

    # 4. Concurrent host CPU op keeping the CPU busy between launches
    cpu_name = cpu_op_index.max_overlap(g_start, g_end)
    if cpu_name is not None:
        return "host_cpu", cpu_name

    # If a launch call overlapped even a longer gap without other CPU ops, still launch.
    if launch_name is not None:
        return "launch", launch_name

    # 5. Never fabricate a cause when ambiguous.
    return "unattributed", None


def parse_chrome_trace_events(
    events: list[dict[str, Any]],
    *,
    run_id: str,
    config_id: str,
    workload: str,
    tier: Tier = Tier.TIER_1,
    default_stage: str = "unscoped",
    default_repetition: int = 0,
    min_gap_us: float = 10.0,
    stage_classifier: Optional[Callable[[dict[str, Any]], Optional[tuple[str, int]]]] = None,
) -> TraceParseResult:
    """Parse Chrome trace events into KernelRecord, TransferRecord, and GapRecord lists."""
    result = TraceParseResult()

    stage_spans: list[_Span] = []
    blocked_intervals: list[tuple[float, float, str]] = []
    sync_intervals: list[tuple[float, float, str]] = []
    cpu_ops: list[tuple[float, float, str]] = []
    raw_runtime_events: list[dict[str, Any]] = []
    raw_kernel_events: list[dict[str, Any]] = []
    raw_memcpy_events: list[dict[str, Any]] = []

    # Pass 1: classify complete ("X") events into spans, runtime calls, GPU kernels, memcpys.
    for ev in events:
        if ev.get("ph") != "X":
            continue
        ts = ev.get("ts")
        dur = ev.get("dur")
        if ts is None or dur is None:
            continue
        start_us = float(ts)
        dur_us = float(dur)
        if dur_us < 0:
            continue
        end_us = start_us + dur_us
        cat = str(ev.get("cat", "")).lower()
        name = str(ev.get("name", ""))

        marker = parse_stage_marker(name)
        if marker is not None:
            stage_spans.append(
                _Span(
                    stage=marker[0],
                    repetition=marker[1],
                    start_us=start_us,
                    end_us=end_us,
                    tid=ev.get("tid"),
                )
            )
            continue

        if name.startswith(BLOCKED_MARKER_PREFIX):
            blocked_intervals.append((start_us, end_us, name[len(BLOCKED_MARKER_PREFIX):]))
            continue

        if cat in _KERNEL_CATS:
            raw_kernel_events.append(ev)
        elif cat in _MEMCPY_CATS or (cat == "gpu_user_annotation" and "memcpy" in name.lower()):
            raw_memcpy_events.append(ev)
        elif cat in _RUNTIME_CATS:
            raw_runtime_events.append(ev)
            if any(sub in name.lower() for sub in _SYNC_CALL_SUBSTRINGS):
                sync_intervals.append((start_us, end_us, name))
        elif cat in _CPU_OP_CATS:
            cpu_ops.append((start_us, end_us, name))

    # Pass 2: map CPU CUDA runtime calls -> stage & Correlation ID.
    corr_map: dict[int, _RuntimeCall] = {}
    stage_launch_calls: dict[tuple[str, int], list[tuple[float, float, str]]] = {}

    for ev in raw_runtime_events:
        start_us = float(ev["ts"])
        end_us = start_us + float(ev["dur"])
        name = str(ev.get("name", ""))
        args = ev.get("args") or {}
        corr = _get_correlation_id(args)

        span = _find_enclosing_span(start_us, end_us, stage_spans)
        if span is not None:
            st, rep = span.stage, span.repetition
        elif stage_classifier is not None:
            classified = stage_classifier(ev)
            st, rep = classified if classified is not None else (default_stage, default_repetition)
        else:
            st, rep = default_stage, default_repetition

        rc = _RuntimeCall(
            name=name,
            start_us=start_us,
            end_us=end_us,
            correlation_id=corr,
            stage=st,
            repetition=rep,
        )
        if corr is not None:
            corr_map[corr] = rc
        stage_launch_calls.setdefault((st, rep), []).append((start_us, end_us, name))

    # Helper to attribute a GPU event via Correlation ID first, then span fallback.
    def _resolve_gpu_stage(ev: dict[str, Any]) -> tuple[str, int, Optional[float]]:
        args = ev.get("args") or {}
        corr = _get_correlation_id(args)
        start_us = float(ev["ts"])
        end_us = start_us + float(ev["dur"])
        if corr is not None and corr in corr_map:
            rc = corr_map[corr]
            launch_lat = max(0.0, start_us - rc.start_us)
            return rc.stage, rc.repetition, launch_lat
        if stage_classifier is not None:
            classified = stage_classifier(ev)
            if classified is not None:
                return classified[0], classified[1], None
        span = _find_enclosing_span(start_us, end_us, stage_spans)
        if span is not None:
            return span.stage, span.repetition, None
        return default_stage, default_repetition, None

    # Track per-stage GPU busy intervals and next-kernel launch timestamps for gap attribution.
    stage_gpu_intervals: dict[tuple[str, int], list[tuple[float, float]]] = {}
    stage_kernel_launches: dict[tuple[str, int], list[tuple[float, float]]] = {}

    # Pass 3: emit KernelRecord rows.
    for ev in raw_kernel_events:
        args = ev.get("args") or {}
        start_us = float(ev["ts"])
        dur_us = float(ev["dur"])
        end_us = start_us + dur_us
        stage, rep, launch_lat = _resolve_gpu_stage(ev)
        corr = _get_correlation_id(args)

        gx, gy, gz = _parse_dim3(args.get("grid"))
        bx, by, bz = _parse_dim3(args.get("block"))
        regs = _parse_int(args.get("registers per thread", args.get("registers_per_thread")))
        shm = _parse_int(args.get("shared memory", args.get("shared_memory")))
        stream = _parse_int(args.get("stream"))

        rec = KernelRecord(
            run_id=run_id,
            config_id=config_id,
            workload=workload,
            stage=stage,
            repetition=rep,
            tier=tier,
            name=str(ev.get("name", "")),
            start_ns=int(round(start_us * 1000.0)),
            end_ns=int(round(end_us * 1000.0)),
            duration_us=dur_us,
            correlation_id=corr,
            stream=stream,
            grid_x=gx,
            grid_y=gy,
            grid_z=gz,
            block_x=bx,
            block_y=by,
            block_z=bz,
            registers_per_thread=regs,
            shared_memory_bytes=shm,
            launch_latency_us=launch_lat,
        )
        result.kernels.append(rec)
        stage_gpu_intervals.setdefault((stage, rep), []).append((start_us, end_us))
        if corr is not None and corr in corr_map:
            stage_kernel_launches.setdefault((stage, rep), []).append(
                (start_us, corr_map[corr].start_us)
            )

    # Pass 4: emit TransferRecord rows.
    for ev in raw_memcpy_events:
        args = ev.get("args") or {}
        start_us = float(ev["ts"])
        dur_us = float(ev["dur"])
        end_us = start_us + dur_us
        stage, rep, _ = _resolve_gpu_stage(ev)
        corr = _get_correlation_id(args)
        direction, pinned = parse_memcpy_direction_and_pinned(str(ev.get("name", "")), args)
        nbytes = _parse_int(args.get("bytes")) or 0
        stream = _parse_int(args.get("stream"))

        trec = TransferRecord(
            run_id=run_id,
            config_id=config_id,
            workload=workload,
            stage=stage,
            repetition=rep,
            tier=tier,
            direction=direction,
            bytes_transferred=nbytes,
            pinned=pinned,
            start_ns=int(round(start_us * 1000.0)),
            end_ns=int(round(end_us * 1000.0)),
            duration_us=dur_us,
            stream=stream,
            correlation_id=corr,
        )
        result.transfers.append(trec)
        stage_gpu_intervals.setdefault((stage, rep), []).append((start_us, end_us))

    # Pass 5: build stage windows and compute + attribute GPU idle gaps.
    sync_index = _IntervalIndex(sync_intervals)
    blocked_index = _IntervalIndex(blocked_intervals)
    cpu_op_index = _IntervalIndex(cpu_ops)

    span_by_key: dict[tuple[str, int], _Span] = {
        (sp.stage, sp.repetition): sp for sp in stage_spans
    }
    all_keys = sorted(set(span_by_key.keys()) | set(stage_gpu_intervals.keys()))

    for key in all_keys:
        stage, rep = key
        intervals = stage_gpu_intervals.get(key, [])
        merged = merge_intervals(intervals)

        if key in span_by_key:
            sp = span_by_key[key]
            # Async GPU kernels launched inside the stage can finish slightly after
            # the CPU record_function exits; include them in the stage GPU window.
            win_start = sp.start_us
            win_end = max(sp.end_us, merged[-1][1]) if merged else sp.end_us
        elif merged:
            win_start = merged[0][0]
            win_end = merged[-1][1]
        else:
            continue

        # Clamp merged intervals to [win_start, win_end] and sum busy time.
        clamped = [
            (max(win_start, s), min(win_end, e))
            for s, e in merged
            if min(win_end, e) > max(win_start, s)
        ]
        busy_us = sum(e - s for s, e in clamped)
        result.stage_windows_us[key] = (win_start, win_end)
        result.stage_busy_us[key] = busy_us

        # Compute idle gaps between clamped busy intervals inside [win_start, win_end].
        raw_gaps: list[tuple[float, float]] = []
        cursor = win_start
        for bs, be in clamped:
            if bs > cursor:
                raw_gaps.append((cursor, bs))
            cursor = max(cursor, be)
        if win_end > cursor:
            raw_gaps.append((cursor, win_end))

        # Index kernel launch timestamps by GPU start time for lookup.
        launch_by_gpu_start = {
            gpu_s: cpu_s for gpu_s, cpu_s in stage_kernel_launches.get(key, [])
        }
        launch_index = _IntervalIndex(stage_launch_calls.get(key, []))

        for gs, ge in raw_gaps:
            gdur = ge - gs
            if gdur < min_gap_us:
                continue
            next_launch = launch_by_gpu_start.get(ge)
            cause, host_act = _attribute_gap(
                gs,
                ge,
                sync_index=sync_index,
                blocked_index=blocked_index,
                launch_index=launch_index,
                cpu_op_index=cpu_op_index,
                next_kernel_launch_us=next_launch,
            )
            result.gaps.append(
                GapRecord(
                    run_id=run_id,
                    config_id=config_id,
                    workload=workload,
                    stage=stage,
                    repetition=rep,
                    start_ns=int(round(gs * 1000.0)),
                    end_ns=int(round(ge * 1000.0)),
                    duration_us=gdur,
                    cause=cause,
                    concurrent_host_activity=host_act,
                )
            )

    return result


def parse_chrome_trace_file(
    path: Path | str,
    *,
    run_id: str,
    config_id: str,
    workload: str,
    tier: Tier = Tier.TIER_1,
    default_stage: str = "unscoped",
    default_repetition: int = 0,
    min_gap_us: float = 10.0,
    stage_classifier: Optional[Callable[[dict[str, Any]], Optional[tuple[str, int]]]] = None,
) -> TraceParseResult:
    """Load and parse a `.json` or `.json.gz` Chrome trace file."""
    events = load_chrome_trace(path)
    return parse_chrome_trace_events(
        events,
        run_id=run_id,
        config_id=config_id,
        workload=workload,
        tier=tier,
        default_stage=default_stage,
        default_repetition=default_repetition,
        min_gap_us=min_gap_us,
        stage_classifier=stage_classifier,
    )


def apply_trace_to_stage_records(
    parsed: TraceParseResult,
    records: list[StageRecord],
    *,
    vendor: Vendor = Vendor.NVIDIA,
) -> None:
    """Backfill Tier 1 CUPTI aggregates into matching `StageRecord` instances."""
    by_key: dict[tuple[str, int], StageRecord] = {
        (r.stage, r.repetition): r for r in records
    }

    kernels_by_key: dict[tuple[str, int], list[KernelRecord]] = {}
    for k in parsed.kernels:
        kernels_by_key.setdefault((k.stage, k.repetition), []).append(k)

    transfers_by_key: dict[tuple[str, int], list[TransferRecord]] = {}
    for t in parsed.transfers:
        transfers_by_key.setdefault((t.stage, t.repetition), []).append(t)

    gaps_by_key: dict[tuple[str, int], list[GapRecord]] = {}
    for g in parsed.gaps:
        gaps_by_key.setdefault((g.stage, g.repetition), []).append(g)

    for key, rec in by_key.items():
        ks = kernels_by_key.get(key, [])
        ts = transfers_by_key.get(key, [])
        gs = gaps_by_key.get(key, [])
        has_window = key in parsed.stage_windows_us

        if not (ks or ts or gs or has_window):
            continue

        rec.gpu_vendor = vendor
        rec.gpu_kernel_count = len(ks)
        rec.gpu_kernel_time_s = sum(k.duration_us for k in ks) / 1e6

        h2d_bytes = sum(t.bytes_transferred for t in ts if t.direction == "h2d")
        d2h_bytes = sum(t.bytes_transferred for t in ts if t.direction == "d2h")
        rec.copy_engine_bytes_h2d = h2d_bytes
        rec.copy_engine_bytes_d2h = d2h_bytes
        # Exact CUPTI memcpy bytes supersede coarse NVML PCIe throughput estimates.
        rec.pcie_h2d_bytes = h2d_bytes
        rec.pcie_d2h_bytes = d2h_bytes

        if has_window:
            win_s, win_e = parsed.stage_windows_us[key]
            busy_us = parsed.stage_busy_us.get(key, 0.0)
            rec.gpu_idle_time_s = max(0.0, (win_e - win_s) - busy_us) / 1e6
            rec.gpu_idle_attributed_launch_s = (
                sum(g.duration_us for g in gs if g.cause == "launch") / 1e6
            )
            rec.gpu_idle_attributed_host_s = (
                sum(g.duration_us for g in gs if g.cause == "host_cpu") / 1e6
            )
            rec.gpu_idle_attributed_blocked_s = (
                sum(
                    g.duration_us
                    for g in gs
                    if g.cause in ("io_or_network_blocked", "sync")
                )
                / 1e6
            )
            rec.gpu_idle_unattributed_s = (
                sum(g.duration_us for g in gs if g.cause == "unattributed") / 1e6
            )
