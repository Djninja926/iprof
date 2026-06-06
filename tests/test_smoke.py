"""
End-to-end smoke test on a synthetic workload.

Runs on any Linux box, no CUDA required. Proves:
  1. Capability probe returns without exceptions.
  2. Runner activates only collectors whose requirements are met.
  3. A stage produces a StageRecord with the expected fields populated.
  4. RSS delta reflects a real allocation.
  5. CPU user time reflects a real busy loop.

This is the M2 validation approach in miniature: measure a workload with a known
answer and check that what comes out matches. On real hardware we replace the
synthetic loop with a known GEMM and check achieved FLOPs against peak.
"""

from __future__ import annotations

import tempfile

from iprof.collectors.gpu_energy import AmdEnergyCollector, NvidiaEnergyCollector
from iprof.collectors.psutil_process import PsutilProcessCollector
from iprof.core.probe import probe_environment
from iprof.core.runner import make_run
from iprof.core.types import Capability, Phase, Tier, Vendor


def test_probe_returns_something():
    result = probe_environment()
    # PSUTIL should always be present because it's a core dep.
    assert Capability.PSUTIL in result.available
    # Every absent capability must have a reason.
    for cap, reason in result.reasons.items():
        assert reason, f"{cap} marked absent with empty reason"


def test_runner_activates_available_collectors_only():
    probe = probe_environment()
    with tempfile.TemporaryDirectory() as tmp:
        run = make_run(
            workload="synthetic",
            tier=Tier.TIER_0,
            output_dir=tmp,
            capabilities=probe.available,
            collectors=[PsutilProcessCollector, NvidiaEnergyCollector,
                        AmdEnergyCollector],
        )
        with run:
            # psutil should activate on any Linux box.
            assert "psutil_process" in run.active_collector_names
            disabled = [n for n, _ in run.disabled_collectors]
            # On a box with no NVIDIA GPU, the NVIDIA energy collector is disabled.
            if Capability.NVML_ENERGY not in probe.available:
                assert "nvidia_energy" in disabled
            # On a box with no AMD GPU, the AMD energy collector is disabled.
            if Capability.ROCM_SMI not in probe.available:
                assert "amd_energy" in disabled


def test_vendor_neutral_gpu_collectors_coexist():
    """Both vendor energy collectors can be requested together; whichever vendor
    is present activates, the other disables cleanly. This is the core of the
    vendor-neutral design: the caller lists both and the harness sorts it out."""
    probe = probe_environment()
    with tempfile.TemporaryDirectory() as tmp:
        run = make_run(
            workload="synthetic",
            tier=Tier.TIER_0,
            output_dir=tmp,
            capabilities=probe.available,
            collectors=[NvidiaEnergyCollector, AmdEnergyCollector],
        )
        with run:
            active = set(run.active_collector_names)
            # At most one GPU vendor collector should be active in a normal single
            # -vendor environment. Never both on a single-vendor box.
            assert not ({"nvidia_energy", "amd_energy"} <= active)


def test_stage_populates_record():
    probe = probe_environment()
    with tempfile.TemporaryDirectory() as tmp:
        run = make_run(
            workload="synthetic",
            tier=Tier.TIER_0,
            output_dir=tmp,
            capabilities=probe.available,
            collectors=[PsutilProcessCollector],
        )
        with run:
            with run.stage("busy", phase=Phase.ONLINE) as rec:
                # A busy loop plus an allocation. Both should be visible in the record.
                blob = bytearray(50 * 1024 * 1024)  # 50 MB
                acc = 0
                for i in range(2_000_000):
                    acc += i * i
                rec.metadata["synthetic_acc"] = acc
                # Keep blob alive until stage end.
                blob[0] = 1

        assert len(run.records) == 1
        r = run.records[0]

        # Timing was populated.
        assert r.wall_time_s > 0
        assert r.end_ns > r.start_ns

        # CPU time was recorded and is nonzero (busy loop).
        assert r.cpu_user_s is not None
        assert r.cpu_user_s > 0

        # RSS delta reflects the 50 MB alloc, at least loosely. Allow slack for
        # the allocator; the point is a large-positive delta, not an exact number.
        assert r.rss_delta_bytes is not None
        assert r.rss_delta_bytes > 20 * 1024 * 1024

        # Workload-provided metadata survives.
        assert "synthetic_acc" in r.metadata


def test_multiple_stages_get_separate_repetition_ids():
    probe = probe_environment()
    with tempfile.TemporaryDirectory() as tmp:
        run = make_run(
            workload="synthetic",
            tier=Tier.TIER_0,
            output_dir=tmp,
            capabilities=probe.available,
            collectors=[PsutilProcessCollector],
        )
        with run:
            for _ in range(3):
                with run.stage("embed", phase=Phase.ONLINE):
                    _ = sum(range(1000))
            with run.stage("decode", phase=Phase.ONLINE):
                _ = sum(range(1000))

        assert len(run.records) == 4
        embed_reps = [r.repetition for r in run.records if r.stage == "embed"]
        assert sorted(embed_reps) == [0, 1, 2]
        decode = [r for r in run.records if r.stage == "decode"]
        assert len(decode) == 1
        assert decode[0].repetition == 0
