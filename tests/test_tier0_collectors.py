"""
Phase 2 (M1b) unit tests: SamplingCollector and all Tier 0 collectors.

Every test runs cleanly on CPU-only Windows or Linux machines using synthetic
sysfs/proc files and mock NVML/amdsmi/torch backends where hardware is absent.
"""

from __future__ import annotations

import time
from pathlib import Path
from types import SimpleNamespace
from typing import ClassVar

import pytest

from iprof.collectors import (
    DEFAULT_TIER0_COLLECTORS,
    AmdGpuMemoryCollector,
    NetworkCollector,
    NvidiaGpuMemoryCollector,
    NvmlSamplingCollector,
    ProcIoCollector,
    RaplCollector,
    SamplePoint,
    SamplingCollector,
    measure_net_blocked,
)
from iprof.collectors.cpu_sampling import compute_pmu_deltas
from iprof.collectors.gpu_sampling import decode_nvml_throttle_reasons
from iprof.collectors.network import parse_proc_net_snmp_retransmits
from iprof.collectors.proc_io import parse_proc_io
from iprof.collectors.rapl import discover_rapl_domains, rapl_delta_uj
from iprof.core.probe import probe_environment
from iprof.core.runner import make_run
from iprof.core.types import Capability, Phase, RunContext, StageRecord, Tier, Vendor
from iprof.schema import read_manifest, read_stages, read_timeseries


def _make_ctx(tmp_path: Path, caps: set[Capability] | None = None) -> RunContext:
    return RunContext.new(
        workload="unit_test",
        tier=Tier.TIER_0,
        output_dir=str(tmp_path),
        capabilities=caps if caps is not None else {Capability.PSUTIL},
    )


def _make_record(start_ns: int = 1000, end_ns: int = 2000) -> StageRecord:
    return StageRecord(
        run_id="r1",
        config_id="c1",
        workload="unit_test",
        stage="s1",
        phase=Phase.ONLINE,
        repetition=0,
        tier=Tier.TIER_0,
        start_ns=start_ns,
        end_ns=end_ns,
        wall_time_s=(end_ns - start_ns) / 1e9,
    )


# ---------------------------------------------------------------------------
# 1. SamplingCollector: short-stage 0-sample rule & window slicing
# ---------------------------------------------------------------------------

class _FakeSampler(SamplingCollector):
    required: ClassVar[frozenset[Capability]] = frozenset()
    name: ClassVar[str] = "fake_sampler"

    def __init__(self, ctx: RunContext) -> None:
        super().__init__(ctx, interval_s=10.0)
        self.aggregate_calls = 0

    def run_start(self) -> None:
        # Don't spawn a thread; test injects samples directly via _samples.
        pass

    def _sample(self) -> dict[str, float]:
        return {"gpu_sm_clock_mhz": 1500.0}

    def _aggregate_samples(self, record: StageRecord, window: list[SamplePoint]) -> None:
        self.aggregate_calls += 1
        vals = [pt.metrics["gpu_sm_clock_mhz"] for pt in window]
        record.gpu_sm_clock_avg_mhz = sum(vals) / len(vals)


def test_sampling_collector_short_stage_zero_samples_leaves_fields_none(tmp_path: Path):
    ctx = _make_ctx(tmp_path)
    col = _FakeSampler(ctx)
    # Samples exist BEFORE and AFTER the 2 ms stage, none inside [10_000, 12_000].
    col._samples.append(SamplePoint(timestamp_ns=5_000, metrics={"gpu_sm_clock_mhz": 1200.0}))
    col._samples.append(SamplePoint(timestamp_ns=20_000, metrics={"gpu_sm_clock_mhz": 1500.0}))

    rec = _make_record(start_ns=10_000, end_ns=12_000)
    col.stage_end("tokenize", rec)

    assert col.aggregate_calls == 0
    assert rec.gpu_sm_clock_avg_mhz is None  # NEVER 0!
    assert rec.sample_count == 0
    assert rec.metadata["fake_sampler_sample_count"] == 0


def test_sampling_collector_slices_in_window_samples_and_tags_timeseries(tmp_path: Path):
    ctx = _make_ctx(tmp_path)
    col = _FakeSampler(ctx)
    col._samples.extend([
        SamplePoint(timestamp_ns=5_000, metrics={"gpu_sm_clock_mhz": 900.0}),
        SamplePoint(timestamp_ns=10_500, metrics={"gpu_sm_clock_mhz": 1400.0}),
        SamplePoint(timestamp_ns=11_500, metrics={"gpu_sm_clock_mhz": 1600.0}),
        SamplePoint(timestamp_ns=20_000, metrics={"gpu_sm_clock_mhz": 900.0}),
    ])

    rec = _make_record(start_ns=10_000, end_ns=12_000)
    col.stage_end("prefill", rec)

    assert col.aggregate_calls == 1
    assert rec.gpu_sm_clock_avg_mhz == pytest.approx(1500.0)
    assert rec.sample_count == 2
    assert rec.metadata["fake_sampler_sample_count"] == 2

    ts = col.collect_timeseries()
    assert len(ts) == 4
    in_stage = [s for s in ts if s.stage == "prefill"]
    assert len(in_stage) == 2
    assert all(s.repetition == 0 for s in in_stage)


# ---------------------------------------------------------------------------
# 2. ProcIoCollector (/proc/<pid>/io)
# ---------------------------------------------------------------------------

def test_proc_io_parser_and_cold_vs_warm_cache_deltas(tmp_path: Path):
    io_file = tmp_path / "proc_io"
    io_file.write_text(
        "rchar: 1000\n"
        "wchar: 200\n"
        "syscr: 10\n"
        "syscw: 2\n"
        "read_bytes: 0\n"
        "write_bytes: 0\n"
        "cancelled_write_bytes: 0\n",
        encoding="utf-8",
    )
    snap0 = parse_proc_io(io_file.read_text(encoding="utf-8"))
    assert snap0.rchar == 1000 and snap0.syscr == 10

    ctx = _make_ctx(tmp_path, {Capability.PROC_IO})
    col = ProcIoCollector(ctx, proc_io_path=io_file)
    col.run_start()

    # Stage 1: cold disk read of 4 MiB (hits block device)
    col.stage_start("model_load_cold")
    io_file.write_text(
        f"rchar: {1000 + 4_194_304}\n"
        "wchar: 200\n"
        "syscr: 522\n"
        "syscw: 2\n"
        "read_bytes: 4194304\n"
        "write_bytes: 0\n",
        encoding="utf-8",
    )
    r_cold = _make_record()
    col.stage_end("model_load_cold", r_cold)
    assert r_cold.io_syscall_read_bytes == 4_194_304
    assert r_cold.io_block_read_bytes == 4_194_304
    assert r_cold.io_read_count == 512

    # Stage 2: warm page cache read of 4 MiB (0 block bytes!)
    col.stage_start("model_load_warm")
    io_file.write_text(
        f"rchar: {1000 + 8_388_608}\n"
        "wchar: 200\n"
        "syscr: 1034\n"
        "syscw: 2\n"
        "read_bytes: 4194304\n"
        "write_bytes: 0\n",
        encoding="utf-8",
    )
    r_warm = _make_record()
    col.stage_end("model_load_warm", r_warm)
    assert r_warm.io_syscall_read_bytes == 4_194_304
    assert r_warm.io_block_read_bytes == 0
    assert r_warm.io_read_count == 512


# ---------------------------------------------------------------------------
# 3. NetworkCollector & measure_net_blocked
# ---------------------------------------------------------------------------

def test_parse_proc_net_snmp_retransmits_and_blocked_helper(tmp_path: Path):
    snmp_text = (
        "Ip: Forwarding DefaultTTL\n"
        "Ip: 2 64\n"
        "Tcp: RtoAlgorithm RtoMin ActiveOpens RetransSegs InErrs\n"
        "Tcp: 1 200 45 12 0\n"
    )
    assert parse_proc_net_snmp_retransmits(snmp_text) == 12

    snmp_file = tmp_path / "snmp"
    snmp_file.write_text(snmp_text, encoding="utf-8")

    ctx = _make_ctx(tmp_path, {Capability.PSUTIL})
    col = NetworkCollector(ctx, snmp_path=snmp_file)
    col.run_start()
    col.stage_start("retrieve_external")

    snmp_file.write_text(
        "Tcp: RtoAlgorithm RtoMin ActiveOpens RetransSegs InErrs\n"
        "Tcp: 1 200 46 15 0\n",
        encoding="utf-8",
    )
    rec = _make_record()
    with measure_net_blocked(rec):
        time.sleep(0.015)
    with measure_net_blocked(rec):
        time.sleep(0.015)
    col.stage_end("retrieve_external", rec)

    assert rec.net_bytes_sent is not None and rec.net_bytes_sent >= 0
    assert rec.net_bytes_recv is not None and rec.net_bytes_recv >= 0
    assert rec.net_retransmits == 3
    assert rec.net_blocked_time_s is not None and rec.net_blocked_time_s >= 0.02


def test_network_collector_missing_snmp_keeps_retransmits_none(tmp_path: Path):
    ctx = _make_ctx(tmp_path, {Capability.PSUTIL})
    col = NetworkCollector(ctx, snmp_path=tmp_path / "does_not_exist")
    col.run_start()
    col.stage_start("s")
    rec = _make_record()
    col.stage_end("s", rec)
    assert rec.net_retransmits is None


# ---------------------------------------------------------------------------
# 4. RaplCollector (wraparound + multi-socket + optional DRAM)
# ---------------------------------------------------------------------------

def test_rapl_wraparound_math():
    # Normal increment
    assert rapl_delta_uj(100_000, 250_000, 1_000_000) == 150_000
    # Single rollover across max_energy_range_uj
    assert rapl_delta_uj(990_000, 20_000, 1_000_000) == 30_000


def test_rapl_collector_multi_socket_and_rollover(tmp_path: Path):
    rapl_root = tmp_path / "intel-rapl"
    # Use '-' instead of ':' in synthetic dir names so the test runs on Windows NTFS too.
    pkg0 = rapl_root / "intel-rapl-0"
    dram0 = pkg0 / "intel-rapl-0-0"
    pkg1 = rapl_root / "intel-rapl-1"
    for d in (pkg0, dram0, pkg1):
        d.mkdir(parents=True)

    (pkg0 / "name").write_text("package-0\n", encoding="utf-8")
    (pkg0 / "max_energy_range_uj").write_text("1000000\n", encoding="utf-8")
    (pkg0 / "energy_uj").write_text("950000\n", encoding="utf-8")

    (dram0 / "name").write_text("dram\n", encoding="utf-8")
    (dram0 / "max_energy_range_uj").write_text("500000\n", encoding="utf-8")
    (dram0 / "energy_uj").write_text("100000\n", encoding="utf-8")

    (pkg1 / "name").write_text("package-1\n", encoding="utf-8")
    (pkg1 / "max_energy_range_uj").write_text("1000000\n", encoding="utf-8")
    (pkg1 / "energy_uj").write_text("200000\n", encoding="utf-8")

    domains = discover_rapl_domains(rapl_root)
    assert len(domains) == 3

    ctx = _make_ctx(tmp_path, {Capability.RAPL})
    col = RaplCollector(ctx, base_dir=rapl_root)
    col.run_start()
    col.stage_start("index_build")

    # pkg0 rolls over: (1_000_000 - 950_000) + 150_000 = 200_000 uJ (0.2 J)
    (pkg0 / "energy_uj").write_text("150000\n", encoding="utf-8")
    # pkg1 increments: 500_000 - 200_000 = 300_000 uJ (0.3 J) -> total pkg = 0.5 J
    (pkg1 / "energy_uj").write_text("500000\n", encoding="utf-8")
    # dram0 increments: 250_000 - 100_000 = 150_000 uJ (0.15 J)
    (dram0 / "energy_uj").write_text("250000\n", encoding="utf-8")

    rec = _make_record()
    col.stage_end("index_build", rec)
    assert rec.cpu_energy_j == pytest.approx(0.5)
    assert rec.dram_energy_j == pytest.approx(0.15)


def test_rapl_collector_package_only_keeps_dram_none(tmp_path: Path):
    rapl_root = tmp_path / "intel-rapl"
    pkg0 = rapl_root / "intel-rapl-0"
    pkg0.mkdir(parents=True)
    (pkg0 / "name").write_text("package-0\n", encoding="utf-8")
    (pkg0 / "max_energy_range_uj").write_text("1000000\n", encoding="utf-8")
    (pkg0 / "energy_uj").write_text("100000\n", encoding="utf-8")

    ctx = _make_ctx(tmp_path, {Capability.RAPL})
    col = RaplCollector(ctx, base_dir=rapl_root)
    col.run_start()
    col.stage_start("tokenize")
    (pkg0 / "energy_uj").write_text("150000\n", encoding="utf-8")
    rec = _make_record()
    col.stage_end("tokenize", rec)

    assert rec.cpu_energy_j == pytest.approx(0.05)
    assert rec.dram_energy_j is None


# ---------------------------------------------------------------------------
# 5. GpuMemoryCollector (NVIDIA + AMD with mocked backends)
# ---------------------------------------------------------------------------

def test_nvidia_gpu_memory_collector_with_torch_and_nvml(tmp_path: Path):
    state = {"dev_used": 8_000_000_000, "alloc": 4_000_000_000, "hwm": 4_000_000_000, "res": 6_000_000_000}

    fake_nvml = SimpleNamespace(
        nvmlInit=lambda: None,
        nvmlShutdown=lambda: None,
        nvmlDeviceGetHandleByIndex=lambda i: f"handle-{i}",
        nvmlDeviceGetMemoryInfo=lambda h: SimpleNamespace(used=state["dev_used"]),
    )
    fake_torch = SimpleNamespace(
        cuda=SimpleNamespace(
            is_available=lambda: True,
            reset_peak_memory_stats=lambda idx: state.__setitem__("hwm", state["alloc"]),
            memory_allocated=lambda idx: state["alloc"],
            max_memory_allocated=lambda idx: state["hwm"],
            memory_reserved=lambda idx: state["res"],
        )
    )

    ctx = _make_ctx(tmp_path, {Capability.NVML})
    col = NvidiaGpuMemoryCollector(ctx, pynvml_mod=fake_nvml, torch_mod=fake_torch)
    col.run_start()
    col.stage_start("prefill")

    # Simulate activation spike + persistent KV cache growth + non-PyTorch FAISS index
    state["dev_used"] = 9_500_000_000
    state["hwm"] = 5_200_000_000
    state["alloc"] = 4_500_000_000
    state["res"] = 7_000_000_000

    rec = _make_record()
    col.stage_end("prefill", rec)
    col.run_end()

    assert rec.gpu_vendor is Vendor.NVIDIA
    assert rec.gpu_device_used_bytes == 9_500_000_000
    assert rec.gpu_alloc_high_water_bytes == 5_200_000_000
    assert rec.gpu_alloc_delta_bytes == 500_000_000
    assert rec.gpu_reserved_bytes == 7_000_000_000


def test_amd_gpu_memory_collector_mib_conversion(tmp_path: Path):
    fake_amdsmi = SimpleNamespace(
        amdsmi_init=lambda: None,
        amdsmi_shut_down=lambda: None,
        amdsmi_get_processor_handles=lambda: ["gpu0"],
        amdsmi_get_gpu_vram_usage=lambda dev: {"vram_used": 2048},
    )
    fake_torch_no_cuda = SimpleNamespace(cuda=SimpleNamespace(is_available=lambda: False))

    ctx = _make_ctx(tmp_path, {Capability.ROCM_SMI})
    col = AmdGpuMemoryCollector(ctx, amdsmi_mod=fake_amdsmi, torch_mod=fake_torch_no_cuda)
    col.run_start()
    col.stage_start("decode")
    rec = _make_record()
    col.stage_end("decode", rec)
    col.run_end()

    assert rec.gpu_vendor is Vendor.AMD
    assert rec.gpu_device_used_bytes == 2048 * 1024 * 1024
    assert rec.gpu_alloc_high_water_bytes is None


def test_amd_sampling_handles_na_average_socket_power(tmp_path: Path):
    """Regression for ROCm 10.2 MI300X: average_socket_power='N/A' must fall back
    to current_socket_power rather than short-circuiting on truthy 'N/A'."""
    from iprof.collectors import AmdSamplingCollector

    fake_amdsmi = SimpleNamespace(
        AmdSmiClkType=SimpleNamespace(SYS=0, MEM=1),
        AmdSmiTemperatureType=SimpleNamespace(EDGE=0),
        AmdSmiTemperatureMetric=SimpleNamespace(CURRENT=0),
        amdsmi_init=lambda: None,
        amdsmi_shut_down=lambda: None,
        amdsmi_get_processor_handles=lambda: ["gpu0"],
        amdsmi_get_power_info=lambda dev: {
            "socket_power": 148,
            "current_socket_power": 148,
            "average_socket_power": "N/A",
        },
        amdsmi_get_clock_info=lambda dev, clk: {"clk": 2100 if clk == 0 else 1300},
        amdsmi_get_temp_metric=lambda dev, t, m: 42.0,
    )
    ctx = _make_ctx(tmp_path, {Capability.ROCM_SMI})
    col = AmdSamplingCollector(ctx, amdsmi_mod=fake_amdsmi, start_thread=False)
    col.run_start()
    pt = col.sample_now()
    col.run_end()
    assert pt is not None
    assert pt.metrics["gpu_power_w"] == pytest.approx(148.0)


# ---------------------------------------------------------------------------
# 6. NvmlSamplingCollector (throttle bitmask, RX->H2D / TX->D2H, power priority)
# ---------------------------------------------------------------------------

def test_nvml_throttle_bitmask_decoding():
    # Benign idle bit (0x1) and app clock setting (0x2) must not count as throttling.
    assert decode_nvml_throttle_reasons(0x1) == []
    assert decode_nvml_throttle_reasons(0x3) == []
    # Power cap (0x4) + SW thermal slowdown (0x20)
    assert decode_nvml_throttle_reasons(0x1 | 0x4 | 0x20) == [
        "sw_power_cap",
        "sw_thermal_slowdown",
    ]


def test_nvml_sampling_aggregation_and_power_precedence(tmp_path: Path):
    tick = {"i": 0}
    readings = [
        # Sample 0: idle bit only (not throttled), 65 W, 1500 MHz SM, 60 C, NVDEC 80%, RX 2000 KB/s
        {"pwr": 65_000, "sm": 1500, "mem": 5000, "temp": 60, "mask": 0x1, "dec": 80, "enc": 0, "rx": 2000, "tx": 500},
        # Sample 1: sw_power_cap (0x4), 70 W, 1300 MHz SM, 68 C, NVDEC 40%, RX 4000 KB/s
        {"pwr": 70_000, "sm": 1300, "mem": 5000, "temp": 68, "mask": 0x4, "dec": 40, "enc": 10, "rx": 4000, "tx": 1500},
    ]

    def _cur():
        return readings[min(tick["i"], len(readings) - 1)]

    fake_nvml = SimpleNamespace(
        NVML_CLOCK_SM=0,
        NVML_CLOCK_MEM=1,
        NVML_TEMPERATURE_GPU=0,
        NVML_PCIE_UTIL_TX_BYTES=0,
        NVML_PCIE_UTIL_RX_BYTES=1,
        nvmlInit=lambda: None,
        nvmlShutdown=lambda: None,
        nvmlDeviceGetHandleByIndex=lambda i: "h0",
        nvmlDeviceGetPowerUsage=lambda h: _cur()["pwr"],
        nvmlDeviceGetClockInfo=lambda h, k: _cur()["sm"] if k == 0 else _cur()["mem"],
        nvmlDeviceGetTemperature=lambda h, t: _cur()["temp"],
        nvmlDeviceGetCurrentClocksThrottleReasons=lambda h: _cur()["mask"],
        nvmlDeviceGetDecoderUtilization=lambda h: (_cur()["dec"], 1000),
        nvmlDeviceGetEncoderUtilization=lambda h: (_cur()["enc"], 1000),
        nvmlDeviceGetPcieThroughput=lambda h, d: _cur()["rx"] if d == 1 else _cur()["tx"],
    )

    ctx = _make_ctx(tmp_path, {Capability.NVML})
    col = NvmlSamplingCollector(ctx, pynvml_mod=fake_nvml, start_thread=False)
    col.run_start()

    t0 = time.monotonic_ns()
    tick["i"] = 0
    col.sample_now()
    tick["i"] = 1
    col.sample_now()
    t1 = time.monotonic_ns()

    rec = _make_record(start_ns=t0, end_ns=t1)
    rec.wall_time_s = 2.0
    # Simulate exact NvidiaEnergyCollector having already written gpu_avg_power_w.
    rec.gpu_avg_power_w = 68.123
    col.stage_end("media_decode", rec)
    col.run_end()

    assert rec.gpu_vendor is Vendor.NVIDIA
    assert rec.gpu_sm_clock_avg_mhz == pytest.approx(1400.0)
    assert rec.gpu_mem_clock_avg_mhz == pytest.approx(5000.0)
    assert rec.gpu_temp_max_c == pytest.approx(68.0)
    assert rec.gpu_throttled_frac == pytest.approx(0.5)
    assert rec.gpu_throttle_reasons == "sw_power_cap"
    assert rec.nvdec_active_frac == pytest.approx(0.6)
    assert rec.nvenc_active_frac == pytest.approx(0.05)
    # Exact power from energy counter must NOT be overwritten by sampled power.
    assert rec.gpu_avg_power_w == pytest.approx(68.123)
    # RX mean = 3000 KB/s * 1024 * 2.0 s = 6_144_000 bytes H2D
    assert rec.pcie_h2d_bytes == 6_144_000
    # TX mean = 1000 KB/s * 1024 * 2.0 s = 2_048_000 bytes D2H
    assert rec.pcie_d2h_bytes == 2_048_000


# ---------------------------------------------------------------------------
# 7. CpuSamplingCollector, PerfPmu math, and end-to-end DEFAULT_TIER0_COLLECTORS
# ---------------------------------------------------------------------------

def test_pmu_delta_and_ipc_math():
    assert compute_pmu_deltas(1000, 3000, 500, 3500) == (2000, 3000, pytest.approx(1.5))
    assert compute_pmu_deltas(1000, 1000, 500, 500) == (0, 0, None)


def test_default_tier0_collectors_end_to_end_run(tmp_path: Path):
    probe = probe_environment()
    out_dir = tmp_path / "tier0_e2e"
    run = make_run(
        workload="synthetic_tier0",
        tier=Tier.TIER_0,
        output_dir=str(out_dir),
        probe=probe,
        collectors=DEFAULT_TIER0_COLLECTORS,
    )
    with run:
        with run.stage("cpu_work", phase=Phase.ONLINE):
            # ~100 ms of real CPU work so CpuSamplingCollector captures multiple 20 ms ticks.
            t_end = time.monotonic() + 0.12
            acc = 0
            while time.monotonic() < t_end:
                for i in range(50_000):
                    acc += i * i

    assert "psutil_process" in run.active_collector_names
    assert "cpu_sampling" in run.active_collector_names
    assert "network" in run.active_collector_names

    stages = read_stages(out_dir / "stages.parquet")
    assert len(stages) == 1
    s = stages[0]
    assert s.cpu_user_s is not None and s.cpu_user_s > 0
    assert s.sample_count is not None and s.sample_count >= 1
    assert s.cpu_avg_active_cores is not None and s.cpu_avg_active_cores > 0
    assert s.cpu_max_active_cores is not None and s.cpu_max_active_cores >= 1
    assert s.net_bytes_sent is not None and s.net_bytes_recv is not None

    ts = read_timeseries(out_dir / "timeseries.parquet")
    assert len(ts) >= 1
    assert any(sample.source == "cpu_sampling" and sample.stage == "cpu_work" for sample in ts)

    manifest = read_manifest(out_dir / "manifest.json")
    assert "timeseries" in manifest["artifacts"]
    assert "stages" in manifest["artifacts"]
