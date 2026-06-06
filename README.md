# iprof

Stage-level profiling harness for LLM inference workloads. Reduces every stage of
every workload to the same fixed resource vector so that multiplexing decisions
become computable rather than heuristic.

Design doc: `InferenceProfilingHarness_Design.md`.

## Status

M1 skeleton in place:
- Capability probe (`iprof.core.probe`) with 12 capabilities, fail-soft.
- Collector base classes (`iprof.collectors.base`), interval and sampling variants.
- Run runner with stage context manager (`iprof.core.runner`).
- Reference collectors:
  - `PsutilProcessCollector`: user/system CPU, RSS delta, context switches, page faults.
  - `NvmlEnergyCollector`: exact joules from NVML total-energy counter, plus avg power.
- Smoke tests passing on CPU-only environments.

Not yet built: Parquet schema writers, manifest, config loader, CLI, remaining
collectors (CUPTI, DCGM, RAPL, proc/io storage, network, sampling collectors for
power/clocks/throttle), analysis (roofline, complementarity scoring).

## Install

```bash
# CPU-only dev machine
pip install -e .

# GPU node with NVIDIA tools
pip install -e ".[standard]"

# Full dev environment
pip install -e ".[dev,standard]"
```

## Use

```python
from iprof.core.probe import probe_environment
from iprof.core.runner import make_run
from iprof.core.types import Phase, Tier
from iprof.collectors.psutil_process import PsutilProcessCollector
from iprof.collectors.nvml_energy import NvmlEnergyCollector

probe = probe_environment()
run = make_run(
    workload="rag",
    tier=Tier.TIER_0,
    output_dir="/tmp/run",
    capabilities=probe.available,
    collectors=[PsutilProcessCollector, NvmlEnergyCollector],
)
with run:
    with run.stage("embed", phase=Phase.ONLINE) as rec:
        rec.metadata["batch_size"] = 32
        do_embedding()
    with run.stage("decode", phase=Phase.ONLINE):
        generate_tokens()

for r in run.records:
    print(r.stage, r.wall_time_s, r.cpu_user_s, r.gpu_energy_j)
```

## Adding a collector

1. Subclass `IntervalCollector` (cumulative counters) or `SamplingCollector` (TBD, background thread).
2. Declare `required: ClassVar[frozenset[Capability]]`.
3. Implement `run_start`, `_snapshot`, `_write_delta` (interval) or the sampling loop.
4. Only touch the record fields your collector is responsible for.

If a needed capability isn't in `iprof.core.probe`, add it to the `Capability`
enum and a probe function to `_PROBES`.

## Adding a workload

TBD (M4). The interface will be one file per workload declaring stages and
implementing `setup(config)` and `run(request_batch)`, wrapping each stage in
`run.stage(...)`.
