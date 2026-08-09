# Plugin Authoring Guide

Adding a new inference workload to `iprof` requires creating **one Python file** with **zero edits** to any harness core file (`iprof.core`, `iprof.collectors`, `iprof.schema`, or `iprof.analysis`).

Once your plugin emits `StageRecord` rows through `run.stage(...)`, every downstream tool works automatically: Tier 0/1/2 collectors, `manifest.json`, Parquet schemas, resumable grid sweeps, roofline placement, bottleneck corroboration, 8-axis resource vectors, complementarity ranking, and dual-process co-location.

---

## The 4-Method Contract

Create `src/iprof/workloads/my_workload.py` (or any external Python module referenced as `my_module:MyPlugin` in TOML) and subclass `WorkloadPlugin`:

```python
from typing import Any, ClassVar
from iprof.core.runner import Run
from iprof.core.types import Phase
from iprof.workloads import KnobSpec, StageSpec, WorkloadPlugin


class SpeculativeDecodePlugin(WorkloadPlugin):
    name: ClassVar[str] = "speculative_decode"
    description: ClassVar[str] = "Draft + target verification speculative decoding."

    def declare_stages(self) -> list[StageSpec]:
        return [
            StageSpec("model_load", Phase.OFFLINE, "storage_and_pcie"),
            StageSpec("draft_tokens", Phase.ONLINE, "gpu_mem_bw"),
            StageSpec("target_verify", Phase.ONLINE, "gpu_compute"),
        ]

    def config_space(self) -> list[KnobSpec]:
        return [
            KnobSpec("batch_size", "int", default=1, min_value=1, max_value=64),
            KnobSpec("draft_k", "int", default=4, min_value=1, max_value=16),
        ]

    def setup(self, config: dict[str, Any], run: Run) -> None:
        self._cfg = config
        with run.stage("model_load", phase=Phase.OFFLINE):
            # Load draft and target models here
            pass

    def run(self, request_batch: Any, run: Run) -> Any:
        b = request_batch["batch_size"]
        with run.stage("draft_tokens", phase=Phase.ONLINE) as rec:
            rec.batch_size = b
            rec.output_tokens = self._cfg["draft_k"]
            # Run K draft decode steps
        with run.stage("target_verify", phase=Phase.ONLINE) as rec:
            rec.batch_size = b
            rec.input_tokens = self._cfg["draft_k"]
            # Run parallel target verification forward pass
```

---

## Rules for Clean Measurements

1. **Instrument setup too**: Wrap model and index loading in `with run.stage("model_load", phase=Phase.OFFLINE):` so startup storage/PCIe costs are measured instead of hidden.
2. **Synchronize CUDA at stage boundaries**: Inside GPU stages, call `torch.cuda.synchronize()` before exiting `with run.stage(...)` so asynchronous kernels finish inside the stage's wall-time and energy window.
3. **Populate shape fields directly**: Set `rec.batch_size`, `rec.input_tokens`, `rec.output_tokens`, `rec.gpu_kv_cache_bytes`, and `rec.host_pinned_bytes` when known. Use `rec.metadata[...]` for workload-specific extras. Never write collector fields (`gpu_energy_j`, `cpu_user_s`, etc.) from workload code.
4. **Mark external network/RPC waits**: Wrap remote vector DB or RPC calls in `with measure_net_blocked(rec):` so Tier 0 records `net_blocked_time_s` and Tier 1 CUPTI gap analysis labels the concurrent GPU idle window `io_or_network_blocked`.
5. **Keep stage names stable**: Use consistent lowercase stage names across configurations so grid sweeps and cross-workload complementarity tables align cleanly.

---

## Verify Discovery & Run

```bash
iprof plugins
iprof run my_sweep.toml --dry-run
iprof run my_sweep.toml
iprof analyze runs/my_sweep
```
