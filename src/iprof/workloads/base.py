"""
Workload plugin contract and zero-harness-edit plugin discovery.

Design Doc Section 8.2 defines the modularity gate: adding a new workload must
require creating ONE new Python file with ZERO edits to harness core files.

A plugin subclasses `WorkloadPlugin`, sets a unique `name`, and implements:
  - `declare_stages()`: names, offline/online phase, expected primary resource
  - `config_space()`: legal knobs, types, defaults, and bounds/choices
  - `setup(config, run)`: one-time prep (instrumented with `run.stage(...)`)
  - `run(request_batch, run)`: request-path execution (instrumented with `run.stage(...)`)

`discover_plugins()` automatically scans `iprof.workloads.*` via `pkgutil`,
and `load_plugin()` also supports external `module.path:ClassName` specs so
collaborators can run plugins outside the package without touching `iprof`.
"""

from __future__ import annotations

import abc
import importlib
import inspect
import pkgutil
from dataclasses import dataclass
from typing import Any, ClassVar, Optional

from ..core.runner import Run
from ..core.types import Phase


@dataclass(frozen=True)
class StageSpec:
    """Metadata declared by a plugin for one stage (used for reporting/validation)."""
    name: str
    phase: Phase
    expected_primary_resource: str
    description: str = ""


@dataclass(frozen=True)
class KnobSpec:
    """Declaration and validation rule for one workload configuration knob."""
    name: str
    kind: str  # "int", "float", "str", "bool"
    default: Any
    choices: Optional[tuple[Any, ...]] = None
    min_value: Optional[float] = None
    max_value: Optional[float] = None
    description: str = ""

    def validate(self, value: Any) -> Any:
        if self.kind == "bool":
            if not isinstance(value, bool):
                raise ValueError(f"knob '{self.name}' expects bool, got {type(value).__name__}")
        elif self.kind == "int":
            if isinstance(value, bool) or not isinstance(value, int):
                raise ValueError(f"knob '{self.name}' expects int, got {type(value).__name__}")
        elif self.kind == "float":
            if isinstance(value, bool) or not isinstance(value, (int, float)):
                raise ValueError(f"knob '{self.name}' expects float, got {type(value).__name__}")
            value = float(value)
        elif self.kind == "str":
            if not isinstance(value, str):
                raise ValueError(f"knob '{self.name}' expects str, got {type(value).__name__}")

        if self.choices is not None and value not in self.choices:
            raise ValueError(
                f"knob '{self.name}' value {value!r} not in allowed choices {self.choices!r}"
            )
        if self.min_value is not None and value < self.min_value:
            raise ValueError(
                f"knob '{self.name}' value {value!r} < min_value {self.min_value!r}"
            )
        if self.max_value is not None and value > self.max_value:
            raise ValueError(
                f"knob '{self.name}' value {value!r} > max_value {self.max_value!r}"
            )
        return value


class WorkloadPlugin(abc.ABC):
    """Abstract base class for every workload plugged into `iprof`."""

    name: ClassVar[str] = ""
    description: ClassVar[str] = ""

    @abc.abstractmethod
    def declare_stages(self) -> list[StageSpec]:
        """Declare every stage name, phase, and expected primary resource."""

    @abc.abstractmethod
    def config_space(self) -> list[KnobSpec]:
        """Declare all legal configuration knobs and their defaults/ranges."""

    @abc.abstractmethod
    def setup(self, config: dict[str, Any], run: Run) -> None:
        """One-time setup (model load, index build/load), instrumented via `run.stage`."""

    @abc.abstractmethod
    def run(self, request_batch: Any, run: Run) -> Any:
        """Execute one request batch, wrapping each stage in `with run.stage(...)`."""

    def make_request_batch(self, config: dict[str, Any]) -> Any:
        """Build a default request batch from `config` for CLI/sweep execution."""
        return {"batch_size": config.get("batch_size", 1)}

    def teardown(self) -> None:
        """Optional cleanup hook called after all repetitions in a cell finish."""

    def validate_config(self, raw_config: dict[str, Any]) -> dict[str, Any]:
        """Apply defaults from `config_space()`, validate types/bounds, and preserve extras."""
        specs = {k.name: k for k in self.config_space()}
        resolved: dict[str, Any] = {}
        for name, spec in specs.items():
            val = raw_config.get(name, spec.default)
            resolved[name] = spec.validate(val)
        # Preserve any extra workload keys not explicitly listed in config_space.
        for k, v in raw_config.items():
            if k not in resolved:
                resolved[k] = v
        return resolved


def discover_plugins(package_name: str = "iprof.workloads") -> dict[str, type[WorkloadPlugin]]:
    """Auto-discover every concrete `WorkloadPlugin` subclass under `package_name`."""
    pkg = importlib.import_module(package_name)
    found: dict[str, type[WorkloadPlugin]] = {}
    pkg_path = getattr(pkg, "__path__", None)
    if not pkg_path:
        return found

    for mod_info in pkgutil.iter_modules(pkg_path):
        if mod_info.name.startswith("_") or mod_info.name == "base":
            continue
        mod = importlib.import_module(f"{package_name}.{mod_info.name}")
        for _, obj in inspect.getmembers(mod, inspect.isclass):
            if (
                issubclass(obj, WorkloadPlugin)
                and obj is not WorkloadPlugin
                and not inspect.isabstract(obj)
                and obj.name
            ):
                found[obj.name] = obj
    return found


def load_plugin(spec: str, *, package_name: str = "iprof.workloads") -> WorkloadPlugin:
    """Instantiate a plugin by registered name or explicit `module.path:ClassName`."""
    if ":" in spec:
        mod_path, cls_name = spec.split(":", 1)
        mod = importlib.import_module(mod_path)
        cls = getattr(mod, cls_name)
        if not (inspect.isclass(cls) and issubclass(cls, WorkloadPlugin)):
            raise TypeError(f"{spec!r} is not a WorkloadPlugin subclass")
        return cls()

    plugins = discover_plugins(package_name=package_name)
    if spec not in plugins:
        avail = ", ".join(sorted(plugins)) or "(none)"
        raise KeyError(f"unknown workload plugin {spec!r}; discovered: {avail}")
    return plugins[spec]()
