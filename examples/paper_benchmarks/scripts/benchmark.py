# ruff: noqa: B008
"""Scaling benchmark for PhasedReactiveSystem construction, checking, and ticks.

The parent process runs each configuration in a fresh child interpreter so
that peak-memory measurements are isolated and so that a slow configuration
can be stopped after a wall-clock cutoff.  A child reports timing splits,
per-tick medians, hand-written reference timings, and tracemalloc peaks.
"""

from __future__ import annotations

import argparse
import gc
import json
import os
import platform
import random
import statistics
import subprocess
import sys
import tempfile
import time
import tracemalloc
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import casadi as ca
import matplotlib
import numpy as np
import regelum as rg
import z3
from regelum.core import _system as system_module

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

DEFAULT_TIMEOUT_SECONDS = 135.0
FULL_REPEATS = 5
QUICK_REPEATS = 2
SLOW_REPEATS = 3
SLOW_COMPILE_SECONDS = 10.0
WARMUP_TICKS = 3

NODE_SIZES = (10, 30, 100, 300, 1000, 3000)
PHASE_SIZES = (2, 4, 8, 16, 32, 64, 128, 256)
SCC_SIZES = (2, 4, 8, 16, 32, 64)
SCC_DEPTHS = (2, 4, 8, 16, 32, 64)
ODE_SIZES = (2, 4, 8, 16, 32, 64, 128, 256)
QUICK_NODES = (10, 100, 1000)
QUICK_PHASES = (2, 16, 128)
QUICK_SCC = (2, 8, 32)
QUICK_DEPTHS = (2, 8, 16)
QUICK_ODE = (2, 16, 64)

CHECK_KEYS = (
    ("compile_nodes", "check_nodes_s"),
    ("_phase_dependency_edges", "check_c1_s"),
    ("_topological_order", "check_c1_s"),
    ("_check_c3_for_phase", "check_c3_s"),
    ("_check_c2star_checks", "check_c2star_s"),
    ("_check_continuous_phase_contract", "check_continuous_s"),
    ("_check_cross_ode_system_coupling", "check_continuous_s"),
)


class SourceFloatNode(rg.Node):
    class State(rg.NodeState):
        value: float = rg.var(init=1.0)

    def update(self) -> State:
        return self.State(value=1.0)


class FanInFloatNode(rg.Node):
    class Inputs(rg.NodeInputs):
        left: float = rg.src()
        right: float = rg.src()

    class State(rg.NodeState):
        value: float = rg.var(init=0.0)

    def update(self, inputs: Inputs) -> State:
        return self.State(value=0.5 * inputs.left + 0.25 * inputs.right + 0.001)


class SelfStateNode(rg.Node):
    class State(rg.NodeState):
        value: float = rg.var(init=0.0)

    def update(self, state: State) -> State:
        return self.State(value=0.5 * state.value + 1.0)


class BitNode(rg.Node):
    class State(rg.NodeState):
        bit: bool = rg.var(init=False)

    def update(self) -> State:
        return self.State(bit=True)


class ControllerNode(rg.Node):
    class State(rg.NodeState):
        u: float = rg.var(init=0.0)

    def update(self, state: State) -> State:
        return self.State(u=0.25 - 0.5 * state.u)


class CoupledLinearODE(rg.ODENode):
    def __init__(self, size: int) -> None:
        self.size = size

    class State(rg.NodeState):
        x: np.ndarray = rg.var(init=lambda self: np.zeros(self.size))

    def dstate(  # ty: ignore[invalid-method-override]
        self,
        state: State,
        u: float = rg.src(lambda: ControllerNode.State.u),
    ) -> State:
        x = state.x
        parts = []
        for index in range(self.size):
            value = -x[index]
            if index > 0:
                value = value + 0.1 * x[index - 1]
            if index + 1 < self.size:
                value = value + 0.1 * x[index + 1]
            if index == 0:
                value = value + u
            parts.append(value)
        return self.State(x=ca.vertcat(*parts))


def dag_parents(count: int, fan_in: int = 2) -> list[tuple[int, ...]]:
    rng = random.Random(20261220 + count)
    parents: list[tuple[int, ...]] = []
    for index in range(count):
        if index < fan_in:
            parents.append(())
        else:
            parents.append(tuple(sorted(rng.sample(range(index), fan_in))))
    return parents


def make_configs(quick: bool) -> list[dict[str, Any]]:
    node_sizes = QUICK_NODES if quick else NODE_SIZES
    phase_sizes = QUICK_PHASES if quick else PHASE_SIZES
    scc_sizes = QUICK_SCC if quick else SCC_SIZES
    depths = QUICK_DEPTHS if quick else SCC_DEPTHS
    ode_sizes = QUICK_ODE if quick else ODE_SIZES
    configs: list[dict[str, Any]] = []
    for size in node_sizes:
        configs.append(
            {
                "id": f"nodes_N{size}",
                "scenario": "nodes",
                "parameter": size,
                "label": "N",
            }
        )
    for size in phase_sizes:
        configs.append(
            {
                "id": f"phases_P{size}",
                "scenario": "phases",
                "parameter": size,
                "label": "P",
            }
        )
    for size in scc_sizes:
        configs.append(
            {
                "id": f"scc_K{size}",
                "scenario": "scc_size",
                "parameter": size,
                "label": "K",
            }
        )
    for depth in depths:
        configs.append(
            {
                "id": f"scc_depth_d{depth}",
                "scenario": "scc_depth",
                "parameter": depth,
                "label": "d",
                "scc_size": 64,
                "c2star_depth": depth,
                "strict": False,
            }
        )
    for size in ode_sizes:
        configs.append(
            {
                "id": f"ode_M{size}",
                "scenario": "ode",
                "parameter": size,
                "label": "M",
            }
        )
    return configs


def build_bundle(spec: dict[str, Any]) -> tuple[list[rg.Phase], dict[str, Any]]:
    scenario = spec["scenario"]
    size = int(spec["parameter"])
    kwargs: dict[str, Any] = {}

    if scenario == "nodes":
        parents = dag_parents(size)
        nodes: list[rg.Node] = []
        for index in range(size):
            if not parents[index]:
                node: rg.Node = SourceFloatNode(name=f"n{index}")
            else:
                node = FanInFloatNode(name=f"n{index}")
                parent_left, parent_right = parents[index]
                rg.port(node.Inputs.left).connect(nodes[parent_left].State.value)
                rg.port(node.Inputs.right).connect(nodes[parent_right].State.value)
            nodes.append(node)
        phases = [
            rg.Phase(
                "all",
                nodes=tuple(nodes),
                transitions=(rg.Goto(rg.terminate),),
                is_initial=True,
            )
        ]
        return phases, kwargs

    if scenario == "phases":
        nodes = [SelfStateNode(name=f"p{index}") for index in range(size)]
        phases = []
        for index, node in enumerate(nodes):
            target = rg.terminate if index + 1 == size else f"phase_{index + 1}"
            phases.append(
                rg.Phase(
                    f"phase_{index}",
                    nodes=(node,),
                    transitions=(rg.Goto(target),),
                    is_initial=(index == 0),
                )
            )
        kwargs["max_phase_steps"] = size + 1
        return phases, kwargs

    if scenario in ("scc_size", "scc_depth"):
        scc_size = int(spec.get("scc_size", size))
        nodes = [BitNode(name=f"b{index}") for index in range(scc_size)]
        phases = []
        for index, node in enumerate(nodes):
            next_index = (index + 1) % scc_size
            condition = rg.V(node.State.bit) & ~rg.V(nodes[next_index].State.bit)
            phases.append(
                rg.Phase(
                    f"s{index}",
                    nodes=(node,),
                    transitions=(
                        rg.If(condition, f"s{next_index}", name="loop"),
                        rg.Else(rg.terminate, name="exit"),
                    ),
                    is_initial=(index == 0),
                )
            )
        if scenario == "scc_depth":
            kwargs["c2star_depth"] = int(spec["c2star_depth"])
        return phases, kwargs

    if scenario == "ode":
        controller = ControllerNode()
        ode_node = CoupledLinearODE(size=size)
        ode_system = rg.ODESystem(nodes=(ode_node,), dt="0.05")
        phases = [
            rg.Phase(
                "control",
                nodes=(controller,),
                transitions=(rg.Goto("plant"),),
                is_initial=True,
            ),
            rg.Phase(
                "plant",
                nodes=(ode_system,),
                transitions=(rg.Goto(rg.terminate),),
            ),
        ]
        return phases, kwargs

    raise ValueError(f"unknown scenario {scenario!r}")


@dataclass
class Reference:
    step: Callable[[], None]
    reset: Callable[[], None] | None = None


def build_reference(spec: dict[str, Any]) -> Reference:
    scenario = spec["scenario"]
    size = int(spec["parameter"])

    if scenario == "nodes":
        parents = dag_parents(size)
        nodes: list[rg.Node] = []
        for index in range(size):
            if not parents[index]:
                nodes.append(SourceFloatNode(name=f"n{index}"))
            else:
                nodes.append(FanInFloatNode(name=f"n{index}"))
        values = [1.0 if not parents[index] else 0.0 for index in range(size)]

        def step_nodes() -> None:
            for index, node in enumerate(nodes):
                parent_pair = parents[index]
                if not parent_pair:
                    result = node.update()
                else:
                    result = node.update(
                        FanInFloatNode.Inputs(
                            left=values[parent_pair[0]],
                            right=values[parent_pair[1]],
                        )
                    )
                values[index] = result.value

        return Reference(step=step_nodes)

    if scenario == "phases":
        nodes = [SelfStateNode(name=f"p{index}") for index in range(size)]
        values = [0.0] * size

        def step_phases() -> None:
            for index, node in enumerate(nodes):
                result = node.update(SelfStateNode.State(value=values[index]))
                values[index] = result.value

        return Reference(step=step_phases)

    if scenario in ("scc_size", "scc_depth"):
        scc_size = int(spec.get("scc_size", size))
        nodes = [BitNode(name=f"b{index}") for index in range(scc_size)]
        bits = [False] * scc_size

        def reset_scc() -> None:
            for index in range(scc_size):
                bits[index] = False

        def step_scc() -> None:
            index = 0
            while True:
                result = nodes[index].update()
                bits[index] = result.bit
                next_index = (index + 1) % scc_size
                if bits[index] and not bits[next_index]:
                    index = next_index
                else:
                    break

        return Reference(step=step_scc, reset=reset_scc)

    if scenario == "ode":
        dt = 0.05
        controller = ControllerNode()
        ode_node = CoupledLinearODE(size=size)
        ode_system = rg.ODESystem(nodes=(ode_node,), dt=str(dt))
        state = {"u": 0.0, "time": 0.0}

        def step_ode() -> None:
            controller_result = controller.update(ControllerNode.State(u=state["u"]))
            state["u"] = controller_result.u
            start = state["time"]
            stop = start + dt
            ode_system.update(
                state_snapshot={"ControllerNode.u": state["u"]},
                time_start=start,
                time_stop=stop,
            )
            state["time"] = stop

        return Reference(step=step_ode)

    raise ValueError(f"unknown scenario {scenario!r}")


def read_rss_mb() -> dict[str, float]:
    values: dict[str, float] = {}
    try:
        lines = Path("/proc/self/status").read_text(encoding="utf-8").splitlines()
    except OSError:
        return values
    for line in lines:
        if line.startswith("VmRSS:"):
            values["rss_mb"] = float(line.split()[1]) / 1024.0
        if line.startswith("VmHWM:"):
            values["hwm_mb"] = float(line.split()[1]) / 1024.0
    return values


def choose_ticks(spec: dict[str, Any], quick: bool) -> int:
    scale = max(1, int(spec["parameter"]))
    if spec["scenario"] in ("scc_size", "scc_depth"):
        scale = max(scale, int(spec.get("scc_size", scale)))
    full_ticks = max(20, min(500, 60000 // scale))
    if quick:
        return max(5, min(40, full_ticks // 4))
    return full_ticks


@contextmanager
def timed_checks() -> Iterator[dict[str, float]]:
    totals = {key: 0.0 for _, key in CHECK_KEYS}
    originals: dict[str, Any] = {}
    for name, key in CHECK_KEYS:
        original = getattr(system_module, name, None)
        if original is None:
            continue
        originals[name] = original

        def make_wrapper(func: Any, bucket: str) -> Callable[..., Any]:
            def wrapper(*args: Any, **kwargs: Any) -> Any:
                start = time.perf_counter()
                try:
                    return func(*args, **kwargs)
                finally:
                    totals[bucket] += time.perf_counter() - start

            return wrapper

        setattr(system_module, name, make_wrapper(original, key))
    try:
        yield totals
    finally:
        for name, original in originals.items():
            setattr(system_module, name, original)


def time_steps(
    step: Callable[[], None],
    reset: Callable[[], None] | None,
    ticks: int,
) -> list[float]:
    for _ in range(WARMUP_TICKS):
        if reset is not None:
            reset()
        step()
    samples: list[float] = []
    for _ in range(ticks):
        if reset is not None:
            reset()
        start = time.perf_counter_ns()
        step()
        samples.append((time.perf_counter_ns() - start) * 1e-9)
    return samples


def median_iqr(samples: list[float]) -> dict[str, float]:
    array = np.asarray(samples, dtype=float)
    q1 = float(np.percentile(array, 25.0))
    q3 = float(np.percentile(array, 75.0))
    return {
        "median": float(np.median(array)),
        "q1": q1,
        "q3": q3,
        "iqr": q3 - q1,
        "min": float(np.min(array)),
        "max": float(np.max(array)),
    }


def summarize(values: list[float]) -> dict[str, float]:
    array = np.asarray(values, dtype=float)
    q1 = float(np.percentile(array, 25.0))
    q3 = float(np.percentile(array, 75.0))
    return {
        "median": float(np.median(array)),
        "q1": q1,
        "q3": q3,
        "iqr": q3 - q1,
    }


def run_config(spec: dict[str, Any], quick: bool) -> dict[str, Any]:
    repeats = QUICK_REPEATS if quick else FULL_REPEATS
    ticks = choose_ticks(spec, quick)
    memory_ticks = max(1, min(ticks, 20))
    measurements: list[dict[str, Any]] = []
    compile_report_info: dict[str, Any] | None = None
    strict = bool(spec.get("strict", True))
    if spec["scenario"] == "scc_depth":
        strict = bool(spec.get("strict", False))

    compile_peak_mb: float | None = None
    repeat_target = repeats
    for repeat_index in range(repeats):
        gc.collect()
        build_start = time.perf_counter()
        phases, kwargs = build_bundle(spec)
        model_build_s = time.perf_counter() - build_start

        with timed_checks() as check_totals:
            compile_start = time.perf_counter()
            system = rg.PhasedReactiveSystem(
                phases=phases,
                strict=strict,
                **kwargs,
            )
            compile_total_s = time.perf_counter() - compile_start

        if compile_report_info is None:
            report = system.compile_report
            compile_report_info = {
                "ok": bool(report.ok),
                "issue_count": len(report.issues),
                "issues": [
                    {"location": issue.location, "message": issue.message}
                    for issue in report.issues[:5]
                ],
            }

        reset_system = system.reset if spec["scenario"] in ("scc_size", "scc_depth") else None
        tick_samples = time_steps(system.step, reset_system, ticks)

        reference = build_reference(spec)
        reference_samples = time_steps(reference.step, reference.reset, ticks)

        if repeat_index == 0:
            gc.collect()
            tracemalloc.start()
            mem_phases, mem_kwargs = build_bundle(spec)
            mem_system = rg.PhasedReactiveSystem(
                phases=mem_phases,
                strict=strict,
                **mem_kwargs,
            )
            _, compile_peak_bytes = tracemalloc.get_traced_memory()
            tracemalloc.stop()
            compile_peak_mb = compile_peak_bytes / (1024.0 * 1024.0)
            reset_mem = (
                mem_system.reset if spec["scenario"] in ("scc_size", "scc_depth") else None
            )
            for _ in range(WARMUP_TICKS):
                if reset_mem is not None:
                    reset_mem()
                mem_system.step()
        else:
            mem_system = system
            reset_mem = reset_system

        gc.collect()
        tracemalloc.start()
        for _ in range(memory_ticks):
            if reset_mem is not None:
                reset_mem()
            mem_system.step()
        _, tick_peak_bytes = tracemalloc.get_traced_memory()
        tracemalloc.stop()

        tick_median = float(statistics.median(tick_samples))
        reference_median = float(statistics.median(reference_samples))
        measurements.append(
            {
                "model_build_s": model_build_s,
                "compile_total_s": compile_total_s,
                "check_nodes_s": check_totals["check_nodes_s"],
                "check_c1_s": check_totals["check_c1_s"],
                "check_c3_s": check_totals["check_c3_s"],
                "check_c2star_s": check_totals["check_c2star_s"],
                "check_continuous_s": check_totals["check_continuous_s"],
                "check_other_s": max(
                    0.0,
                    compile_total_s
                    - check_totals["check_nodes_s"]
                    - check_totals["check_c1_s"]
                    - check_totals["check_c3_s"]
                    - check_totals["check_c2star_s"]
                    - check_totals["check_continuous_s"],
                ),
                "tick_s": tick_median,
                "reference_tick_s": reference_median,
                "overhead_factor": tick_median / reference_median,
                "tick_samples": ticks,
                "compile_peak_mb": compile_peak_mb if repeat_index == 0 else None,
                "tick_peak_mb": tick_peak_bytes / (1024.0 * 1024.0),
            }
        )
        if repeat_index == 0 and compile_total_s > SLOW_COMPILE_SECONDS and repeats > SLOW_REPEATS:
            repeat_target = SLOW_REPEATS
        if repeat_index + 1 >= repeat_target:
            break

    numeric_fields = [
        "model_build_s",
        "compile_total_s",
        "check_nodes_s",
        "check_c1_s",
        "check_c3_s",
        "check_c2star_s",
        "check_continuous_s",
        "check_other_s",
        "tick_s",
        "reference_tick_s",
        "overhead_factor",
        "tick_peak_mb",
    ]
    summary = {
        field: summarize([entry[field] for entry in measurements])
        for field in numeric_fields
    }
    compile_values = [
        entry["compile_peak_mb"]
        for entry in measurements
        if entry["compile_peak_mb"] is not None
    ]
    summary["compile_peak_mb"] = summarize(compile_values)
    return {
        "config": spec,
        "status": "ok",
        "ticks_per_repeat": ticks,
        "repeats": measurements,
        "summary": summary,
        "compile_report": compile_report_info,
        "rss": read_rss_mb(),
    }


def collect_machine_info() -> dict[str, Any]:
    cpu_model = platform.processor()
    try:
        for line in Path("/proc/cpuinfo").read_text(encoding="utf-8").splitlines():
            if line.lower().startswith("model name"):
                cpu_model = line.split(":", 1)[1].strip()
                break
    except OSError:
        pass
    memory_gb = None
    try:
        for line in Path("/proc/meminfo").read_text(encoding="utf-8").splitlines():
            if line.startswith("MemTotal:"):
                memory_gb = float(line.split()[1]) / (1024.0 * 1024.0)
                break
    except OSError:
        pass
    return {
        "platform": platform.platform(),
        "python": sys.version,
        "cpu_model": cpu_model,
        "cpu_count": os.cpu_count(),
        "memory_gb": memory_gb,
        "machine": platform.machine(),
    }


def collect_versions() -> dict[str, str]:
    import importlib.metadata

    packages = (
        "regelum",
        "numpy",
        "scipy",
        "casadi",
        "z3-solver",
        "matplotlib",
        "scienceplots",
    )
    versions = {}
    for package in packages:
        try:
            versions[package] = importlib.metadata.version(package)
        except importlib.metadata.PackageNotFoundError:
            versions[package] = "not-installed"
    versions["python"] = platform.python_version()
    versions["z3_version_string"] = z3.get_version_string()
    return versions


def run_sweep(configs: list[dict[str, Any]], quick: bool, timeout: float) -> list[dict[str, Any]]:
    auto_cutoff = float(os.environ.get("REGELUM_BENCHMARK_TIMEOUT", timeout))
    results: list[dict[str, Any]] = []
    stopped_scenarios: set[str] = set()
    with tempfile.TemporaryDirectory(prefix="regelum-bench-") as directory:
        for spec in configs:
            scenario = spec["scenario"]
            if scenario in stopped_scenarios:
                results.append(
                    {
                        "config": spec,
                        "status": "skipped_after_cutoff",
                    }
                )
                continue
            result_path = Path(directory) / f"{spec['id']}.json"
            command = [
                sys.executable,
                str(Path(__file__).resolve()),
                "--worker",
                "--worker-spec",
                json.dumps(spec),
                "--worker-quick",
                "1" if quick else "0",
                "--worker-output",
                str(result_path),
            ]
            started = time.perf_counter()
            try:
                completed = subprocess.run(
                    command,
                    capture_output=True,
                    text=True,
                    timeout=auto_cutoff,
                )
            except subprocess.TimeoutExpired:
                elapsed = time.perf_counter() - started
                results.append(
                    {
                        "config": spec,
                        "status": "cutoff",
                        "timeout_s": auto_cutoff,
                        "elapsed_s": elapsed,
                    }
                )
                stopped_scenarios.add(scenario)
                continue
            if completed.returncode != 0:
                results.append(
                    {
                        "config": spec,
                        "status": "error",
                        "returncode": completed.returncode,
                        "stderr_tail": completed.stderr[-4000:],
                        "stdout_tail": completed.stdout[-1000:],
                    }
                )
                continue
            results.append(json.loads(result_path.read_text(encoding="utf-8")))
    return results


def series_for(results: list[dict[str, Any]]) -> dict[str, list[dict[str, Any]]]:
    series: dict[str, list[dict[str, Any]]] = {}
    for entry in results:
        if entry["status"] != "ok":
            continue
        scenario = entry["config"]["scenario"]
        point = {
            "parameter": entry["config"]["parameter"],
            "label": entry["config"]["label"],
            "summary": entry["summary"],
        }
        series.setdefault(scenario, []).append(point)
    for points in series.values():
        points.sort(key=lambda point: point["parameter"])
    return series


SCENARIO_STYLE = {
    "nodes": ("#1f77b4", "o", "nodes N"),
    "phases": ("#d62728", "s", "phases P"),
    "scc_size": ("#2ca02c", "^", "SCC size K"),
    "scc_depth": ("#9467bd", "D", "C2* depth d (K=64)"),
    "ode": ("#ff7f0e", "v", "ODE states M"),
}


def setup_figure(width: float, height: float) -> tuple[plt.Figure, Any]:
    plt.rcParams.update(
        {
            "font.size": 7.5,
            "axes.labelsize": 7.5,
            "axes.titlesize": 8.0,
            "legend.fontsize": 6.5,
            "xtick.labelsize": 6.5,
            "ytick.labelsize": 6.5,
            "lines.markersize": 3.5,
            "lines.linewidth": 1.1,
            "pdf.fonttype": 42,
        }
    )
    figure, axes = plt.subplots(figsize=(width, height), constrained_layout=True)
    return figure, axes


def plot_compile(series: dict[str, list[dict[str, Any]]], output: Path) -> None:
    figure, axes = setup_figure(3.5, 2.7)
    for scenario, (color, marker, label) in SCENARIO_STYLE.items():
        points = series.get(scenario)
        if not points:
            continue
        x = [point["parameter"] for point in points]
        y = [point["summary"]["compile_total_s"]["median"] * 1e3 for point in points]
        axes.loglog(x, y, color=color, marker=marker, label=label)
    axes.set_xlabel("configuration parameter")
    axes.set_ylabel("construction + compile time (ms)")
    axes.grid(True, which="both", alpha=0.25, linewidth=0.5)
    axes.legend(frameon=False, loc="best")
    figure.savefig(output, format="pdf", bbox_inches="tight")
    plt.close(figure)


def plot_tick(series: dict[str, list[dict[str, Any]]], output: Path) -> None:
    figure, (top, bottom) = plt.subplots(
        2,
        1,
        figsize=(3.5, 4.8),
        constrained_layout=True,
        gridspec_kw={"height_ratios": (2.0, 1.0)},
    )
    for scenario, (color, marker, label) in SCENARIO_STYLE.items():
        points = series.get(scenario)
        if not points:
            continue
        x = [point["parameter"] for point in points]
        tick_ms = [point["summary"]["tick_s"]["median"] * 1e3 for point in points]
        ref_ms = [point["summary"]["reference_tick_s"]["median"] * 1e3 for point in points]
        overhead = [point["summary"]["overhead_factor"]["median"] for point in points]
        top.loglog(x, tick_ms, color=color, marker=marker, label=label)
        top.loglog(
            x,
            ref_ms,
            color=color,
            marker=marker,
            linestyle="--",
            markerfacecolor="white",
        )
        bottom.loglog(x, overhead, color=color, marker=marker, label=label)
    top.set_ylabel("per-tick time (ms)")
    top.grid(True, which="both", alpha=0.25, linewidth=0.5)
    top.legend(frameon=False, loc="best")
    bottom.axhline(1.0, color="black", linestyle=":", linewidth=0.8)
    bottom.set_xlabel("configuration parameter")
    bottom.set_ylabel("overhead factor")
    bottom.grid(True, which="both", alpha=0.25, linewidth=0.5)
    figure.savefig(output, format="pdf", bbox_inches="tight")
    plt.close(figure)


def plot_memory(series: dict[str, list[dict[str, Any]]], output: Path) -> None:
    figure, (top, bottom) = plt.subplots(
        2,
        1,
        figsize=(3.5, 4.8),
        constrained_layout=True,
    )
    for scenario, (color, marker, label) in SCENARIO_STYLE.items():
        points = series.get(scenario)
        if not points:
            continue
        x = [point["parameter"] for point in points]
        compile_mb = [point["summary"]["compile_peak_mb"]["median"] for point in points]
        tick_mb = [point["summary"]["tick_peak_mb"]["median"] for point in points]
        top.loglog(x, compile_mb, color=color, marker=marker, label=label)
        bottom.loglog(x, tick_mb, color=color, marker=marker, label=label)
    top.set_ylabel("compile peak memory (MB)")
    top.grid(True, which="both", alpha=0.25, linewidth=0.5)
    top.legend(frameon=False, loc="best")
    bottom.set_xlabel("configuration parameter")
    bottom.set_ylabel("tick peak memory (MB)")
    bottom.grid(True, which="both", alpha=0.25, linewidth=0.5)
    figure.savefig(output, format="pdf", bbox_inches="tight")
    plt.close(figure)


def format_number(value: float, digits: int = 2) -> str:
    if value == 0.0:
        return "0"
    magnitude = abs(value)
    if magnitude >= 1000.0:
        return f"{value:.0f}"
    if magnitude >= 100.0:
        return f"{value:.1f}"
    if magnitude >= 1.0:
        return f"{value:.{digits}f}"
    if magnitude >= 0.01:
        return f"{value:.3f}"
    return f"{value:.2e}"


def render_table(results: list[dict[str, Any]]) -> str:
    rows = [
        "Scenario & Size & Compile (ms) & C3 (ms) & C2* (ms) & "
        "Tick ($\\mu$s) & Ref. tick ($\\mu$s) & Overhead & "
        "Compile mem (MB) & Tick mem (MB) \\\\",
        "\\midrule",
    ]
    previous_scenario: str | None = None
    for entry in results:
        spec = entry["config"]
        scenario = spec["scenario"]
        if previous_scenario is not None and scenario != previous_scenario:
            rows.append("\\midrule")
        previous_scenario = scenario
        size_text = f"{spec['label']}={spec['parameter']}"
        if scenario == "scc_depth":
            size_text += f" ({spec['scc_size']})$"
            size_text = f"${spec['label']}={spec['parameter']}$ ({spec['scc_size']})"
        else:
            size_text = f"${spec['label']}={spec['parameter']}$"
        if entry["status"] != "ok":
            status = entry["status"].replace("_", "\\_")
            rows.append(
                " & ".join(
                    [scenario.replace("_", "\\_"), size_text, status]
                    + ["--"] * 7
                )
                + " \\\\"
            )
            continue
        summary = entry["summary"]
        values = [
            scenario.replace("_", "\\_"),
            size_text,
            format_number(summary["compile_total_s"]["median"] * 1e3),
            format_number(summary["check_c3_s"]["median"] * 1e3),
            format_number(summary["check_c2star_s"]["median"] * 1e3),
            format_number(summary["tick_s"]["median"] * 1e6),
            format_number(summary["reference_tick_s"]["median"] * 1e6),
            format_number(summary["overhead_factor"]["median"]),
            format_number(summary["compile_peak_mb"]["median"]),
            format_number(summary["tick_peak_mb"]["median"]),
        ]
        rows.append(" & ".join(values) + " \\\\")
    return "\n".join(rows) + "\n"


def loglog_slope(points: list[dict[str, Any]]) -> float:
    x = np.log([float(point["parameter"]) for point in points])
    y = np.log(
        [float(point["summary"]["compile_total_s"]["median"]) for point in points]
    )
    slope, _ = np.polyfit(x, y, 1)
    return float(slope)


def derived_metrics(series: dict[str, list[dict[str, Any]]]) -> dict[str, Any]:
    metrics: dict[str, Any] = {
        "fit_method": (
            "least-squares fit of log(median compile_total_s) on log(size parameter) "
            "over all measured configurations of the family"
        ),
        "nodes_compile_exponent": None,
        "phases_compile_exponent": None,
        "phases_P256_c3_share_of_compile": None,
    }
    if series.get("nodes"):
        metrics["nodes_compile_exponent"] = loglog_slope(series["nodes"])
    if series.get("phases"):
        metrics["phases_compile_exponent"] = loglog_slope(series["phases"])
        for point in series["phases"]:
            if point["parameter"] == 256:
                summary = point["summary"]
                compile_median = summary["compile_total_s"]["median"]
                c3_median = summary["check_c3_s"]["median"]
                if compile_median:
                    metrics["phases_P256_c3_share_of_compile"] = (
                        float(c3_median) / float(compile_median)
                    )
                break
    return metrics


def write_outputs(output_dir: Path, results: list[dict[str, Any]]) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    series = series_for(results)
    plot_compile(series, output_dir / "benchmark_compile.pdf")
    plot_tick(series, output_dir / "benchmark_tick.pdf")
    plot_memory(series, output_dir / "benchmark_memory.pdf")
    (output_dir / "benchmark_table.tex").write_text(
        render_table(results),
        encoding="utf-8",
    )
    payload = {
        "machine": collect_machine_info(),
        "versions": collect_versions(),
        "timing_notes": {
            "model_build_s": "instantiation of node, phase, and connection objects",
            "compile_total_s": "wall time of PhasedReactiveSystem(...) including _compile() and reset()",
            "check_nodes_s": "wrapped regelum.core._checks.compile_nodes",
            "check_c1_s": "wrapped _phase_dependency_edges and _topological_order calls in _system",
            "check_c3_s": "sum of wrapped _check_c3_for_phase calls",
            "check_c2star_s": "wrapped _check_c2star_checks",
            "check_continuous_s": "wrapped _check_continuous_phase_contract and _check_cross_ode_system_coupling",
            "check_other_s": "compile_total_s minus wrapped check sums (reachability, transition structure, required initial state, bookkeeping)",
            "tick_s": "median of per-tick wall times after 3 warmup ticks; SCC ticks reset state before each timed tick so the full K-phase SCC is traversed",
            "reference_tick_s": "median of per-tick wall times of a hand-written Python loop calling the same node update functions in the same order",
            "compile_peak_mb": "tracemalloc peak during fresh model construction plus PhasedReactiveSystem(...); measured once per configuration in a fresh process",
            "tick_peak_mb": "tracemalloc peak during warmed-up ticks",
            "timeout_s": "wall time per configuration across all repeats; on timeout the sweep stops and records a cutoff",
            "repeats": "5 repeats normally; a configuration whose first compile exceeds 10 s uses 3 repeats to stay within the ~2-minute cutoff",
        },
        "configs": results,
    }
    metrics = derived_metrics(series)
    payload["derived_metrics"] = metrics
    (output_dir / "benchmark.json").write_text(
        json.dumps(payload, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    print("Derived scaling metrics:", flush=True)
    for key in (
        "nodes_compile_exponent",
        "phases_compile_exponent",
        "phases_P256_c3_share_of_compile",
    ):
        value = metrics[key]
        text = f"{value:.4f}" if value is not None else "not available"
        print(f"  {key}: {text}", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--quick", action="store_true")
    parser.add_argument("--timeout-seconds", type=float, default=DEFAULT_TIMEOUT_SECONDS)
    parser.add_argument("--worker", action="store_true")
    parser.add_argument("--worker-spec")
    parser.add_argument("--worker-quick", default="0")
    parser.add_argument("--worker-output", type=Path)
    args = parser.parse_args()

    if args.worker:
        spec = json.loads(args.worker_spec)
        result = run_config(spec, args.worker_quick == "1")
        args.worker_output.write_text(json.dumps(result) + "\n", encoding="utf-8")
        return

    if args.output_dir is None:
        parser.error("--output-dir is required unless --worker is used")
    configs = make_configs(args.quick)
    results = run_sweep(configs, args.quick, args.timeout_seconds)
    write_outputs(args.output_dir, results)


if __name__ == "__main__":
    main()
