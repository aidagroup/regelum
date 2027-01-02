# ruff: noqa: B008
"""Scaling experiment for a common-bus multi-inverter microgrid.

The system instantiates the node classes of the two-inverter static droop
example for one master inverter and n - 1 slave inverters.  All branches are
connected to one common load bus and integrated by a single ODESystem whose
state dimension grows linearly with n.  The script sweeps n = 2, 4, 8, 16, 32,
64, measuring compile time (with the per-check split), per-tick wall time for
SciPy LSODA and CasADi CVODES, simulated-time-per-wall-time, and peak memory.
"""

from __future__ import annotations

import argparse
import gc
import importlib.util
import json
import os
import platform
import subprocess
import sys
import tempfile
import time
import tracemalloc
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Any

import matplotlib
import numpy as np
import regelum as rg
from regelum.core import _system as system_module

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

SCRIPT_DIR = Path(__file__).resolve().parent
ROOT = SCRIPT_DIR.parent
sys.path.insert(0, str(SCRIPT_DIR))

import two_inverter_nodes as nodes  # noqa: E402

DEFAULT_TIMEOUT_SECONDS = 120.0
SWEEP_NS = (2, 4, 8, 16, 32, 64)
QUICK_NS = (2, 4, 8)
FULL_TICKS = 50
QUICK_TICKS = 10
WARMUP_TICKS = 3
FULL_COMPILE_REPEATS = 3
QUICK_COMPILE_REPEATS = 1
MEMORY_TICKS = 10
STEPS = 2000
DT_S = 5.0e-5
BACKENDS = {
    "casadi_cvodes": {
        "backend": "casadi",
        "method": "cvodes",
        "options": {"abstol": 1e-9, "reltol": 1e-8},
    },
    "scipy_lsoda": {
        "backend": "scipy",
        "method": "LSODA",
        "options": {"rtol": 1e-3, "atol": 1e-6},
    },
}
SCALING_LOGGER_RECORD = ["Lc1.v_abc", "MasterDroop.frequency_hz"]
CHECK_KEYS = (
    ("compile_nodes", "check_nodes_s"),
    ("_phase_dependency_edges", "check_c1_s"),
    ("_topological_order", "check_c1_s"),
    ("_check_c3_for_phase", "check_c3_s"),
    ("_check_c2star_checks", "check_c2star_s"),
    ("_check_continuous_phase_contract", "check_continuous_s"),
    ("_check_cross_ode_system_coupling", "check_continuous_s"),
)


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

    packages = ("regelum", "numpy", "scipy", "casadi", "matplotlib")
    versions = {}
    for package in packages:
        try:
            versions[package] = importlib.metadata.version(package)
        except importlib.metadata.PackageNotFoundError:
            versions[package] = "not-installed"
    versions["python"] = platform.python_version()
    return versions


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


def median_iqr(samples: list[float]) -> dict[str, float]:
    summary = summarize(samples)
    array = np.asarray(samples, dtype=float)
    summary["min"] = float(np.min(array))
    summary["max"] = float(np.max(array))
    return summary


def measure_backend(
    n: int,
    backend_name: str,
    spec: dict[str, Any],
    *,
    quick: bool,
) -> dict[str, Any]:
    repeats = QUICK_COMPILE_REPEATS if quick else FULL_COMPILE_REPEATS
    ticks = QUICK_TICKS if quick else FULL_TICKS
    compile_measurements: list[dict[str, Any]] = []
    system: rg.PhasedReactiveSystem | None = None
    compile_report_info: dict[str, Any] | None = None

    for repeat_index in range(repeats):
        gc.collect()
        start = time.perf_counter()
        phases, kwargs = nodes.build_microgrid_bundle(
            n,
            steps=STEPS,
            backend=spec["backend"],
            method=spec["method"],
            options=spec["options"],
            logger_record=SCALING_LOGGER_RECORD,
        )
        model_build_s = time.perf_counter() - start
        with timed_checks() as check_totals:
            start = time.perf_counter()
            candidate = rg.PhasedReactiveSystem(phases=phases, **kwargs)
            compile_total_s = time.perf_counter() - start
        if compile_report_info is None:
            report = candidate.compile_report
            compile_report_info = {
                "ok": bool(report.ok),
                "issue_count": len(report.issues),
                "issues": [
                    {"location": issue.location, "message": issue.message}
                    for issue in report.issues[:5]
                ],
            }
            if not report.ok:
                raise AssertionError(report.format())
        if system is not None:
            del system
        system = candidate
        compile_measurements.append(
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
            }
        )
    assert system is not None
    for _ in range(WARMUP_TICKS):
        system.step()
    tick_samples: list[float] = []
    for _ in range(ticks):
        start = time.perf_counter()
        system.step()
        tick_samples.append(time.perf_counter() - start)
    tick_summary = median_iqr(tick_samples)
    sim_ratio = float(system.base_dt) / tick_summary["median"]

    gc.collect()
    tracemalloc.start()
    for _ in range(min(MEMORY_TICKS, ticks)):
        system.step()
    _, tick_peak_bytes = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    tick_peak_mb = tick_peak_bytes / (1024.0 * 1024.0)
    rss_after_ticks = read_rss_mb()

    del system
    gc.collect()
    tracemalloc.start()
    phases, kwargs = nodes.build_microgrid_bundle(
        n,
        steps=STEPS,
        backend=spec["backend"],
        method=spec["method"],
        options=spec["options"],
        logger_record=SCALING_LOGGER_RECORD,
    )
    memory_system = rg.PhasedReactiveSystem(phases=phases, **kwargs)
    _, compile_peak_bytes = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    compile_peak_mb = compile_peak_bytes / (1024.0 * 1024.0)
    del memory_system
    gc.collect()

    numeric_fields = (
        "model_build_s",
        "compile_total_s",
        "check_nodes_s",
        "check_c1_s",
        "check_c3_s",
        "check_c2star_s",
        "check_continuous_s",
        "check_other_s",
    )
    compile_summary = {
        field: summarize([entry[field] for entry in compile_measurements])
        for field in numeric_fields
    }
    return {
        "backend": spec["backend"],
        "method": spec["method"],
        "options": spec["options"],
        "compile": compile_summary,
        "compile_repeats": compile_measurements,
        "compile_peak_mb": compile_peak_mb,
        "compile_report": compile_report_info,
        "ticks": ticks,
        "tick_s": tick_summary,
        "tick_samples_s": tick_samples,
        "tick_peak_mb": tick_peak_mb,
        "sim_time_per_wall_time": sim_ratio,
        "rss": rss_after_ticks,
    }


def run_worker(n: int, quick: bool) -> dict[str, Any]:
    started = time.perf_counter()
    phases, kwargs = nodes.build_microgrid_bundle(
        n,
        steps=STEPS,
        backend="casadi",
        method="cvodes",
        options=BACKENDS["casadi_cvodes"]["options"],
        logger_record=SCALING_LOGGER_RECORD,
    )
    probe = rg.PhasedReactiveSystem(phases=phases, **kwargs)
    electrical = nodes.electrical_system(probe)
    ode_states = len(electrical._pack_state())
    phase_level_nodes = sum(len(phase.nodes) for phase in probe.phases)
    total_nodes = len(probe.nodes)
    ode_nodes = sum(
        len(getattr(node, "nodes", ()))
        for node in probe.nodes
        if getattr(node, "_is_ode_system", False)
    )
    rss_start = read_rss_mb()
    del probe
    gc.collect()

    backend_results = {
        name: measure_backend(n, name, spec, quick=quick)
        for name, spec in BACKENDS.items()
    }
    return {
        "n": n,
        "status": "ok",
        "node_counts": {
            "total": total_nodes,
            "phase_level": phase_level_nodes,
            "ode_nodes": ode_nodes,
            "odesystem_containers": 1,
        },
        "nodes": total_nodes,
        "phase_nodes": phase_level_nodes,
        "ode_nodes": ode_nodes,
        "ode_states": ode_states,
        "base_dt_s": DT_S,
        "compile_report": backend_results["casadi_cvodes"]["compile_report"],
        "backends": backend_results,
        "rss": {
            "start": rss_start,
            "end": read_rss_mb(),
        },
        "wall_time_worker_s": time.perf_counter() - started,
    }


def run_sweep(ns: tuple[int, ...], quick: bool, timeout: float) -> list[dict[str, Any]]:
    results: list[dict[str, Any]] = []
    stopped = False
    with tempfile.TemporaryDirectory(prefix="regelum-microgrid-") as directory:
        for n in ns:
            if stopped:
                results.append(
                    {
                        "n": n,
                        "status": "skipped_after_cutoff",
                        "nodes": None,
                        "ode_states": None,
                    }
                )
                continue
            result_path = Path(directory) / f"n{n}.json"
            command = [
                sys.executable,
                str(Path(__file__).resolve()),
                "--worker",
                "--worker-n",
                str(n),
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
                    timeout=timeout,
                )
            except subprocess.TimeoutExpired:
                elapsed = time.perf_counter() - started
                results.append(
                    {
                        "n": n,
                        "status": "cutoff",
                        "timeout_s": timeout,
                        "elapsed_s": elapsed,
                        "nodes": None,
                        "ode_states": None,
                    }
                )
                stopped = True
                continue
            if completed.returncode != 0:
                results.append(
                    {
                        "n": n,
                        "status": "error",
                        "returncode": completed.returncode,
                        "stderr_tail": completed.stderr[-4000:],
                        "stdout_tail": completed.stdout[-1000:],
                        "nodes": None,
                        "ode_states": None,
                    }
                )
                continue
            results.append(json.loads(result_path.read_text(encoding="utf-8")))
    return results


def load_vendor_standalone():
    path = ROOT / "omg" / "vendor" / "regelum_v0.5.0" / "standalone.py"
    name = "regelum_v050_standalone_for_scaling"
    if name in sys.modules:
        return sys.modules[name]
    vendor_dir = str(path.parent)
    if vendor_dir not in sys.path:
        sys.path.insert(0, vendor_dir)
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"cannot load {path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def check_n2_consistency(quick: bool) -> dict[str, Any]:
    steps = 200 if quick else 2000
    options = BACKENDS["casadi_cvodes"]["options"]
    standalone = load_vendor_standalone()
    original = standalone.build_system(steps=steps)
    replica = nodes.build_microgrid_system(
        2,
        steps=steps,
        backend="casadi",
        method="cvodes",
        options=options,
        logger_record=SCALING_LOGGER_RECORD,
    )
    if not original.compile_report.ok:
        raise AssertionError(original.compile_report.format())
    if not replica.compile_report.ok:
        raise AssertionError(replica.compile_report.format())
    keys = sorted(set(original.snapshot()) & set(replica.snapshot()) - {"Logger.samples"})
    keys = [key for key in keys if key != "Logger.samples"]
    per_key = {key: 0.0 for key in keys}
    for _ in range(steps):
        original.step()
        replica.step()
        original_snapshot = original.snapshot()
        replica_snapshot = replica.snapshot()
        for key in keys:
            left = np.asarray(original_snapshot[key], dtype=float)
            right = np.asarray(replica_snapshot[key], dtype=float)
            difference = float(np.max(np.abs(left - right)))
            if difference > per_key[key]:
                per_key[key] = difference
    maximum = max(per_key.values()) if per_key else 0.0
    return {
        "steps": steps,
        "dt_s": DT_S,
        "backend": "casadi",
        "method": "cvodes",
        "options": options,
        "compared_keys": len(keys),
        "max_abs_diff": maximum,
        "identical": maximum == 0.0,
        "per_key_max_abs_diff": per_key,
        "original": "omg/vendor/regelum_v0.5.0/standalone.py",
    }


def plot_n8_voltages(output_dir: Path, quick: bool) -> dict[str, Any]:
    n = 8
    steps = 400 if quick else STEPS
    slave_names = ["SlavePLL"] + [f"SlavePLL_{index}" for index in range(2, n)]
    record = (
        ["Lc1.v_abc", "MasterDroop.frequency_hz"]
        + [f"{name}.frequency_hz" for name in slave_names]
    )
    system = nodes.build_microgrid_system(
        n,
        steps=steps,
        backend="casadi",
        method="cvodes",
        options=BACKENDS["casadi_cvodes"]["options"],
        logger_record=record,
    )
    if not system.compile_report.ok:
        raise AssertionError(system.compile_report.format())
    system.run(steps)
    samples = system.snapshot()["Logger.samples"]
    times_ms = np.array([sample["time"] * 1e3 for sample in samples])
    bus_voltage = np.array([sample["Lc1.v_abc"] for sample in samples])
    master_frequency = np.array([sample["MasterDroop.frequency_hz"] for sample in samples])
    slave_frequencies = np.array(
        [[sample[f"{name}.frequency_hz"] for name in slave_names] for sample in samples]
    )

    plt.rcParams.update(
        {
            "font.size": 7.5,
            "axes.labelsize": 7.5,
            "axes.titlesize": 8.0,
            "legend.fontsize": 6.5,
            "xtick.labelsize": 6.5,
            "ytick.labelsize": 6.5,
            "lines.markersize": 3.5,
            "lines.linewidth": 1.0,
            "pdf.fonttype": 42,
        }
    )
    figure, (voltage_ax, frequency_ax) = plt.subplots(
        2,
        1,
        figsize=(3.5, 4.2),
        constrained_layout=True,
    )
    for phase, label in enumerate(("phase A", "phase B", "phase C")):
        voltage_ax.plot(times_ms, bus_voltage[:, phase], label=label, linewidth=0.9)
    voltage_ax.set_xlabel("time (ms)")
    voltage_ax.set_ylabel("bus voltage (V)")
    voltage_ax.grid(True, alpha=0.25, linewidth=0.5)
    voltage_ax.legend(frameon=False, loc="upper right", ncol=3)

    frequency_ax.plot(
        times_ms,
        master_frequency,
        color="black",
        linewidth=1.1,
        label="master droop",
    )
    for index in range(slave_frequencies.shape[1]):
        frequency_ax.plot(
            times_ms,
            slave_frequencies[:, index],
            color="#1f77b4",
            linewidth=0.7,
            alpha=0.55,
            label="slave PLLs (7)" if index == 0 else None,
        )
    frequency_ax.set_xlabel("time (ms)")
    frequency_ax.set_ylabel("frequency (Hz)")
    frequency_ax.grid(True, alpha=0.25, linewidth=0.5)
    frequency_ax.legend(frameon=False, loc="best")
    figure.savefig(
        output_dir / "microgrid_n8_voltages.pdf",
        format="pdf",
        bbox_inches="tight",
    )
    plt.close(figure)
    return {
        "n": n,
        "steps": steps,
        "dt_s": DT_S,
        "bus_voltage_rms_last_50ms": float(
            np.sqrt(np.mean(bus_voltage[-min(len(bus_voltage), 1000) :] ** 2))
        ),
        "master_frequency_final_hz": float(master_frequency[-1]),
        "slave_frequency_final_hz": float(slave_frequencies[-1, 0]),
        "max_slave_frequency_spread_final_hz": float(
            float(np.max(slave_frequencies[-1]) - np.min(slave_frequencies[-1]))
        ),
    }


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
        "$n$ & Nodes & ODE states & Compile (ms) & Continuous checks (ms) & "
        "Tick CVODES ($\\mu$s) & Tick LSODA ($\\mu$s) & "
        "Compile mem (MB) & Tick mem (MB) & Sim/wall (CVODES) \\\\",
        "\\midrule",
    ]
    for entry in results:
        n = entry["n"]
        if entry["status"] != "ok":
            status = entry["status"].replace("_", "\\_")
            rows.append(
                " & ".join(
                    [f"${n}$", status] + ["--"] * 8
                )
                + " \\\\"
            )
            continue
        casadi = entry["backends"]["casadi_cvodes"]
        scipy_backend = entry["backends"]["scipy_lsoda"]
        compile_summary = casadi["compile"]
        values = [
            f"${n}$",
            str(entry["nodes"]),
            str(entry["ode_states"]),
            format_number(compile_summary["compile_total_s"]["median"] * 1e3),
            format_number(compile_summary["check_continuous_s"]["median"] * 1e3),
            format_number(casadi["tick_s"]["median"] * 1e6),
            format_number(scipy_backend["tick_s"]["median"] * 1e6),
            format_number(casadi["compile_peak_mb"]),
            format_number(max(casadi["tick_peak_mb"], scipy_backend["tick_peak_mb"])),
            format_number(casadi["sim_time_per_wall_time"]),
        ]
        rows.append(" & ".join(values) + " \\\\")
    return "\n".join(rows) + "\n"


def plot_scaling(results: list[dict[str, Any]], output: Path) -> None:
    ok = [entry for entry in results if entry["status"] == "ok"]
    plt.rcParams.update(
        {
            "font.size": 7.5,
            "axes.labelsize": 7.5,
            "axes.titlesize": 8.0,
            "legend.fontsize": 6.2,
            "xtick.labelsize": 6.5,
            "ytick.labelsize": 6.5,
            "lines.markersize": 3.5,
            "lines.linewidth": 1.1,
            "pdf.fonttype": 42,
        }
    )
    figure, (time_ax, memory_ax) = plt.subplots(
        2,
        1,
        figsize=(3.5, 4.6),
        constrained_layout=True,
    )
    x = [entry["n"] for entry in ok]
    compile_ms = [
        entry["backends"]["casadi_cvodes"]["compile"]["compile_total_s"]["median"] * 1e3
        for entry in ok
    ]
    tick_cvodes_ms = [
        entry["backends"]["casadi_cvodes"]["tick_s"]["median"] * 1e3 for entry in ok
    ]
    tick_lsoda_ms = [
        entry["backends"]["scipy_lsoda"]["tick_s"]["median"] * 1e3 for entry in ok
    ]
    time_ax.loglog(x, compile_ms, marker="o", color="#1f77b4", label="compile (CVODES system)")
    time_ax.loglog(x, tick_cvodes_ms, marker="s", color="#d62728", label="tick CVODES")
    time_ax.loglog(
        x,
        tick_lsoda_ms,
        marker="^",
        color="#2ca02c",
        linestyle="--",
        markerfacecolor="white",
        label="tick LSODA",
    )
    time_ax.set_ylabel("time (ms)")
    time_ax.grid(True, which="both", alpha=0.25, linewidth=0.5)
    time_ax.legend(frameon=False, loc="best")

    compile_mem = [
        entry["backends"]["casadi_cvodes"]["compile_peak_mb"] for entry in ok
    ]
    tick_mem_cvodes = [
        entry["backends"]["casadi_cvodes"]["tick_peak_mb"] for entry in ok
    ]
    tick_mem_lsoda = [
        entry["backends"]["scipy_lsoda"]["tick_peak_mb"] for entry in ok
    ]
    memory_ax.loglog(
        x, compile_mem, marker="o", color="#1f77b4", label="compile peak"
    )
    memory_ax.loglog(
        x, tick_mem_cvodes, marker="s", color="#d62728", label="tick peak CVODES"
    )
    memory_ax.loglog(
        x,
        tick_mem_lsoda,
        marker="^",
        color="#2ca02c",
        linestyle="--",
        markerfacecolor="white",
        label="tick peak LSODA",
    )
    memory_ax.set_xlabel("number of inverter agents $n$")
    memory_ax.set_ylabel("memory (MB)")
    memory_ax.grid(True, which="both", alpha=0.25, linewidth=0.5)
    memory_ax.legend(frameon=False, loc="best")
    figure.savefig(output, format="pdf", bbox_inches="tight")
    plt.close(figure)


def generate_outputs(output_dir: Path, quick: bool, timeout: float) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    ns = QUICK_NS if quick else SWEEP_NS
    results = run_sweep(ns, quick, timeout)
    consistency = check_n2_consistency(quick)
    n8_figure_info = plot_n8_voltages(output_dir, quick)
    plot_scaling(results, output_dir / "microgrid_scaling.pdf")
    (output_dir / "microgrid_scaling_table.tex").write_text(
        render_table(results),
        encoding="utf-8",
    )
    payload = {
        "variant": (
            "single common load bus: one master inverter and n-1 slave inverters "
            "connected to one common bus, integrated by one ODESystem"
        ),
        "parametrization": (
            "same node classes as the two-inverter example; unique node names via name=; "
            "per-slave inverse-droop p_gain=40000/(n-1) and q_gain=50/(n-1) preserve "
            "the aggregate droop gain (n=2 equals the paper values 40000 and 50)"
        ),
        "machine": collect_machine_info(),
        "versions": collect_versions(),
        "settings": {
            "sweep_n": list(ns),
            "full_sweep_n": list(SWEEP_NS),
            "quick": quick,
            "steps": STEPS,
            "dt_s": DT_S,
            "warmup_ticks": WARMUP_TICKS,
            "timed_ticks": QUICK_TICKS if quick else FULL_TICKS,
            "compile_repeats": QUICK_COMPILE_REPEATS if quick else FULL_COMPILE_REPEATS,
            "memory_ticks": MEMORY_TICKS,
            "timeout_s": timeout,
            "backends": BACKENDS,
            "timing_notes": {
                "model_build_s": "instantiation of node, phase, and connection objects",
                "compile_total_s": "PhasedReactiveSystem(...) including _compile() and reset()",
                "check_split": "same wrapped Regelum check functions as scripts/benchmark.py",
                "tick_s": "per-tick wall time after 3 warmup ticks; median and IQR",
                "sim_time_per_wall_time": "base_dt / median tick wall time",
                "compile_peak_mb": "tracemalloc peak for fresh construction plus compile",
                "tick_peak_mb": "tracemalloc peak for warmed-up ticks",
                "rss": "VmRSS/VmHWM from /proc/self/status in the per-n worker",
            },
        },
        "n2_consistency": consistency,
        "n8_figure": n8_figure_info,
        "results": results,
    }
    (output_dir / "microgrid_scaling.json").write_text(
        json.dumps(payload, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--quick", action="store_true")
    parser.add_argument("--timeout-seconds", type=float, default=DEFAULT_TIMEOUT_SECONDS)
    parser.add_argument("--worker", action="store_true")
    parser.add_argument("--worker-n", type=int)
    parser.add_argument("--worker-quick", default="0")
    parser.add_argument("--worker-output", type=Path)
    args = parser.parse_args()

    if args.worker:
        if args.worker_n is None or args.worker_output is None:
            parser.error("--worker requires --worker-n and --worker-output")
        result = run_worker(args.worker_n, args.worker_quick == "1")
        args.worker_output.write_text(json.dumps(result) + "\n", encoding="utf-8")
        return

    if args.output_dir is None:
        parser.error("--output-dir is required unless --worker is used")
    generate_outputs(args.output_dir, args.quick, args.timeout_seconds)


if __name__ == "__main__":
    main()
