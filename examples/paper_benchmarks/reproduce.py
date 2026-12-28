#!/usr/bin/env python3
"""Run the measurements of the Regelum paper and check them against the stored results."""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent
SCRIPTS = ROOT / "scripts"
ARTIFACTS = ROOT / "artifacts"
EXPECTED = ROOT / "expected"
HASHES = EXPECTED / "sha256sums.txt"
BENCHMARK_STRUCTURE = EXPECTED / "benchmark_structure.json"
OMG_COMPARE = ROOT / "omg" / "compare.py"

DETERMINISTIC_ARTIFACTS = (
    "algebraic_loop.json",
    "algebraic_loop_table.tex",
)
BENCHMARK_ARTIFACTS = (
    "benchmark.json",
    "benchmark_table.tex",
    "benchmark_compile.pdf",
    "benchmark_tick.pdf",
    "benchmark_memory.pdf",
)
SUMMARY_FIELDS = (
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
    "compile_peak_mb",
    "tick_peak_mb",
)
REPEAT_FIELDS = (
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
    "tick_samples",
    "compile_peak_mb",
    "tick_peak_mb",
)
ALLOWED_STATUSES = {"ok", "cutoff", "skipped_after_cutoff", "error"}
MICROGRID_ARTIFACTS = (
    "microgrid_scaling.json",
    "microgrid_scaling_table.tex",
    "microgrid_scaling.pdf",
    "microgrid_n8_voltages.pdf",
)
MICROGRID_FULL_NS = (2, 4, 8, 16, 32, 64)
MICROGRID_QUICK_NS = (2, 4, 8)
MICROGRID_BACKENDS = ("casadi_cvodes", "scipy_lsoda")
MICROGRID_COMPILE_FIELDS = (
    "model_build_s",
    "compile_total_s",
    "check_nodes_s",
    "check_c1_s",
    "check_c3_s",
    "check_c2star_s",
    "check_continuous_s",
    "check_other_s",
)


def run(*arguments: str | Path) -> None:
    command = [str(argument) for argument in arguments]
    print("+", " ".join(command), flush=True)
    subprocess.run(command, check=True, cwd=ROOT)


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def write_expected(directory: Path) -> None:
    EXPECTED.mkdir(parents=True, exist_ok=True)
    lines = []
    for name in DETERMINISTIC_ARTIFACTS:
        path = directory / name
        if not path.is_file():
            raise SystemExit(f"missing deterministic artifact: {name}")
        lines.append(f"{sha256(path)}  {name}")
    HASHES.write_text("\n".join(lines) + "\n", encoding="utf-8")

    benchmark_path = directory / "benchmark.json"
    if not benchmark_path.is_file():
        raise SystemExit("missing benchmark.json")
    payload = json.loads(benchmark_path.read_text(encoding="utf-8"))
    config_ids = [entry["config"]["id"] for entry in payload["configs"]]
    structure = {
        "required_top_level": sorted(payload.keys()),
        "config_ids": config_ids,
        "config_required_keys": ["config", "status"],
        "config_spec_required_keys": ["id", "scenario", "parameter", "label"],
        "ok_config_required_keys": [
            "config",
            "status",
            "ticks_per_repeat",
            "repeats",
            "summary",
            "compile_report",
            "rss",
        ],
        "repeat_required_keys": list(REPEAT_FIELDS),
        "summary_required_keys": list(SUMMARY_FIELDS),
        "summary_stat_keys": ["median", "q1", "q3", "iqr"],
        "allowed_statuses": sorted(ALLOWED_STATUSES),
    }
    BENCHMARK_STRUCTURE.write_text(
        json.dumps(structure, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    print(f"Recorded expected baseline in {EXPECTED}")


def expected_hashes() -> dict[str, str]:
    if not HASHES.is_file():
        raise SystemExit(f"missing expected hash manifest: {HASHES}")
    hashes: dict[str, str] = {}
    for line in HASHES.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        value, name = line.split(maxsplit=1)
        hashes[name] = value
    return hashes


def verify_deterministic(directory: Path) -> None:
    expected = expected_hashes()
    failures = []
    for name in DETERMINISTIC_ARTIFACTS:
        path = directory / name
        if not path.is_file():
            failures.append(f"missing deterministic artifact: {name}")
            continue
        actual = sha256(path)
        if actual != expected.get(name):
            failures.append(
                f"hash mismatch: {name}\n"
                f"  expected {expected.get(name, '<not recorded>')}\n"
                f"  actual   {actual}"
            )
    if failures:
        raise SystemExit("\n".join(failures))
    print(f"Verified {len(DETERMINISTIC_ARTIFACTS)} deterministic artifacts by sha256")


def is_number(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool)


def validate_benchmark_structure(payload: dict[str, Any], quick: bool) -> None:
    if not BENCHMARK_STRUCTURE.is_file():
        raise SystemExit(f"missing benchmark structure manifest: {BENCHMARK_STRUCTURE}")
    expected = json.loads(BENCHMARK_STRUCTURE.read_text(encoding="utf-8"))
    failures: list[str] = []
    for key in expected["required_top_level"]:
        if key not in payload:
            failures.append(f"benchmark.json missing top-level key: {key}")
    if failures:
        raise SystemExit("\n".join(failures))
    for key in ("machine", "versions", "timing_notes", "configs"):
        if key in expected["required_top_level"] and not payload[key]:
            failures.append(f"benchmark.json has empty top-level key: {key}")

    configs = payload["configs"]
    if not isinstance(configs, list) or not configs:
        raise SystemExit("benchmark.json configs must be a non-empty list")
    actual_ids = [entry["config"]["id"] for entry in configs]
    expected_ids = expected["config_ids"]
    if len(actual_ids) != len(set(actual_ids)):
        failures.append("duplicate config ids in benchmark.json")
    if quick:
        unknown = sorted(set(actual_ids) - set(expected_ids))
        if unknown:
            failures.append(f"quick config ids not in expected baseline: {unknown}")
        if not actual_ids:
            failures.append("quick benchmark produced no configurations")
    elif set(actual_ids) != set(expected_ids):
        missing = sorted(set(expected_ids) - set(actual_ids))
        extra = sorted(set(actual_ids) - set(expected_ids))
        failures.append(
            f"benchmark config ids differ from expected: missing={missing}, extra={extra}"
        )

    allowed_statuses = set(expected["allowed_statuses"])
    ok_keys = set(expected["ok_config_required_keys"])
    repeat_keys = set(expected["repeat_required_keys"])
    summary_keys = set(expected["summary_required_keys"])
    stat_keys = set(expected["summary_stat_keys"])
    spec_keys = set(expected["config_spec_required_keys"])

    for entry in configs:
        spec = entry.get("config", {})
        identifier = spec.get("id", "<unknown>")
        for key in spec_keys:
            if key not in spec:
                failures.append(f"{identifier}: config spec missing {key}")
        status = entry.get("status")
        if status not in allowed_statuses:
            failures.append(f"{identifier}: invalid status {status!r}")
            continue
        if status != "ok":
            continue
        for key in ok_keys:
            if key not in entry:
                failures.append(f"{identifier}: ok config missing {key}")
        if failures:
            continue
        if not isinstance(entry["compile_report"], dict) or "ok" not in entry["compile_report"]:
            failures.append(f"{identifier}: compile_report missing 'ok'")
        repeats = entry["repeats"]
        if not isinstance(repeats, list) or not repeats:
            failures.append(f"{identifier}: repeats must be a non-empty list")
            continue
        for repeat in repeats:
            for key in repeat_keys:
                if key not in repeat:
                    failures.append(f"{identifier}: repeat missing {key}")
                elif key == "compile_peak_mb":
                    if repeat[key] is not None and not is_number(repeat[key]):
                        failures.append(f"{identifier}: repeat {key} is not numeric or null")
                elif not is_number(repeat[key]):
                    failures.append(f"{identifier}: repeat {key} is not numeric")
        summary = entry["summary"]
        for key in summary_keys:
            if key not in summary:
                failures.append(f"{identifier}: summary missing {key}")
                continue
            stats = summary[key]
            if not isinstance(stats, dict):
                failures.append(f"{identifier}: summary {key} is not an object")
                continue
            for stat in stat_keys:
                if stat not in stats or not is_number(stats[stat]):
                    failures.append(f"{identifier}: summary {key} missing numeric {stat}")
        if not isinstance(entry["ticks_per_repeat"], int) or entry["ticks_per_repeat"] < 1:
            failures.append(f"{identifier}: ticks_per_repeat must be a positive integer")

    if failures:
        raise SystemExit("\n".join(failures))
    print(
        "Verified benchmark structure: "
        f"{len(configs)} configurations "
        f"({sum(1 for entry in configs if entry['status'] == 'ok')} measured)"
    )


def verify_benchmark_artifacts(directory: Path, quick: bool) -> None:
    for name in BENCHMARK_ARTIFACTS:
        path = directory / name
        if not path.is_file() or path.stat().st_size == 0:
            raise SystemExit(f"missing or empty benchmark artifact: {name}")
    payload = json.loads((directory / "benchmark.json").read_text(encoding="utf-8"))
    validate_benchmark_structure(payload, quick)
    table_lines = [
        line
        for line in (directory / "benchmark_table.tex").read_text(encoding="utf-8").splitlines()
        if line.strip() and not line.startswith("Scenario") and "midrule" not in line
    ]
    if len(table_lines) != len(payload["configs"]):
        raise SystemExit(
            "benchmark_table.tex row count does not match benchmark.json configs "
            f"({len(table_lines)} vs {len(payload['configs'])})"
        )
    print(f"Verified {len(BENCHMARK_ARTIFACTS)} benchmark artifacts")


def verify_stiffness(directory: Path) -> None:
    path = directory / "stiffness.json"
    if not path.is_file() or path.stat().st_size == 0:
        raise SystemExit("missing or empty stiffness artifact: stiffness.json")
    payload = json.loads(path.read_text(encoding="utf-8"))
    failures: list[str] = []
    if payload.get("state_count") != 24:
        failures.append(f"stiffness state_count is {payload.get('state_count')}, expected 24")
    loads = payload.get("loads", {})
    for load_name in ("R20", "R40"):
        load = loads.get(load_name)
        if not isinstance(load, dict):
            failures.append(f"stiffness.json missing load {load_name}")
            continue
        if load.get("state_count") != 24:
            failures.append(f"{load_name}: state_count is not 24")
        for key in (
            "min_decay_rate_s^-1",
            "max_decay_rate_s^-1",
            "stiffness_ratio",
            "fastest_time_constant_s",
            "fastest_time_constant_us",
        ):
            value = load.get(key)
            if not is_number(value) or value <= 0:
                failures.append(f"{load_name}: invalid {key}")
        if failures:
            continue
        ratio = load["max_decay_rate_s^-1"] / load["min_decay_rate_s^-1"]
        if abs(load["stiffness_ratio"] - ratio) > 1e-6 * max(1.0, ratio):
            failures.append(f"{load_name}: stiffness_ratio inconsistent with decay rates")
        tau = 1.0 / load["max_decay_rate_s^-1"]
        if abs(load["fastest_time_constant_s"] - tau) > 1e-12:
            failures.append(f"{load_name}: fastest_time_constant_s inconsistent")
        if load_name == "R20" and not (
            100.0 < load["min_decay_rate_s^-1"] < 200.0
            and 1.0e4 < load["max_decay_rate_s^-1"] < 2.0e4
        ):
            failures.append("R20 decay rates outside expected range")
        if load_name == "R40" and not (
            50.0 < load["min_decay_rate_s^-1"] < 150.0
            and 3.0e4 < load["max_decay_rate_s^-1"] < 4.5e4
        ):
            failures.append("R40 decay rates outside expected range")
    if not payload.get("fastest_overall_shorter_than_tick"):
        failures.append("fastest time constant should be shorter than the 5e-5 s tick")
    if failures:
        raise SystemExit("\n".join(failures))
    print("Verified stiffness.json")


def verify_microgrid(directory: Path, quick: bool) -> None:
    for name in MICROGRID_ARTIFACTS:
        path = directory / name
        if not path.is_file() or path.stat().st_size == 0:
            raise SystemExit(f"missing or empty microgrid artifact: {name}")
    payload = json.loads((directory / "microgrid_scaling.json").read_text(encoding="utf-8"))
    failures: list[str] = []
    for key in ("variant", "machine", "versions", "settings", "n2_consistency", "n8_figure", "results"):
        if key not in payload:
            failures.append(f"microgrid_scaling.json missing top-level key: {key}")
    if failures:
        raise SystemExit("\n".join(failures))
    settings = payload["settings"]
    backends = settings.get("backends", {})
    for name in MICROGRID_BACKENDS:
        if name not in backends:
            failures.append(f"microgrid settings missing backend {name}")
    consistency = payload["n2_consistency"]
    for key in ("steps", "max_abs_diff", "identical", "compared_keys"):
        if key not in consistency:
            failures.append(f"n2_consistency missing key: {key}")
    if is_number(consistency.get("max_abs_diff")) and consistency["max_abs_diff"] <= 1e-9:
        pass
    else:
        failures.append("n2_consistency max_abs_diff is missing or too large")
    if consistency.get("max_abs_diff") != 0.0:
        failures.append("n2_consistency is not exact")
    n8 = payload["n8_figure"]
    for key in ("n", "steps", "bus_voltage_rms_last_50ms", "master_frequency_final_hz"):
        if key not in n8:
            failures.append(f"n8_figure missing key: {key}")
    if n8.get("n") != 8:
        failures.append("n8_figure n is not 8")

    results = payload["results"]
    if not isinstance(results, list) or not results:
        raise SystemExit("microgrid_scaling.json results must be a non-empty list")
    actual_ns = [entry["n"] for entry in results]
    expected_ns = list(MICROGRID_QUICK_NS if quick else MICROGRID_FULL_NS)
    if quick:
        unknown = sorted(set(actual_ns) - set(MICROGRID_FULL_NS))
        if unknown:
            failures.append(f"quick microgrid ns not in full sweep: {unknown}")
        if not actual_ns:
            failures.append("quick microgrid produced no results")
    elif set(actual_ns) != set(MICROGRID_FULL_NS):
        failures.append(
            f"microgrid n values differ from expected: got {actual_ns}, expected {expected_ns}"
        )
    if len(actual_ns) != len(set(actual_ns)):
        failures.append("duplicate n values in microgrid_scaling.json")

    for entry in results:
        n = entry["n"]
        status = entry.get("status")
        if status not in ALLOWED_STATUSES:
            failures.append(f"n={n}: invalid status {status!r}")
            continue
        if status != "ok":
            continue
        for key in ("nodes", "phase_nodes", "ode_nodes", "ode_states", "backends", "compile_report", "rss"):
            if key not in entry:
                failures.append(f"n={n}: ok result missing {key}")
        if failures:
            continue
        if entry["nodes"] != 5 * n + 5:
            failures.append(f"n={n}: node count {entry['nodes']} != {5 * n + 5}")
        if entry["ode_states"] != 9 * n + 6:
            failures.append(f"n={n}: ODE state count {entry['ode_states']} != {9 * n + 6}")
        if not isinstance(entry["compile_report"], dict) or not entry["compile_report"].get("ok"):
            failures.append(f"n={n}: compile report is not ok")
        for backend_name in MICROGRID_BACKENDS:
            backend = entry["backends"].get(backend_name)
            if not isinstance(backend, dict):
                failures.append(f"n={n}: missing backend {backend_name}")
                continue
            for key in (
                "compile",
                "compile_peak_mb",
                "compile_report",
                "tick_s",
                "tick_peak_mb",
                "sim_time_per_wall_time",
                "rss",
            ):
                if key not in backend:
                    failures.append(f"n={n} {backend_name}: missing {key}")
            for field in MICROGRID_COMPILE_FIELDS:
                stats = backend.get("compile", {}).get(field)
                if not isinstance(stats, dict) or not is_number(stats.get("median")):
                    failures.append(f"n={n} {backend_name}: compile field {field} missing median")
            tick_stats = backend.get("tick_s", {})
            for stat in ("median", "q1", "q3", "iqr", "min", "max"):
                if not is_number(tick_stats.get(stat)):
                    failures.append(f"n={n} {backend_name}: tick_s missing {stat}")
            if not is_number(backend.get("compile_peak_mb")) or not is_number(
                backend.get("tick_peak_mb")
            ):
                failures.append(f"n={n} {backend_name}: peak memory is not numeric")
            if not is_number(backend.get("sim_time_per_wall_time")):
                failures.append(f"n={n} {backend_name}: sim_time_per_wall_time is not numeric")
            elif is_number(tick_stats.get("median")):
                expected_ratio = float(settings.get("dt_s", 5e-5)) / tick_stats["median"]
                if abs(backend["sim_time_per_wall_time"] - expected_ratio) > 1e-6 * max(1.0, expected_ratio):
                    failures.append(f"n={n} {backend_name}: sim_time_per_wall_time inconsistent")

    table_lines = [
        line
        for line in (directory / "microgrid_scaling_table.tex").read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    expected_rows = len(results) + 2
    if len(table_lines) != expected_rows:
        failures.append(
            f"microgrid_scaling_table.tex has {len(table_lines)} lines, expected {expected_rows}"
        )
    if failures:
        raise SystemExit("\n".join(failures))
    print(
        "Verified microgrid artifacts: "
        f"{len(results)} results "
        f"({sum(1 for entry in results if entry['status'] == 'ok')} measured)"
    )


def verify(directory: Path, quick: bool) -> None:
    verify_deterministic(directory)
    verify_stiffness(directory)
    verify_microgrid(directory, quick)
    verify_benchmark_artifacts(directory, quick)


def run_omg_if_present() -> None:
    if not OMG_COMPARE.is_file():
        print("omg/compare.py not present; skipping OpenModelica comparison")
        return
    omg_dir = OMG_COMPARE.parent
    if not (omg_dir / ".venv-omg").is_dir():
        subprocess.run(["sh", str(omg_dir / "setup.sh")], check=True)
    venv_python = omg_dir / ".venv-regelum" / "bin" / "python"
    if venv_python.is_file():
        command = [str(venv_python), str(OMG_COMPARE)]
    elif (omg_dir / "pyproject.toml").exists():
        uv = shutil.which("uv") or str(Path.home() / ".local" / "bin" / "uv")
        command = [
            uv,
            "run",
            "--project",
            str(omg_dir),
            "--frozen",
            "python",
            str(OMG_COMPARE),
        ]
    else:
        command = [sys.executable, str(OMG_COMPARE)]
    print("+", " ".join(command), flush=True)
    subprocess.run(command, check=True, cwd=omg_dir)


def generate(directory: Path, quick: bool, skip_omg: bool) -> None:
    directory.mkdir(parents=True, exist_ok=True)
    run(sys.executable, SCRIPTS / "algebraic_loop.py", "--output-dir", directory)
    run(sys.executable, SCRIPTS / "stiffness.py", "--output-dir", directory)
    benchmark_args = [sys.executable, SCRIPTS / "benchmark.py", "--output-dir", directory]
    if quick:
        benchmark_args.append("--quick")
    run(*benchmark_args)
    microgrid_args = [sys.executable, SCRIPTS / "microgrid_scaling.py", "--output-dir", directory]
    if quick:
        microgrid_args.append("--quick")
    run(*microgrid_args)
    if skip_omg:
        print("--skip-omg: skipping OpenModelica comparison")
    else:
        run_omg_if_present()

    if not HASHES.is_file() or not BENCHMARK_STRUCTURE.is_file():
        if not quick:
            write_expected(directory)
        else:
            print(
                "Expected baseline does not exist yet; --quick does not create it. "
                "Run the full reproduction once to record expected/."
            )
            return
    verify(directory, quick)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--quick",
        action="store_true",
        help="Run a small benchmark subset for smoke testing.",
    )
    parser.add_argument(
        "--skip-omg",
        action="store_true",
        help="Skip the optional omg/compare.py OpenModelica step.",
    )
    parser.add_argument(
        "--check-only",
        action="store_true",
        help="Verify existing artifacts without regenerating them.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.check_only:
        verify(ARTIFACTS, quick=False)
        return
    generate(ARTIFACTS, quick=args.quick, skip_omg=args.skip_omg)


if __name__ == "__main__":
    main()
