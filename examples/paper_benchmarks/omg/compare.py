"""Single deterministic entry point for the Regelum vs OMG comparison.

Run with the Regelum virtual environment (which has numpy + matplotlib):
    omg/.venv-regelum/bin/python omg/compare.py

Outputs (under omg/artifacts/):
    omg_comparison_table.tex
    omg_comparison.pdf
    omg_comparison.json
"""

from __future__ import annotations

import argparse
import json
import os
import platform
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ARTIFACTS = HERE / "artifacts"
VENV_OMG = HERE / ".venv-omg" / "bin" / "python"
VENV_REGELUM = HERE / ".venv-regelum" / "bin" / "python"

DT = 0.5e-4
STEPS = 6000

PHASE_LETTERS = {1: "a", 2: "b", 3: "c"}

SIGNAL_SPECS = []
for prefix, symbol, unit, group in [
    ("lc1_v", "v", "V", "Voltages"),
    ("lcl1_v", "v", "V", "Voltages"),
    ("lc2_v", "v", "V", "Voltages"),
    ("lc1_i", "i", "A", "Currents"),
    ("lcl1_inv_i", "i", "A", "Currents"),
    ("lcl1_bus_i", "i", "A", "Currents"),
    ("lc2_i", "i", "A", "Currents"),
    ("rl1_i", "i", "A", "Currents"),
]:
    for k in (1, 2, 3):
        SIGNAL_SPECS.append(
            {
                "key": f"{prefix}{k}",
                "tex": f"{prefix.replace('_', '')} ${symbol}_{{{PHASE_LETTERS[k]}}}$",
                "unit": unit,
                "group": group,
                "kind": "physics",
            }
        )

# Nicer labels for the table.
TABLE_LABELS = {
    "lc1_v": r"$v_{%s}^{\mathrm{lc1}}$",
    "lcl1_v": r"$v_{%s}^{\mathrm{lcl1}}$",
    "lc2_v": r"$v_{%s}^{\mathrm{lc2}}$",
    "lc1_i": r"$i_{%s}^{\mathrm{lc1}}$",
    "lcl1_inv_i": r"$i_{%s}^{\mathrm{lcl1,inv}}$",
    "lcl1_bus_i": r"$i_{%s}^{\mathrm{lcl1,bus}}$",
    "lc2_i": r"$i_{%s}^{\mathrm{lc2}}$",
    "rl1_i": r"$i_{%s}^{\mathrm{RL}}$",
}
for spec in SIGNAL_SPECS:
    key = spec["key"]
    for prefix, tmpl in TABLE_LABELS.items():
        if key.startswith(prefix) and key[len(prefix):] in ("1", "2", "3"):
            phase = PHASE_LETTERS[int(key[len(prefix):])]
            spec["tex"] = tmpl % phase
            break

SIGNAL_SPECS.extend(
    [
        {
            "key": "resistance",
            "tex": r"$R_{\mathrm{load}}$",
            "unit": r"$\Omega$",
            "group": "Load / frequencies",
            "kind": "physics",
        },
        {
            "key": "master_freq",
            "tex": r"$f^{\mathrm{master}}$",
            "unit": "Hz",
            "group": "Load / frequencies",
            "kind": "freq",
        },
        {
            "key": "slave_freq",
            "tex": r"$f^{\mathrm{slave}}$",
            "unit": "Hz",
            "group": "Load / frequencies",
            "kind": "freq",
        },
    ]
)


def _cpu_info():
    model = "unknown"
    physical = None
    try:
        with open("/proc/cpuinfo") as f:
            text = f.read()
        pairs = set()
        for block in text.strip().split("\n\n"):
            d = {}
            for line in block.splitlines():
                if ":" in line:
                    k, v = line.split(":", 1)
                    d[k.strip()] = v.strip()
            if "model name" in d:
                model = d["model name"]
            if "physical id" in d and "core id" in d:
                pairs.add((d["physical id"], d["core id"]))
        if pairs:
            physical = len(pairs)
    except Exception:
        pass
    return {
        "platform": platform.platform(),
        "cpu_model": model,
        "logical_cpus": os.cpu_count(),
        "physical_cores": physical,
    }


def _run(cmd, env=None, cwd=None):
    proc = subprocess.run(
        cmd,
        env=env,
        cwd=str(cwd) if cwd else None,
        text=True,
        capture_output=True,
    )
    if proc.returncode != 0:
        sys.stderr.write(proc.stdout)
        sys.stderr.write(proc.stderr)
        raise RuntimeError(
            f"Command failed ({proc.returncode}): {' '.join(map(str, cmd))}"
        )
    return proc


def _compute_metrics(ref_t, ref, reg_t, reg):
    ref_t = np.asarray(ref_t, dtype=float)
    ref = np.asarray(ref, dtype=float)
    reg_t = np.asarray(reg_t, dtype=float)
    reg = np.asarray(reg, dtype=float)
    if reg_t.shape != ref_t.shape or (
        len(reg_t) and np.max(np.abs(reg_t - ref_t)) > 1e-12
    ):
        reg_on_ref = np.interp(ref_t, reg_t, reg)
        interpolated = True
    else:
        reg_on_ref = reg
        interpolated = False
    err = ref - reg_on_ref
    ref_rms = float(np.sqrt(np.mean(ref**2)))
    reg_rms = float(np.sqrt(np.mean(reg_on_ref**2)))
    max_abs = float(np.max(np.abs(err)))
    rms_err = float(np.sqrt(np.mean(err**2)))
    return {
        "n_samples": int(len(ref)),
        "t_start_s": float(ref_t[0]),
        "t_end_s": float(ref_t[-1]),
        "interpolated": bool(interpolated),
        "ref_rms": ref_rms,
        "reg_rms": reg_rms,
        "max_abs_error": max_abs,
        "rms_error": rms_err,
        "max_abs_rel_rms": max_abs / ref_rms if ref_rms else float("nan"),
        "rms_rel_rms": rms_err / ref_rms if ref_rms else float("nan"),
    }


def _compare_backend(omg, omg_meta, reg, reg_meta):
    omg_t = np.asarray(omg["time"], dtype=float)
    reg_t_phys = np.asarray(reg["time_phys"], dtype=float)
    reg_t_ctrl = np.asarray(reg["time_ctrl"], dtype=float)
    signals = {}
    for spec in SIGNAL_SPECS:
        key = spec["key"]
        if spec["kind"] == "freq":
            n = len(reg[key])
            ref_t = omg_t[:n]
            ref = omg[key][:n]
            reg_t = reg_t_ctrl
            rv = reg[key]
        else:
            ref_t = omg_t
            ref = omg[key]
            reg_t = reg_t_phys
            rv = reg[key]
        m = _compute_metrics(ref_t, ref, reg_t, rv)
        m["unit"] = spec["unit"]
        m["group"] = spec["group"]
        signals[key] = m
    max_rms_rel_physics = max(
        m["rms_rel_rms"]
        for k, m in signals.items()
        if k not in ("master_freq", "slave_freq")
    )
    max_rms_rel_freq = max(
        signals[k]["rms_rel_rms"] for k in ("master_freq", "slave_freq")
    )
    return {
        "regelum_settings": {
            "backend": reg_meta["backend"],
            "method": reg_meta["method"],
            "options": reg_meta["options"],
            "python": reg_meta["python"],
            "versions": reg_meta["versions"],
            "wall_time_median_total_s": float(
                np.median(reg_meta["wall_time_total_seconds"])
            ),
            "wall_time_total_seconds": reg_meta[
                "wall_time_total_seconds"
            ],
            "wall_time_setup_seconds": reg_meta[
                "wall_time_setup_seconds"
            ],
            "wall_time_run_seconds": reg_meta["wall_time_run_seconds"],
            "wall_time_definition": reg_meta["wall_time_definition"],
            "deterministic_repeats": reg_meta["deterministic_repeats"],
            "repeat_max_abs_diff": reg_meta["repeat_max_abs_diff"],
        },
        "signals": signals,
        "summary": {
            "max_rms_rel_rms_physics": max_rms_rel_physics,
            "max_rms_rel_rms_frequency": max_rms_rel_freq,
            "max_abs_error_all_physics": max(
                m["max_abs_error"]
                for k, m in signals.items()
                if k not in ("master_freq", "slave_freq")
            ),
        },
    }


def _latex_sci(x, digits=2):
    if not np.isfinite(x):
        return r"--"
    if x == 0:
        return r"$0$"
    ax = abs(x)
    if 1e-2 <= ax < 1e2:
        return f"${x:.3f}$"
    exp = int(np.floor(np.log10(ax)))
    mant = x / (10.0**exp)
    return f"${mant:.{digits}f}\\times10^{{{exp}}}$"


def _write_table(path, primary):
    signals = primary["signals"]
    groups = ["Voltages", "Currents", "Load / frequencies"]
    lines = [
        "% Generated by omg/compare.py -- do not edit by hand.",
        "% Reference: OpenModelica Microgrid Gym (shipped FMU, OpenModelica 1.17.0~dev).",
        "% Regelum: v0.5.0, CasADi CVODES, abstol=1e-9, reltol=1e-8.",
        r"\begin{tabular}{@{}llrrrr@{}}",
        r"\toprule",
        r"Signal & Unit & $\max|e|$ & $\operatorname{RMS}(e)$ & $\max|e|/\operatorname{RMS}$ & $\operatorname{RMS}(e)/\operatorname{RMS}$ \\",
        r"\midrule",
    ]
    first_group = True
    for group in groups:
        group_specs = [s for s in SIGNAL_SPECS if s["group"] == group]
        if not group_specs:
            continue
        if not first_group:
            lines.append(r"\midrule")
        first_group = False
        for spec in group_specs:
            m = signals[spec["key"]]
            lines.append(
                "{} & {} & {} & {} & {} & {} \\\\".format(
                    spec["tex"],
                    spec["unit"],
                    _latex_sci(m["max_abs_error"]),
                    _latex_sci(m["rms_error"]),
                    _latex_sci(m["max_abs_rel_rms"]),
                    _latex_sci(m["rms_rel_rms"]),
                )
            )
    lines += [r"\bottomrule", r"\end{tabular}"]
    path.write_text("\n".join(lines) + "\n")


def _write_figure(path, omg, omg_meta, reg):
    """Load current around the load step and its deviation from the reference."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update(
        {"font.size": 7.5, "lines.linewidth": 1.0, "pdf.fonttype": 42, "ps.fonttype": 42}
    )

    t = np.asarray(omg["time"], dtype=float)
    ref = np.asarray(omg["rl1_i1"], dtype=float)
    rg = np.asarray(reg["rl1_i1"], dtype=float)
    window = (t >= 0.19) & (t <= 0.22)
    ms = 1e3 * t[window]

    fig, (ax, err) = plt.subplots(
        2, 1, figsize=(3.45, 2.1), sharex=True, gridspec_kw={"height_ratios": [2.2, 1.0]}
    )
    ax.plot(ms, ref[window], color="#9ecae1", lw=3.2, label="OpenModelica")
    ax.plot(ms, rg[window], color="#d62728", ls="--", label="Regelum")
    ax.set_ylabel("current (A)")
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=2, frameon=False)

    err.plot(ms, 1e3 * (rg - ref)[window], color="0.25", lw=0.8)
    err.set_ylabel("error (mA)")
    err.set_xlabel("time (ms)")
    err.set_xlim(ms[0], ms[-1])

    for a in (ax, err):
        a.grid(True, alpha=0.25)
        a.spines[["top", "right"]].set_visible(False)
        a.tick_params(length=2, pad=1.5)
    fig.align_ylabels()
    fig.tight_layout(h_pad=0.4)
    fig.savefig(path, format="pdf", bbox_inches="tight")
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--repeat", type=int, default=5)
    parser.add_argument("--skip-scipy", action="store_true")
    args = parser.parse_args()

    if not VENV_OMG.exists() or not VENV_REGELUM.exists():
        raise SystemExit(
            "Missing virtual environments. Run omg/setup.sh first."
        )

    ARTIFACTS.mkdir(parents=True, exist_ok=True)
    work = Path(tempfile.mkdtemp(prefix=".work-", dir=ARTIFACTS))
    try:
        print(f"[compare] OMG reference ({args.repeat} repeats)...", flush=True)
        env_omg = os.environ.copy()
        env_omg["PYTHONPATH"] = str(HERE / "omg_compat")
        env_omg["MPLBACKEND"] = "Agg"
        _run(
            [
                str(VENV_OMG),
                str(HERE / "omg_worker.py"),
                "--steps",
                str(STEPS),
                "--repeat",
                str(args.repeat),
                "--out-npz",
                str(work / "omg.npz"),
                "--out-json",
                str(work / "omg.json"),
            ],
            env=env_omg,
            cwd=HERE,
        )

        print("[compare] Regelum CasADi/CVODES...", flush=True)
        _run(
            [
                str(VENV_REGELUM),
                str(HERE / "regelum_worker.py"),
                "--steps",
                str(STEPS),
                "--first-switch-tick",
                "4001",
                "--second-switch-tick",
                str(STEPS + 1),
                "--backend",
                "casadi",
                "--method",
                "cvodes",
                "--options-json",
                json.dumps({"abstol": 1e-9, "reltol": 1e-8}),
                "--repeat",
                str(args.repeat),
                "--out-npz",
                str(work / "regelum_casadi.npz"),
                "--out-json",
                str(work / "regelum_casadi.json"),
            ],
            cwd=HERE,
        )

        if not args.skip_scipy:
            print("[compare] Regelum SciPy/LSODA...", flush=True)
            _run(
                [
                    str(VENV_REGELUM),
                    str(HERE / "regelum_worker.py"),
                    "--steps",
                    str(STEPS),
                    "--first-switch-tick",
                    "4001",
                    "--second-switch-tick",
                    str(STEPS + 1),
                    "--backend",
                    "scipy",
                    "--method",
                    "LSODA",
                    "--options-json",
                    json.dumps({"rtol": 1e-3, "atol": 1e-6}),
                    "--repeat",
                    str(args.repeat),
                    "--out-npz",
                    str(work / "regelum_scipy.npz"),
                    "--out-json",
                    str(work / "regelum_scipy.json"),
                ],
                cwd=HERE,
            )

        omg = np.load(work / "omg.npz")
        omg_meta = json.loads((work / "omg.json").read_text())
        reg_casadi = np.load(work / "regelum_casadi.npz")
        reg_casadi_meta = json.loads(
            (work / "regelum_casadi.json").read_text()
        )
        primary = _compare_backend(
            omg, omg_meta, reg_casadi, reg_casadi_meta
        )
        comparisons = {"regelum_casadi_cvodes": primary}
        if not args.skip_scipy:
            reg_scipy = np.load(work / "regelum_scipy.npz")
            reg_scipy_meta = json.loads(
                (work / "regelum_scipy.json").read_text()
            )
            comparisons["regelum_scipy_lsoda"] = _compare_backend(
                omg, omg_meta, reg_scipy, reg_scipy_meta
            )

        result = {
            "generated_by": "omg/compare.py",
            "machine": _cpu_info(),
            "protocol": {
                "steps": STEPS,
                "dt_s": DT,
                "horizon_s": STEPS * DT,
                "sampling": "uniform grid t_k = k*dt, k=0..6000",
                "load_schedule": (
                    "20 Ohm for t<0.2 s, 40 Ohm for t>=0.2 s on all three phases; "
                    "effective switch tick 4001 (0.20005 s) in OMG due to accumulated "
                    "time floating-point drift, matched in Regelum"
                ),
                "alignment_adjustments": [
                    "Regelum horizon changed from standalone default 2000 steps/0.1 s "
                    "to OMG reference 6000 steps/0.3 s",
                    "Regelum load schedule changed from default switches at steps//3 and "
                    "2*steps//3 to single switch matching OMG default example, with "
                    "first_switch_tick=4001 to match OMG's effective switch tick",
                    "OMG master-inverter Gaussian measurement noise disabled for "
                    "deterministic comparison",
                    "OMG net output list extended to expose lc2 states and lcl1 bus-side "
                    "currents; dynamics unchanged",
                    "Regelum inverter v_dc left at default 1000 (gain 500), matching the "
                    "shipped OMG FMU effective gain gain1.k=500",
                    "Regelum physics logger prepended with t=0 initial state; controller "
                    "frequencies aligned at tick*dt (one-sample logging offset handled "
                    "explicitly)",
                ],
            },
            "reference": {
                "name": "OpenModelica Microgrid Gym two-inverter static droop example",
                "repo": omg_meta["omg_repo"],
                "commit": omg_meta["omg_commit"],
                "fmu": {
                    "path": omg_meta["fmu_path"],
                    "sha256": omg_meta["fmu_sha256"],
                    "md5": omg_meta["fmu_md5"],
                    "description": omg_meta["fmu_description"],
                    "probe_initial_values": omg_meta["fmu_probe"],
                },
                "python": omg_meta["python"],
                "scipy": omg_meta["scipy"],
                "numpy": omg_meta["numpy"],
                "solver": omg_meta["solver"],
                "steps": omg_meta["steps"],
                "dt_s": omg_meta["dt"],
                "load_schedule": omg_meta["load_schedule"],
                "noise": omg_meta["noise"],
                "wall_time_definition": omg_meta["wall_time_definition"],
                "wall_time_median_total_s": float(
                    np.median(omg_meta["wall_time_total_seconds"])
                ),
                "wall_time_total_seconds": omg_meta[
                    "wall_time_total_seconds"
                ],
                "wall_time_setup_seconds": omg_meta[
                    "wall_time_setup_seconds"
                ],
                "wall_time_run_seconds": omg_meta["wall_time_run_seconds"],
                "repeat": omg_meta["repeat"],
                "deterministic_repeats": omg_meta["deterministic_repeats"],
                "repeat_max_abs_diff": omg_meta["repeat_max_abs_diff"],
            },
            "regelum": {
                "standalone_source": reg_casadi_meta[
                    "regelum_standalone"
                ],
                "standalone_sha256": reg_casadi_meta[
                    "regelum_standalone_sha256"
                ],
                "versions": reg_casadi_meta["versions"],
                "frequency_sampling": reg_casadi_meta[
                    "frequency_sampling"
                ],
                "load_schedule": reg_casadi_meta["load_schedule"],
            },
            "comparisons": comparisons,
        }

        (ARTIFACTS / "omg_comparison.json").write_text(
            json.dumps(result, indent=2) + "\n"
        )
        _write_table(ARTIFACTS / "omg_comparison_table.tex", primary)
        _write_figure(
            ARTIFACTS / "omg_comparison.pdf", omg, omg_meta, reg_casadi
        )
        print(f"[compare] wrote {ARTIFACTS / 'omg_comparison.json'}")
        print(f"[compare] wrote {ARTIFACTS / 'omg_comparison_table.tex'}")
        print(f"[compare] wrote {ARTIFACTS / 'omg_comparison.pdf'}")
    finally:
        shutil.rmtree(work, ignore_errors=True)


if __name__ == "__main__":
    main()
