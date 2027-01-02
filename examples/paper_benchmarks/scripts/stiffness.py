"""Eigenvalue and stiffness analysis of the two-inverter electrical ODESystem.

The electrical subsystem of ``omg/vendor/regelum_v0.5.0/standalone.py`` is
linear in its 24 states.  Its Jacobian is generated symbolically by Regelum and
evaluated at the nominal load R=20 Ohm and doubled load R=40 Ohm.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
VENDOR = ROOT / "omg" / "vendor" / "regelum_v0.5.0"
sys.path.insert(0, str(VENDOR))

import standalone as standalone  # noqa: E402

TICK_S = 5.0e-5
ZERO_TOLERANCE = 1.0e-6
LOADS = (20.0, 40.0)


def analyse_load(ode, graph, base_snapshot: dict, resistance: float, states: int) -> dict:
    snapshot = dict(base_snapshot)
    resistance_key = next(
        field.path for field in graph.parameter_fields if "resistance" in field.path
    )
    snapshot[resistance_key] = resistance
    parameters = ode._pack_parameters(graph.parameter_fields, snapshot)
    jacobian = np.array(
        graph.jacobian_function(0.0, ode._pack_state(), parameters).full(),
        dtype=float,
    )
    eigenvalues = np.linalg.eigvals(jacobian)
    nonzero = eigenvalues[np.abs(eigenvalues) > ZERO_TOLERANCE]
    decaying_real = np.abs(nonzero.real)
    min_decay = float(np.min(decaying_real))
    max_decay = float(np.max(decaying_real))
    fastest_tau = 1.0 / max_decay
    ordered = sorted(
        (
            {"real": float(value.real), "imag": float(value.imag)}
            for value in eigenvalues
        ),
        key=lambda item: (item["real"], item["imag"]),
    )
    return {
        "resistance_ohm": resistance,
        "state_count": states,
        "eigenvalue_count": len(eigenvalues),
        "zero_mode_count": int(np.count_nonzero(np.abs(eigenvalues) <= ZERO_TOLERANCE)),
        "min_decay_rate_s^-1": min_decay,
        "max_decay_rate_s^-1": max_decay,
        "stiffness_ratio": max_decay / min_decay,
        "max_abs_eigenvalue_s^-1": float(np.max(np.abs(eigenvalues))),
        "max_imaginary_part_s^-1": float(np.max(np.abs(eigenvalues.imag))),
        "fastest_time_constant_s": fastest_tau,
        "fastest_time_constant_us": fastest_tau * 1e6,
        "tick_over_fastest_time_constant": TICK_S / fastest_tau,
        "fastest_time_constant_shorter_than_tick": fastest_tau < TICK_S,
        "eigenvalues": ordered,
    }


def build_data() -> dict:
    system = standalone.build_system(steps=2000)
    if not system.compile_report.ok:
        raise AssertionError(system.compile_report.format())
    system.step()
    ode = next(node for node in system.nodes if getattr(node, "_is_ode_system", False))
    graph = ode._get_casadi_graph(dict(system._state))
    states = len(ode._pack_state())
    loads = {
        f"R{int(resistance)}": analyse_load(
            ode, graph, dict(system._state), resistance, states
        )
        for resistance in LOADS
    }
    fastest = min(load["fastest_time_constant_s"] for load in loads.values())
    return {
        "model": "two-inverter electrical ODESystem (Lc1, Lcl1, Lc2, Rl1)",
        "source": "omg/vendor/regelum_v0.5.0/standalone.py",
        "state_count": states,
        "tick_s": TICK_S,
        "zero_eigenvalue_tolerance": ZERO_TOLERANCE,
        "definitions": {
            "decay_rate_s^-1": "absolute real part of nonzero Jacobian eigenvalues",
            "stiffness_ratio": "max decay rate divided by min decay rate",
            "fastest_time_constant_s": "reciprocal of the maximum decay rate",
        },
        "loads": loads,
        "fastest_overall_time_constant_s": fastest,
        "fastest_overall_time_constant_us": fastest * 1e6,
        "fastest_overall_shorter_than_tick": fastest < TICK_S,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    data = build_data()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    (args.output_dir / "stiffness.json").write_text(
        json.dumps(data, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    for key, load in data["loads"].items():
        print(
            f"{key}: states={load['state_count']} "
            f"decay={load['min_decay_rate_s^-1']:.1f}..{load['max_decay_rate_s^-1']:.1f} s^-1 "
            f"ratio={load['stiffness_ratio']:.1f} "
            f"tau_min={load['fastest_time_constant_us']:.1f} us"
        )


if __name__ == "__main__":
    main()
