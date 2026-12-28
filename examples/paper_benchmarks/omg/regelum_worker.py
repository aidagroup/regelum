"""Run the Regelum v0.5.0 two-inverter static droop model and save trajectories.

Executed with the Regelum virtual environment:
    .venv-regelum/bin/python regelum_worker.py ...

The model/controller classes are imported verbatim from the read-only copy
``vendor/regelum_v0.5.0/standalone.py`` (git tag v0.5.0).  The script only
parametrizes the system instance:
  * horizon 6000 steps (0.3 s), dt = 5e-5 s, matching the OMG reference;
  * load resistance 20 Ohm -> 40 Ohm at tick 4001 (the effective switch tick
    of the OMG reference; analytical 0.2 s would be tick 4000);
  * a recording node logs all continuous states, the load resistance and the
    two controller frequencies;
  * inverter v_dc stays at the library default 1000 V, which yields effective
    gain 0.5*v_dc = 500, matching the shipped OMG FMU gain.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import platform
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
REGELUM_VENDOR = HERE / "vendor" / "regelum_v0.5.0"
sys.path.insert(0, str(REGELUM_VENDOR))

import regelum as rg  # noqa: E402
import standalone as st  # noqa: E402

Lc1 = st.Lc1
Lcl1 = st.Lcl1
Lc2 = st.Lc2
Rl1 = st.Rl1
MasterDroop = st.MasterDroop
MasterLc1VPI = st.MasterLc1VPI
MasterLc1IPI = st.MasterLc1IPI
SlavePLL = st.SlavePLL
SlaveInverseDroop = st.SlaveInverseDroop
SlaveLcl1IPI = st.SlaveLcl1IPI
Inverter1 = st.Inverter1
Inverter2 = st.Inverter2
ResistanceScenario = st.ResistanceScenario

DT = 0.5e-4


class Recorder(rg.Node):
    class Inputs(rg.NodeInputs):
        time_s: float = rg.src(rg.Clock.time)
        lc1_v: np.ndarray = rg.src(lambda: Lc1.State.v_abc)
        lc1_i: np.ndarray = rg.src(lambda: Lc1.State.i_abc)
        lcl1_v: np.ndarray = rg.src(lambda: Lcl1.State.v_abc)
        lcl1_inv_i: np.ndarray = rg.src(lambda: Lcl1.State.inv_i_abc)
        lcl1_bus_i: np.ndarray = rg.src(lambda: Lcl1.State.bus_i_abc)
        lc2_v: np.ndarray = rg.src(lambda: Lc2.State.v_abc)
        lc2_i: np.ndarray = rg.src(lambda: Lc2.State.i_abc)
        rl1_i: np.ndarray = rg.src(lambda: Rl1.State.i_abc)
        resistance: float = rg.src(ResistanceScenario.State.resistance)
        master_freq: float = rg.src(MasterDroop.State.frequency_hz)
        slave_freq: float = rg.src(SlavePLL.State.frequency_hz)

    class State(rg.NodeState):
        samples: list = rg.var(init=list)

    def update(self, inputs, prev_state: State) -> State:
        prev_state.samples.append(
            {
                "time": float(inputs.time_s),
                "lc1_v": np.array(inputs.lc1_v, dtype=float),
                "lc1_i": np.array(inputs.lc1_i, dtype=float),
                "lcl1_v": np.array(inputs.lcl1_v, dtype=float),
                "lcl1_inv_i": np.array(inputs.lcl1_inv_i, dtype=float),
                "lcl1_bus_i": np.array(inputs.lcl1_bus_i, dtype=float),
                "lc2_v": np.array(inputs.lc2_v, dtype=float),
                "lc2_i": np.array(inputs.lc2_i, dtype=float),
                "rl1_i": np.array(inputs.rl1_i, dtype=float),
                "resistance": float(inputs.resistance),
                "master_freq": float(inputs.master_freq),
                "slave_freq": float(inputs.slave_freq),
            }
        )
        return self.State(samples=prev_state.samples)


def build_system(
    *,
    steps: int,
    first_switch_tick: int,
    second_switch_tick: int,
    backend: str,
    method: str,
    options: dict,
):
    master_droop = MasterDroop()
    master_lc1_v_pi = MasterLc1VPI()
    master_lc1_i_pi = MasterLc1IPI()
    slave_pll = SlavePLL()
    slave_inverse_droop = SlaveInverseDroop()
    slave_lcl1_i_pi = SlaveLcl1IPI()
    inverter1 = Inverter1()
    inverter2 = Inverter2()
    resistance = ResistanceScenario(
        base_resistance=20.0,
        first_switch_tick=first_switch_tick,
        second_switch_tick=second_switch_tick,
    )
    lc1 = Lc1()
    lcl1 = Lcl1()
    lc2 = Lc2()
    rl1 = Rl1()
    electrical = rg.ODESystem(
        nodes=(lc1, lcl1, lc2, rl1),
        dt="0.00005",
        backend=backend,
        method=method,
        options=options,
    )
    recorder = Recorder()
    system = rg.PhasedReactiveSystem(
        phases=[
            rg.Phase(
                "control",
                nodes=(
                    master_droop,
                    master_lc1_v_pi,
                    master_lc1_i_pi,
                    slave_pll,
                    slave_inverse_droop,
                    slave_lcl1_i_pi,
                ),
                transitions=(rg.Goto("inverters"),),
                is_initial=True,
            ),
            rg.Phase(
                "inverters",
                nodes=(inverter1, inverter2),
                transitions=(rg.Goto("scenario"),),
            ),
            rg.Phase(
                "scenario",
                nodes=(resistance,),
                transitions=(rg.Goto("electrical"),),
            ),
            rg.Phase(
                "electrical",
                nodes=(electrical,),
                transitions=(rg.Goto("log"),),
            ),
            rg.Phase(
                "log",
                nodes=(recorder,),
                transitions=(rg.Goto(rg.terminate),),
            ),
        ]
    )
    return system


def _run_once(
    *,
    steps: int,
    first_switch_tick: int,
    second_switch_tick: int,
    backend: str,
    method: str,
    options: dict,
):
    t0 = time.perf_counter()
    system = build_system(
        steps=steps,
        first_switch_tick=first_switch_tick,
        second_switch_tick=second_switch_tick,
        backend=backend,
        method=method,
        options=options,
    )
    t1 = time.perf_counter()
    system.run(steps)
    t2 = time.perf_counter()
    samples = system.snapshot()["Recorder.samples"]
    out = {}
    physics_keys = [
        "lc1_v",
        "lc1_i",
        "lcl1_v",
        "lcl1_inv_i",
        "lcl1_bus_i",
        "lc2_v",
        "lc2_i",
        "rl1_i",
    ]
    for key in physics_keys:
        arr = np.array([s[key] for s in samples], dtype=float)
        for k in range(3):
            # prepend the t=0 initial state (all zero), giving 6001 samples
            out[f"{key}{k + 1}"] = np.concatenate(
                [[0.0], arr[:, k]]
            )
    out["resistance"] = np.concatenate(
        [[20.0], np.array([s["resistance"] for s in samples], dtype=float)]
    )
    sample_times = np.array([s["time"] for s in samples], dtype=float)
    out["time_phys"] = np.concatenate([[0.0], sample_times])
    # Controller outputs are computed at tick m from the state at t = m*dt,
    # while the recorder runs after the electrical phase of tick m.
    out["master_freq"] = np.array(
        [s["master_freq"] for s in samples], dtype=float
    )
    out["slave_freq"] = np.array(
        [s["slave_freq"] for s in samples], dtype=float
    )
    out["time_ctrl"] = sample_times - DT
    return out, (t1 - t0), (t2 - t1), (t2 - t0)


def _hash_arrays(data):
    h = hashlib.sha256()
    for key in sorted(data):
        if key.startswith("time"):
            continue
        arr = np.ascontiguousarray(data[key], dtype=np.float64)
        h.update(key.encode())
        h.update(arr.tobytes())
    return h.hexdigest()


def _max_abs_diff(a, b):
    keys = [k for k in a if not k.startswith("time")]
    return max(float(np.max(np.abs(a[k] - b[k]))) for k in keys)


def _sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--steps", type=int, default=6000)
    parser.add_argument("--first-switch-tick", type=int, default=4001)
    parser.add_argument("--second-switch-tick", type=int, default=None)
    parser.add_argument(
        "--backend", choices=("casadi", "scipy"), default="casadi"
    )
    parser.add_argument("--method", default=None)
    parser.add_argument("--options-json", default=None)
    parser.add_argument("--repeat", type=int, default=1)
    parser.add_argument("--out-npz", type=Path, required=True)
    parser.add_argument("--out-json", type=Path, required=True)
    args = parser.parse_args()

    if args.method is None:
        args.method = "cvodes" if args.backend == "casadi" else "LSODA"
    if args.options_json is None:
        if args.backend == "casadi":
            options = {"abstol": 1e-9, "reltol": 1e-8}
        else:
            options = {"rtol": 1e-3, "atol": 1e-6}
    else:
        options = json.loads(args.options_json)

    second_switch_tick = (
        args.second_switch_tick
        if args.second_switch_tick is not None
        else args.steps + 1
    )

    total_times, setup_times, run_times = [], [], []
    first_data = None
    repeat_max_diff = 0.0
    previous_hash = None
    all_hashes_equal = True

    for _ in range(args.repeat):
        data, setup_t, run_t, total_t = _run_once(
            steps=args.steps,
            first_switch_tick=args.first_switch_tick,
            second_switch_tick=second_switch_tick,
            backend=args.backend,
            method=args.method,
            options=options,
        )
        total_times.append(total_t)
        setup_times.append(setup_t)
        run_times.append(run_t)
        h = _hash_arrays(data)
        if previous_hash is not None and h != previous_hash:
            all_hashes_equal = False
        previous_hash = h
        if first_data is None:
            first_data = data
        else:
            repeat_max_diff = max(
                repeat_max_diff, _max_abs_diff(first_data, data)
            )

    args.out_npz.parent.mkdir(parents=True, exist_ok=True)
    np.savez(args.out_npz, **first_data)

    try:
        from importlib.metadata import version

        versions = {
            name: version(name)
            for name in ("regelum", "numpy", "scipy", "casadi")
        }
    except Exception:
        import numpy
        import scipy

        versions = {
            "regelum": getattr(rg, "__version__", "unknown"),
            "numpy": numpy.__version__,
            "scipy": scipy.__version__,
        }

    meta = {
        "worker": "regelum_worker.py",
        "python": platform.python_version(),
        "platform": platform.platform(),
        "versions": versions,
        "regelum_standalone": "vendor/regelum_v0.5.0/standalone.py",
        "regelum_standalone_sha256": _sha256(
            REGELUM_VENDOR / "standalone.py"
        ),
        "steps": args.steps,
        "dt": DT,
        "backend": args.backend,
        "method": args.method,
        "options": options,
        "load_schedule": {
            "base_resistance_ohm": 20.0,
            "first_switch_tick": args.first_switch_tick,
            "second_switch_tick": second_switch_tick,
            "first_switch_time_s": args.first_switch_tick * DT,
            "note": (
                "aligned to the effective switch tick of the OMG reference "
                "(4001 instead of analytical 4000=0.2s/dt)"
            ),
        },
        "frequency_sampling": (
            "controller outputs (master_freq, slave_freq) are logged once per tick "
            "at t = tick*dt (length steps); physical states are logged after the "
            "continuous phase at t = (tick+1)*dt, with the t=0 initial state prepended"
        ),
        "wall_time_definition": (
            "per repeat: build_system (PRS compile) + system.run(steps) "
            "(includes lazy ODE expression-graph build for RHS/Jacobian); "
            "excludes Python import/startup"
        ),
        "repeat": args.repeat,
        "wall_time_setup_seconds": setup_times,
        "wall_time_run_seconds": run_times,
        "wall_time_total_seconds": total_times,
        "deterministic_repeats": all_hashes_equal,
        "repeat_max_abs_diff": repeat_max_diff,
    }
    with open(args.out_json, "w") as f:
        json.dump(meta, f, indent=2)
    print(
        json.dumps(
            {
                "worker": "regelum_worker",
                "backend": args.backend,
                "method": args.method,
                "ok": True,
                "median_total_s": float(np.median(total_times)),
            }
        )
    )


if __name__ == "__main__":
    main()
