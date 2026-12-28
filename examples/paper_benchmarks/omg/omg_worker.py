# SPDX-License-Identifier: GPL-3.0-only
# Adapted from examples/two_inverter_static_droop_control.py of
# https://github.com/upb-lea/openmodelica-microgrid-gym (GPL-3.0).
"""Run the OpenModelica Microgrid Gym reference example and save trajectories.

This script is executed with the OMG virtual environment:
    .venv-omg/bin/python omg_worker.py ...

It reproduces the OMG ``examples/two_inverter_static_droop_control.py`` model
and controllers, with the following documentation-only changes for a
deterministic 1:1 comparison against Regelum:
  * the default Gaussian measurement noise on the master inverter (v_noise /
    i_noise, N(0, 0.001) in net/net.yaml) is disabled;
  * a few internal FMU outputs (lc2 voltages/currents and lcl1 bus-side
    currents) are exposed in the network output list so they can be logged;
  * the default OMG scenario is kept: 6000 steps, dt = 5e-5 s (0.3 s horizon),
    load resistance 20 Ohm for t < 0.2 s and 40 Ohm afterwards.
"""

from __future__ import annotations

import argparse
import hashlib
import inspect
import json
import os
import platform
import subprocess
import sys
import time
import xml.etree.ElementTree as ET
import zipfile
from functools import partial
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
VENDOR = HERE / "vendor" / "openmodelica-microgrid-gym"

sys.path.insert(0, str(VENDOR))
if str(HERE / "omg_compat") not in sys.path:
    sys.path.insert(0, str(HERE / "omg_compat"))

DT = 0.5e-4


def _make_network(Network):
    net = Network.load(str(VENDOR / "net" / "net.yaml"))
    for comp in net.components:
        if getattr(comp, "id", None) == "inverter1":
            comp.v_noise = lambda: np.zeros(3)
            comp.i_noise = lambda: np.zeros(3)
    load = net["rl1"]
    load.out_vars["lc2v"] = [
        "lc2.capacitor1.v",
        "lc2.capacitor2.v",
        "lc2.capacitor3.v",
    ]
    load.out_vars["lc2i"] = [
        "lc2.inductor1.i",
        "lc2.inductor2.i",
        "lc2.inductor3.i",
    ]
    load.out_vars["lcl1bus"] = [
        "lcl1.inductor4.i",
        "lcl1.inductor5.i",
        "lcl1.inductor6.i",
    ]
    net.components = net.components
    return net


def _load_step(t, gain):
    return 1 * gain if t < 0.2 else 2 * gain


def _build_env_and_agent(
    env_factory, AgentClass, auxiliary, Network, steps
):
    (
        PI_params,
        DroopParams,
        MultiPhaseDQ0PIPIController,
        MultiPhaseDQCurrentController,
        InverseDroopParams,
        PLLParams,
    ) = auxiliary

    net = _make_network(Network)
    delta_t = net.ts
    freq_nom = net.freq_nom
    v_nom = net.v_nom
    i_lim = net["inverter1"].i_lim

    ctrl = []
    ctrl.append(
        MultiPhaseDQ0PIPIController(
            PI_params(kP=0.025, kI=60, limits=(-i_lim, i_lim)),
            PI_params(kP=0.012, kI=90, limits=(-1, 1)),
            DroopParams(40000.0, 0.005, freq_nom),
            DroopParams(1000.0, 0.002, v_nom),
            ts_sim=delta_t,
            name="master",
        )
    )
    ctrl.append(
        MultiPhaseDQCurrentController(
            PI_params(kP=0.005, kI=200, limits=(-1, 1)),
            PLLParams(kP=10, kI=200, limits=None, f_nom=freq_nom),
            i_lim,
            InverseDroopParams(40000.0, delta_t, freq_nom, tau_filt=0.04),
            InverseDroopParams(50.0, delta_t, v_nom, tau_filt=0.01),
            ts_sim=delta_t,
            name="slave",
        )
    )
    agent = AgentClass(
        ctrl,
        {
            "master": [
                [f"lc1.inductor{k}.i" for k in "123"],
                [f"lc1.capacitor{k}.v" for k in "123"],
            ],
            "slave": [
                [f"lcl1.inductor{k}.i" for k in "123"],
                [f"lcl1.capacitor{k}.v" for k in "123"],
                np.zeros(3),
            ],
        },
    )

    env = env_factory(
        viz_mode=None,
        log_level=40,
        max_episode_steps=steps,
        model_params={
            "rl1.resistor1.R": partial(_load_step, gain=20),
            "rl1.resistor2.R": partial(_load_step, gain=20),
            "rl1.resistor3.R": partial(_load_step, gain=20),
            "rl1.inductor1.L": 0.001,
            "rl1.inductor2.L": 0.001,
            "rl1.inductor3.L": 0.001,
        },
        model_path=str(VENDOR / "omg_grid" / "grid.network.fmu"),
        net=net,
        is_normalized=False,
    )
    return env, agent


def _run_once(env_factory, AgentClass, auxiliary, Network, steps):
    t0 = time.perf_counter()
    env, agent = _build_env_and_agent(
        env_factory, AgentClass, auxiliary, Network, steps
    )
    delta_t = env.net.ts
    t1 = time.perf_counter()

    agent.reset()
    agent.obs_varnames = env.history.cols
    env.history.cols = (
        env.history.structured_cols(None) + agent.measurement_cols
    )
    env.measure = agent.measure

    obs = env.reset()
    done, reward = False, None
    for _ in range(env.max_episode_steps):
        agent.observe(reward, done)
        act = agent.act(obs)
        obs, reward, done, info = env.step(act)
        if done:
            break
    t2 = time.perf_counter()

    df = env.history.df
    time_grid = df.index.to_numpy(dtype=float) * delta_t
    out = {"time": time_grid}
    for k in (1, 2, 3):
        out[f"lc1_v{k}"] = df[f"lc1.capacitor{k}.v"].to_numpy(dtype=float)
        out[f"lc1_i{k}"] = df[f"lc1.inductor{k}.i"].to_numpy(dtype=float)
        out[f"lcl1_v{k}"] = df[f"lcl1.capacitor{k}.v"].to_numpy(dtype=float)
        out[f"lcl1_inv_i{k}"] = df[f"lcl1.inductor{k}.i"].to_numpy(
            dtype=float
        )
        out[f"lcl1_bus_i{k}"] = df[f"lcl1.inductor{k + 3}.i"].to_numpy(
            dtype=float
        )
        out[f"lc2_v{k}"] = df[f"lc2.capacitor{k}.v"].to_numpy(dtype=float)
        out[f"lc2_i{k}"] = df[f"lc2.inductor{k}.i"].to_numpy(dtype=float)
        out[f"rl1_i{k}"] = df[f"rl1.inductor{k}.i"].to_numpy(dtype=float)
    out["resistance"] = df["rl1.resistor1.R"].to_numpy(dtype=float)
    out["master_freq"] = df["master.freq"].to_numpy(dtype=float)
    out["slave_freq"] = df["slave.freq"].to_numpy(dtype=float)
    return out, (t1 - t0), (t2 - t1), (t2 - t0)


def _hash_arrays(data):
    h = hashlib.sha256()
    for key in sorted(data):
        if key == "time":
            continue
        arr = np.ascontiguousarray(data[key], dtype=np.float64)
        h.update(key.encode())
        h.update(arr.tobytes())
    return h.hexdigest()


def _max_abs_diff(a, b):
    keys = [k for k in a if k != "time"]
    return max(float(np.max(np.abs(a[k] - b[k]))) for k in keys)


def _probe_fmu(fmu_path):
    import pyfmi

    model = pyfmi.load_fmu(str(fmu_path))
    try:
        model.reset()
        model.setup_experiment(start_time=0.0)
        model.initialize()
        names = [
            "inverter1.v_DC",
            "inverter1.gain1.k",
            "inverter2.v_DC",
            "inverter2.gain1.k",
            "lc1.inductor1.L",
            "lc1.capacitor1.C",
            "rl1.resistor1.R",
            "rl1.inductor1.L",
        ]
        vrs = [model.get_variable_valueref(n) for n in names]
        vals = model.get_real(vrs)
        return {n: float(v) for n, v in zip(names, vals)}
    finally:
        model.freeInstance()


def _sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _md5(path):
    h = hashlib.md5()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _fmu_description(fmu_path):
    with zipfile.ZipFile(fmu_path, "r") as zf:
        root = ET.fromstring(zf.read("modelDescription.xml"))
    return {
        "generationTool": root.get("generationTool"),
        "generationDateAndTime": root.get("generationDateAndTime"),
        "guid": root.get("guid"),
        "fmiVersion": root.get("fmiVersion"),
        "modelName": root.get("modelName"),
        "defaultExperiment": root.find("DefaultExperiment").attrib,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--steps", type=int, default=6000)
    parser.add_argument("--repeat", type=int, default=1)
    parser.add_argument("--rtol", type=float, default=None)
    parser.add_argument("--atol", type=float, default=None)
    parser.add_argument("--out-npz", type=Path, required=True)
    parser.add_argument("--out-json", type=Path, required=True)
    args = parser.parse_args()

    os.environ.setdefault("MPLBACKEND", "Agg")
    import scipy
    import scipy.integrate
    from openmodelica_microgrid_gym.agents import StaticControlAgent
    from openmodelica_microgrid_gym.aux_ctl import (
        DroopParams,
        InverseDroopParams,
        MultiPhaseDQ0PIPIController,
        MultiPhaseDQCurrentController,
        PI_params,
        PLLParams,
    )
    from openmodelica_microgrid_gym.env import ModelicaEnv
    from openmodelica_microgrid_gym.net import Network

    auxiliary = (
        PI_params,
        DroopParams,
        MultiPhaseDQ0PIPIController,
        MultiPhaseDQCurrentController,
        InverseDroopParams,
        PLLParams,
    )

    if args.rtol is None and args.atol is None:

        def env_factory(**kwargs):
            return ModelicaEnv(**kwargs)

    else:

        class TunedModelicaEnv(ModelicaEnv):
            def __init__(self, *, _rtol=None, _atol=None, **kwargs):
                self._rtol = _rtol
                self._atol = _atol
                super().__init__(**kwargs)

            def _simulate(self):
                x0 = self.model.states
                opts = {}
                if self._rtol is not None:
                    opts["rtol"] = self._rtol
                if self._atol is not None:
                    opts["atol"] = self._atol
                sol_out = scipy.integrate.solve_ivp(
                    self._get_deriv,
                    self.sim_time_interval,
                    x0,
                    method=self.solver_method,
                    jac=self._calc_jac,
                    **opts,
                )
                self.model.states = sol_out.y[:, -1]
                return self.model.obs

        def env_factory(**kwargs):
            return TunedModelicaEnv(_rtol=args.rtol, _atol=args.atol, **kwargs)

    total_times, setup_times, run_times = [], [], []
    first_data = None
    repeat_max_diff = 0.0
    previous_hash = None
    all_hashes_equal = True

    for _ in range(args.repeat):
        data, setup_t, run_t, total_t = _run_once(
            env_factory, StaticControlAgent, auxiliary, Network, args.steps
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

    fmu_path = VENDOR / "omg_grid" / "grid.network.fmu"
    try:
        commit = subprocess.check_output(
            ["git", "-C", str(VENDOR), "rev-parse", "HEAD"], text=True
        ).strip()
    except Exception:
        commit = "unknown"

    sig = inspect.signature(scipy.integrate.solve_ivp)
    default_rtol = (
        sig.parameters["rtol"].default
        if "rtol" in sig.parameters
        else 1e-3
    )
    default_atol = (
        sig.parameters["atol"].default
        if "atol" in sig.parameters
        else 1e-6
    )

    meta = {
        "worker": "omg_worker.py",
        "python": platform.python_version(),
        "scipy": scipy.__version__,
        "numpy": np.__version__,
        "platform": platform.platform(),
        "omg_commit": commit,
        "omg_repo": "https://github.com/upb-lea/openmodelica-microgrid-gym",
        "fmu_path": str(fmu_path.relative_to(HERE)),
        "fmu_sha256": _sha256(fmu_path),
        "fmu_md5": _md5(fmu_path),
        "fmu_description": _fmu_description(fmu_path),
        "fmu_probe": _probe_fmu(fmu_path),
        "steps": args.steps,
        "dt": DT,
        "solver": {
            "method": "LSODA",
            "call": "scipy.integrate.solve_ivp(..., jac=fmu_directional_derivative)",
            "rtol": args.rtol if args.rtol is not None else default_rtol,
            "atol": args.atol if args.atol is not None else default_atol,
            "rtol_atol_source": (
                "explicit"
                if args.rtol is not None or args.atol is not None
                else "SciPy defaults; OMG ModelicaEnv._simulate passes no tolerance arguments"
            ),
            "jacobian": "FMU fmi2GetDirectionalDerivative (dense 24x24)",
        },
        "load_schedule": {
            "base_resistance_ohm": 20.0,
            "step_at_t_s_requested": 0.2,
            "effective_switch_tick": 4001,
            "effective_switch_time_s": 4001 * DT,
            "note": (
                "OMG accumulates sim_time_interval by += dt; after 4000 additions "
                "it is 0.19999999999998613 < 0.2, so the step fires one tick later."
            ),
        },
        "noise": (
            "disabled on master inverter v_noise/i_noise for deterministic comparison"
        ),
        "wall_time_definition": (
            "per repeat: construction (network + env/FMU load + agent) + full OMG solve "
            "loop (reset + 6000 env.step calls); excludes Python import/startup"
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
                "worker": "omg_worker",
                "ok": True,
                "median_total_s": float(np.median(total_times)),
            }
        )
    )


if __name__ == "__main__":
    main()
