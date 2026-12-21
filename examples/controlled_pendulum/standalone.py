from __future__ import annotations

import argparse
import math
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import cast

import casadi as ca
import numpy as np
from matplotlib.axes import Axes
from matplotlib.figure import Figure

import regelum as rg

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from examples.utils import figstyle

DEFAULT_STEPS = 700
DEFAULT_OUTPUT = Path("docs/assets/examples/pendulum/controlled_pendulum_response_torque4.svg")
Sample = tuple[float, float, float, float]


def _trim_yticks(ax: Axes) -> None:
    low, high = ax.get_ylim()
    ax.set_yticks([tick for tick in ax.get_yticks() if low <= tick <= high])


class PendulumODE(rg.ODENode):
    mass: float = 1.0
    length: float = 1.0
    gravity: float = 9.81

    def __init__(self, theta0: float, omega0: float) -> None:
        self.theta0 = theta0
        self.omega0 = omega0

    class State(rg.NodeState):
        theta: float = rg.var(init=lambda self: cast(PendulumODE, self).theta0)
        omega: float = rg.var(init=lambda self: cast(PendulumODE, self).omega0)

    def dstate(  # ty: ignore[invalid-method-override]
        self,
        state: State,
        tau: float = rg.src(lambda: Controller.State.tau),
    ) -> State:
        tau_c = 3.0 / (self.mass * self.length**2)
        g_c = (3.0 * self.gravity) / (2.0 * self.length)
        return self.State(
            theta=state.omega,
            omega=g_c * ca.sin(state.theta) + tau_c * tau,
        )


class Observer(rg.Node):
    class State(rg.NodeState):
        sin_theta: float
        cos_theta: float
        omega: float

    class Inputs(rg.NodeInputs):
        theta: float = rg.src(PendulumODE.State.theta)
        omega: float = rg.src(PendulumODE.State.omega)

    def update(self, inputs: Inputs) -> State:
        return self.State(
            sin_theta=math.sin(inputs.theta),
            cos_theta=math.cos(inputs.theta),
            omega=inputs.omega,
        )


class Controller(rg.Node):
    dt: str = "0.05"
    tau_max: float = 4.0

    def __init__(self, kp: float, kd: float) -> None:
        self.kp = kp
        self.kd = kd

    class State(rg.NodeState):
        tau: float

    def update(
        self,
        sin_theta: float = rg.src(Observer.State.sin_theta),
        cos_theta: float = rg.src(Observer.State.cos_theta),
        omega: float = rg.src(Observer.State.omega),
    ) -> State:
        theta = math.atan2(sin_theta, cos_theta)
        raw = -self.kp * theta - self.kd * omega
        tau = float(np.clip(raw, -self.tau_max, self.tau_max))
        return self.State(tau=tau)


class Logger(rg.Node):
    class State(rg.NodeState):
        samples: list[tuple[float, float, float, float]] = rg.var(init=list)

    def update(
        self,
        state: State,
        time: float = rg.src(rg.Clock.time),
        theta: float = rg.src(PendulumODE.State.theta),
        omega: float = rg.src(PendulumODE.State.omega),
        tau: float = rg.src(Controller.State.tau),
    ) -> State:
        state.samples.append((time, theta, omega, tau))
        return self.State(samples=state.samples)


def draw(system: rg.PhasedReactiveSystem, samples: Sequence[Sample]) -> Figure:
    """Phase graph, pendulum angle, angular velocity and control torque over time."""
    th = figstyle.theme()
    time = [sample[0] for sample in samples]
    theta = [sample[1] for sample in samples]
    omega = [sample[2] for sample in samples]
    tau = [sample[3] for sample in samples]

    board = figstyle.storyboard(system, side="left", plot_height=4.4)
    angle_ax, omega_ax, torque_ax = board.plots.subplots(3, 1, sharex=True)
    angle_ax.plot(time, theta, color=th.series[0])
    figstyle.title(angle_ax, "Pendulum angle", unit="radians")
    _trim_yticks(angle_ax)
    omega_ax.plot(time, omega, color=th.series[6])
    figstyle.title(omega_ax, "Angular velocity", unit="radians per second")
    _trim_yticks(omega_ax)
    torque_ax.step(time, tau, where="post", color=th.series[1])
    figstyle.reference_line(torque_ax, Controller.tau_max, "torque limit")
    figstyle.reference_line(torque_ax, -Controller.tau_max, "torque limit")
    torque_ax.set_ylim(-Controller.tau_max - 0.5, Controller.tau_max + 0.5)
    torque_ax.set_yticks([-Controller.tau_max, 0.0, Controller.tau_max])
    figstyle.title(torque_ax, "Control torque", unit="newton metres")
    torque_ax.set_xlabel("time (s)")
    torque_ax.set_xlim(time[0], time[-1])
    return board.fig


def build_system(
    theta0: float = math.pi,
    omega0: float = 0.0,
    kp: float = 14.0,
    kd: float = 4.0,
) -> rg.PhasedReactiveSystem:
    pendulum = PendulumODE(theta0=theta0, omega0=omega0)
    plant = rg.ODESystem(nodes=(pendulum,), dt="0.01")
    observer = Observer()
    controller = Controller(kp=kp, kd=kd)
    logger = Logger()

    return rg.PhasedReactiveSystem(
        phases=[
            rg.Phase(
                "observe_and_control",
                nodes=(observer, controller, logger),
                transitions=(rg.Goto("plant"),),
                is_initial=True,
            ),
            rg.Phase(
                "plant",
                nodes=(plant,),
                transitions=(rg.Goto(rg.terminate),),
            ),
        ],
    )


def run_samples(system: rg.PhasedReactiveSystem, steps: int) -> list[Sample]:
    system.run(steps)
    return cast(list[Sample], system.read(Logger.State.samples))


def run(
    theta0: float = math.pi,
    omega0: float = 0.0,
    kp: float = 14.0,
    kd: float = 4.0,
    steps: int = DEFAULT_STEPS,
) -> list[Sample]:
    system = build_system(theta0=theta0, omega0=omega0, kp=kp, kd=kd)
    return run_samples(system, steps)


def main() -> None:
    parser = argparse.ArgumentParser(description="Run the controlled pendulum example.")
    parser.add_argument("--theta0", type=float, default=math.pi)
    parser.add_argument("--omega0", type=float, default=0.0)
    parser.add_argument("--kp", type=float, default=14.0)
    parser.add_argument("--kd", type=float, default=4.0)
    parser.add_argument("--steps", type=int, default=DEFAULT_STEPS)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()

    system = build_system(theta0=args.theta0, omega0=args.omega0, kp=args.kp, kd=args.kd)
    samples = run_samples(system, args.steps)
    figstyle.save(lambda: draw(system, samples), args.output)
    time, theta, omega, tau = samples[-1]
    print(f"time={time:.2f}")
    print(f"theta={theta:.6f}")
    print(f"omega={omega:.6f}")
    print(f"tau={tau:.6f}")


if __name__ == "__main__":
    main()
