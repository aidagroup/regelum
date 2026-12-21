from __future__ import annotations

import argparse
import math
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import cast

import casadi as ca
from matplotlib.axes import Axes
from matplotlib.figure import Figure

import regelum as rg

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from examples.utils import figstyle

BASE_DT = "0.01"
GRAVITY = 9.81
LENGTH = 1.0
DAMPING = 0.08
DEFAULT_STEPS = 700
DEFAULT_OUTPUT = Path("docs/assets/examples/pendulum/free_pendulum_response.svg")
Sample = tuple[float, float, float, float, float]


def _trim_yticks(ax: Axes) -> None:
    low, high = ax.get_ylim()
    ax.set_yticks([tick for tick in ax.get_yticks() if low <= tick <= high])


class FreePendulum(rg.ODENode):
    def __init__(
        self,
        *,
        theta0: float = 0.85,
        omega0: float = 0.0,
        gravity: float = GRAVITY,
        length: float = LENGTH,
        damping: float = DAMPING,
    ) -> None:
        self.theta0 = theta0
        self.omega0 = omega0
        self.gravity = gravity
        self.length = length
        self.damping = damping

    class State(rg.NodeState):
        theta: float = rg.var(init=lambda self: cast(FreePendulum, self).theta0)
        omega: float = rg.var(init=lambda self: cast(FreePendulum, self).omega0)

    def dstate(self, state: State) -> State:  # ty: ignore[invalid-method-override]
        theta_dot = state.omega
        omega_dot = (
            -(3.0 * self.gravity) / (2.0 * self.length) * ca.sin(state.theta)
            - self.damping * state.omega
        )
        return self.State(theta=theta_dot, omega=omega_dot)


class Observer(rg.Node):
    class Inputs(rg.NodeInputs):
        theta: float = rg.src(FreePendulum.State.theta)
        omega: float = rg.src(FreePendulum.State.omega)

    class State(rg.NodeState):
        sin_angle: float
        cos_angle: float
        angular_velocity: float

    def update(self, inputs: Inputs) -> State:
        return self.State(
            sin_angle=math.sin(inputs.theta),
            cos_angle=math.cos(inputs.theta),
            angular_velocity=inputs.omega,
        )


class Logger(rg.Node):
    class Inputs(rg.NodeInputs):
        time: float = rg.src(rg.Clock.time)
        theta: float = rg.src(FreePendulum.State.theta)
        sin_angle: float = rg.src(Observer.State.sin_angle)
        cos_angle: float = rg.src(Observer.State.cos_angle)
        angular_velocity: float = rg.src(Observer.State.angular_velocity)

    class State(rg.NodeState):
        samples: list[tuple[float, float, float, float, float]] = rg.var(init=list)

    def update(self, inputs: Inputs, prev_state: State) -> State:
        sample = (
            inputs.time,
            inputs.theta,
            inputs.sin_angle,
            inputs.cos_angle,
            inputs.angular_velocity,
        )
        prev_state.samples.append(sample)
        return self.State(samples=prev_state.samples)


def build_system() -> rg.PhasedReactiveSystem:
    pendulum = FreePendulum()
    observer = Observer()
    logger = Logger()
    plant = rg.ODESystem(nodes=(pendulum,), dt=BASE_DT)
    return rg.PhasedReactiveSystem(
        phases=[
            rg.Phase(
                "plant",
                nodes=(plant,),
                transitions=(rg.Goto("observe"),),
                is_initial=True,
            ),
            rg.Phase(
                "observe",
                nodes=(observer, logger),
                transitions=(rg.Goto(rg.terminate),),
            ),
        ],
        base_dt=BASE_DT,
    )


def run_response(
    steps: int = DEFAULT_STEPS, system: rg.PhasedReactiveSystem | None = None
) -> list[Sample]:
    if system is None:
        system = build_system()
    system.run(steps)
    return cast(
        list[Sample],
        system.read(Logger.State.samples),
    )


def draw(system: rg.PhasedReactiveSystem, samples: Sequence[Sample]) -> Figure:
    """Phase graph, pendulum angle and angular velocity over time."""
    th = figstyle.theme()
    time = [sample[0] for sample in samples]
    theta = [sample[1] for sample in samples]
    omega = [sample[4] for sample in samples]

    board = figstyle.storyboard(system, side="left", plot_height=3.4)
    angle_ax, omega_ax = board.plots.subplots(2, 1, sharex=True)
    angle_ax.plot(time, theta, color=th.series[0])
    figstyle.title(angle_ax, "Pendulum angle", unit="radians")
    _trim_yticks(angle_ax)
    omega_ax.plot(time, omega, color=th.series[6])
    figstyle.title(omega_ax, "Angular velocity", unit="radians per second")
    _trim_yticks(omega_ax)
    omega_ax.set_xlabel("time (s)")
    omega_ax.set_xlim(time[0], time[-1])
    return board.fig


def main() -> None:
    parser = argparse.ArgumentParser(description="Run the free pendulum example.")
    parser.add_argument("--steps", type=int, default=DEFAULT_STEPS)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()

    system = build_system()
    samples = run_response(args.steps, system=system)
    time, theta, sin_angle, cos_angle, omega = samples[-1]
    print(f"time={time:.2f}")
    print(f"theta={theta:.6f}")
    print(f"sin(theta)={sin_angle:.6f}")
    print(f"cos(theta)={cos_angle:.6f}")
    print(f"omega={omega:.6f}")
    figstyle.save(lambda: draw(system, samples), args.output)


if __name__ == "__main__":
    main()
