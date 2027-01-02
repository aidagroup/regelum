"""Free damped pendulum: a continuous rod plant observed by one discrete node.

Steps (the sections of this file and of the documentation page):

1. Plant      - BASE_DT, gravity, rod length, damping, FreePendulum: uniform rod, no torque.
2. Observer   - Observer: sine, cosine and angular velocity features.
3. Scenario   - initial angle, initial angular velocity and default run length.
4. Logging    - Logger: one sample per tick.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path
from typing import cast

import casadi as ca

import regelum as rg
from examples.free_pendulum import figures
from examples.free_pendulum.figures import draw as draw
from examples.utils import cli, console

# ---------------------------------------------------------------------------
# 1. Plant
# ---------------------------------------------------------------------------
BASE_DT = "0.01"  # s, integration step of the plant
GRAVITY = 9.81  # m/s^2, gravitational acceleration
LENGTH = 1.0  # m, rod length
DAMPING = 0.08  # 1/s, angular damping coefficient


class FreePendulum(rg.ODENode):
    """Uniform rigid rod pivoting at one end, with gravity and damping and no torque."""

    def __init__(
        self,
        *,
        theta0: float,
        omega0: float,
        gravity: float | None = None,
        length: float | None = None,
        damping: float | None = None,
    ) -> None:
        self.theta0 = theta0
        self.omega0 = omega0
        self.gravity = GRAVITY if gravity is None else gravity
        self.length = LENGTH if length is None else length
        self.damping = DAMPING if damping is None else damping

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


# ---------------------------------------------------------------------------
# 2. Observer
# ---------------------------------------------------------------------------
class Observer(rg.Node):
    """Turns the plant angle into the angle features read by the logger."""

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


# ---------------------------------------------------------------------------
# 3. Scenario
# ---------------------------------------------------------------------------
THETA0 = 0.85  # rad, initial angle from the downward equilibrium
OMEGA0 = 0.0  # rad/s, initial angular velocity
DEFAULT_STEPS = 700  # ticks of the default run


# ---------------------------------------------------------------------------
# 4. Logging
# ---------------------------------------------------------------------------
Sample = tuple[float, float, float, float, float]


class Logger(rg.Node):
    """Appends time, angle, observer features and angular velocity every tick."""

    class Inputs(rg.NodeInputs):
        time: float = rg.src(rg.Clock.time)
        theta: float = rg.src(FreePendulum.State.theta)
        sin_angle: float = rg.src(Observer.State.sin_angle)
        cos_angle: float = rg.src(Observer.State.cos_angle)
        angular_velocity: float = rg.src(Observer.State.angular_velocity)

    class State(rg.NodeState):
        samples: list[Sample] = rg.var(init=list)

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
    """Wire the plant, the observer and the logger into two phases."""
    # 1. Plant
    pendulum = FreePendulum(theta0=THETA0, omega0=OMEGA0)
    plant = rg.ODESystem(nodes=(pendulum,), dt=BASE_DT)
    # 2. Observer
    observer = Observer()
    # 4. Logging
    logger = Logger()
    # Phases and guards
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


def run(
    steps: int = DEFAULT_STEPS,
    system: rg.PhasedReactiveSystem | None = None,
) -> list[Sample]:
    """Run the pendulum and return the logged samples."""
    if system is None:
        system = build_system()
    system.run(steps)
    return cast(list[Sample], system.read(Logger.State.samples))


def print_result(samples: list[Sample], output_dir: Path) -> None:
    """Print the last sample and the figure path."""
    time, theta, sin_angle, cos_angle, omega = samples[-1]
    print(f"time={time:.2f}")
    print(f"theta={theta:.6f}")
    print(f"sin(theta)={sin_angle:.6f}")
    print(f"cos(theta)={cos_angle:.6f}")
    print(f"omega={omega:.6f}")
    print(f"figure = {output_dir / 'free_pendulum.svg'}")


@dataclass(frozen=True)
class Options:
    """Run the free pendulum example."""

    steps: int = DEFAULT_STEPS
    """Number of ticks."""
    output_dir: Path = Path("docs/assets/examples/free_pendulum")
    """Where the figure, the structure graph and the animation are written."""


def main() -> None:
    options = cli.parse(Options)
    system = build_system()
    console.print_compile_summary(system)
    samples = run(options.steps, system=system)
    figures.save_all(system, samples, options.output_dir)
    print_result(samples, options.output_dir)


if __name__ == "__main__":
    main()
