"""Controlled upright pendulum: a sampled PD torque stabilizes the rod.

Steps (the sections of this file and of the documentation page):

1. Plant      - PLANT_DT, rod mass, length and gravity, PendulumODE: uniform rod
                driven by the held torque.
2. Controller - CONTROL_DT, gains, torque bound, Observer and Controller: angle
                features and clipped PD torque.
3. Scenario   - initial angle, initial angular velocity and default run length.
4. Logging    - Logger: one sample per tick with the held torque.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path
from typing import cast

import casadi as ca
import numpy as np

import regelum as rg
from examples.controlled_pendulum import figures
from examples.controlled_pendulum.figures import draw as draw
from examples.utils import cli, console

# ---------------------------------------------------------------------------
# 1. Plant
# ---------------------------------------------------------------------------
PLANT_DT = "0.01"  # s, integration step of the plant (100 Hz)
MASS = 1.0  # kg, rod mass
LENGTH = 1.0  # m, rod length
GRAVITY = 9.81  # m/s^2, gravitational acceleration


class PendulumODE(rg.ODENode):
    """Uniform rod around the upright equilibrium, driven by the pivot torque."""

    def __init__(
        self,
        theta0: float,
        omega0: float,
        *,
        mass: float | None = None,
        length: float | None = None,
        gravity: float | None = None,
    ) -> None:
        self.theta0 = theta0
        self.omega0 = omega0
        self.mass = MASS if mass is None else mass
        self.length = LENGTH if length is None else length
        self.gravity = GRAVITY if gravity is None else gravity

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


# ---------------------------------------------------------------------------
# 2. Controller
# ---------------------------------------------------------------------------
CONTROL_DT = "0.05"  # s, controller step (20 Hz)
KP = 14.0  # N m / rad, proportional gain
KD = 4.0  # N m s / rad, derivative gain
TORQUE_MAX = 4.0  # N m, command saturation


class Observer(rg.Node):
    """Publishes sine, cosine and angular velocity for the controller."""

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
    """Clipped PD torque toward the upright equilibrium, run at ``CONTROL_DT``."""

    def __init__(
        self,
        kp: float,
        kd: float,
        *,
        tau_max: float | None = None,
    ) -> None:
        self.kp = kp
        self.kd = kd
        self.tau_max = TORQUE_MAX if tau_max is None else tau_max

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


# ---------------------------------------------------------------------------
# 3. Scenario
# ---------------------------------------------------------------------------
THETA0 = math.pi  # rad, start hanging down
OMEGA0 = 0.0  # rad/s, initial angular velocity
DEFAULT_STEPS = 700  # ticks of the default run


# ---------------------------------------------------------------------------
# 4. Logging
# ---------------------------------------------------------------------------
Sample = tuple[float, float, float, float]


class Logger(rg.Node):
    """Appends time, angle, angular velocity and held torque every tick."""

    class State(rg.NodeState):
        samples: list[Sample] = rg.var(init=list)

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


def build_system(
    theta0: float = THETA0,
    omega0: float = OMEGA0,
    kp: float = KP,
    kd: float = KD,
) -> rg.PhasedReactiveSystem:
    """Wire plant, observer, controller and logger into a closed loop."""
    # 3. Scenario: initial angle and angular velocity enter the plant here.
    pendulum = PendulumODE(theta0=theta0, omega0=omega0)
    # 1. Plant
    plant = rg.ODESystem(nodes=(pendulum,), dt=PLANT_DT)
    # 2. Controller
    observer = Observer()
    controller = Controller(kp=kp, kd=kd, dt=CONTROL_DT)
    # 4. Logging
    logger = Logger()
    # Phases and guards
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


def run(
    theta0: float = THETA0,
    omega0: float = OMEGA0,
    kp: float = KP,
    kd: float = KD,
    steps: int = DEFAULT_STEPS,
    system: rg.PhasedReactiveSystem | None = None,
) -> list[Sample]:
    """Run the closed loop and return the logged samples."""
    if system is None:
        system = build_system(theta0=theta0, omega0=omega0, kp=kp, kd=kd)
    system.run(steps)
    return cast(list[Sample], system.read(Logger.State.samples))


def print_result(samples: list[Sample], output_dir: Path) -> None:
    """Print the last sample and the figure path."""
    time, theta, omega, tau = samples[-1]
    print(f"time={time:.2f}")
    print(f"theta={theta:.6f}")
    print(f"omega={omega:.6f}")
    print(f"tau={tau:.6f}")
    print(f"figure = {output_dir / 'controlled_pendulum.svg'}")


@dataclass(frozen=True)
class Options:
    """Run the controlled pendulum example."""

    theta0: float = THETA0
    """Initial angle from the upright position, in radians."""
    omega0: float = OMEGA0
    """Initial angular velocity, in radians per second."""
    kp: float = KP
    """Proportional gain of the PD controller."""
    kd: float = KD
    """Derivative gain of the PD controller."""
    steps: int = DEFAULT_STEPS
    """Number of ticks."""
    output_dir: Path = Path("docs/assets/examples/controlled_pendulum")
    """Where the figure, the structure graph and the animation are written."""


def main() -> None:
    options = cli.parse(Options)
    system = build_system(
        theta0=options.theta0, omega0=options.omega0, kp=options.kp, kd=options.kd
    )
    console.print_compile_summary(system)
    samples = run(
        theta0=options.theta0,
        omega0=options.omega0,
        kp=options.kp,
        kd=options.kd,
        steps=options.steps,
        system=system,
    )
    figures.save_all(system, samples, options.output_dir, tau_max=TORQUE_MAX)
    print_result(samples, options.output_dir)


if __name__ == "__main__":
    main()
