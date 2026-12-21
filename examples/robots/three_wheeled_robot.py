"""Three-wheeled robot parking with a guarded mode-switching controller.

The plant is a kinematic unicycle. A supervisor latches three hysteretic mode
flags and the guards select one of four controller modes in every tick:
``turn_to_goal``, ``drive``, ``final_turn`` or ``hold``.

Steps (the sections of this file and of the documentation page):

1. Plant      - DT, command bounds, RobotODE: kinematic unicycle.
2. Supervisor - CONTROL_DT, gains, hysteresis bands, mode indices, ModeEstimator,
                the four mode controllers and Actuator.
3. Scenario   - initial pose, goal and default run length.
4. Logging    - Logger: one sample per tick.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path
from typing import cast

import casadi as ca
import numpy as np

import regelum as rg
from examples.robots import figures
from examples.utils import cli, console

# ---------------------------------------------------------------------------
# 1. Plant
# ---------------------------------------------------------------------------
DT = "0.02"  # s, integration step of the plant
V_MAX = 1.0  # m/s, speed command bound
OMEGA_MAX = 2.0  # rad/s, turn-rate command bound


def _wrap(angle: float) -> float:
    """Wrap an angle into ``(-pi, pi]``."""
    return math.atan2(math.sin(angle), math.cos(angle))


def bearing_error(x: float, y: float, theta: float) -> float:
    """Angle from the heading of the robot to the direction of the goal at the origin."""
    return _wrap(math.atan2(-y, -x) - theta)


class RobotODE(rg.ODENode):
    """Kinematic unicycle integrated in the continuous ``plant`` phase."""

    def __init__(
        self,
        initial_state: tuple[float, float, float],
        *,
        name: str | None = None,
    ) -> None:
        self.initial_state = initial_state

    class Inputs(rg.NodeInputs):
        command: np.ndarray = rg.src(lambda: Actuator.State.command)

    class State(rg.NodeState):
        x: float = rg.var(init=lambda self: cast(RobotODE, self).initial_state[0])
        y: float = rg.var(init=lambda self: cast(RobotODE, self).initial_state[1])
        theta: float = rg.var(init=lambda self: cast(RobotODE, self).initial_state[2])

    def dstate(  # ty: ignore[invalid-method-override]
        self,
        inputs: Inputs,
        state: State,
    ) -> State:
        v = inputs.command[0]
        omega = inputs.command[1]
        return self.State(
            x=v * ca.cos(state.theta),
            y=v * ca.sin(state.theta),
            theta=omega,
        )


# ---------------------------------------------------------------------------
# 2. Supervisor
# ---------------------------------------------------------------------------
CONTROL_DT = "0.02"  # s, step of every discrete node
GAIN_DISTANCE = 0.8  # 1/s, distance gain of DriveController
GAIN_BEARING = 1.5  # 1/s, bearing gain of DriveController
GAIN_TURN = 3.0  # 1/s, pivot gain of the two turn controllers

# Hysteresis bands of the three mode flags.
AT_GOAL_ENTER = 0.03  # m, enter radius of at_goal
AT_GOAL_EXIT = 0.10  # m, exit radius of at_goal
FACING_ENTER = 1.2  # rad, enter threshold of facing
FACING_EXIT = 1.6  # rad, exit threshold of facing
HEADING_ENTER = 0.01  # rad, enter threshold of heading_zero
HEADING_EXIT = 0.05  # rad, exit threshold of heading_zero

MODE_TURN_TO_GOAL = 0
MODE_DRIVE = 1
MODE_FINAL_TURN = 2
MODE_HOLD = 3
MODE_NAMES = ("turn_to_goal", "drive", "final_turn", "hold")


def _latch(previous: bool, error: float, enter: float, exit_: float) -> bool:
    """Boolean hysteresis: enter below ``enter``, leave above ``exit_``."""
    if previous:
        return error <= exit_
    return error < enter


def _saturate(value: float, limit: float) -> float:
    return max(-limit, min(limit, value))


class ModeEstimator(rg.Node):
    """Reads the pose and latches the three flags that select the mode."""

    class Inputs(rg.NodeInputs):
        x: float = rg.src(RobotODE.State.x)
        y: float = rg.src(RobotODE.State.y)
        theta: float = rg.src(RobotODE.State.theta)
        previous_at_goal: bool = rg.src(lambda: ModeEstimator.State.at_goal)
        previous_facing: bool = rg.src(lambda: ModeEstimator.State.facing)
        previous_heading_zero: bool = rg.src(lambda: ModeEstimator.State.heading_zero)

    class State(rg.NodeState):
        at_goal: bool = rg.var(init=False)
        facing: bool = rg.var(init=False)
        heading_zero: bool = rg.var(init=False)
        active_mode: int = rg.var(init=lambda self: MODE_TURN_TO_GOAL, domain=(0, 1, 2, 3))

    def update(self, inputs: Inputs) -> State:
        distance = math.hypot(inputs.x, inputs.y)
        bearing = abs(bearing_error(inputs.x, inputs.y, inputs.theta))
        heading = abs(_wrap(inputs.theta))

        at_goal = _latch(inputs.previous_at_goal, distance, AT_GOAL_ENTER, AT_GOAL_EXIT)
        facing = _latch(inputs.previous_facing, bearing, FACING_ENTER, FACING_EXIT)
        heading_zero = _latch(inputs.previous_heading_zero, heading, HEADING_ENTER, HEADING_EXIT)
        return self.State(
            at_goal=at_goal,
            facing=facing,
            heading_zero=heading_zero,
            active_mode=self._select_mode(at_goal, facing, heading_zero),
        )

    @staticmethod
    def _select_mode(at_goal: bool, facing: bool, heading_zero: bool) -> int:
        if at_goal:
            return MODE_HOLD if heading_zero else MODE_FINAL_TURN
        return MODE_DRIVE if facing else MODE_TURN_TO_GOAL


class TurnToGoalController(rg.Node):
    """Pivot in place toward the goal."""

    class Inputs(rg.NodeInputs):
        x: float = rg.src(RobotODE.State.x)
        y: float = rg.src(RobotODE.State.y)
        theta: float = rg.src(RobotODE.State.theta)

    class State(rg.NodeState):
        v: float = rg.var(init=0.0)
        omega: float = rg.var(init=0.0)

    def update(self, inputs: Inputs) -> State:
        bearing = bearing_error(inputs.x, inputs.y, inputs.theta)
        return self.State(v=0.0, omega=_saturate(GAIN_TURN * bearing, OMEGA_MAX))


class DriveController(rg.Node):
    """Drive forward and steer toward the goal."""

    class Inputs(rg.NodeInputs):
        x: float = rg.src(RobotODE.State.x)
        y: float = rg.src(RobotODE.State.y)
        theta: float = rg.src(RobotODE.State.theta)

    class State(rg.NodeState):
        v: float = rg.var(init=0.0)
        omega: float = rg.var(init=0.0)

    def update(self, inputs: Inputs) -> State:
        distance = math.hypot(inputs.x, inputs.y)
        bearing = bearing_error(inputs.x, inputs.y, inputs.theta)
        speed = min(V_MAX, GAIN_DISTANCE * distance) * max(math.cos(bearing), 0.0)
        return self.State(v=speed, omega=_saturate(GAIN_BEARING * bearing, OMEGA_MAX))


class FinalTurnController(rg.Node):
    """Pivot at the goal to the parking heading."""

    class Inputs(rg.NodeInputs):
        theta: float = rg.src(RobotODE.State.theta)

    class State(rg.NodeState):
        v: float = rg.var(init=0.0)
        omega: float = rg.var(init=0.0)

    def update(self, inputs: Inputs) -> State:
        return self.State(v=0.0, omega=_saturate(-GAIN_TURN * _wrap(inputs.theta), OMEGA_MAX))


class HoldController(rg.Node):
    """Zero command at the parked pose."""

    class State(rg.NodeState):
        v: float = rg.var(init=0.0)
        omega: float = rg.var(init=0.0)

    def update(self) -> State:
        return self.State(v=0.0, omega=0.0)


class Actuator(rg.Node):
    """Publishes the single command read by the plant.

    It is listed in every mode phase after the controller of that mode, so the
    command of the active controller is already written when the actuator runs.
    """

    class Inputs(rg.NodeInputs):
        active_mode: int = rg.src(ModeEstimator.State.active_mode)
        turn_v: float = rg.src(TurnToGoalController.State.v)
        turn_omega: float = rg.src(TurnToGoalController.State.omega)
        drive_v: float = rg.src(DriveController.State.v)
        drive_omega: float = rg.src(DriveController.State.omega)
        final_v: float = rg.src(FinalTurnController.State.v)
        final_omega: float = rg.src(FinalTurnController.State.omega)
        hold_v: float = rg.src(HoldController.State.v)
        hold_omega: float = rg.src(HoldController.State.omega)

    class State(rg.NodeState):
        command: np.ndarray = rg.var(init=lambda: np.zeros(2))

    def update(self, inputs: Inputs) -> State:
        if inputs.active_mode == MODE_TURN_TO_GOAL:
            v, omega = inputs.turn_v, inputs.turn_omega
        elif inputs.active_mode == MODE_DRIVE:
            v, omega = inputs.drive_v, inputs.drive_omega
        elif inputs.active_mode == MODE_FINAL_TURN:
            v, omega = inputs.final_v, inputs.final_omega
        else:
            v, omega = inputs.hold_v, inputs.hold_omega
        return self.State(command=np.array([_saturate(v, V_MAX), _saturate(omega, OMEGA_MAX)]))


# ---------------------------------------------------------------------------
# 3. Scenario
# ---------------------------------------------------------------------------
INITIAL_STATE = (1.8, 5.6, 0.6)  # m, m, rad, initial pose
DEFAULT_STEPS = 800  # ticks of the default run


# ---------------------------------------------------------------------------
# 4. Logging
# ---------------------------------------------------------------------------
LoggerSample = tuple[int, float, float, float, float, float, float, int]


class Logger(rg.Node):
    """Appends one sample per tick after the plant has been integrated."""

    class Inputs(rg.NodeInputs):
        tick: int = rg.src(rg.Clock.tick)
        time: float = rg.src(rg.Clock.time)
        x: float = rg.src(RobotODE.State.x)
        y: float = rg.src(RobotODE.State.y)
        theta: float = rg.src(RobotODE.State.theta)
        command: np.ndarray = rg.src(Actuator.State.command)
        active_mode: int = rg.src(ModeEstimator.State.active_mode)
        history: list[LoggerSample] = rg.src(lambda: Logger.State.history)

    class State(rg.NodeState):
        history: list[LoggerSample] = rg.var(init=lambda: [])

    def update(self, inputs: Inputs) -> State:
        record: LoggerSample = (
            inputs.tick,
            inputs.time,
            inputs.x,
            inputs.y,
            inputs.theta,
            float(inputs.command[0]),
            float(inputs.command[1]),
            inputs.active_mode,
        )
        inputs.history.append(record)
        return self.State(history=inputs.history)


def build_system(
    initial_state: tuple[float, float, float] = INITIAL_STATE,
) -> rg.PhasedReactiveSystem:
    """Wire the nodes into phases and compile the phase graph."""
    # 3. Scenario: the initial pose enters the plant here.
    robot = RobotODE(initial_state=initial_state)
    # 1. Plant
    plant = rg.ODESystem(nodes=(robot,), dt=DT, backend="casadi", method="cvodes")
    # 2. Supervisor
    estimator = ModeEstimator(dt=CONTROL_DT)
    turn_to_goal = TurnToGoalController(dt=CONTROL_DT)
    drive = DriveController(dt=CONTROL_DT)
    final_turn = FinalTurnController(dt=CONTROL_DT)
    hold = HoldController(dt=CONTROL_DT)
    actuator = Actuator(dt=CONTROL_DT)
    # 4. Logging
    logger = Logger(dt=CONTROL_DT)
    # Phases and guards
    at_goal = rg.V(estimator.State.at_goal)
    facing = rg.V(estimator.State.facing)
    heading_zero = rg.V(estimator.State.heading_zero)
    phases = [
        rg.Phase(
            "sense",
            nodes=(estimator,),
            transitions=(
                rg.If(~at_goal & ~facing, "turn_to_goal", name="goal-behind"),
                rg.Elif(~at_goal & facing, "drive", name="goal-ahead"),
                rg.Elif(at_goal & ~heading_zero, "final_turn", name="off-heading"),
                rg.Else("hold", name="parked"),
            ),
            is_initial=True,
        ),
        rg.Phase(
            "turn_to_goal",
            nodes=(turn_to_goal, actuator),
            transitions=(rg.Goto("plant"),),
        ),
        rg.Phase("drive", nodes=(drive, actuator), transitions=(rg.Goto("plant"),)),
        rg.Phase(
            "final_turn",
            nodes=(final_turn, actuator),
            transitions=(rg.Goto("plant"),),
        ),
        rg.Phase("hold", nodes=(hold, actuator), transitions=(rg.Goto("plant"),)),
        rg.Phase("plant", nodes=(plant,), transitions=(rg.Goto("log"),)),
        rg.Phase("log", nodes=(logger,), transitions=(rg.Goto(rg.terminate),)),
    ]
    return rg.PhasedReactiveSystem(phases=phases, base_dt=DT)


def run(
    initial_state: tuple[float, float, float] = INITIAL_STATE,
    *,
    steps: int = DEFAULT_STEPS,
) -> list[LoggerSample]:
    """Run the closed loop and return the logged samples."""
    system = build_system(initial_state=initial_state)
    system.run(steps)
    return cast(list[LoggerSample], system.read(Logger.State.history))


def print_result(samples: list[LoggerSample], output_dir: Path) -> None:
    """Print the final pose, command extrema and time spent in every mode."""
    final = samples[-1]
    counts = {name: 0 for name in MODE_NAMES}
    for sample in samples:
        counts[MODE_NAMES[sample[7]]] += 1
    parked = next((sample[1] for sample in samples if sample[7] == MODE_HOLD), None)

    print()
    print(f"steps = {len(samples)}, dt = {DT} s")
    print(f"final pose = (x={final[2]:.6f}, y={final[3]:.6f}, theta={final[4]:.6f})")
    print(f"final position error = {math.hypot(final[2], final[3]):.6f} m")
    print(f"final heading error = {abs(_wrap(final[4])):.6f} rad")
    print(f"largest speed command = {max(abs(sample[5]) for sample in samples):.3f} m/s")
    print(f"largest turn-rate command = {max(abs(sample[6]) for sample in samples):.3f} rad/s")
    if parked is not None:
        print(f"parked at t = {parked:.2f} s")
    print("ticks per mode:")
    for name in MODE_NAMES:
        print(f"  {name:<12s} {counts[name]}")
    print(f"figure = {output_dir / 'three_wheeled_robot.svg'}")


@dataclass(frozen=True)
class Options:
    """Run the three-wheeled robot parking example."""

    steps: int = DEFAULT_STEPS
    """Number of ticks."""
    output_dir: Path = Path("docs/assets/examples/three_wheeled_robot")
    """Where the figure, the structure graph and the animation are written."""


def main() -> None:
    options = cli.parse(Options)
    system = build_system()
    console.print_compile_summary(system)
    system.run(options.steps)
    samples = cast(list[LoggerSample], system.read(Logger.State.history))
    figures.save_parking(system, samples, options.output_dir, initial_state=INITIAL_STATE)
    print_result(samples, options.output_dir)


if __name__ == "__main__":
    main()
