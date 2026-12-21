"""Three-wheeled robot parking with a guarded mode-switching controller.

The plant is the kinematic model of a three-wheeled robot (a unicycle)

    dx = v cos(theta),  dy = v sin(theta),  dtheta = omega,

with the command bounds ``|v| <= 1`` m/s and ``|omega| <= 2`` rad/s.  The robot
parks at the origin with zero heading.  The controller is a hybrid automaton
with four modes:

* ``turn_to_goal`` pivots in place while the goal is behind the robot;
* ``drive`` moves forward and steers toward the goal;
* ``final_turn`` pivots at the goal to the parking heading;
* ``hold`` keeps the parked pose.

Phase graph::

    sense (init) -+-[goal-behind]---> turn_to_goal --+
                  +-[goal-ahead]----> drive ---------+
                  +-[off-heading]---> final_turn ----+--> plant -> log -> terminate
                  +-[parked]--------> hold ----------+

The guards read three Boolean flags that the ``ModeEstimator`` latches with
hysteresis.  The compiler checks that the guards cover every valuation of the
flags and that every tick terminates.  One ``Actuator`` node owns the command
read by the plant; it runs in every mode phase after the controller of that mode.
"""

from __future__ import annotations

import argparse
import math
from pathlib import Path
from typing import cast

import casadi as ca
import numpy as np
from matplotlib.figure import Figure

import regelum as rg
from examples.utils import figstyle

DT = "0.02"
CONTROL_DT = "0.02"
INITIAL_STATE = (1.8, 5.6, 0.6)
V_MAX = 1.0
OMEGA_MAX = 2.0
GAIN_DISTANCE = 0.8
GAIN_BEARING = 1.5
GAIN_TURN = 3.0

# Hysteresis bands of the three mode flags.
AT_GOAL_ENTER = 0.03
AT_GOAL_EXIT = 0.10
FACING_ENTER = 1.2
FACING_EXIT = 1.6
HEADING_ENTER = 0.01
HEADING_EXIT = 0.05

MODE_TURN_TO_GOAL = 0
MODE_DRIVE = 1
MODE_FINAL_TURN = 2
MODE_HOLD = 3
MODE_NAMES = ("turn_to_goal", "drive", "final_turn", "hold")


def _wrap(angle: float) -> float:
    return math.atan2(math.sin(angle), math.cos(angle))


def bearing_error(x: float, y: float, theta: float) -> float:
    """Angle from the heading of the robot to the direction of the goal."""
    return _wrap(math.atan2(-y, -x) - theta)


def _latch(previous: bool, error: float, enter: float, exit_: float) -> bool:
    """Boolean hysteresis: enter below ``enter``, leave above ``exit_``."""
    if previous:
        return error <= exit_
    return error < enter


def _saturate(value: float, limit: float) -> float:
    return max(-limit, min(limit, value))


class RobotODE(rg.ODENode):
    """Kinematic unicycle integrated in the continuous ``plant`` phase."""

    def __init__(
        self,
        initial_state: tuple[float, float, float] = INITIAL_STATE,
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


class ModeEstimator(rg.Node):
    """Reads the pose and latches the three flags that select the mode."""

    dt: str = CONTROL_DT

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
        active_mode: int = rg.var(init=MODE_TURN_TO_GOAL, domain=(0, 1, 2, 3))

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

    dt: str = CONTROL_DT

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

    dt: str = CONTROL_DT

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

    dt: str = CONTROL_DT

    class Inputs(rg.NodeInputs):
        theta: float = rg.src(RobotODE.State.theta)

    class State(rg.NodeState):
        v: float = rg.var(init=0.0)
        omega: float = rg.var(init=0.0)

    def update(self, inputs: Inputs) -> State:
        return self.State(v=0.0, omega=_saturate(-GAIN_TURN * _wrap(inputs.theta), OMEGA_MAX))


class HoldController(rg.Node):
    """Zero command at the parked pose."""

    dt: str = CONTROL_DT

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

    dt: str = CONTROL_DT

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


LoggerSample = tuple[int, float, float, float, float, float, float, int]


class Logger(rg.Node):
    """Appends one sample per tick after the plant has been integrated."""

    dt: str = CONTROL_DT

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
    """Build and compile the phase graph of the parking controller."""
    robot = RobotODE(initial_state=initial_state)
    plant = rg.ODESystem(nodes=(robot,), dt=DT, backend="casadi", method="cvodes")
    estimator = ModeEstimator()
    turn_to_goal = TurnToGoalController()
    drive = DriveController()
    final_turn = FinalTurnController()
    hold = HoldController()
    actuator = Actuator()
    logger = Logger()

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
        rg.Phase("turn_to_goal", nodes=(turn_to_goal, actuator), transitions=(rg.Goto("plant"),)),
        rg.Phase("drive", nodes=(drive, actuator), transitions=(rg.Goto("plant"),)),
        rg.Phase("final_turn", nodes=(final_turn, actuator), transitions=(rg.Goto("plant"),)),
        rg.Phase("hold", nodes=(hold, actuator), transitions=(rg.Goto("plant"),)),
        rg.Phase("plant", nodes=(plant,), transitions=(rg.Goto("log"),)),
        rg.Phase("log", nodes=(logger,), transitions=(rg.Goto(rg.terminate),)),
    ]
    return rg.PhasedReactiveSystem(phases=phases, base_dt=DT)


def run(
    initial_state: tuple[float, float, float] = INITIAL_STATE,
    *,
    steps: int = 800,
) -> list[LoggerSample]:
    """Run the closed loop and return the logged samples."""
    system = build_system(initial_state=initial_state)
    system.run(steps)
    return cast(list[LoggerSample], system.read(Logger.State.history))


BRANCHES = ("turn_to_goal", "drive", "final_turn")


def branch_colors() -> dict[str, str]:
    """Colours of the guarded branches, shared by the phase graph and the ribbon."""
    series = figstyle.theme().series
    return {"turn_to_goal": series[7], "drive": series[1], "final_turn": series[2]}


def _along_path(xs: list[float], ys: list[float], fractions: tuple[float, ...]) -> list[int]:
    """Sample indices at the given fractions of the path length."""
    steps = np.hypot(np.diff(xs), np.diff(ys))
    length = np.concatenate([[0.0], np.cumsum(steps)])
    return [int(np.searchsorted(length, fraction * length[-1])) for fraction in fractions]


def draw(
    system: rg.PhasedReactiveSystem,
    samples: list[LoggerSample],
    initial_state: tuple[float, float, float] = INITIAL_STATE,
) -> Figure:
    """Phase graph, top view of the manoeuvre, and state and command histories."""
    th = figstyle.theme()
    colors = branch_colors()
    blue, violet = th.series[0], th.series[6]
    times = [sample[1] for sample in samples]
    branches = [MODE_NAMES[sample[7]] for sample in samples]
    xs = [initial_state[0]] + [sample[2] for sample in samples]
    ys = [initial_state[1]] + [sample[3] for sample in samples]
    headings = [initial_state[2]] + [sample[4] for sample in samples]

    board = figstyle.storyboard(system, side="top", plot_height=4.5, colors=colors)
    left, right = board.plots.subfigures(1, 2, width_ratios=[1.0, 1.55])

    map_ax = left.subplots()
    figstyle.trajectory(map_ax, xs, ys, blue)
    for index in _along_path(xs, ys, (0.0, 0.14, 0.38, 0.62, 0.86)):
        figstyle.robot(map_ax, xs[index], ys[index], headings[index], blue, size=0.21, ghost=True)
    figstyle.robot(map_ax, xs[-1], ys[-1], headings[-1], blue, size=0.21)
    figstyle.ring(map_ax, 0.0, 0.0, text="goal", offset=(8.0, -8.0))
    map_ax.annotate(
        "start",
        xy=(xs[0], ys[0]),
        xytext=(-9.0, 5.0),
        textcoords="offset points",
        ha="right",
        fontsize=7.5,
        color=th.ink2,
    )
    figstyle.plane(map_ax, "Top view")

    ribbon, distance_ax, angle_ax, v_ax, omega_ax = right.subplots(
        5, 1, sharex=True, height_ratios=[0.11, 1.0, 1.0, 0.9, 0.9]
    )
    patches = figstyle.phase_ribbon(ribbon, times, branches, colors)
    figstyle.legend(ribbon, handles=patches)
    figstyle.phase_bands((distance_ax, angle_ax, v_ax, omega_ax), times, branches, colors)

    distance_ax.plot(times, np.hypot(xs[1:], ys[1:]), color=blue)
    figstyle.title(distance_ax, "Distance to the goal", unit="metres")

    moving = [index for index, name in enumerate(branches) if name in ("turn_to_goal", "drive")]
    angle_ax.plot(
        [times[index] for index in moving],
        [bearing_error(xs[index + 1], ys[index + 1], headings[index + 1]) for index in moving],
        color=blue,
        label="bearing error",
    )
    angle_ax.plot(times, [_wrap(theta) for theta in headings[1:]], color=violet, label="heading")
    figstyle.title(angle_ax, "Angles", unit="radians")
    figstyle.legend(angle_ax)

    v_ax.plot(times, [sample[5] for sample in samples], color=blue)
    figstyle.reference_line(v_ax, V_MAX, "speed limit", above=False)
    v_ax.set_ylim(-0.08, V_MAX * 1.12)
    figstyle.title(v_ax, "Commanded speed", unit="metres per second")

    omega_ax.plot(times, [sample[6] for sample in samples], color=violet)
    figstyle.reference_line(omega_ax, OMEGA_MAX, "rate limit", above=False)
    figstyle.reference_line(omega_ax, -OMEGA_MAX, "rate limit")
    omega_ax.set_ylim(-OMEGA_MAX * 1.15, OMEGA_MAX * 1.15)
    figstyle.title(omega_ax, "Commanded turn rate", unit="radians per second")
    omega_ax.set_xlabel("time (seconds)")
    omega_ax.set_xlim(times[0], times[-1])
    return board.fig


def main() -> None:
    parser = argparse.ArgumentParser(description="Run the three-wheeled robot parking example.")
    parser.add_argument("--steps", type=int, default=800)
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("docs/assets/examples/robots/three_wheeled_robot.svg"),
    )
    args = parser.parse_args()

    system = build_system()
    report = system.compile_report
    print(f"compile_ok = {report.ok}, verified = {report.verified}")
    print(
        "phase schedules: "
        + " | ".join(f"{name}={schedule}" for name, schedule in report.phase_schedules.items())
    )
    system.run(args.steps)
    samples = cast(list[LoggerSample], system.read(Logger.State.history))
    figstyle.save(lambda: draw(system, samples), args.output)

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
    print(f"figure = {args.output}")


if __name__ == "__main__":
    main()
