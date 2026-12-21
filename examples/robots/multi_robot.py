"""Position swap of several three-wheeled robots with a guarded avoidance branch.

``n_robots`` kinematic unicycles share one ``rg.ODESystem``. Every robot drives
to the point opposite to its start, so all straight paths cross near the centre
of the ring. A safety monitor latches the ``conflict`` flag with hysteresis and
the guards switch the whole fleet between the ``nominal`` controllers and the
``avoid`` controllers that pass the centre as a roundabout.

Steps (the sections of this file and of the documentation page):

1. Plant                   - DT, command bounds, RobotODE: one kinematic unicycle per robot.
2. Supervisor and controllers - CONTROL_DT, gains, safety thresholds, roundabout
                               angle, SafetyMonitor, branch controllers, FleetActuator.
3. Scenario                - start ring, goals, default fleet size and run length.
4. Logging                 - Logger: one sample per tick.
"""

from __future__ import annotations

import math
import time
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, cast

import casadi as ca
import numpy as np

import regelum as rg
from examples.robots import figures
from examples.utils import cli, console

Pose = tuple[float, float, float]


# ---------------------------------------------------------------------------
# 1. Plant
# ---------------------------------------------------------------------------
DT = "0.02"  # s, integration step of the plant
V_MAX = 1.0  # m/s, speed command bound
OMEGA_MAX = 3.0  # rad/s, turn-rate command bound


def _wrap(angle: float) -> float:
    """Wrap an angle into ``(-pi, pi]``."""
    return math.atan2(math.sin(angle), math.cos(angle))


class RobotODE(rg.ODENode):
    """Kinematic unicycle instantiated once per robot."""

    def __init__(self, index: int, initial_pose: Pose, *, name: str | None = None) -> None:
        self.index = index
        self.initial_pose = initial_pose

    class Inputs(rg.NodeInputs):
        commands: np.ndarray = rg.src("FleetActuator.commands")

    class State(rg.NodeState):
        x: float = rg.var(init=lambda self: cast(RobotODE, self).initial_pose[0])
        y: float = rg.var(init=lambda self: cast(RobotODE, self).initial_pose[1])
        theta: float = rg.var(init=lambda self: cast(RobotODE, self).initial_pose[2])

    def dstate(  # ty: ignore[invalid-method-override]
        self,
        inputs: Inputs,
        state: State,
    ) -> State:
        v = inputs.commands[self.index, 0]
        omega = inputs.commands[self.index, 1]
        return self.State(
            x=v * ca.cos(state.theta),
            y=v * ca.sin(state.theta),
            theta=omega,
        )


# ---------------------------------------------------------------------------
# 2. Supervisor and controllers
# ---------------------------------------------------------------------------
CONTROL_DT = "0.02"  # s, step of every discrete node
GAIN_DISTANCE = 1.0  # 1/s, distance gain of the steering law
GAIN_BEARING = 3.0  # 1/s, bearing gain of the steering law
SAFETY_DISTANCE = 0.6  # m, minimum separation in the push weight
TRIGGER_DISTANCE = 1.8  # m, conflict rises below this distance
RELEASE_DISTANCE = 2.2  # m, conflict clears at this distance
INFLUENCE_DISTANCE = 2.2  # m, pairs closer than this contribute a push
AVOID_GAIN = 1.6  # dimensionless, weight of the avoidance push
ROUNDABOUT_ANGLE = math.radians(60.0)  # rad, rotation of the push to the right


def _saturate(value: float, limit: float) -> float:
    return max(-limit, min(limit, value))


def _make_inputs(name: str, sources: dict[str, Any]) -> type[rg.NodeInputs]:
    """Create an input namespace from a mapping of port names to sources."""
    return type(name, (rg.NodeInputs,), sources)


def steer(direction: np.ndarray, demand: float, theta: float) -> np.ndarray:
    """Unicycle command that turns toward ``direction`` and moves at ``demand`` of the speed."""
    bearing = _wrap(math.atan2(float(direction[1]), float(direction[0])) - theta)
    speed = V_MAX * min(1.0, demand) * max(math.cos(bearing), 0.0)
    return np.array([speed, _saturate(GAIN_BEARING * bearing, OMEGA_MAX)])


class GoToGoalController(rg.Node):
    """Drive forward and steer toward the goal of the robot."""

    def __init__(self, goal: np.ndarray, *, name: str | None = None) -> None:
        self.goal = goal

    class Inputs(rg.NodeInputs):
        x: float = rg.src()
        y: float = rg.src()
        theta: float = rg.src()

    class State(rg.NodeState):
        command: np.ndarray = rg.var(init=lambda: np.zeros(2))

    def update(self, inputs: Inputs) -> State:
        to_goal = self.goal - np.array([inputs.x, inputs.y])
        distance = float(np.linalg.norm(to_goal))
        return self.State(command=steer(to_goal, GAIN_DISTANCE * distance / V_MAX, inputs.theta))


class AvoidanceController(rg.Node):
    """Go-to-goal direction plus the push of the safety monitor."""

    def __init__(self, index: int, goal: np.ndarray, *, name: str | None = None) -> None:
        self.index = index
        self.goal = goal

    class Inputs(rg.NodeInputs):
        x: float = rg.src()
        y: float = rg.src()
        theta: float = rg.src()
        push: np.ndarray = rg.src()

    class State(rg.NodeState):
        command: np.ndarray = rg.var(init=lambda: np.zeros(2))

    def update(self, inputs: Inputs) -> State:
        to_goal = self.goal - np.array([inputs.x, inputs.y])
        distance = float(np.linalg.norm(to_goal))
        pull = to_goal / max(distance, 1e-9) * min(1.0, GAIN_DISTANCE * distance / V_MAX)
        desired = pull + AVOID_GAIN * np.asarray(inputs.push[self.index], dtype=float)
        return self.State(
            command=steer(desired, float(np.linalg.norm(desired)), inputs.theta),
        )


def _make_safety_monitor(n_robots: int, robots: Sequence[Any]) -> type[rg.Node]:
    """Class of the safety monitor for a fleet of ``n_robots`` robots."""
    monitor_inputs: dict[str, Any] = {"previous_conflict": rg.src()}
    for index, robot in enumerate(robots):
        monitor_inputs[f"x{index}"] = rg.src(robot.State.x)
        monitor_inputs[f"y{index}"] = rg.src(robot.State.y)
    rotation = np.array(
        [
            [math.cos(ROUNDABOUT_ANGLE), math.sin(ROUNDABOUT_ANGLE)],
            [-math.sin(ROUNDABOUT_ANGLE), math.cos(ROUNDABOUT_ANGLE)],
        ]
    )

    class SafetyMonitor(rg.Node):
        """Smallest pairwise distance, the latched conflict flag, and the pushes."""

        Inputs = _make_inputs("SafetyMonitorInputs", monitor_inputs)

        def __init__(self, *, avoidance_enabled: bool = True) -> None:
            self.avoidance_enabled = avoidance_enabled

        class State(rg.NodeState):
            min_distance: float = rg.var(init=float("inf"))
            conflict: bool = rg.var(init=False)
            push: np.ndarray = rg.var(init=lambda: np.zeros((n_robots, 2)))

        def update(self, inputs: Any) -> State:
            positions = np.array(
                [[getattr(inputs, f"x{i}"), getattr(inputs, f"y{i}")] for i in range(n_robots)],
                dtype=float,
            )
            min_distance = float("inf")
            push = np.zeros((n_robots, 2))
            for i in range(n_robots):
                for j in range(i + 1, n_robots):
                    delta = positions[i] - positions[j]
                    distance = float(np.hypot(delta[0], delta[1]))
                    min_distance = min(min_distance, distance)
                    if distance < INFLUENCE_DISTANCE:
                        weight = (INFLUENCE_DISTANCE - distance) / (
                            INFLUENCE_DISTANCE - SAFETY_DISTANCE
                        )
                        away = delta / max(distance, 1e-9)
                        push[i] += weight * (rotation @ away)
                        push[j] -= weight * (rotation @ away)
            if not self.avoidance_enabled:
                conflict = False
            elif inputs.previous_conflict:
                conflict = min_distance < RELEASE_DISTANCE
            else:
                conflict = min_distance < TRIGGER_DISTANCE
            return self.State(min_distance=min_distance, conflict=bool(conflict), push=push)

    return SafetyMonitor


def _make_fleet_actuator(n_robots: int, actuator_inputs: dict[str, Any]) -> type[rg.Node]:
    """Class of the actuator that publishes the command matrix of the active branch."""

    class FleetActuator(rg.Node):
        """Owns the command matrix; publishes the commands of the branch that ran."""

        Inputs = _make_inputs("FleetActuatorInputs", actuator_inputs)

        class State(rg.NodeState):
            commands: np.ndarray = rg.var(init=lambda: np.zeros((n_robots, 2)))

        def update(self, inputs: Any) -> State:
            branch = "avoidance" if inputs.conflict else "nominal"
            commands = np.array(
                [getattr(inputs, f"{branch}{index}") for index in range(n_robots)], dtype=float
            )
            return self.State(commands=commands)

    return FleetActuator


# ---------------------------------------------------------------------------
# 3. Scenario
# ---------------------------------------------------------------------------
RING_RADIUS = 3.0  # m, base radius of the start ring
DEFAULT_ROBOTS = 3  # robots in the default run
DEFAULT_STEPS = 700  # ticks of the default run


def ring_radius(n_robots: int) -> float:
    """Radius of the start ring; it grows with the fleet so the goals stay apart."""
    return max(RING_RADIUS, 1.3 / math.sin(math.pi / n_robots))


def initial_poses(n_robots: int) -> tuple[Pose, ...]:
    """Start poses on the ring, facing the centre, with slightly uneven radii."""
    poses: list[Pose] = []
    for index in range(n_robots):
        angle = 2.0 * math.pi * index / n_robots
        radius = ring_radius(n_robots) + 0.25 * ((index % 3) - 1)
        poses.append((radius * math.cos(angle), radius * math.sin(angle), _wrap(angle + math.pi)))
    return tuple(poses)


def goal_positions(poses: tuple[Pose, ...]) -> np.ndarray:
    """Goal of every robot: the point opposite to its start."""
    return np.array([[-pose[0], -pose[1]] for pose in poses], dtype=float)


# ---------------------------------------------------------------------------
# 4. Logging
# ---------------------------------------------------------------------------
LoggerSample = tuple[
    int,
    float,
    bool,
    float,
    tuple[Pose, ...],
    tuple[tuple[float, float], ...],
]


def _make_logger(n_robots: int, base_inputs: dict[str, Any]) -> type[rg.Node]:
    """Class of the logger that records every robot state and the command matrix."""
    logger_inputs = dict(base_inputs)
    logger_inputs["history"] = rg.src(lambda: Logger.State.history)

    class Logger(rg.Node):
        """Appends one sample per tick after the plant has been integrated."""

        Inputs = _make_inputs("LoggerInputs", logger_inputs)

        class State(rg.NodeState):
            history: list[LoggerSample] = rg.var(init=lambda: [])

        def update(self, inputs: Any) -> State:
            record: LoggerSample = (
                int(inputs.tick),
                float(inputs.time),
                bool(inputs.conflict),
                float(inputs.min_distance),
                tuple(
                    (
                        float(getattr(inputs, f"x{i}")),
                        float(getattr(inputs, f"y{i}")),
                        float(getattr(inputs, f"theta{i}")),
                    )
                    for i in range(n_robots)
                ),
                tuple(
                    (float(inputs.commands[i, 0]), float(inputs.commands[i, 1]))
                    for i in range(n_robots)
                ),
            )
            inputs.history.append(record)
            return self.State(history=inputs.history)

    return Logger


def build_system(
    n_robots: int = DEFAULT_ROBOTS,
    *,
    avoidance_enabled: bool = True,
    initial: tuple[Pose, ...] | None = None,
) -> rg.PhasedReactiveSystem:
    """Wire the nodes into phases and compile the position swap for ``n_robots`` robots."""
    # 3. Scenario: start ring, heading toward the centre and opposite goals.
    if n_robots < 2:
        raise ValueError("n_robots must be at least 2")
    poses = initial if initial is not None else initial_poses(n_robots)
    if len(poses) != n_robots:
        raise ValueError("initial must provide one pose per robot")
    goals = goal_positions(poses)

    # 1. Plant
    robots = [RobotODE(index=i, initial_pose=poses[i], name=f"robot_{i}") for i in range(n_robots)]
    plant = rg.ODESystem(nodes=tuple(robots), dt=DT, backend="casadi", method="cvodes")

    # 2. Supervisor and controllers
    monitor_cls = _make_safety_monitor(n_robots, robots)
    monitor = monitor_cls(avoidance_enabled=avoidance_enabled, name="SafetyMonitor", dt=CONTROL_DT)
    rg.port(monitor.Inputs.previous_conflict).connect(monitor.State.conflict)

    nominal_controllers = [
        GoToGoalController(goal=goals[i], name=f"nominal_{i}", dt=CONTROL_DT)
        for i in range(n_robots)
    ]
    avoidance_controllers = [
        AvoidanceController(index=i, goal=goals[i], name=f"avoid_{i}", dt=CONTROL_DT)
        for i in range(n_robots)
    ]
    for robot, nominal, avoidance in zip(
        robots, nominal_controllers, avoidance_controllers, strict=True
    ):
        for controller in (nominal, avoidance):
            rg.port(controller.Inputs.x).connect(robot.State.x)
            rg.port(controller.Inputs.y).connect(robot.State.y)
            rg.port(controller.Inputs.theta).connect(robot.State.theta)
        rg.port(avoidance.Inputs.push).connect(monitor.State.push)

    actuator_inputs: dict[str, Any] = {"conflict": rg.src(monitor.State.conflict)}
    for index in range(n_robots):
        actuator_inputs[f"nominal{index}"] = rg.src(nominal_controllers[index].State.command)
        actuator_inputs[f"avoidance{index}"] = rg.src(avoidance_controllers[index].State.command)
    actuator_cls = _make_fleet_actuator(n_robots, actuator_inputs)
    actuator = actuator_cls(name="FleetActuator", dt=CONTROL_DT)

    # 4. Logging
    logger_inputs: dict[str, Any] = {
        "tick": rg.src(rg.Clock.tick),
        "time": rg.src(rg.Clock.time),
        "conflict": rg.src(monitor.State.conflict),
        "min_distance": rg.src(monitor.State.min_distance),
        "commands": rg.src(actuator.State.commands),
    }
    for index, robot in enumerate(robots):
        logger_inputs[f"x{index}"] = rg.src(robot.State.x)
        logger_inputs[f"y{index}"] = rg.src(robot.State.y)
        logger_inputs[f"theta{index}"] = rg.src(robot.State.theta)
    logger_cls = _make_logger(n_robots, logger_inputs)
    logger = logger_cls(name="Logger", dt=CONTROL_DT)

    # Phases and guards
    return rg.PhasedReactiveSystem(
        phases=[
            rg.Phase(
                "sense",
                nodes=(monitor,),
                transitions=(
                    rg.If(rg.V(monitor.State.conflict), "avoid", name="conflict"),
                    rg.Else("nominal", name="clear"),
                ),
                is_initial=True,
            ),
            rg.Phase(
                "avoid",
                nodes=(*avoidance_controllers, actuator),
                transitions=(rg.Goto("plant"),),
            ),
            rg.Phase(
                "nominal",
                nodes=(*nominal_controllers, actuator),
                transitions=(rg.Goto("plant"),),
            ),
            rg.Phase("plant", nodes=(plant,), transitions=(rg.Goto("log"),)),
            rg.Phase("log", nodes=(logger,), transitions=(rg.Goto(rg.terminate),)),
        ],
        base_dt=DT,
    )


def run(
    n_robots: int = DEFAULT_ROBOTS,
    *,
    avoidance_enabled: bool = True,
    steps: int = DEFAULT_STEPS,
) -> list[LoggerSample]:
    """Run the position swap and return the logged samples."""
    system = build_system(n_robots, avoidance_enabled=avoidance_enabled)
    system.run(steps)
    return cast(list[LoggerSample], system.snapshot()["Logger.history"])


def goal_distances(sample: LoggerSample, goals: np.ndarray) -> list[float]:
    """Distance of every robot to its goal at the sample."""
    return [
        float(np.hypot(pose[0] - goal[0], pose[1] - goal[1]))
        for pose, goal in zip(sample[4], goals, strict=True)
    ]


def scaling_table(
    robot_counts: tuple[int, ...] = (2, 3, 4, 6, 8),
) -> list[tuple[int, int, int, int, float]]:
    """Rows of (robots, nodes, continuous states, verified checks, compile seconds)."""
    rows: list[tuple[int, int, int, int, float]] = []
    for count in robot_counts:
        start = time.perf_counter()
        system = build_system(count)
        elapsed = time.perf_counter() - start
        report = system.compile_report
        if not report.verified:
            raise RuntimeError(f"system for {count} robots is not verified: {report.summary()}")
        rows.append((count, len(report.nodes), 3 * count, report.check_counts["verified"], elapsed))
    return rows


def print_result(
    samples: list[LoggerSample],
    baseline: list[LoggerSample],
    n_robots: int,
    output_dir: Path,
) -> None:
    """Print the swap outcome and the compile-time scaling table."""
    goals = goal_positions(initial_poses(n_robots))
    conflict_times = [sample[1] for sample in samples if sample[2]]
    print()
    print(f"n_robots = {n_robots}, steps = {len(samples)}, dt = {DT} s")
    print(f"avoid ticks = {len(conflict_times)}")
    if conflict_times:
        print(f"avoid branch from t = {conflict_times[0]:.2f} s to t = {conflict_times[-1]:.2f} s")
    print(f"safety distance = {SAFETY_DISTANCE:.3f} m")
    print(f"smallest distance with avoidance = {min(sample[3] for sample in samples):.6f} m")
    print(f"smallest distance without avoidance = {min(sample[3] for sample in baseline):.6f} m")
    print(f"largest final goal distance = {max(goal_distances(samples[-1], goals)):.6f} m")
    print()
    print("scaling with the number of robots:")
    print("n_robots | nodes | continuous_states | verified_checks | compile_time_s")
    for count, nodes, continuous, checks, elapsed in scaling_table():
        print(f"{count:8d} | {nodes:5d} | {continuous:17d} | {checks:15d} | {elapsed:14.4f}")
    print(f"figure = {output_dir / 'multi_robot.svg'}")


@dataclass(frozen=True)
class Options:
    """Run the multi-robot position swap example."""

    n_robots: int = DEFAULT_ROBOTS
    """Number of robots in the fleet."""
    steps: int = DEFAULT_STEPS
    """Number of ticks."""
    output_dir: Path = Path("docs/assets/examples/multi_robot")
    """Where the figure, the structure graph and the animation are written."""


def main() -> None:
    options = cli.parse(Options)
    n_robots = options.n_robots
    system = build_system(n_robots)
    console.print_compile_summary(system)

    samples = run(n_robots, avoidance_enabled=True, steps=options.steps)
    baseline = run(n_robots, avoidance_enabled=False, steps=options.steps)
    figures.save_multi_robot(system, samples, baseline, options.output_dir, n_robots=n_robots)
    print_result(samples, baseline, n_robots, options.output_dir)


if __name__ == "__main__":
    main()
