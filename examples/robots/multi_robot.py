"""Position swap of several three-wheeled robots with a guarded avoidance branch.

``n_robots`` kinematic unicycles share one ``rg.ODESystem``.  The robots start
on a ring and every robot drives to the point opposite to its start, so all
straight paths cross near the centre of the ring.  A ``SafetyMonitor`` computes
the smallest distance between two robots and latches the ``conflict`` flag with
hysteresis.  While the flag is set, the ``avoid`` branch runs the avoidance
controllers: every robot adds to its go-to-goal direction a push away from its
neighbours that is rotated to the right, so the fleet passes the centre as a
roundabout.  Otherwise the ``nominal`` branch runs the go-to-goal controllers.

Phase graph::

    sense (init) -+-[conflict]--> avoid ----+
                  +-[clear]-----> nominal --+--> plant -> log -> terminate

One ``FleetActuator`` node owns the command matrix read by the plant.  It is
listed in both branches after the branch controllers and publishes the commands
of the branch that ran; every ``RobotODE`` reads its own row.
"""

from __future__ import annotations

import argparse
import math
import time
from pathlib import Path
from typing import Any, cast

import casadi as ca
import numpy as np
from matplotlib.figure import Figure
from matplotlib.patches import Circle

import regelum as rg
from examples.utils import figstyle

DT = "0.02"
CONTROL_DT = "0.02"
V_MAX = 1.0
OMEGA_MAX = 3.0
GAIN_DISTANCE = 1.0
GAIN_BEARING = 3.0
SAFETY_DISTANCE = 0.6
TRIGGER_DISTANCE = 1.8
RELEASE_DISTANCE = 2.2
INFLUENCE_DISTANCE = 2.2
AVOID_GAIN = 1.6
ROUNDABOUT_ANGLE = math.radians(60.0)
RING_RADIUS = 3.0

Pose = tuple[float, float, float]


def _wrap(angle: float) -> float:
    return math.atan2(math.sin(angle), math.cos(angle))


def _saturate(value: float, limit: float) -> float:
    return max(-limit, min(limit, value))


def _make_inputs(name: str, sources: dict[str, Any]) -> type[rg.NodeInputs]:
    """Create an input namespace from a mapping of port names to sources."""
    return type(name, (rg.NodeInputs,), sources)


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


def steer(direction: np.ndarray, demand: float, theta: float) -> np.ndarray:
    """Unicycle command that turns toward ``direction`` and moves at ``demand`` of the speed."""
    bearing = _wrap(math.atan2(float(direction[1]), float(direction[0])) - theta)
    speed = V_MAX * min(1.0, demand) * max(math.cos(bearing), 0.0)
    return np.array([speed, _saturate(GAIN_BEARING * bearing, OMEGA_MAX)])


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


class GoToGoalController(rg.Node):
    """Drive forward and steer toward the goal of the robot."""

    dt: str = CONTROL_DT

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

    dt: str = CONTROL_DT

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


LoggerSample = tuple[
    int,
    float,
    bool,
    float,
    tuple[Pose, ...],
    tuple[tuple[float, float], ...],
]


def build_system(
    n_robots: int = 3,
    *,
    avoidance_enabled: bool = True,
    initial: tuple[Pose, ...] | None = None,
) -> rg.PhasedReactiveSystem:
    """Build and compile the position swap for ``n_robots`` robots."""
    if n_robots < 2:
        raise ValueError("n_robots must be at least 2")
    poses = initial if initial is not None else initial_poses(n_robots)
    if len(poses) != n_robots:
        raise ValueError("initial must provide one pose per robot")
    goals = goal_positions(poses)

    robots = [RobotODE(index=i, initial_pose=poses[i], name=f"robot_{i}") for i in range(n_robots)]
    plant = rg.ODESystem(nodes=tuple(robots), dt=DT, backend="casadi", method="cvodes")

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

        dt: str = CONTROL_DT
        Inputs = _make_inputs("SafetyMonitorInputs", monitor_inputs)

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
            if not avoidance_enabled:
                conflict = False
            elif inputs.previous_conflict:
                conflict = min_distance < RELEASE_DISTANCE
            else:
                conflict = min_distance < TRIGGER_DISTANCE
            return self.State(min_distance=min_distance, conflict=bool(conflict), push=push)

    monitor = SafetyMonitor(name="SafetyMonitor")
    rg.port(monitor.Inputs.previous_conflict).connect(monitor.State.conflict)

    nominal_controllers = [
        GoToGoalController(goal=goals[i], name=f"nominal_{i}") for i in range(n_robots)
    ]
    avoidance_controllers = [
        AvoidanceController(index=i, goal=goals[i], name=f"avoid_{i}") for i in range(n_robots)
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

    class FleetActuator(rg.Node):
        """Owns the command matrix; publishes the commands of the branch that ran."""

        dt: str = CONTROL_DT
        Inputs = _make_inputs("FleetActuatorInputs", actuator_inputs)

        class State(rg.NodeState):
            commands: np.ndarray = rg.var(init=lambda: np.zeros((n_robots, 2)))

        def update(self, inputs: Any) -> State:
            branch = "avoidance" if inputs.conflict else "nominal"
            commands = np.array(
                [getattr(inputs, f"{branch}{index}") for index in range(n_robots)], dtype=float
            )
            return self.State(commands=commands)

    actuator = FleetActuator(name="FleetActuator")

    logger_inputs: dict[str, Any] = {
        "tick": rg.src(rg.Clock.tick),
        "time": rg.src(rg.Clock.time),
        "conflict": rg.src(monitor.State.conflict),
        "min_distance": rg.src(monitor.State.min_distance),
        "commands": rg.src(actuator.State.commands),
        "history": rg.src(lambda: Logger.State.history),
    }
    for index, robot in enumerate(robots):
        logger_inputs[f"x{index}"] = rg.src(robot.State.x)
        logger_inputs[f"y{index}"] = rg.src(robot.State.y)
        logger_inputs[f"theta{index}"] = rg.src(robot.State.theta)

    class Logger(rg.Node):
        """Appends one sample per tick after the plant has been integrated."""

        dt: str = CONTROL_DT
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

    logger = Logger(name="Logger")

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
    n_robots: int = 3,
    *,
    avoidance_enabled: bool = True,
    steps: int = 700,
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


def branch_colors() -> dict[str, str]:
    """Colour of the guarded branch, shared by the phase graph and the ribbon."""
    return {"avoid": figstyle.theme().series[7]}


def draw(
    system: rg.PhasedReactiveSystem,
    samples: list[LoggerSample],
    without_avoidance: list[LoggerSample],
    *,
    n_robots: int = 3,
) -> Figure:
    """Phase graph, top view of the swap, separation, progress, and speed commands."""
    th = figstyle.theme()
    colors = branch_colors()
    blue = th.series[0]
    robot_colors = [th.series[index % len(th.series)] for index in range(n_robots)]
    poses = initial_poses(n_robots)
    goals = goal_positions(poses)
    times = [sample[1] for sample in samples]
    branches = ["avoid" if sample[2] else "nominal" for sample in samples]
    closest = int(np.argmin([sample[3] for sample in samples]))

    board = figstyle.storyboard(
        system, side="top", aside=True, band_height=3.1, plot_height=4.1, colors=colors
    )
    assert board.aside is not None

    map_ax = board.aside.subplots()
    for index in range(n_robots):
        map_ax.plot(
            [poses[index][0]] + [sample[4][index][0] for sample in without_avoidance],
            [poses[index][1]] + [sample[4][index][1] for sample in without_avoidance],
            color=th.axis,
            linewidth=0.9,
            zorder=2.2,
        )
    for index, color in enumerate(robot_colors):
        xs = [poses[index][0]] + [sample[4][index][0] for sample in samples]
        ys = [poses[index][1]] + [sample[4][index][1] for sample in samples]
        figstyle.trajectory(map_ax, xs, ys, color)
        figstyle.robot(map_ax, *poses[index], color, size=0.24, ghost=True)
        near = samples[closest][4][index]
        map_ax.add_patch(
            Circle(
                (near[0], near[1]),
                SAFETY_DISTANCE / 2.0,
                facecolor=figstyle.tint(color, 0.18),
                edgecolor=color,
                linewidth=0.7,
                zorder=3.5,
            )
        )
        figstyle.robot(map_ax, *near, color, size=0.2, ghost=True)
        figstyle.robot(map_ax, *samples[-1][4][index], color, size=0.24)
        map_ax.annotate(
            f"robot {index}",
            xy=poses[index][:2],
            xytext=(0.0, 11.0 if poses[index][1] > -0.1 else -11.0),
            textcoords="offset points",
            ha="center",
            va="center",
            fontsize=7.5,
            color=th.ink2,
        )
    figstyle.ring(map_ax, goals[:, 0], goals[:, 1], label="goals")
    map_ax.plot([], [], color=th.axis, linewidth=0.9, label="straight paths")
    map_ax.plot(
        [],
        [],
        marker="o",
        markersize=7.0,
        markerfacecolor=figstyle.tint(blue, 0.18),
        markeredgecolor=blue,
        markeredgewidth=0.7,
        linestyle="none",
        label="closest approach",
    )
    figstyle.plane(map_ax, "Top view", margin=0.16)
    figstyle.legend(map_ax, where="below", ncol=2)

    ribbon, separation_ax, goal_ax, speed_ax = board.plots.subplots(
        4, 1, sharex=True, height_ratios=[0.11, 1.0, 1.0, 0.95]
    )
    patches = figstyle.phase_ribbon(ribbon, times, branches, colors)
    figstyle.legend(ribbon, handles=patches)
    figstyle.phase_bands((separation_ax, goal_ax, speed_ax), times, branches, colors)

    separation_ax.plot(
        [sample[1] for sample in without_avoidance],
        [sample[3] for sample in without_avoidance],
        color=th.ink2,
        linewidth=1.1,
        label="without avoidance",
    )
    separation_ax.plot(times, [sample[3] for sample in samples], color=blue, label="with avoidance")
    figstyle.reference_line(separation_ax, SAFETY_DISTANCE, "safety distance")
    separation_ax.set_ylim(bottom=0.0)
    figstyle.title(separation_ax, "Smallest distance between two robots", unit="metres")
    figstyle.legend(separation_ax)

    distances = np.array([goal_distances(sample, goals) for sample in samples])
    for index, color in enumerate(robot_colors):
        goal_ax.plot(times, distances[:, index], color=color, label=f"robot {index}")
        speed_ax.plot(times, [sample[5][index][0] for sample in samples], color=color)
    figstyle.title(goal_ax, "Distance to the goal", unit="metres")
    figstyle.legend(goal_ax)
    figstyle.reference_line(speed_ax, V_MAX, "speed limit", above=False)
    speed_ax.set_ylim(-0.06, V_MAX * 1.14)
    figstyle.title(speed_ax, "Speed commands", unit="metres per second")
    speed_ax.set_xlabel("time (seconds)")
    speed_ax.set_xlim(times[0], times[-1])
    return board.fig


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


def main() -> None:
    parser = argparse.ArgumentParser(description="Run the multi-robot position swap.")
    parser.add_argument("--steps", type=int, default=700)
    parser.add_argument("--n-robots", type=int, default=3)
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("docs/assets/examples/robots/multi_robot.svg"),
    )
    args = parser.parse_args()

    n_robots = args.n_robots
    system = build_system(n_robots)
    report = system.compile_report
    print(f"compile_ok = {report.ok}, verified = {report.verified}")
    print(
        "phase schedules: "
        + " | ".join(f"{name}={schedule}" for name, schedule in report.phase_schedules.items())
    )

    samples = run(n_robots, avoidance_enabled=True, steps=args.steps)
    baseline = run(n_robots, avoidance_enabled=False, steps=args.steps)
    figstyle.save(lambda: draw(system, samples, baseline, n_robots=n_robots), args.output)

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
    print(f"figure = {args.output}")


if __name__ == "__main__":
    main()
