"""Omnidirectional robot waypoint mission with a supervisor and drift compensation.

The plant is a kinematic point that moves with the commanded velocity plus an
unknown constant drift,

    dp/dt = u + d,   |u| <= 1 m/s,

for example a floor slope or wheel slip.  A ``DriftObserver`` estimates ``d``
from the motion the robot actually made, and the controller subtracts the
estimate from a saturated proportional law toward the active waypoint.

The mission is a list of waypoints.  The ``ArrivalMonitor`` raises ``arrived``
when the robot is inside the arrival radius of the active waypoint, and the
guarded phase ``advance_waypoint`` runs the ``WaypointLedger`` that owns the
waypoint index: it records the arrival time and moves to the next waypoint.

Phase graph::

    sense (init) -+-[arrived]--> advance_waypoint --+
                  +-[en-route]----------------------+--> control -> plant -> log -> terminate

The same mission is run with the compensation switched off: the proportional
law then stops where it balances the drift, outside the arrival radius of the
first waypoint, and the mission stalls there.
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import cast

import casadi as ca
import numpy as np
from matplotlib.figure import Figure

import regelum as rg
from examples.utils import figstyle

DT = "0.02"
CONTROL_DT = "0.02"
GAIN = 1.2
U_MAX = 1.0
INITIAL_POSITION = (0.0, 0.0)
DRIFT = (0.22, -0.16)
OBSERVER_GAIN = 0.03
WAYPOINTS = ((4.0, 0.6), (5.2, 3.0), (2.2, 3.8), (0.4, 2.2))
WAYPOINT_RADIUS = 0.15


class OmnibotODE(rg.ODENode):
    """Kinematic point driven by the commanded velocity plus a constant drift."""

    def __init__(
        self,
        initial_position: tuple[float, float] = INITIAL_POSITION,
        drift: tuple[float, float] = DRIFT,
        *,
        name: str | None = None,
    ) -> None:
        self.initial_position = initial_position
        self.drift = drift

    class Inputs(rg.NodeInputs):
        command: np.ndarray = rg.src(lambda: Controller.State.command)

    class State(rg.NodeState):
        position: np.ndarray = rg.var(
            init=lambda self: np.array(cast(OmnibotODE, self).initial_position, dtype=float)
        )

    def dstate(  # ty: ignore[invalid-method-override]
        self,
        inputs: Inputs,
        state: State,
    ) -> State:
        return self.State(position=inputs.command + ca.DM(self.drift))


class ArrivalMonitor(rg.Node):
    """Raises ``arrived`` inside the arrival radius of the active waypoint."""

    dt: str = CONTROL_DT

    def __init__(
        self,
        waypoints: tuple[tuple[float, float], ...] = WAYPOINTS,
        radius: float = WAYPOINT_RADIUS,
        *,
        name: str | None = None,
    ) -> None:
        self.waypoints = waypoints
        self.radius = radius

    class Inputs(rg.NodeInputs):
        position: np.ndarray = rg.src(OmnibotODE.State.position)
        index: int = rg.src(lambda: WaypointLedger.State.index)
        complete: bool = rg.src(lambda: WaypointLedger.State.complete)

    class State(rg.NodeState):
        distance: float = rg.var(init=0.0)
        arrived: bool = rg.var(init=False)

    def update(self, inputs: Inputs) -> State:
        target = np.array(self.waypoints[inputs.index], dtype=float)
        distance = float(np.linalg.norm(inputs.position - target))
        return self.State(
            distance=distance,
            arrived=distance < self.radius and not inputs.complete,
        )


class WaypointLedger(rg.Node):
    """Owns the waypoint index; runs once per arrival in ``advance_waypoint``."""

    dt: str = CONTROL_DT

    def __init__(
        self,
        waypoints: tuple[tuple[float, float], ...] = WAYPOINTS,
        *,
        name: str | None = None,
    ) -> None:
        self.last = len(waypoints) - 1

    class Inputs(rg.NodeInputs):
        time: float = rg.src(rg.Clock.time)
        index: int = rg.src(lambda: WaypointLedger.State.index)
        arrivals: list[tuple[int, float]] = rg.src(lambda: WaypointLedger.State.arrivals)

    class State(rg.NodeState):
        index: int = rg.var(init=0)
        complete: bool = rg.var(init=False)
        arrivals: list[tuple[int, float]] = rg.var(init=lambda: [])

    def update(self, inputs: Inputs) -> State:
        inputs.arrivals.append((inputs.index, float(inputs.time)))
        return self.State(
            index=min(inputs.index + 1, self.last),
            complete=inputs.index >= self.last,
            arrivals=inputs.arrivals,
        )


class DriftObserver(rg.Node):
    """First-order estimate of the drift from the displacement over one tick.

    Over one tick the plant integrates the held command plus the drift, so
    ``(p_k - p_{k-1}) / dt - u_{k-1}`` measures the drift; the observer filters
    this measurement with the gain ``OBSERVER_GAIN``.
    """

    dt: str = CONTROL_DT

    def __init__(
        self,
        initial_position: tuple[float, float] = INITIAL_POSITION,
        *,
        enabled: bool = True,
        name: str | None = None,
    ) -> None:
        self.initial_position = initial_position
        self.enabled = enabled

    class Inputs(rg.NodeInputs):
        position: np.ndarray = rg.src(OmnibotODE.State.position)
        previous_position: np.ndarray = rg.src(lambda: DriftObserver.State.previous_position)
        previous_command: np.ndarray = rg.src(lambda: Controller.State.command)
        previous_estimate: np.ndarray = rg.src(lambda: DriftObserver.State.estimate)

    class State(rg.NodeState):
        estimate: np.ndarray = rg.var(init=lambda: np.zeros(2))
        previous_position: np.ndarray = rg.var(
            init=lambda self: np.array(cast(DriftObserver, self).initial_position, dtype=float)
        )

    def update(self, inputs: Inputs) -> State:
        if not self.enabled:
            return self.State(estimate=np.zeros(2), previous_position=inputs.position)
        measured = (inputs.position - inputs.previous_position) / float(DT)
        innovation = measured - inputs.previous_command - inputs.previous_estimate
        return self.State(
            estimate=inputs.previous_estimate + OBSERVER_GAIN * innovation,
            previous_position=inputs.position,
        )


class Controller(rg.Node):
    """Saturated proportional law toward the active waypoint minus the drift estimate."""

    dt: str = CONTROL_DT

    def __init__(
        self,
        waypoints: tuple[tuple[float, float], ...] = WAYPOINTS,
        *,
        name: str | None = None,
    ) -> None:
        self.waypoints = waypoints

    class Inputs(rg.NodeInputs):
        position: np.ndarray = rg.src(OmnibotODE.State.position)
        index: int = rg.src(WaypointLedger.State.index)
        drift_estimate: np.ndarray = rg.src(DriftObserver.State.estimate)

    class State(rg.NodeState):
        command: np.ndarray = rg.var(init=lambda: np.zeros(2))

    def update(self, inputs: Inputs) -> State:
        target = np.array(self.waypoints[inputs.index], dtype=float)
        command = GAIN * (target - inputs.position) - inputs.drift_estimate
        speed = float(np.linalg.norm(command))
        if speed > U_MAX:
            command = command * (U_MAX / speed)
        return self.State(command=command)


LoggerSample = tuple[int, float, float, float, float, float, int, bool, float, float, float]


class Logger(rg.Node):
    """Appends one sample per tick after the plant has been integrated."""

    dt: str = CONTROL_DT

    class Inputs(rg.NodeInputs):
        tick: int = rg.src(rg.Clock.tick)
        time: float = rg.src(rg.Clock.time)
        position: np.ndarray = rg.src(OmnibotODE.State.position)
        command: np.ndarray = rg.src(Controller.State.command)
        index: int = rg.src(WaypointLedger.State.index)
        arrived: bool = rg.src(ArrivalMonitor.State.arrived)
        distance: float = rg.src(ArrivalMonitor.State.distance)
        estimate: np.ndarray = rg.src(DriftObserver.State.estimate)
        history: list[LoggerSample] = rg.src(lambda: Logger.State.history)

    class State(rg.NodeState):
        history: list[LoggerSample] = rg.var(init=lambda: [])

    def update(self, inputs: Inputs) -> State:
        record: LoggerSample = (
            inputs.tick,
            inputs.time,
            float(inputs.position[0]),
            float(inputs.position[1]),
            float(inputs.command[0]),
            float(inputs.command[1]),
            int(inputs.index),
            bool(inputs.arrived),
            float(inputs.distance),
            float(inputs.estimate[0]),
            float(inputs.estimate[1]),
        )
        inputs.history.append(record)
        return self.State(history=inputs.history)


def build_system(
    *,
    compensate: bool = True,
    waypoints: tuple[tuple[float, float], ...] = WAYPOINTS,
    drift: tuple[float, float] = DRIFT,
    initial_position: tuple[float, float] = INITIAL_POSITION,
) -> rg.PhasedReactiveSystem:
    """Build and compile the waypoint mission with or without drift compensation."""
    robot = OmnibotODE(initial_position=initial_position, drift=drift)
    plant = rg.ODESystem(nodes=(robot,), dt=DT, backend="casadi", method="cvodes")
    monitor = ArrivalMonitor(waypoints=waypoints)
    observer = DriftObserver(initial_position=initial_position, enabled=compensate)
    ledger = WaypointLedger(waypoints=waypoints)
    controller = Controller(waypoints=waypoints)
    logger = Logger()

    return rg.PhasedReactiveSystem(
        phases=[
            rg.Phase(
                "sense",
                nodes=(monitor, observer),
                transitions=(
                    rg.If(rg.V(monitor.State.arrived), "advance_waypoint", name="arrived"),
                    rg.Else("control", name="en-route"),
                ),
                is_initial=True,
            ),
            rg.Phase("advance_waypoint", nodes=(ledger,), transitions=(rg.Goto("control"),)),
            rg.Phase("control", nodes=(controller,), transitions=(rg.Goto("plant"),)),
            rg.Phase("plant", nodes=(plant,), transitions=(rg.Goto("log"),)),
            rg.Phase("log", nodes=(logger,), transitions=(rg.Goto(rg.terminate),)),
        ],
        base_dt=DT,
    )


def run(
    *,
    compensate: bool = True,
    steps: int = 1000,
    waypoints: tuple[tuple[float, float], ...] = WAYPOINTS,
    drift: tuple[float, float] = DRIFT,
) -> tuple[list[LoggerSample], list[tuple[int, float]]]:
    """Run one variant and return the log and the arrival times of the ledger."""
    system = build_system(compensate=compensate, waypoints=waypoints, drift=drift)
    system.run(steps)
    samples = cast(list[LoggerSample], system.read(Logger.State.history))
    arrivals = cast(list[tuple[int, float]], system.read(WaypointLedger.State.arrivals))
    return samples, arrivals


def branch_colors() -> dict[str, str]:
    """Colour of the guarded branch, shared by the phase graph and the ribbon."""
    return {"advance_waypoint": figstyle.theme().series[7]}


def _headings(xs: list[float], ys: list[float]) -> np.ndarray:
    """Direction of motion along the path."""
    return np.arctan2(np.gradient(np.asarray(ys)), np.gradient(np.asarray(xs)))


def draw(
    system: rg.PhasedReactiveSystem,
    compensated: list[LoggerSample],
    uncompensated: list[LoggerSample],
    *,
    waypoints: tuple[tuple[float, float], ...] = WAYPOINTS,
    drift: tuple[float, float] = DRIFT,
    initial_position: tuple[float, float] = INITIAL_POSITION,
) -> Figure:
    """Phase graph, top view of the mission, tracking distance, drift estimate, commands."""
    th = figstyle.theme()
    colors = branch_colors()
    blue, violet = th.series[0], th.series[6]
    times = [sample[1] for sample in compensated]
    branches = ["advance_waypoint" if sample[7] else "en-route" for sample in compensated]
    xs = [initial_position[0]] + [sample[2] for sample in compensated]
    ys = [initial_position[1]] + [sample[3] for sample in compensated]
    headings = _headings(xs, ys)

    board = figstyle.storyboard(
        system, side="top", aside=True, band_height=2.9, plot_height=4.0, colors=colors
    )
    assert board.aside is not None

    map_ax = board.aside.subplots()
    stall_x = [initial_position[0]] + [sample[2] for sample in uncompensated]
    stall_y = [initial_position[1]] + [sample[3] for sample in uncompensated]
    map_ax.plot(stall_x, stall_y, color=th.ink2, linewidth=1.1, zorder=2.5)
    map_ax.plot(
        stall_x[-1:],
        stall_y[-1:],
        marker="x",
        markersize=5.0,
        markeredgewidth=1.3,
        color=th.ink2,
        zorder=2.6,
    )
    map_ax.annotate(
        "stalls without\ncompensation",
        xy=(stall_x[-1], stall_y[-1]),
        xytext=(9.0, -1.0),
        textcoords="offset points",
        ha="left",
        va="center",
        fontsize=7.5,
        linespacing=1.15,
        color=th.ink2,
    )
    figstyle.trajectory(map_ax, xs, ys, blue)
    arrival_ticks = [index + 1 for index, sample in enumerate(compensated) if sample[7]]
    for start, stop in zip([0, *arrival_ticks[:-1]], arrival_ticks, strict=True):
        middle = (start + stop) // 2
        figstyle.robot(
            map_ax, xs[middle], ys[middle], headings[middle], blue, size=0.17, ghost=True
        )
    figstyle.robot(map_ax, xs[-1], ys[-1], headings[arrival_ticks[-1]], blue, size=0.17)
    figstyle.ring(
        map_ax, [waypoint[0] for waypoint in waypoints], [waypoint[1] for waypoint in waypoints]
    )
    centre = np.mean(np.asarray(waypoints, dtype=float), axis=0)
    for index, waypoint in enumerate(waypoints):
        outward = np.asarray(waypoint, dtype=float) - centre
        outward = 11.0 * outward / float(np.linalg.norm(outward))
        if np.hypot(stall_x[-1] - waypoint[0], stall_y[-1] - waypoint[1]) < 0.5:
            outward = -outward  # the stall mark takes the outer side
        map_ax.annotate(
            str(index + 1),
            xy=waypoint,
            xytext=(float(outward[0]), float(outward[1])),
            textcoords="offset points",
            ha="center",
            va="center",
            fontsize=7.5,
            color=th.ink2,
            zorder=8,
        )
    map_ax.annotate(
        "start",
        xy=initial_position,
        xytext=(0.0, 8.0),
        textcoords="offset points",
        ha="center",
        fontsize=7.5,
        color=th.ink2,
    )
    figstyle.plane(map_ax, "Top view", margin=0.12)

    ribbon, distance_ax, drift_ax, command_ax = board.plots.subplots(
        4, 1, sharex=True, height_ratios=[0.11, 1.0, 1.0, 0.95]
    )
    patches = figstyle.phase_ribbon(ribbon, times, branches, colors, min_span=0.004)
    figstyle.legend(ribbon, handles=patches)
    figstyle.phase_bands(
        (distance_ax, drift_ax, command_ax), times, branches, colors, amount=0.45, min_span=0.002
    )

    distance_ax.plot(
        [sample[1] for sample in uncompensated],
        [sample[8] for sample in uncompensated],
        color=th.ink2,
        linewidth=1.1,
        label="without compensation",
    )
    distance_ax.plot(
        times, [sample[8] for sample in compensated], color=blue, label="with compensation"
    )
    figstyle.reference_line(distance_ax, WAYPOINT_RADIUS, "arrival radius")
    figstyle.title(distance_ax, "Distance to the waypoint", unit="metres")
    figstyle.legend(distance_ax)

    for component, color, name in ((0, blue, "x"), (1, violet, "y")):
        drift_ax.plot(
            times,
            [sample[9 + component] for sample in compensated],
            color=color,
            label=f"estimate, {name}",
        )
        drift_ax.axhline(drift[component], color=th.ink, linewidth=0.9, zorder=2.2)
    drift_ax.plot([], [], color=th.ink, linewidth=0.9, label="true drift")
    figstyle.title(drift_ax, "Drift estimate", unit="metres per second")
    figstyle.legend(drift_ax)

    command_ax.plot(times, [sample[4] for sample in compensated], color=blue, label="x")
    command_ax.plot(times, [sample[5] for sample in compensated], color=violet, label="y")
    figstyle.title(command_ax, "Commanded velocity", unit="metres per second")
    figstyle.legend(command_ax)
    command_ax.set_xlabel("time (seconds)")
    command_ax.set_xlim(times[0], times[-1])
    return board.fig


def main() -> None:
    parser = argparse.ArgumentParser(description="Run the omnidirectional robot mission.")
    parser.add_argument("--steps", type=int, default=1000)
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("docs/assets/examples/robots/omnibot.svg"),
    )
    args = parser.parse_args()

    system = build_system(compensate=True)
    report = system.compile_report
    print(f"compile_ok = {report.ok}, verified = {report.verified}")
    print(
        "phase schedules: "
        + " | ".join(f"{name}={schedule}" for name, schedule in report.phase_schedules.items())
    )
    compensated, arrivals = run(compensate=True, steps=args.steps)
    uncompensated, stalled_arrivals = run(compensate=False, steps=args.steps)
    figstyle.save(lambda: draw(system, compensated, uncompensated), args.output)

    final, stalled = compensated[-1], uncompensated[-1]
    print()
    print(f"steps = {len(compensated)}, dt = {DT} s")
    print("waypoint arrival times with compensation:")
    for index, arrival_time in arrivals:
        print(f"  waypoint {index + 1}: t = {arrival_time:.2f} s")
    print(f"waypoints visited with compensation = {len(arrivals)} / {len(WAYPOINTS)}")
    print(f"waypoints visited without compensation = {len(stalled_arrivals)} / {len(WAYPOINTS)}")
    print(f"final distance to the last waypoint with compensation = {final[8]:.6f} m")
    print(f"final distance to waypoint 1 without compensation = {stalled[8]:.6f} m")
    print(f"final drift estimate = ({final[9]:.4f}, {final[10]:.4f}) m/s, true = {DRIFT}")
    print(
        "largest speed command = "
        f"{max(float(np.hypot(sample[4], sample[5])) for sample in compensated):.3f} m/s"
    )
    print(f"figure = {args.output}")


if __name__ == "__main__":
    main()
