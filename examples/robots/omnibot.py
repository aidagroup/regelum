"""Omnidirectional robot waypoint mission with a supervisor and drift compensation.

The plant is a kinematic point that moves with the commanded velocity plus an
unknown constant drift. A drift observer estimates the drift, a waypoint ledger
counts arrivals, and a saturated proportional controller follows the active
waypoint. Without compensation the same mission stalls outside waypoint 1.

Steps (the sections of this file and of the documentation page):

1. Plant                   - DT, OmnibotODE: kinematic point plus drift.
2. Supervisor and controller - CONTROL_DT, waypoint radius, gains, ArrivalMonitor,
                               WaypointLedger, DriftObserver, Controller.
3. Scenario                - initial position, drift, waypoints and default run length.
4. Logging                 - Logger: one sample per tick.
"""

from __future__ import annotations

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
DT = "0.02"  # s, integration step and observer difference step


class OmnibotODE(rg.ODENode):
    """Kinematic point driven by the commanded velocity plus a constant drift."""

    def __init__(
        self,
        initial_position: tuple[float, float],
        drift: tuple[float, float],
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


# ---------------------------------------------------------------------------
# 2. Supervisor and controller
# ---------------------------------------------------------------------------
CONTROL_DT = "0.02"  # s, step of every discrete node
GAIN = 1.2  # 1/s, proportional gain toward the active waypoint
U_MAX = 1.0  # m/s, bound on the command norm
OBSERVER_GAIN = 0.03  # dimensionless, drift-observer filter gain
WAYPOINT_RADIUS = 0.15  # m, arrival radius of the active waypoint


class ArrivalMonitor(rg.Node):
    """Raises ``arrived`` inside the arrival radius of the active waypoint."""

    def __init__(
        self,
        waypoints: tuple[tuple[float, float], ...],
        radius: float | None = None,
        *,
        name: str | None = None,
    ) -> None:
        self.waypoints = waypoints
        self.radius = WAYPOINT_RADIUS if radius is None else radius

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

    def __init__(
        self,
        waypoints: tuple[tuple[float, float], ...],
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

    def __init__(
        self,
        initial_position: tuple[float, float],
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

    def __init__(
        self,
        waypoints: tuple[tuple[float, float], ...],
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


# ---------------------------------------------------------------------------
# 3. Scenario
# ---------------------------------------------------------------------------
INITIAL_POSITION = (0.0, 0.0)  # m, initial position
DRIFT = (0.22, -0.16)  # m/s, constant unknown drift vector
WAYPOINTS = ((4.0, 0.6), (5.2, 3.0), (2.2, 3.8), (0.4, 2.2))  # m, in visit order
DEFAULT_STEPS = 1000  # ticks of the default run


# ---------------------------------------------------------------------------
# 4. Logging
# ---------------------------------------------------------------------------
LoggerSample = tuple[int, float, float, float, float, float, int, bool, float, float, float]


class Logger(rg.Node):
    """Appends one sample per tick after the plant has been integrated."""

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
    # 3. Scenario: initial position and drift enter the plant here.
    robot = OmnibotODE(initial_position=initial_position, drift=drift)
    # 1. Plant
    plant = rg.ODESystem(nodes=(robot,), dt=DT, backend="casadi", method="cvodes")
    # 2. Supervisor and controller
    monitor = ArrivalMonitor(waypoints=waypoints, dt=CONTROL_DT)
    observer = DriftObserver(initial_position=initial_position, enabled=compensate, dt=CONTROL_DT)
    ledger = WaypointLedger(waypoints=waypoints, dt=CONTROL_DT)
    controller = Controller(waypoints=waypoints, dt=CONTROL_DT)
    # 4. Logging
    logger = Logger(dt=CONTROL_DT)
    # Phases and guards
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
            rg.Phase(
                "advance_waypoint",
                nodes=(ledger,),
                transitions=(rg.Goto("control"),),
            ),
            rg.Phase("control", nodes=(controller,), transitions=(rg.Goto("plant"),)),
            rg.Phase("plant", nodes=(plant,), transitions=(rg.Goto("log"),)),
            rg.Phase("log", nodes=(logger,), transitions=(rg.Goto(rg.terminate),)),
        ],
        base_dt=DT,
    )


def run(
    *,
    compensate: bool = True,
    steps: int = DEFAULT_STEPS,
    waypoints: tuple[tuple[float, float], ...] = WAYPOINTS,
    drift: tuple[float, float] = DRIFT,
) -> tuple[list[LoggerSample], list[tuple[int, float]]]:
    """Run one variant and return the log and the arrival times of the ledger."""
    system = build_system(compensate=compensate, waypoints=waypoints, drift=drift)
    system.run(steps)
    samples = cast(list[LoggerSample], system.read(Logger.State.history))
    arrivals = cast(list[tuple[int, float]], system.read(WaypointLedger.State.arrivals))
    return samples, arrivals


def print_result(
    compensated: list[LoggerSample],
    uncompensated: list[LoggerSample],
    arrivals: list[tuple[int, float]],
    stalled_arrivals: list[tuple[int, float]],
    output_dir: Path,
) -> None:
    """Print arrivals, final distances, drift estimate and command bound."""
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
    print(f"figure = {output_dir / 'omnibot.svg'}")


@dataclass(frozen=True)
class Options:
    """Run the omnidirectional robot mission."""

    steps: int = DEFAULT_STEPS
    """Number of ticks."""
    output_dir: Path = Path("docs/assets/examples/omnibot")
    """Where the figure, the structure graph and the animation are written."""


def main() -> None:
    options = cli.parse(Options)
    system = build_system(compensate=True)
    console.print_compile_summary(system)
    compensated, arrivals = run(compensate=True, steps=options.steps)
    uncompensated, stalled_arrivals = run(compensate=False, steps=options.steps)
    figures.save_omnibot(system, compensated, uncompensated, options.output_dir)
    print_result(compensated, uncompensated, arrivals, stalled_arrivals, options.output_dir)


if __name__ == "__main__":
    main()
