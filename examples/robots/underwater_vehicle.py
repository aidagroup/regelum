"""Underwater vehicle that detours around a contaminated zone and surfaces under a boat.

The plant is the planar vehicle of the CALF benchmark ``auv``. A navigator
latches two flags and the guards select one of three guidance laws in every
tick: ``detour`` around the zone, ``ascend`` to the opening, or ``dock`` there.

Steps (the sections of this file and of the documentation page):

1. Plant                 - DT, VehicleODE: planar rigid body with drag.
2. Guidance and control  - CONTROL_DT, gains, Navigator, the three guidance nodes,
                           Actuator: force demand to body thrusts.
3. Scenario              - initial state, detour point and default run length.
4. Logging               - Logger: one sample per tick.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path
from typing import cast

import casadi as ca
import numpy as np

import regelum as rg
from examples.rl.benchmarks.auv import AUV
from examples.robots import figures
from examples.robots.geometry import saturate, wrap
from examples.utils import cli, console

# ---------------------------------------------------------------------------
# 1. Plant
# ---------------------------------------------------------------------------
DT = "0.02"  # s, integration step of the plant
MODEL = AUV()  # mass, inertia, drag, thrust bounds, opening and zone of the benchmark

State6 = tuple[float, float, float, float, float, float]


class VehicleODE(rg.ODENode):
    """Planar rigid body with quadratic drag, a constant sinking force and two thrusts."""

    def __init__(self, initial_state: State6, *, name: str | None = None) -> None:
        self.initial_state = initial_state

    class Inputs(rg.NodeInputs):
        thrust: np.ndarray = rg.src(lambda: Actuator.State.thrust)

    class State(rg.NodeState):
        x: float = rg.var(init=lambda self: cast(VehicleODE, self).initial_state[0])
        y: float = rg.var(init=lambda self: cast(VehicleODE, self).initial_state[1])
        theta: float = rg.var(init=lambda self: cast(VehicleODE, self).initial_state[2])
        vx: float = rg.var(init=lambda self: cast(VehicleODE, self).initial_state[3])
        vy: float = rg.var(init=lambda self: cast(VehicleODE, self).initial_state[4])
        omega: float = rg.var(init=lambda self: cast(VehicleODE, self).initial_state[5])

    def dstate(  # ty: ignore[invalid-method-override]
        self,
        inputs: Inputs,
        state: State,
    ) -> State:
        along, across = inputs.thrust[0], inputs.thrust[1]
        cos, sin = ca.cos(state.theta), ca.sin(state.theta)
        drag = MODEL.drag * ca.sqrt(state.vx**2 + state.vy**2 + 1e-12)
        return self.State(
            x=state.vx,
            y=state.vy,
            theta=state.omega,
            vx=(cos * along - sin * across - drag * state.vx) / MODEL.mass,
            vy=(sin * along + cos * across - drag * state.vy - MODEL.gravity) / MODEL.mass,
            omega=MODEL.offset_lateral * across / MODEL.inertia,
        )


# ---------------------------------------------------------------------------
# 2. Guidance and control
# ---------------------------------------------------------------------------
CONTROL_DT = "0.02"  # s, step of every discrete node
GAIN_POSITION = 0.6  # N/m, pull toward the active target
GAIN_VELOCITY = 1.3  # N s/m, damping of the translation
PULL_MAX = 0.75  # N, bound on the pull toward the target
GAIN_ATTITUDE = 12.0  # 1/s^2, attitude loop
GAIN_RATE = 6.0  # 1/s, damping of the turn rate

MODE_DETOUR = 0
MODE_ASCEND = 1
MODE_DOCK = 2
MODE_NAMES = ("detour", "ascend", "dock")


def in_zone(x: float, y: float) -> bool:
    """True inside the contaminated zone of the benchmark."""
    return MODEL.in_high_cost_area(np.array([x, y]))


def demand(target: tuple[float, float], x: float, y: float, vx: float, vy: float) -> np.ndarray:
    """Force that pulls the vehicle to ``target``, damps it and carries its weight."""
    pull = GAIN_POSITION * np.array([target[0] - x, target[1] - y])
    size = float(np.linalg.norm(pull))
    if size > PULL_MAX:
        pull = pull * (PULL_MAX / size)
    return pull - GAIN_VELOCITY * np.array([vx, vy]) + np.array([0.0, MODEL.gravity])


class Navigator(rg.Node):
    """Latches ``clear`` once the zone is passed and ``surfaced`` in the opening."""

    def __init__(self, detour: bool, *, name: str | None = None) -> None:
        self.detour = detour

    class Inputs(rg.NodeInputs):
        x: float = rg.src(VehicleODE.State.x)
        y: float = rg.src(VehicleODE.State.y)
        previous_clear: bool = rg.src(lambda: Navigator.State.clear)
        previous_surfaced: bool = rg.src(lambda: Navigator.State.surfaced)

    class State(rg.NodeState):
        clear: bool = rg.var(init=False)
        surfaced: bool = rg.var(init=False)
        mode: int = rg.var(init=MODE_DETOUR, domain=(0, 1, 2))

    def update(self, inputs: Inputs) -> State:
        passed = (inputs.x >= CLEAR_X and inputs.y >= CLEAR_Y) or not self.detour
        clear = inputs.previous_clear or passed
        inside = inputs.y >= MODEL.top_y and abs(inputs.x) <= MODEL.hole_half_width
        surfaced = inputs.previous_surfaced or inside
        mode = MODE_DOCK if surfaced else MODE_ASCEND if clear else MODE_DETOUR
        return self.State(clear=clear, surfaced=surfaced, mode=mode)


class Guidance(rg.Node):
    """Force demand toward a fixed target; one instance per mode."""

    def __init__(self, target: tuple[float, float], *, name: str | None = None) -> None:
        self.target = target

    class Inputs(rg.NodeInputs):
        x: float = rg.src(VehicleODE.State.x)
        y: float = rg.src(VehicleODE.State.y)
        vx: float = rg.src(VehicleODE.State.vx)
        vy: float = rg.src(VehicleODE.State.vy)

    class State(rg.NodeState):
        force: np.ndarray = rg.var(init=lambda: np.zeros(2))

    def update(self, inputs: Inputs) -> State:
        return self.State(force=demand(self.target, inputs.x, inputs.y, inputs.vx, inputs.vy))


class Actuator(rg.Node):
    """Turns the nose along the demanded force and publishes the two thrusts.

    The main thrust is the demand projected on the body axis; the lateral thrust
    acts off the centre of mass and closes the attitude loop.
    """

    class Inputs(rg.NodeInputs):
        mode: int = rg.src(Navigator.State.mode)
        detour: np.ndarray
        ascend: np.ndarray
        dock: np.ndarray
        theta: float = rg.src(VehicleODE.State.theta)
        omega: float = rg.src(VehicleODE.State.omega)

    class State(rg.NodeState):
        thrust: np.ndarray = rg.var(init=lambda: np.zeros(2))

    def update(self, inputs: Inputs) -> State:
        force = (inputs.detour, inputs.ascend, inputs.dock)[inputs.mode]
        heading_error = wrap(math.atan2(force[1], force[0]) - inputs.theta)
        turn = GAIN_ATTITUDE * heading_error - GAIN_RATE * inputs.omega
        across = turn * MODEL.inertia / MODEL.offset_lateral
        along = force[0] * math.cos(inputs.theta) + force[1] * math.sin(inputs.theta)
        return self.State(
            thrust=np.array([saturate(along, MODEL.max_f_long), saturate(across, MODEL.max_f_lat)])
        )


# ---------------------------------------------------------------------------
# 3. Scenario
# ---------------------------------------------------------------------------
INITIAL_STATE: State6 = (-1.1, 0.45, math.pi / 2, 0.0, 0.0, 0.0)  # m, rad, m/s, rad/s
DETOUR_POINT = (1.7, 1.1)  # m, right of the tip of the zone and below it
CLEAR_X = 1.15  # m, abscissa beyond which the way up is free (the tip is at 0.81 m)
CLEAR_Y = 0.9  # m, height from which the way to the opening passes the tip
OPENING = (0.0, MODEL.top_y + 0.05)  # m, target under the boat
DEFAULT_STEPS = 800  # ticks of the default run


# ---------------------------------------------------------------------------
# 4. Logging
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class Sample:
    """One tick of the closed loop."""

    time: float
    state: State6
    thrust: tuple[float, float]
    mode: int
    in_zone: bool


class Logger(rg.Node):
    """Appends one sample per tick after the plant has been integrated."""

    class Inputs(rg.NodeInputs):
        time: float = rg.src(rg.Clock.time)
        x: float = rg.src(VehicleODE.State.x)
        y: float = rg.src(VehicleODE.State.y)
        theta: float = rg.src(VehicleODE.State.theta)
        vx: float = rg.src(VehicleODE.State.vx)
        vy: float = rg.src(VehicleODE.State.vy)
        omega: float = rg.src(VehicleODE.State.omega)
        thrust: np.ndarray = rg.src(Actuator.State.thrust)
        mode: int = rg.src(Navigator.State.mode)
        history: list[Sample] = rg.src(lambda: Logger.State.history)

    class State(rg.NodeState):
        history: list[Sample] = rg.var(init=lambda: [])

    def update(self, inputs: Inputs) -> State:
        inputs.history.append(
            Sample(
                time=inputs.time,
                state=(inputs.x, inputs.y, inputs.theta, inputs.vx, inputs.vy, inputs.omega),
                thrust=(float(inputs.thrust[0]), float(inputs.thrust[1])),
                mode=inputs.mode,
                in_zone=in_zone(inputs.x, inputs.y),
            )
        )
        return self.State(history=inputs.history)


def build_system(
    *, detour: bool = True, initial_state: State6 = INITIAL_STATE
) -> rg.PhasedReactiveSystem:
    """Wire the nodes into phases and compile; ``detour=False`` ascends at once."""
    # 1. Plant
    vehicle = VehicleODE(initial_state=initial_state)
    plant = rg.ODESystem(nodes=(vehicle,), dt=DT, backend="casadi", method="cvodes")
    # 2. Guidance and control
    navigator = Navigator(detour=detour, dt=CONTROL_DT)
    detour_guidance = Guidance(target=DETOUR_POINT, name="DetourGuidance", dt=CONTROL_DT)
    ascend_guidance = Guidance(target=OPENING, name="AscendGuidance", dt=CONTROL_DT)
    dock_guidance = Guidance(target=OPENING, name="DockGuidance", dt=CONTROL_DT)
    actuator = Actuator(dt=CONTROL_DT)
    rg.port(actuator.Inputs.detour).connect(detour_guidance.State.force)
    rg.port(actuator.Inputs.ascend).connect(ascend_guidance.State.force)
    rg.port(actuator.Inputs.dock).connect(dock_guidance.State.force)
    # 4. Logging
    logger = Logger(dt=CONTROL_DT)
    # Phases and guards
    clear, surfaced = rg.V(navigator.State.clear), rg.V(navigator.State.surfaced)
    return rg.PhasedReactiveSystem(
        phases=[
            rg.Phase(
                "sense",
                nodes=(navigator,),
                transitions=(
                    rg.If(surfaced, "dock", name="surfaced"),
                    rg.Elif(clear & ~surfaced, "ascend", name="zone-passed"),
                    rg.Else("detour", name="zone-ahead"),
                ),
                is_initial=True,
            ),
            rg.Phase("detour", nodes=(detour_guidance, actuator), transitions=(rg.Goto("plant"),)),
            rg.Phase("ascend", nodes=(ascend_guidance, actuator), transitions=(rg.Goto("plant"),)),
            rg.Phase("dock", nodes=(dock_guidance, actuator), transitions=(rg.Goto("plant"),)),
            rg.Phase("plant", nodes=(plant,), transitions=(rg.Goto("log"),)),
            rg.Phase("log", nodes=(logger,), transitions=(rg.Goto(rg.terminate),)),
        ],
        base_dt=DT,
    )


def run(*, detour: bool = True, steps: int = DEFAULT_STEPS) -> list[Sample]:
    """Run one variant and return its log."""
    system = build_system(detour=detour)
    system.run(steps)
    return cast(list[Sample], system.read(Logger.State.history))


def print_result(name: str, samples: list[Sample]) -> None:
    """Print the surfacing time, the time in the zone and the final position."""
    surfaced = next((sample.time for sample in samples if sample.mode == MODE_DOCK), None)
    exposure = sum(sample.in_zone for sample in samples) * float(DT)
    x, y = samples[-1].state[:2]
    print(f"{name}:")
    print(f"  surfaced at t = {surfaced:.2f} s" if surfaced is not None else "  not surfaced")
    print(f"  time in the contaminated zone = {exposure:.2f} s")
    print(f"  final position = ({x:.3f}, {y:.3f}) m")
    ticks = [sum(sample.mode == mode for sample in samples) for mode in range(3)]
    print(
        "  ticks per mode: " + ", ".join(f"{n} {k}" for n, k in zip(MODE_NAMES, ticks, strict=True))
    )


@dataclass(frozen=True)
class Options:
    """Run the underwater vehicle mission with and without the detour."""

    steps: int = DEFAULT_STEPS
    """Number of ticks."""
    output_dir: Path = Path("docs/assets/examples/underwater_vehicle")
    """Where the figure, the structure graph and the animation are written."""


def main() -> None:
    options = cli.parse(Options)
    system = build_system()
    console.print_compile_summary(system)
    detour = run(detour=True, steps=options.steps)
    direct = run(detour=False, steps=options.steps)
    figures.save_underwater(system, detour, direct, options.output_dir)
    print()
    print_result("with the detour", detour)
    print_result("straight ascent", direct)
    print(f"figure = {options.output_dir / 'underwater_vehicle.svg'}")


if __name__ == "__main__":
    main()
