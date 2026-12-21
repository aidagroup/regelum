"""Two-inverter static droop control in a three-phase microgrid.

Two three-phase inverters feed a shared AC network and load through output
filters.  Inverter 1 is the master: it measures the power at its LC filter,
shifts frequency and voltage setpoints by static droop, and forms the AC bus
with a voltage and current PI loop.  Inverter 2 is the slave: it synchronizes
to the local capacitor voltage with a PLL and injects current according to an
inverse droop law.  A discrete scenario switches the load resistance from R to
2R and back to R during the run.

Steps (the sections of this file and of the documentation page):

1. Inverters and LCL filters - Inverter1, Inverter2, Lc1, Lcl1
2. Network and load         - Lc2, ResistanceScenario, Rl1
3. Droop control            - MasterDroop, MasterLc1VPI, MasterLc1IPI,
                               SlavePLL, SlaveInverseDroop, SlaveLcl1IPI
4. Logging                  - Logger
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path
from typing import cast

import numpy as np

import regelum as rg
from examples.two_inverter_static_droop import figures
from examples.two_inverter_static_droop.three_phase import (
    abc_to_alpha_beta,
    abc_to_dq0,
    abc_to_dq0_cos_sin,
    advance_phase_turns,
    clip,
    cos_sin,
    dq0_to_abc,
    dq0_to_abc_cos_sin,
    inst_power,
    inst_reactive,
    inst_rms,
    normalise_abc,
    pi_update,
    pt1_update,
    zero_abc,
)
from examples.utils import cli, console

# ---------------------------------------------------------------------------
# 1. Inverters and LCL filters
# ---------------------------------------------------------------------------
V_DC = 1000.0  # V, DC link voltage of both inverters
FILTER_INDUCTANCE = 0.001  # H, inductance of every LC, LCL and load branch
FILTER_CAPACITANCE = 1.0e-5  # F, capacitance of every LC and LCL filter


class Inverter1(rg.Node):
    """Master inverter: turns the master modulation into a three-phase voltage."""

    def __init__(self, *, v_dc: float = V_DC) -> None:
        self.gain = 0.5 * v_dc

    class Inputs(rg.NodeInputs):
        modulation: np.ndarray = rg.src(lambda: MasterLc1IPI.State.modulation)

    class State(rg.NodeState):
        v_abc: np.ndarray = rg.var(init=zero_abc)

    def update(self, inputs: Inputs) -> State:
        return self.State(v_abc=inputs.modulation * self.gain)


class Inverter2(rg.Node):
    """Slave inverter: turns the slave modulation into a three-phase voltage."""

    def __init__(self, *, v_dc: float = V_DC) -> None:
        self.gain = 0.5 * v_dc

    class Inputs(rg.NodeInputs):
        modulation: np.ndarray = rg.src(lambda: SlaveLcl1IPI.State.modulation)

    class State(rg.NodeState):
        v_abc: np.ndarray = rg.var(init=zero_abc)

    def update(self, inputs: Inputs) -> State:
        return self.State(v_abc=inputs.modulation * self.gain)


class Lc1(rg.ODENode):
    """LC filter of the master inverter; its capacitor voltage is the AC bus."""

    def __init__(
        self, *, inductance: float = FILTER_INDUCTANCE, capacitance: float = FILTER_CAPACITANCE
    ) -> None:
        self.inductance = inductance
        self.capacitance = capacitance

    class State(rg.NodeState):
        v_abc: np.ndarray = rg.var(init=zero_abc)
        i_abc: np.ndarray = rg.var(init=zero_abc)

    def dstate(
        self,
        state: State,
        inverter_v_abc: np.ndarray = rg.src(Inverter1.State.v_abc),
        lcl1_bus_i_abc: np.ndarray = rg.src(lambda: Lcl1.State.bus_i_abc),
        lc2_i_abc: np.ndarray = rg.src(lambda: Lc2.State.i_abc),
    ) -> State:  # ty: ignore[invalid-method-override]
        return self.State(
            v_abc=(state.i_abc + lcl1_bus_i_abc - lc2_i_abc) / self.capacitance,
            i_abc=(inverter_v_abc - state.v_abc) / self.inductance,
        )


class Lcl1(rg.ODENode):
    """LCL filter of the slave inverter between its bridge and the AC bus."""

    def __init__(
        self, *, inductance: float = FILTER_INDUCTANCE, capacitance: float = FILTER_CAPACITANCE
    ) -> None:
        self.inductance = inductance
        self.capacitance = capacitance

    class State(rg.NodeState):
        v_abc: np.ndarray = rg.var(init=zero_abc)
        inv_i_abc: np.ndarray = rg.var(init=zero_abc)
        bus_i_abc: np.ndarray = rg.var(init=zero_abc)

    def dstate(
        self,
        state: State,
        inverter_v_abc: np.ndarray = rg.src(Inverter2.State.v_abc),
        bus_v_abc: np.ndarray = rg.src(Lc1.State.v_abc),
    ) -> State:  # ty: ignore[invalid-method-override]
        return self.State(
            v_abc=(state.inv_i_abc - state.bus_i_abc) / self.capacitance,
            inv_i_abc=(inverter_v_abc - state.v_abc) / self.inductance,
            bus_i_abc=(state.v_abc - bus_v_abc) / self.inductance,
        )


# ---------------------------------------------------------------------------
# 2. Network and load
# ---------------------------------------------------------------------------
ELECTRICAL_DT = "0.00005"  # s, integration step of the electrical ODESystem
BASE_RESISTANCE = 20.0  # ohm, nominal load resistance R
DEFAULT_STEPS = 2000  # ticks of the default run


class Lc2(rg.ODENode):
    """LC branch between the AC bus and the load."""

    def __init__(
        self, *, inductance: float = FILTER_INDUCTANCE, capacitance: float = FILTER_CAPACITANCE
    ) -> None:
        self.inductance = inductance
        self.capacitance = capacitance

    class State(rg.NodeState):
        v_abc: np.ndarray = rg.var(init=zero_abc)
        i_abc: np.ndarray = rg.var(init=zero_abc)

    def dstate(
        self,
        state: State,
        bus_v_abc: np.ndarray = rg.src(Lc1.State.v_abc),
        rl1_i_abc: np.ndarray = rg.src(lambda: Rl1.State.i_abc),
    ) -> State:  # ty: ignore[invalid-method-override]
        return self.State(
            v_abc=(state.i_abc - rl1_i_abc) / self.capacitance,
            i_abc=(bus_v_abc - state.v_abc) / self.inductance,
        )


class ResistanceScenario(rg.Node):
    """Load resistance of the tick: R, then 2R, then R again."""

    def __init__(
        self,
        *,
        base_resistance: float = BASE_RESISTANCE,
        first_switch_tick: int,
        second_switch_tick: int,
    ) -> None:
        self.base_resistance = base_resistance
        self.first_switch_tick = first_switch_tick
        self.second_switch_tick = second_switch_tick

    class Inputs(rg.NodeInputs):
        tick: int = rg.src(rg.Clock.tick)

    class State(rg.NodeState):
        resistance: float = rg.var(init=BASE_RESISTANCE)

    def update(self, inputs: Inputs) -> State:
        if inputs.tick < self.first_switch_tick:
            resistance = self.base_resistance
        elif inputs.tick < self.second_switch_tick:
            resistance = 2.0 * self.base_resistance
        else:
            resistance = self.base_resistance
        return self.State(resistance=resistance)


class Rl1(rg.ODENode):
    """RL load with the resistance published by the scenario."""

    def __init__(self, *, inductance: float = FILTER_INDUCTANCE) -> None:
        self.inductance = inductance

    class Inputs(rg.NodeInputs):
        lc2_v_abc: np.ndarray = rg.src(Lc2.State.v_abc)
        resistance: float = rg.src(ResistanceScenario.State.resistance)

    class State(rg.NodeState):
        i_abc: np.ndarray = rg.var(init=zero_abc)

    def dstate(self, inputs: Inputs, state: State) -> State:  # ty: ignore[invalid-method-override]
        return self.State(
            i_abc=(inputs.lc2_v_abc - inputs.resistance * state.i_abc) / self.inductance,
        )


# ---------------------------------------------------------------------------
# 3. Droop control
# ---------------------------------------------------------------------------
NODE_DT = 0.5e-4  # s, step of every discrete control node
V_NOM = 230.0 * math.sqrt(2.0)  # V, nominal peak of the phase voltage
FREQ_NOM = 50.0  # Hz, nominal grid frequency
I_LIM = 30.0  # A, limit of the current references


class MasterDroop(rg.Node):
    """Static droop of the master: filtered power shifts the frequency and voltage setpoints."""

    def __init__(
        self,
        *,
        dt: float = NODE_DT,
        v_nom: float = V_NOM,
        freq_nom: float = FREQ_NOM,
    ) -> None:
        self.dt = dt
        self.v_nom = v_nom
        self.freq_nom = freq_nom

    class Inputs(rg.NodeInputs):
        lc1_i_abc: np.ndarray = rg.src(lambda: Lc1.State.i_abc)
        lc1_v_abc: np.ndarray = rg.src(lambda: Lc1.State.v_abc)

    class State(rg.NodeState):
        frequency_hz: float = rg.var(init=50.0)
        voltage_setpoint_v: float = rg.var(init=230.0 * math.sqrt(2.0))
        ac_phase_rad: float = rg.var(init=0.0)
        ac_phase_turns: float = rg.var(init=0.0)
        p_filter: float = rg.var(init=0.0)
        q_filter: float = rg.var(init=0.0)

    def update(self, inputs: Inputs, prev_state: State) -> State:
        instant_power = -inst_power(inputs.lc1_v_abc, inputs.lc1_i_abc)
        p_filter = pt1_update(
            value=instant_power,
            integral=prev_state.p_filter,
            gain=1.0 / 40000.0,
            tau=0.005,
            dt=self.dt,
        )
        frequency_hz = p_filter + self.freq_nom

        instant_q = -inst_reactive(inputs.lc1_v_abc, inputs.lc1_i_abc)
        q_filter = pt1_update(
            value=instant_q,
            integral=prev_state.q_filter,
            gain=1.0 / 1000.0,
            tau=0.002,
            dt=self.dt,
        )
        voltage_setpoint_v = q_filter + self.v_nom
        ac_phase_turns = advance_phase_turns(prev_state.ac_phase_turns, frequency_hz, self.dt)
        return self.State(
            frequency_hz=frequency_hz,
            voltage_setpoint_v=voltage_setpoint_v,
            ac_phase_rad=ac_phase_turns * 2.0 * math.pi,
            ac_phase_turns=ac_phase_turns,
            p_filter=p_filter,
            q_filter=q_filter,
        )


class MasterLc1VPI(rg.Node):
    """Voltage PI loop of the master in the dq0 frame; its output is the current reference."""

    def __init__(self, *, dt: float = NODE_DT, i_lim: float = I_LIM) -> None:
        self.dt = dt
        self.i_lim = i_lim

    class Inputs(rg.NodeInputs):
        lc1_v_abc: np.ndarray = rg.src(lambda: Lc1.State.v_abc)
        ac_phase_rad: float = rg.src(MasterDroop.State.ac_phase_rad)
        voltage_setpoint_v: float = rg.src(MasterDroop.State.voltage_setpoint_v)

    class State(rg.NodeState):
        i_ref_dq0: np.ndarray = rg.var(init=zero_abc)
        integral: np.ndarray = rg.var(init=zero_abc)
        windup: np.ndarray = rg.var(init=zero_abc)

    def update(self, inputs: Inputs, prev_state: State) -> State:
        voltage_dq0 = abc_to_dq0(inputs.lc1_v_abc, inputs.ac_phase_rad)
        voltage_setpoint_dq0 = np.array([inputs.voltage_setpoint_v, 0.0, 0.0], dtype=float)
        i_ref_dq0, integral, windup = pi_update(
            setpoint=voltage_setpoint_dq0,
            measured=voltage_dq0,
            integral=prev_state.integral,
            windup=prev_state.windup,
            kp=0.025,
            ki=60.0,
            limits=(-self.i_lim, self.i_lim),
            dt=self.dt,
        )
        return self.State(
            i_ref_dq0=i_ref_dq0,
            integral=integral,
            windup=windup,
        )


class MasterLc1IPI(rg.Node):
    """Current PI loop of the master in the dq0 frame; its output is the modulation."""

    def __init__(self, *, dt: float = NODE_DT) -> None:
        self.dt = dt

    class Inputs(rg.NodeInputs):
        lc1_i_abc: np.ndarray = rg.src(lambda: Lc1.State.i_abc)
        ac_phase_rad: float = rg.src(MasterDroop.State.ac_phase_rad)
        i_ref_dq0: np.ndarray = rg.src(MasterLc1VPI.State.i_ref_dq0)

    class State(rg.NodeState):
        modulation: np.ndarray = rg.var(init=zero_abc)
        integral: np.ndarray = rg.var(init=zero_abc)
        windup: np.ndarray = rg.var(init=zero_abc)

    def update(self, inputs: Inputs, prev_state: State) -> State:
        i_dq0 = abc_to_dq0(inputs.lc1_i_abc, inputs.ac_phase_rad)
        modulation_dq0, integral, windup = pi_update(
            setpoint=inputs.i_ref_dq0,
            measured=i_dq0,
            integral=prev_state.integral,
            windup=prev_state.windup,
            kp=0.012,
            ki=90.0,
            limits=(-1.0, 1.0),
            dt=self.dt,
        )
        modulation = np.clip(dq0_to_abc(modulation_dq0, inputs.ac_phase_rad), -1.0, 1.0)
        return self.State(modulation=modulation, integral=integral, windup=windup)


class SlavePLL(rg.Node):
    """Phase-locked loop of the slave on its own capacitor voltage."""

    def __init__(self, *, dt: float = NODE_DT, f_nom: float = FREQ_NOM) -> None:
        self.dt = dt
        self.f_nom = f_nom

    class Inputs(rg.NodeInputs):
        lcl1_v_abc: np.ndarray = rg.src(lambda: Lcl1.State.v_abc)

    class State(rg.NodeState):
        cos_ac_phase: float = rg.var(init=1.0)
        sin_ac_phase: float = rg.var(init=0.0)
        frequency_hz: float = rg.var(init=50.0)
        ac_phase_rad: float = rg.var(init=0.0)
        ac_phase_turns: float = rg.var(init=0.0)
        integral: float = rg.var(init=0.0)

    def update(self, inputs: Inputs, prev_state: State) -> State:
        normalised = normalise_abc(inputs.lcl1_v_abc)
        alpha_beta = abc_to_alpha_beta(normalised)
        dphi = alpha_beta[1] * prev_state.cos_ac_phase - alpha_beta[0] * prev_state.sin_ac_phase
        integral = prev_state.integral + 200.0 * dphi * self.dt
        frequency_hz = 10.0 * dphi + integral + self.f_nom
        ac_phase_turns = advance_phase_turns(prev_state.ac_phase_turns, frequency_hz, self.dt)
        ac_phase_rad = ac_phase_turns * 2.0 * math.pi
        cos_ac_phase, sin_ac_phase = cos_sin(ac_phase_rad)
        return self.State(
            cos_ac_phase=cos_ac_phase,
            sin_ac_phase=sin_ac_phase,
            frequency_hz=frequency_hz,
            ac_phase_rad=ac_phase_rad,
            ac_phase_turns=ac_phase_turns,
            integral=integral,
        )


class SlaveInverseDroop(rg.Node):
    """Inverse droop of the slave: frequency and voltage deviations set the current reference."""

    def __init__(
        self,
        *,
        dt: float = NODE_DT,
        v_nom: float = V_NOM,
        i_lim: float = I_LIM,
    ) -> None:
        self.dt = dt
        self.v_nom = v_nom
        self.i_lim = i_lim

    class Inputs(rg.NodeInputs):
        lcl1_v_abc: np.ndarray = rg.src(lambda: Lcl1.State.v_abc)
        frequency_hz: float = rg.src(SlavePLL.State.frequency_hz)

    class State(rg.NodeState):
        i_ref_dq0: np.ndarray = rg.var(init=zero_abc)
        p_filter: float = rg.var(init=0.0)
        p_previous: float = rg.var(init=0.0)
        q_filter: float = rg.var(init=0.0)
        q_previous: float = rg.var(init=0.0)

    def update(self, inputs: Inputs, prev_state: State) -> State:
        v_inst = inst_rms(inputs.lcl1_v_abc)
        if v_inst <= 150.0:
            return self.State(
                i_ref_dq0=zero_abc(),
                p_filter=prev_state.p_filter,
                p_previous=prev_state.p_previous,
                q_filter=prev_state.q_filter,
                q_previous=prev_state.q_previous,
            )

        p_filter = pt1_update(
            value=inputs.frequency_hz - 50.0,
            integral=prev_state.p_filter,
            gain=1.0,
            tau=0.04,
            dt=self.dt,
        )
        p_output = p_filter * 40000.0 + (p_filter - prev_state.p_previous)

        q_filter = pt1_update(
            value=v_inst - self.v_nom,
            integral=prev_state.q_filter,
            gain=1.0,
            tau=0.01,
            dt=self.dt,
        )
        q_output = q_filter * 50.0 + (q_filter - prev_state.q_previous)

        active_i = p_output / v_inst
        reactive_i = q_output / v_inst
        droop = np.array(
            [
                clip(active_i / 3.0 * math.sqrt(2.0), -self.i_lim, self.i_lim),
                clip(reactive_i / 3.0 * math.sqrt(2.0), -self.i_lim, self.i_lim),
                0.0,
            ],
            dtype=float,
        )
        return self.State(
            i_ref_dq0=np.array([-droop[0], droop[1], droop[2]], dtype=float),
            p_filter=p_filter,
            p_previous=p_filter,
            q_filter=q_filter,
            q_previous=q_filter,
        )


class SlaveLcl1IPI(rg.Node):
    """Current PI loop of the slave in the frame of its PLL; its output is the modulation."""

    def __init__(self, *, dt: float = NODE_DT) -> None:
        self.dt = dt

    class Inputs(rg.NodeInputs):
        lcl1_inv_i_abc: np.ndarray = rg.src(lambda: Lcl1.State.inv_i_abc)
        cos_ac_phase: float = rg.src(SlavePLL.State.cos_ac_phase)
        sin_ac_phase: float = rg.src(SlavePLL.State.sin_ac_phase)
        i_ref_dq0: np.ndarray = rg.src(SlaveInverseDroop.State.i_ref_dq0)

    class State(rg.NodeState):
        modulation: np.ndarray = rg.var(init=zero_abc)
        integral: np.ndarray = rg.var(init=zero_abc)
        windup: np.ndarray = rg.var(init=zero_abc)

    def update(self, inputs: Inputs, prev_state: State) -> State:
        i_dq0 = abc_to_dq0_cos_sin(
            inputs.lcl1_inv_i_abc,
            inputs.cos_ac_phase,
            inputs.sin_ac_phase,
        )
        modulation_dq0, integral, windup = pi_update(
            setpoint=inputs.i_ref_dq0,
            measured=i_dq0,
            integral=prev_state.integral,
            windup=prev_state.windup,
            kp=0.005,
            ki=200.0,
            limits=(-1.0, 1.0),
            dt=self.dt,
        )
        modulation = np.clip(
            dq0_to_abc_cos_sin(modulation_dq0, inputs.cos_ac_phase, inputs.sin_ac_phase),
            -1.0,
            1.0,
        )
        return self.State(modulation=modulation, integral=integral, windup=windup)


# ---------------------------------------------------------------------------
# 4. Logging
# ---------------------------------------------------------------------------
# One logged tick: time (s), LCL1 phase A, B, C voltages (V), load resistance (ohm),
# droop frequency (Hz).
Sample = tuple[float, float, float, float, float, float]


class Logger(rg.Node):
    """Records the LCL1 capacitor voltages, load resistance and droop frequency."""

    class Inputs(rg.NodeInputs):
        time_s: float = rg.src(rg.Clock.time)
        lcl1_v_abc: np.ndarray = rg.src(Lcl1.State.v_abc)
        resistance: float = rg.src(ResistanceScenario.State.resistance)
        frequency_hz: float = rg.src(MasterDroop.State.frequency_hz)

    class State(rg.NodeState):
        samples: list[Sample] = rg.var(init=list)

    def update(self, inputs: Inputs, prev_state: State) -> State:
        sample: Sample = (
            inputs.time_s,
            float(inputs.lcl1_v_abc[0]),
            float(inputs.lcl1_v_abc[1]),
            float(inputs.lcl1_v_abc[2]),
            inputs.resistance,
            inputs.frequency_hz,
        )
        prev_state.samples.append(sample)
        return self.State(samples=prev_state.samples)


def build_system(*, steps: int = DEFAULT_STEPS) -> rg.PhasedReactiveSystem:
    """Wire the electrical network, controllers and logger into one tick."""
    # 1. Inverters and LCL filters
    inverter1 = Inverter1()
    inverter2 = Inverter2()
    lc1 = Lc1()
    lcl1 = Lcl1()
    # 2. Network and load
    lc2 = Lc2()
    resistance = ResistanceScenario(
        first_switch_tick=steps // 3,
        second_switch_tick=2 * steps // 3,
    )
    rl1 = Rl1()
    electrical = rg.ODESystem(
        nodes=(lc1, lcl1, lc2, rl1),
        dt=ELECTRICAL_DT,
        backend="casadi",
        method="cvodes",
        options={"abstol": 1e-9, "reltol": 1e-8},
    )
    # 3. Droop control
    master_droop = MasterDroop()
    master_lc1_v_pi = MasterLc1VPI()
    master_lc1_i_pi = MasterLc1IPI()
    slave_pll = SlavePLL()
    slave_inverse_droop = SlaveInverseDroop()
    slave_lcl1_i_pi = SlaveLcl1IPI()
    # 4. Logging
    logger = Logger()

    # Phases and guards
    return rg.PhasedReactiveSystem(
        phases=[
            rg.Phase(
                "control",
                nodes=(
                    master_droop,
                    master_lc1_v_pi,
                    master_lc1_i_pi,
                    slave_pll,
                    slave_inverse_droop,
                    slave_lcl1_i_pi,
                ),
                transitions=(rg.Goto("inverters"),),
                is_initial=True,
            ),
            rg.Phase("inverters", nodes=(inverter1, inverter2), transitions=(rg.Goto("scenario"),)),
            rg.Phase("scenario", nodes=(resistance,), transitions=(rg.Goto("electrical"),)),
            rg.Phase("electrical", nodes=(electrical,), transitions=(rg.Goto("log"),)),
            rg.Phase("log", nodes=(logger,), transitions=(rg.Goto(rg.terminate),)),
        ],
    )


def run(system: rg.PhasedReactiveSystem, steps: int = DEFAULT_STEPS) -> list[Sample]:
    """Run the system for ``steps`` ticks and return the logged samples."""
    system.run(steps)
    return cast(list[Sample], system.read(Logger.State.samples))


def print_result(samples: list[Sample], output_dir: Path) -> None:
    """Print the droop frequency at the end of every load segment and the largest voltage."""
    print()
    print(f"steps = {len(samples)}, dt = {ELECTRICAL_DT} s")
    print("load segments:")
    start = 0
    for end in range(1, len(samples) + 1):
        if end == len(samples) or samples[end][4] != samples[start][4]:
            resistance, frequency = samples[end - 1][4], samples[end - 1][5]
            print(
                f"  ticks {start + 1:4d}-{end:4d}: R = {resistance:.0f} ohm, "
                f"droop frequency at the end = {frequency:.3f} Hz"
            )
            start = end
    peak, peak_time = max(
        (abs(voltage), sample[0]) for sample in samples for voltage in sample[1:4]
    )
    print(
        f"largest LCL1 capacitor voltage = {peak:.1f} V at t = {peak_time:.4f} s, "
        f"nominal peak = {V_NOM:.1f} V"
    )
    print(f"figure = {output_dir / 'two_inverter_static_droop.svg'}")


@dataclass(frozen=True)
class Options:
    """Run the two-inverter static droop example."""

    steps: int = DEFAULT_STEPS
    """Number of ticks."""
    output_dir: Path = Path("docs/assets/examples/two_inverter_static_droop")
    """Where the figure, the structure graph and the animation are written."""


def main() -> None:
    options = cli.parse(Options)
    system = build_system(steps=options.steps)
    console.print_compile_summary(system)
    samples = run(system, options.steps)
    figures.save_all(system, samples, options.output_dir)
    print_result(samples, options.output_dir)


if __name__ == "__main__":
    main()
