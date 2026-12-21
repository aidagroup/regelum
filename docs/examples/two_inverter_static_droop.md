# Two Inverter Static Droop Control

A three-phase microgrid with a master voltage-forming inverter on a static direct droop controller and a slave PLL-based inverse droop inverter, sharing an AC bus and a switched load resistance.

![Two-inverter static droop animation](../assets/examples/two_inverter_static_droop/two_inverter_static_droop.gif#only-light)
![Two-inverter static droop animation](../assets/examples/two_inverter_static_droop/two_inverter_static_droop-dark.gif#only-dark)

## What this example shows

Two inverters feed a shared AC network and load through filters. The master inverter is voltage-forming: it measures the power at its LC filter, shifts its frequency and voltage setpoints by filtered static droop, and forms the bus through voltage and current PI loops. The slave synchronizes to its local capacitor voltage with a PLL and injects current by an inverse droop law. A discrete scenario switches the load resistance from \(R\) to \(2R\) and back to \(R\). The example exercises continuous `rg.ODENode` dynamics in an `rg.ODESystem` with CasADi `cvodes`, a multi-node discrete control phase scheduled from declared reads, and logging of vector-valued electrical state.

## Where it comes from

- S. Heid, D. Weber, H. Bode, E. Hüllermeier, O. Wallscheid, "OMG: A Scalable and Flexible Simulation and Testing Environment Toolbox for Intelligent Microgrid Control", *Journal of Open Source Software*, 2020. [DOI 10.21105/joss.02435](https://doi.org/10.21105/joss.02435) - the OpenModelica Microgrid Gym toolbox whose example this one follows in layout and control split.
- OpenModelica Microgrid Gym, "Two Inverter Static Droop Control". [example page](https://upb-lea.github.io/openmodelica-microgrid-gym/parts/user_guide/examples/two_inverter_static_droop_control.html) - the two-inverter network schematic (master `lc1` filter, slave `lcl1` filter, shared load) and the split into a voltage-forming master with direct droop and a current-injecting slave with inverse droop.
- Written for this example: the Regelum ODE equations, the PI, PLL and inverse-droop gains, the time steps, and the \(R \to 2R \to R\) resistance scenario. This is not a line-by-line port of the OpenModelica model.

## Structure

![Phase graph of the two-inverter microgrid](../assets/examples/two_inverter_static_droop/two_inverter_static_droop_graph.svg#only-light)
![Phase graph of the two-inverter microgrid](../assets/examples/two_inverter_static_droop/two_inverter_static_droop_graph-dark.svg#only-dark)

One tick updates the discrete controllers, converts modulation to inverter voltages, samples the load resistance, integrates the electrical ODEs, and logs. All transitions are unconditional `Goto` transitions; in schedule order:

| Phase | Nodes | What happens |
| --- | --- | --- |
| `control` | `MasterDroop`, `MasterLc1VPI`, `MasterLc1IPI`, `SlavePLL`, `SlaveInverseDroop`, `SlaveLcl1IPI` | Computes the master and slave modulation from the measured capacitor voltages and currents. |
| `inverters` | `Inverter1`, `Inverter2` | Turns each inverter's modulation into three-phase voltage \(v_{abc} = m_{abc} V_{\mathrm{dc}}/2\). |
| `scenario` | `ResistanceScenario` | Publishes the load resistance of the tick: \(R\), then \(2R\), then \(R\). |
| `electrical` | `ODESystem(Lc1, Lcl1, Lc2, Rl1)` | Integrates the coupled LC/LCL/load differential equations with CasADi `cvodes`. |
| `log` | `Logger` | Records time, LCL1 capacitor voltages, load resistance and droop frequency. |

The compiler reports `compile_ok = True, verified = True`; the control phase schedule is resolved from the reads of its six nodes, and the phase graph is acyclic so every tick terminates.

## Steps

### 1. Inverters and LCL filters

Each inverter is a gain on its modulation: `Inverter1` receives the master modulation and `Inverter2` the slave modulation, both with \(V_{\mathrm{dc}} = 1000\) V:

\[
v_{abc} = m_{abc}\,\frac{V_{\mathrm{dc}}}{2}.
\]

The master filter `Lc1` has inductance \(L = 10^{-3}\) H and capacitance \(C = 10^{-5}\) F and stores \(v_{abc}\) and \(i_{abc}\):

\[
\dot v_{abc} = \frac{i_{abc} + i_{bus} - i_{c2}}{C},
\qquad
\dot i_{abc} = \frac{v_{\mathrm{inv},abc} - v_{abc}}{L},
\]

where \(i_{bus}\) is the `Lcl1` bus current and \(i_{c2}\) is the `Lc2` inductor current.

The slave branch `Lcl1` is an LCL filter with the same \(L\) and \(C\); its capacitor voltage \(v_{abc}\) is the signal the PLL and inverse droop read:

\[
\dot v_{abc} = \frac{i_{\mathrm{inv}} - i_{bus}}{C}, \quad
\dot i_{\mathrm{inv},abc} = \frac{v_{\mathrm{inv},abc} - v_{abc}}{L}, \quad
\dot i_{\mathrm{bus},abc} = \frac{v_{abc} - v_{\mathrm{bus},abc}}{L}.
\]

### 2. Network/load

`Lc2` is the load-side LC branch and `Rl1` is the load RL branch with the switched resistance \(R_t\):

\[
\dot v_{abc} = \frac{i_{abc} - i_{RL,abc}}{C}, \quad
\dot i_{abc} = \frac{v_{\mathrm{bus},abc} - v_{abc}}{L},
\qquad
\dot i_{RL,abc} = \frac{v_{Lc2,abc} - R_t i_{RL,abc}}{L}.
\]

`ResistanceScenario` sets \(R_t = 20\) \(\Omega\) on the first third of the ticks, \(2R = 40\) \(\Omega\) on the second third, and \(20\) \(\Omega\) on the last third (switch ticks `steps // 3` and `2 * steps // 3`, i.e. 666 and 1333 for 2000 steps). The four ODE nodes are integrated together in one `rg.ODESystem` at `dt = 0.00005` s with `abstol = 1e-9` and `reltol = 1e-8`.

### 3. Droop control

The discrete nodes use \(\Delta t = 5 \cdot 10^{-5}\) s and nominal values \(f_{\mathrm{nom}} = 50\) Hz and \(V_{\mathrm{nom}} = 230\sqrt{2}\) V.

`MasterDroop` measures the power at `Lc1` with the code's sign convention

\[
P = -v_{abc}^{\mathsf T} i_{abc},
\qquad
Q = \frac{1}{\sqrt{3}}
\begin{bmatrix} v_b - v_c & v_c - v_a & v_a - v_b \end{bmatrix}
i_{abc},
\]

and filters them with first-order updates (`pt1_update`):

\[
p_f \leftarrow p_f + \frac{P/40000 - p_f}{0.005}\,\Delta t,
\qquad
q_f \leftarrow q_f + \frac{Q/1000 - q_f}{0.002}\,\Delta t,
\]

\[
f^\star = f_{\mathrm{nom}} + p_f,
\qquad
V^\star = V_{\mathrm{nom}} + q_f.
\]

It also advances the AC phase by \(f^\star \Delta t\), wrapped to one turn and converted to radians.

`MasterLc1VPI` transforms the measured \(v_{abc}\) to the \(dq0\) frame at that phase, tracks the setpoint \((V^\star, 0, 0)\) with a PI loop (\(k_p = 0.025\), \(k_i = 60\)) whose output is the current reference \(i^\star_{dq0}\), clipped to \(\pm 30\) A. `MasterLc1IPI` transforms the measured `Lc1` current to \(dq0\), tracks \(i^\star_{dq0}\) with a PI loop (\(k_p = 0.012\), \(k_i = 90\)), clips the modulation to \([-1, 1]\), and transforms it back to \(abc\). The shared `pi_update` step with error \(e\), setpoint minus measured, is

\[
z \leftarrow z + (k_i e + w)\Delta t, \quad
u = \operatorname{clip}(k_p e + z + u_{ff}, u_{\min}, u_{\max}), \quad
w \leftarrow (k_p e + z + u_{ff} - u).
\]

`SlavePLL` normalizes the `Lcl1` capacitor voltage, converts it to \(\alpha\beta\), computes the phase error \(d\phi = v_\beta \cos\theta - v_\alpha \sin\theta\), updates \(z \leftarrow z + 200\,d\phi\,\Delta t\), and sets its frequency estimate \(f = 10\,d\phi + z + f_{\mathrm{nom}}\). It advances the AC phase by \(f\,\Delta t\), wrapped to one turn like the master phase. `SlaveInverseDroop` returns a zero current reference while the RMS voltage \(V_{\mathrm{rms}} \le 150\) V; otherwise it filters \(f - f_{\mathrm{nom}}\) (`tau = 0.04`, gain 1) and \(V_{\mathrm{rms}} - V_{\mathrm{nom}}\) (`tau = 0.01`, gain 1), and forms

\[
p_{\mathrm{out}} = 40000\,p_f + (p_f - p_f^{-}), \qquad
q_{\mathrm{out}} = 50\,q_f + (q_f - q_f^{-}),
\]

\[
i_d^\star = -\operatorname{clip}\left(\frac{\sqrt{2}}{3}\frac{p_{\mathrm{out}}}{V_{\mathrm{rms}}}, -30, 30\right), \qquad
i_q^\star = \operatorname{clip}\left(\frac{\sqrt{2}}{3}\frac{q_{\mathrm{out}}}{V_{\mathrm{rms}}}, -30, 30\right), \qquad
i_0^\star = 0.
\]

`SlaveLcl1IPI` tracks that reference on the `Lcl1` inverter current with a PI loop (\(k_p = 0.005\), \(k_i = 200\)), clips the modulation to \([-1, 1]\), and produces the slave modulation.

### 4. Logging

`Logger` appends one `Sample` per tick in the `log` phase: time from `Clock.time`, the three `Lcl1` capacitor voltages, the active load resistance, and the master droop frequency.

## Result

What was run: the default 2000-tick run:

```bash
uv run python -m examples.two_inverter_static_droop.two_inverter_static_droop
```

![Two-inverter static droop run](../assets/examples/two_inverter_static_droop/two_inverter_static_droop.svg#only-light)
![Two-inverter static droop run](../assets/examples/two_inverter_static_droop/two_inverter_static_droop-dark.svg#only-dark)

Printed output:

```text
compile_ok = True, verified = True
phase schedules: control=('MasterDroop', 'MasterLc1VPI', 'MasterLc1IPI', 'SlavePLL', 'SlaveInverseDroop', 'SlaveLcl1IPI') | inverters=('Inverter1', 'Inverter2') | scenario=('ResistanceScenario',) | electrical=('ODESystem',) | log=('Logger',)
steps=2000
samples=2000
figures written: docs/assets/examples/two_inverter_static_droop/two_inverter_static_droop.svg, docs/assets/examples/two_inverter_static_droop/two_inverter_static_droop-dark.svg, docs/assets/examples/two_inverter_static_droop/two_inverter_static_droop_graph.svg, docs/assets/examples/two_inverter_static_droop/two_inverter_static_droop_graph-dark.svg, docs/assets/examples/two_inverter_static_droop/two_inverter_static_droop.gif, docs/assets/examples/two_inverter_static_droop/two_inverter_static_droop-dark.gif
```

The figure shows the LCL1 capacitor voltages and the load resistance over the 2000 logged ticks: the resistance holds at 20 \(\Omega\), steps to 40 \(\Omega\) for the middle third, and returns to 20 \(\Omega\). The logged samples also show the master frequency dropping below 50 Hz while the load is at 2R.

## Run it

```bash
uv run python -m examples.two_inverter_static_droop.two_inverter_static_droop
```

| Option | Default | Meaning |
| --- | --- | --- |
| `--steps` | `2000` | Number of ticks; the two load switches are at one third and two thirds of the ticks. |
| `--output-dir` | `docs/assets/examples/two_inverter_static_droop` | Directory for the figure, the structure graph and the animation. |

The default run regenerates `two_inverter_static_droop.svg` (light and dark), `two_inverter_static_droop_graph.svg` (light and dark), and `two_inverter_static_droop.gif` (light and dark) in the output directory.

## Source code

??? example "examples/two_inverter_static_droop/two_inverter_static_droop.py"

    ```python
    --8<-- "examples/two_inverter_static_droop/two_inverter_static_droop.py"
    ```
