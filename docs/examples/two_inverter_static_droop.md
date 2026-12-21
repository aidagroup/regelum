# Two Inverter Static Droop Control

Two three-phase inverters share an AC bus and a load whose resistance steps from \(R\) to \(2R\) and back: the master forms the bus voltage with static droop, the slave follows it with a PLL and inverse droop.

![Two-inverter static droop animation](../assets/examples/two_inverter_static_droop/two_inverter_static_droop.gif#only-light)
![Two-inverter static droop animation](../assets/examples/two_inverter_static_droop/two_inverter_static_droop-dark.gif#only-dark)

## What this example shows

Two inverters feed a shared AC network and a load through output filters. The master inverter is voltage-forming: it measures the power at its LC filter, shifts its frequency and voltage setpoints by static droop, and forms the bus with a voltage loop and a current loop. The slave synchronizes to its own capacitor voltage with a phase-locked loop (PLL) and injects current by an inverse droop law. A scenario node switches the load resistance from \(R\) to \(2R\) and back to \(R\). The example exercises several `rg.ODENode` filters integrated together in one `rg.ODESystem`, a control phase of six nodes ordered by their declared reads, and logging of vector-valued electrical state.

## Where it comes from

- S. Heid, D. Weber, H. Bode, E. Hüllermeier, O. Wallscheid, "OMG: A Scalable and Flexible Simulation and Testing Environment Toolbox for Intelligent Microgrid Control", *Journal of Open Source Software*, 5(54), 2435, 2020. [DOI 10.21105/joss.02435](https://doi.org/10.21105/joss.02435) - the OpenModelica Microgrid Gym toolbox whose example this one follows in layout and control split.
- OpenModelica Microgrid Gym, "Two Inverter Static Droop Control". [example page](https://upb-lea.github.io/openmodelica-microgrid-gym/parts/user_guide/examples/two_inverter_static_droop_control.html) - the network of two inverters (master filter `lc1`, slave filter `lcl1`, shared load) and the split into a voltage-forming master with direct droop and a current-injecting slave with inverse droop.
- The ODE equations in Regelum, the PI, PLL and inverse-droop gains, the time steps and the \(R \to 2R \to R\) scenario are written for this example. It is not a line-by-line port of the OpenModelica model, and its output is not compared with that toolbox.

## Structure

![Phase graph of the two-inverter microgrid](../assets/examples/two_inverter_static_droop/two_inverter_static_droop_graph.svg#only-light)
![Phase graph of the two-inverter microgrid](../assets/examples/two_inverter_static_droop/two_inverter_static_droop_graph-dark.svg#only-dark)

Every tick runs the controllers in `control`, converts their modulation to inverter voltages in `inverters`, sets the load resistance in `scenario`, integrates the filters and the load in `electrical`, and logs in `log`. All 13 compile checks are verified.

| Phase | Nodes | What happens |
| --- | --- | --- |
| `control` | `MasterDroop`, `MasterLc1VPI`, `MasterLc1IPI`, `SlavePLL`, `SlaveInverseDroop`, `SlaveLcl1IPI` | Computes the master and the slave modulation from the measured filter voltages and currents. |
| `inverters` | `Inverter1`, `Inverter2` | Turns each modulation into a three-phase voltage. |
| `scenario` | `ResistanceScenario` | Publishes the load resistance of the tick: \(R\), then \(2R\), then \(R\). |
| `electrical` | `ODESystem(Lc1, Lcl1, Lc2, Rl1)` | Integrates the coupled filter and load equations over one tick of \(5 \cdot 10^{-5}\) s. |
| `log` | `Logger` | Appends one sample per tick. |

## Steps

Every electrical quantity below is a three-phase vector in the \(abc\) frame. All filter branches share the inductance \(L = 10^{-3}\) H and the capacitance \(C = 10^{-5}\) F.

### 1. Inverters and LCL filters

Each inverter is a gain on its modulation \(m\), with the DC link voltage \(V_{\mathrm{dc}} = 1000\) V. `Inverter1` reads the master modulation and `Inverter2` the slave modulation:

\[
u_1 = m_1\,\frac{V_{\mathrm{dc}}}{2}, \qquad u_2 = m_2\,\frac{V_{\mathrm{dc}}}{2}.
\]

`Lc1` is the LC filter of the master. Its capacitor voltage \(v_1\) is the AC bus, and \(i_1\) is its inductor current:

\[
C\,\dot v_1 = i_1 + i_{2b} - i_3, \qquad L\,\dot{i}_1 = u_1 - v_1.
\]

`Lcl1` is the LCL filter of the slave, with capacitor voltage \(v_2\), inverter-side current \(i_2\) and bus-side current \(i_{2b}\):

\[
C\,\dot v_2 = i_2 - i_{2b}, \qquad L\,\dot{i}_2 = u_2 - v_2, \qquad L\,\dot{i}_{2b} = v_2 - v_1.
\]

### 2. Network and load

`Lc2` is the LC branch between the bus and the load, with capacitor voltage \(v_3\) and inductor current \(i_3\). `Rl1` is the load, an inductance in series with the switched resistance \(R_t\), carrying the current \(i_L\):

\[
C\,\dot v_3 = i_3 - i_L, \qquad L\,\dot{i}_3 = v_1 - v_3, \qquad L\,\dot{i}_L = v_3 - R_t\,i_L.
\]

`ResistanceScenario` sets \(R_t = R = 20\ \Omega\) on the first third of the ticks, \(2R = 40\ \Omega\) on the second third and \(20\ \Omega\) on the last third. The four ODE nodes are integrated together by one `rg.ODESystem` with CasADi `cvodes` at `ELECTRICAL_DT = "0.00005"` s.

### 3. Droop control

The six control nodes run every \(\Delta t = 5 \cdot 10^{-5}\) s with the nominal frequency \(f_{\mathrm{nom}} = 50\) Hz and the nominal peak voltage \(V_{\mathrm{nom}} = 230\sqrt{2}\) V. The frame transforms, the filter step and the PI step they share are plain functions in `three_phase.py`.

**Master droop.** `MasterDroop` measures the active and the reactive power at `Lc1`,

\[
P = -v_1^{\mathsf T} i_1,
\qquad
Q = \frac{1}{\sqrt{3}}
\begin{bmatrix} v_{1b} - v_{1c} & v_{1c} - v_{1a} & v_{1a} - v_{1b} \end{bmatrix}
i_1,
\]

passes them through first-order filters and adds the results to the nominal setpoints:

\[
p_f \leftarrow p_f + \frac{P/40000 - p_f}{0.005}\,\Delta t,
\qquad
q_f \leftarrow q_f + \frac{Q/1000 - q_f}{0.002}\,\Delta t,
\qquad
f^\star = f_{\mathrm{nom}} + p_f,
\qquad
V^\star = V_{\mathrm{nom}} + q_f.
\]

With this sign of \(P\), a heavier load lowers \(f^\star\). The node also advances the AC phase by \(f^\star \Delta t\) turns.

**Master voltage and current loops.** `MasterLc1VPI` transforms \(v_1\) to the \(dq0\) frame at the master phase and tracks the setpoint \((V^\star, 0, 0)\) with a PI controller (\(k_p = 0.025\), \(k_i = 60\)); its output, limited to \(\pm 30\) A, is the current reference. `MasterLc1IPI` tracks that reference on \(i_1\) with a second PI controller (\(k_p = 0.012\), \(k_i = 90\)), limits the modulation to \([-1, 1]\) and transforms it back to \(abc\). With the error \(e\), the integral \(z\) and the anti-windup term \(w\), one step of the shared `pi_update` is

\[
z \leftarrow z + (k_i e + w)\,\Delta t, \qquad
r = k_p e + z, \qquad
u = \operatorname{clip}(r,\ u_{\min},\ u_{\max}), \qquad
w \leftarrow r - u.
\]

**Slave PLL.** `SlavePLL` normalizes \(v_2\), converts it to the \(\alpha\beta\) frame and compares it with its own phase \(\theta\):

\[
\delta = v_\beta \cos\theta - v_\alpha \sin\theta, \qquad
z \leftarrow z + 200\,\delta\,\Delta t, \qquad
f = f_{\mathrm{nom}} + 10\,\delta + z.
\]

It advances its phase by \(f\,\Delta t\) turns.

**Slave inverse droop.** `SlaveInverseDroop` reads the PLL frequency \(f\) and the RMS value \(V_{\mathrm{rms}} = \lVert v_2 \rVert / \sqrt{3}\). While \(V_{\mathrm{rms}} \le 150\) V it requests zero current. Above that, it filters the two deviations,

\[
p_f \leftarrow p_f + \frac{(f - f_{\mathrm{nom}}) - p_f}{0.04}\,\Delta t,
\qquad
q_f \leftarrow q_f + \frac{(V_{\mathrm{rms}} - V_{\mathrm{nom}}) - q_f}{0.01}\,\Delta t,
\]

and turns them into a current reference in the \(dq0\) frame, where \(p_f^{-}\) and \(q_f^{-}\) are the filter values of the previous tick:

\[
p_{\mathrm{out}} = 40000\,p_f + (p_f - p_f^{-}), \qquad
q_{\mathrm{out}} = 50\,q_f + (q_f - q_f^{-}),
\]

\[
i_d^\star = -\operatorname{clip}\!\left(\frac{\sqrt{2}}{3}\,\frac{p_{\mathrm{out}}}{V_{\mathrm{rms}}},\ -30,\ 30\right), \qquad
i_q^\star = \operatorname{clip}\!\left(\frac{\sqrt{2}}{3}\,\frac{q_{\mathrm{out}}}{V_{\mathrm{rms}}},\ -30,\ 30\right), \qquad
i_0^\star = 0.
\]

`SlaveLcl1IPI` tracks that reference on \(i_2\) in the frame of the PLL with a PI controller (\(k_p = 0.005\), \(k_i = 200\)) and limits the slave modulation to \([-1, 1]\).

### 4. Logging

`Logger` appends one sample per tick: the time, the three components of \(v_2\) (the `Lcl1` capacitor voltage), the load resistance and the master droop frequency \(f^\star\).

## Result

What was run: the default 2000-tick run (0.1 s of simulated time), no random seed:

```bash
uv run python -m examples.two_inverter_static_droop.two_inverter_static_droop
```

![Two-inverter static droop run](../assets/examples/two_inverter_static_droop/two_inverter_static_droop.svg#only-light)
![Two-inverter static droop run](../assets/examples/two_inverter_static_droop/two_inverter_static_droop-dark.svg#only-dark)

```text
compile_ok = True, verified = True
phase schedules: control=('MasterDroop', 'MasterLc1VPI', 'MasterLc1IPI', 'SlavePLL', 'SlaveInverseDroop', 'SlaveLcl1IPI') | inverters=('Inverter1', 'Inverter2') | scenario=('ResistanceScenario',) | electrical=('ODESystem',) | log=('Logger',)

steps = 2000, dt = 0.00005 s
load segments:
  ticks    1- 666: R = 20 ohm, droop frequency at the end = 49.826 Hz
  ticks  667-1333: R = 40 ohm, droop frequency at the end = 49.948 Hz
  ticks 1334-2000: R = 20 ohm, droop frequency at the end = 49.873 Hz
largest LCL1 capacitor voltage = 390.2 V at t = 0.0340 s, nominal peak = 325.3 V
figure = docs/assets/examples/two_inverter_static_droop/two_inverter_static_droop.svg
```

The capacitor voltage settles into a three-phase sine within the first cycle. Each load step disturbs it for a few milliseconds; the largest value, `390.2` V at \(t = 0.0340\) s, follows the step to \(2R\) and exceeds the nominal peak of `325.3` V. Under the load \(R = 20\ \Omega\) the droop frequency sags to `49.826` Hz. With the lighter load \(2R\) it recovers to `49.948` Hz, and it falls again, to `49.873` Hz, when the load returns to \(R\).

## Run it

```bash
uv run python -m examples.two_inverter_static_droop.two_inverter_static_droop
```

| Option | Default | Meaning |
| --- | --- | --- |
| `--steps` | `2000` | Number of ticks; the two load switches are at one third and two thirds of the ticks. |
| `--output-dir` | `docs/assets/examples/two_inverter_static_droop` | Where the figure, the structure graph and the animation are written. |

The default run regenerates `two_inverter_static_droop.svg`, `two_inverter_static_droop_graph.svg` and `two_inverter_static_droop.gif`, each with a dark twin, under the output directory.

## Source code

??? example "examples/two_inverter_static_droop/two_inverter_static_droop.py"

    ```python
    --8<-- "examples/two_inverter_static_droop/two_inverter_static_droop.py"
    ```

??? example "examples/two_inverter_static_droop/three_phase.py"

    ```python
    --8<-- "examples/two_inverter_static_droop/three_phase.py"
    ```
