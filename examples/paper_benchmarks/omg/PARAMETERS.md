# Parameter and implementation correspondence

Reference: OpenModelica Microgrid Gym (OMG), commit
`a81e522594c4048aa63ae0cfdc2ea4682ca98307`, example
`examples/two_inverter_static_droop_control.py`, network `net/net.yaml`,
shipped FMU `omg_grid/grid.network.fmu` (OpenModelica
`1.17.0~dev-48-g8f139b3`, built 2020-10-30).

Regelum side: read-only copy of `examples/two_inverter_static_droop/standalone.py`
from the git tag `v0.5.0` stored at
`vendor/regelum_v0.5.0/standalone.py`, executed with `regelum==0.5.0`.

The comparison uses the OMG reference scenario: 6000 steps, `dt = 5e-5 s`,
horizon 0.3 s, load resistance 20 Ohm switching to 40 Ohm at `t = 0.2 s`.
The Regelum system is instantiated with the same scenario in `regelum_worker.py`.
No library code was edited.

## Plant and network

| Quantity | OMG / Modelica | Regelum v0.5.0 | Value (OMG / Regelum) | Match |
|---|---|---|---|---|
| Topology | `Grids/Network.mo`: `inverter1 -> lc1 (LC) -> bus <- lcl1 (LCL) <- inverter2`; bus `-> lc2 (LC) -> rl1 (RL)` | `Lc1`, `Lcl1`, `Lc2`, `Rl1`; same connections through `dstate` inputs | same | yes |
| Master filter inductance | `Filter/IdealFilter/LC.mo`: `L1,L2,L3 = 0.001` | `Lc1(inductance=0.001)` | 1e-3 H / 1e-3 H | yes |
| Master filter capacitance | `LC.mo`: `C1,C2,C3 = 1e-5` | `Lc1(capacitance=1e-5)` | 1e-5 F / 1e-5 F | yes |
| Slave LCL inverter-side inductance | `LCL.mo`: `L1,L2,L3 = 0.001` | `Lcl1(inductance=0.001)` (`inv_i_abc`) | 1e-3 H / 1e-3 H | yes |
| Slave LCL bus-side inductance | `LCL.mo`: `L4,L5,L6 = 0.001` | same `Lcl1.inductance` (`bus_i_abc`) | 1e-3 H / 1e-3 H | yes |
| Slave LCL capacitance | `LCL.mo`: `C1,C2,C3 = 1e-5` | `Lcl1(capacitance=1e-5)` | 1e-5 F / 1e-5 F | yes |
| Load-side filter inductance | `LC.mo` (`lc2`): `L1,L2,L3 = 0.001` | `Lc2(inductance=0.001)` | 1e-3 H / 1e-3 H | yes |
| Load-side filter capacitance | `LC.mo` (`lc2`): `C1,C2,C3 = 1e-5` | `Lc2(capacitance=1e-5)` | 1e-5 F / 1e-5 F | yes |
| Load inductance | `Loads/RL.mo`: `L1,L2,L3 = 0.001`; also set in `model_params` | `Rl1(inductance=0.001)` | 1e-3 H / 1e-3 H | yes |
| Load resistance | `RL.mo`: `R1,R2,R3 = 20`; `model_params` sets all phases via `load_step(t, gain=20)` | `ResistanceScenario(base_resistance=20)` | 20 Ohm -> 40 Ohm | yes after schedule alignment |
| Load schedule | `load_step`: `20 if t < 0.2 else 40` evaluated on accumulated `sim_time_interval[0]` | `ResistanceScenario(first_switch_tick=4001, second_switch_tick=6001)` | OMG effective switch tick 4001 (0.20005 s) | yes, adjusted (see below) |
| Inverter DC scaling / gain | `Inverter.mo` text has `Gain(k=v_DC)`; the **shipped FMU** reports `inverter1.v_DC=1000`, `inverter2.v_DC=1000`, and effective `inverter1.gain1.k=inverter2.gain1.k=500.0` | `Inverter1(v_dc=1000)`, `Inverter2(v_dc=1000)` with `gain = 0.5*v_dc` | effective gain 500 V / 500 V | yes (against shipped FMU) |
| Initial plant states | FMU start values all 0 | `v_abc=0`, `i_abc=0`, `Lcl1.v/inv_i/bus_i=0`, `Rl1.i=0` | all zero | yes |
| Phase ordering | phase 1 = `pin1`/`inductor1`/`capacitor1`; phase 2 = pin2/2/2; phase 3 = pin3/3/3 | index 0,1,2 of `*_abc` | same | yes |

Note on the inverter gain: the shipped `grid.network.fmu` is the actual reference
binary used by OMG. Its `inverter*.gain1.k` is 500 (0.5 * `v_DC`), although the
current Modelica text `omg_grid/Inverters/Inverter.mo` writes `k = v_DC` with
default 1000. The FMU was not rebuilt; the comparison is against the shipped
binary, and Regelum's default inverter node (`gain = 0.5 * v_dc = 500`) matches
its effective gain without modification.

## Controllers

| Quantity | OMG | Regelum | Value | Match |
|---|---|---|---|---|
| Sampling time | `net.ts = 0.5e-4`; controllers called with `ts_sim=delta_t`, `ts_ctrl=None` -> `ts=5e-5`, undersampling 1 | controller `update` uses `dt=0.5e-4`; `ODESystem(dt="0.00005")`; `base_dt` auto = 5e-5 | 5e-5 s | yes |
| Master P droop | `DroopParams(40000.0, 0.005, 50)` -> PT1 gain `1/40000`, `tau=0.005`, output `+50` | `MasterDroop`: `pt1_update(gain=1/40000, tau=0.005)`, `frequency_hz = p_filter + 50` | 40000 W/Hz, tau 5 ms | yes |
| Master Q droop | `DroopParams(1000.0, 0.002, v_nom)` -> PT1 gain `1/1000`, `tau=0.002`, output `+v_nom` | `pt1_update(gain=1/1000, tau=0.002)`, `voltage_setpoint_v = q_filter + v_nom` | 1000 VAR/V, tau 2 ms | yes |
| Master droop inputs | `lc1.inductor{1..3}.i`, `lc1.capacitor{1..3}.v`; `instPow = -(v·i)`, `instQ = -inst_reactive(v,i)` | `Lc1.i_abc`, `Lc1.v_abc`; identical `inst_power`/`inst_reactive` | same | yes |
| Master voltage PI | `PI_params(kP=0.025, kI=60, limits=(-i_lim, i_lim))`, `i_lim=30`, `kB=1`; input error `[v_set,0,0] - dq0(v_lc1)` | `MasterLc1VPI`: `kp=0.025, ki=60, limits=(-30,30)`, `kb=1`; same setpoint/transform | same | yes |
| Master current PI | `PI_params(kP=0.012, kI=90, limits=(-1,1))`; input `i_ref_dq0 - dq0(i_lc1)`; feedforward current estimate is zero (no observer) | `MasterLc1IPI`: `kp=0.012, ki=90, limits=(-1,1)`; no feedforward | same | yes |
| Master modulation clipping | current PI dq0 limits `±1`; `Controller.prepare` also clips final abc action to `[-1,1]` | dq0 PI limits `±1`; `clip(dq0_to_abc(...), -1, 1)` | same | yes |
| Master DDS / phase update | `DDS`: `integral += ts*freq`, wrap `>1` by `-1`, angle `2*pi*integral`; phase updated before voltage/current transforms | `MasterDroop`: `advance_phase_turns(turns, freq, dt)`, same wrap, `ac_phase_rad = turns*2*pi`; used by V/I PI | same | yes |
| Slave PLL | `PLLParams(kP=10, kI=200, limits=None, f_nom=50, theta_0=0)`; `normalise_abc`, `dphi = alpha_beta[1]*cos - alpha_beta[0]*sin`; PI with `integral += kI*dphi*ts`, `freq = kP*dphi + integral + 50` | `SlavePLL`: `integral += 200*dphi*dt`, `frequency_hz = 10*dphi + integral + 50`; `cos/sin` init `(1,0)`, turns 0 | same | yes |
| Slave inverse P droop | `InverseDroopParams(40000.0, delta_t, 50, tau_filt=0.04)`: input filter PT1 gain 1, tau 0.04 on `freq-50`; output `val*40000 + (val-val_prev)` (derivative `(val-val_prev)/ts * tau` with `tau=delta_t`, ratio 1) | `SlaveInverseDroop`: `pt1_update(gain=1, tau=0.04)` on `freq-50`; `p_output = p_filter*40000 + (p_filter - p_previous)` | same | yes |
| Slave inverse Q droop | `InverseDroopParams(50.0, delta_t, v_nom, tau_filt=0.01)`: PT1 gain 1, tau 0.01 on `Vinst-v_nom`; output `val*50 + diff` | `pt1_update(gain=1, tau=0.01)` on `v_inst - v_nom`; `q_output = q_filter*50 + (q_filter - q_previous)` | same | yes |
| Slave droop guard and scaling | `if Vinst > 150` (where `inst_rms = ||v||/1.732...`), else droop zero and droop filters not stepped; `droopPI = Pout/inst_rms(v)`, `droopQI = Qout/Vinst`, `droop = [PI, QI]/3*sqrt(2)`, clipped `±i_lim=30`; `idq0SP += [-droop[0], +droop[1], 0]` | `if v_inst <= 150`: returns zeros preserving filter states; same `active_i/reactive_i`, `/3*sqrt(2)`, clip `±30`, `i_ref_dq0=[-droop0, droop1, 0]` | same | yes |
| Slave current PI | `PI_params(kP=0.005, kI=200, limits=(-1,1))`; input `idq0SP - dq0_cos_sin(lcl1.inductor{1..3}.i)`; abc transform with PLL cos/sin | `SlaveLcl1IPI`: `kp=0.005, ki=200, limits=(-1,1)`; same transform on `Lcl1.inv_i_abc` | same | yes |
| Transforms and powers | `util/transforms.py`: amplitude-invariant `abc_to_dq0`, `dq0_to_abc`, `inst_power`, `inst_reactive`, `inst_rms` (`norm/1.732050807568877`) | copied equivalent functions in `standalone.py`; `inst_rms` divides by `sqrt(3)` | identical up to the last bit of the `sqrt(3)` constant | yes |
| Controller initial states | integrators/filters 0, PLL angle 0, DDS phase 0, outputs 0 | same defaults | all zero | yes |
| OMG master component extra outputs | `MasterInverter.calculate` computes `i_ref`, `v_ref`, `phase` with zero droop gains; `StaticControlAgent` does not feed them back (only `lc1` measurements are used) | no equivalent unused node | irrelevant to closed loop | yes |

## Numerical integration and logging

| Item | OMG reference | Regelum comparison | Match / note |
|---|---|---|---|
| Integrator | `scipy.integrate.solve_ivp(..., method="LSODA", jac=jac)` called once per `dt=5e-5` interval in `ModelicaEnv._simulate` | primary: `rg.ODESystem(backend="casadi", method="cvodes", options={"abstol":1e-9,"reltol":1e-8})`; secondary: `backend="scipy", method="LSODA", options={"rtol":1e-3,"atol":1e-6}` | different solvers/tolerances by design; both hold controller output and load resistance constant over each 5e-5 s interval |
| Tolerances | OMG passes no tolerances -> SciPy 1.10.1 defaults `rtol=1e-3`, `atol=1e-6` | primary CVODES `abstol=1e-9, reltol=1e-8`; secondary LSODA `rtol=1e-3, atol=1e-6` | documented |
| Jacobian | FMU `fmi2GetDirectionalDerivative`, dense 24x24 | CasADi analytic Jacobian of traced RHS | equivalent RHS (all 24 states match) |
| Load resistance before integration | `model_params` evaluated at interval start `sim_time_interval[0]`, then applied over interval | scenario node runs before `electrical` phase, value applied over same interval | aligned at tick 4001 |
| Controller hold | action computed from state at `t_k`, held over `[t_k, t_{k+1}]` | control phase at tick `k` uses state at `t_k`, held over same interval | yes |
| Logging | OMG history has row `k=0..6000` at `t=k*dt`, plus controller measurements (e.g. `master.freq`, `slave.freq`) at the same row/state time | Regelum logger runs in `log` phase after electrical, records states at `t=(k+1)*dt`; worker prepends initial state at `t=0`; controller frequencies are recorded for tick `k` and assigned time `t=k*dt` | aligned; explicitly handled |

## Adjustments made in the comparison script (no library edits)

1. **Horizon/sampling alignment.** The Regelum standalone default is 2000 steps
   (0.1 s) with resistance switches at `steps//3` and `2*steps//3`. The cited OMG
   example uses `max_episode_steps=6000`, `dt=5e-5` (0.3 s) and a single switch
   `20 -> 40 Ohm` at `t=0.2 s`. `compare.py` runs Regelum for 6000 steps on the
   same 5e-5 s grid and with the single-switch schedule.
2. **Effective switch tick.** OMG increments `sim_time_interval` by `+= 5e-5`;
   after 4000 additions the accumulated time is `0.19999999999998613 < 0.2`, so
   its switch fires one tick later, at tick 4001 (`t=0.20005 s`). Regelum is
   instantiated with `first_switch_tick=4001` to match the reference trajectory;
   `second_switch_tick=6001` keeps the 40 Ohm load to the end.
3. **OMG noise disabled.** `net/net.yaml` adds Gaussian noise (`scale=0.001`) to
   the master inverter voltage/current measurements (`inv1.v_noise/i_noise`),
   making the default example non-deterministic. The comparison sets both to
   zero to isolate the deterministic model/controller discrepancy. Regelum has
   no measurement noise.
4. **Extra OMG outputs.** `lc2` capacitor voltages/inductor currents and `lcl1`
   bus-side inductor currents are added to the OMG network output list so all
   plant states can be compared; this does not change OMG dynamics.
5. **Initial sample.** Regelum's logger runs after the continuous phase; the
   worker prepends the known zero initial state at `t=0` (and initial load
   resistance 20 Ohm). Controller frequency samples are aligned at `t=tick*dt`.
6. **Inverter gain.** No gain adjustment was needed: Regelum's default
   `v_dc=1000` -> gain 500 matches the shipped OMG FMU's actual gain 500 (see
   note above).

## Solver discrepancy check

With the secondary Regelum setting (SciPy LSODA, `rtol=1e-3`, `atol=1e-6`),
which uses the same integrator method and tolerances as OMG, the two
trajectories agree to `1.8e-6` absolute maximum error over all compared
voltages/currents (relative RMS error `< 5.4e-10`). The primary CVODES setting
(`abstol=1e-9, reltol=1e-8`) is more accurate and differs from the coarser OMG
LSODA reference by up to `1.07 V` peak at the load-step transient and
`0.085 V` RMS on the master capacitor voltage (`3.7e-4` relative RMS); that
residual is solver-tolerance error of the OMG reference, not a model/parameter
mismatch. Frequency and load-resistance errors are correspondingly small
(`R_load` exactly matches; master frequency RMS error `9.9e-6 Hz`, slave
`2.7e-3 Hz`).
