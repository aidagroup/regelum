# Omnibot Waypoint Mission

This example drives an omnidirectional robot, modeled as a kinematic point,
through a list of waypoints under a constant unknown drift. The plant moves
with the commanded velocity plus the drift, with the command bounded in norm by
`1` m/s. Regelum models the mission as a `PhasedReactiveSystem`: the
`ArrivalMonitor` raises `arrived` inside the arrival radius of the active
waypoint, the guarded phase `advance_waypoint` runs the `WaypointLedger` that
owns the waypoint index, the `DriftObserver` estimates the drift, and the
`Controller` subtracts the estimate from a saturated proportional law toward the
active waypoint. The same mission runs with the compensation switched off; the
proportional law then stops where it balances the drift, outside the arrival
radius of waypoint 1, and the mission stalls there.

![Omnibot phase graph, waypoint paths, and signal histories](../assets/examples/robots/omnibot.svg#only-light)
![Omnibot phase graph, waypoint paths, and signal histories](../assets/examples/robots/omnibot-dark.svg#only-dark)

## Model

The plant state is the position \(p = (x, y)\), with command \(u = (u_x, u_y)\)
and constant drift \(d\):

\[
\dot{p} = u + d, \qquad \|u\|_2 \le 1.0\ \text{m/s}.
\]

The plant is an `rg.ODENode` (`OmnibotODE`) inside an `rg.ODESystem` integrated
at `dt="0.02"` with the CasADi `cvodes` backend. Every discrete node also uses
`dt="0.02"`.

The constants at the top of the file are:

| Constant | Value | Unit and meaning |
| --- | --- | --- |
| `DT` | `"0.02"` | seconds; integration step of the plant `ODESystem` and observer difference step |
| `CONTROL_DT` | `"0.02"` | seconds; step of every discrete node |
| `GAIN` | `1.2` | per second; proportional gain toward the active waypoint |
| `U_MAX` | `1.0` | metres per second; bound on the norm of the command |
| `INITIAL_POSITION` | `(0.0, 0.0)` | metres; initial position |
| `DRIFT` | `(0.22, -0.16)` | metres per second; constant drift vector \(d\) |
| `OBSERVER_GAIN` | `0.03` | dimensionless; filter gain of `DriftObserver` |
| `WAYPOINTS` | `((4.0, 0.6), (5.2, 3.0), (2.2, 3.8), (0.4, 2.2))` | metres; waypoint positions in visit order |
| `WAYPOINT_RADIUS` | `0.15` | metres; arrival radius of the active waypoint |

The `Controller` computes the saturated proportional law

\[
u = \operatorname{sat}_{\|u\| \le 1.0}\!\left(
1.2\,(w_{\text{index}} - p) - \hat d
\right),
\]

where \(w_{\text{index}}\) is the active waypoint and the saturation scales the
vector to norm `U_MAX` when its norm exceeds `U_MAX`.

The `DriftObserver` forms the drift measurement over one step from the
displacement and the previous command, then filters it with `OBSERVER_GAIN`:

\[
m_k = \frac{p_k - p_{k-1}}{\mathrm{DT}},
\qquad
\hat d_k = \hat d_{k-1} + 0.03\,(m_k - u_{k-1} - \hat d_{k-1}).
\]

It reads `OmnibotODE.State.position`, its own previous `previous_position` and
`estimate`, and `Controller.State.command`. The controller runs in the `control`
phase after `sense`, so `Controller.State.command` is the previous-tick command
when the observer runs. With `compensate=False` the observer is disabled and
returns a zero estimate while still tracking `previous_position`.

The `ArrivalMonitor` computes the distance \(\|p - w_{\text{index}}\|_2\) and
publishes `arrived` when the distance is below `WAYPOINT_RADIUS` and the
mission is not `complete`. The `WaypointLedger` owns `index`, `complete`, and
`arrivals`: on each entry to `advance_waypoint` it appends
`(index, time)` to `arrivals`, sets `index = min(index + 1, last)` with
`last = len(waypoints) - 1`, and sets `complete` when the previous `index`
reached `last`.

## Nodes

| Node | Phase | What it reads and writes |
| --- | --- | --- |
| `OmnibotODE` | `plant` | Reads `Controller.State.command`; owns and integrates `position`. |
| `ArrivalMonitor` | `sense` | Reads `OmnibotODE.State.position`, `WaypointLedger.State.index`, and `WaypointLedger.State.complete`; writes `distance` and `arrived`. |
| `DriftObserver` | `sense` | Reads `OmnibotODE.State.position`, its own `previous_position` and `estimate`, and `Controller.State.command`; writes `estimate` and `previous_position`. |
| `WaypointLedger` | `advance_waypoint` | Reads `rg.Clock.time`, its own `index`, and its own `arrivals`; writes `index`, `complete`, and `arrivals`. |
| `Controller` | `control` | Reads `OmnibotODE.State.position`, `WaypointLedger.State.index`, and `DriftObserver.State.estimate`; writes `command`. |
| `Logger` | `log` | Reads `rg.Clock.tick`, `rg.Clock.time`, `OmnibotODE.State.position`, `Controller.State.command`, `WaypointLedger.State.index`, `ArrivalMonitor.State.arrived` and `distance`, `DriftObserver.State.estimate`, and its own `history`; appends one sample to `history`. |

## Phases and guards

```text
sense (init) -+-[arrived]--> advance_waypoint --+
              +-[en-route]----------------------+--> control -> plant -> log -> terminate
```

| Guard | Condition | Target phase |
| --- | --- | --- |
| `arrived` | `rg.V(monitor.State.arrived)` | `advance_waypoint` |
| `en-route` | else branch, `~arrived` | `control` |

The guarded branch is declared in the `sense` phase:

```python
            rg.Phase(
                "sense",
                nodes=(monitor, observer),
                transitions=(
                    rg.If(rg.V(monitor.State.arrived), "advance_waypoint", name="arrived"),
                    rg.Else("control", name="en-route"),
                ),
                is_initial=True,
            ),
```

The `sense` phase runs `ArrivalMonitor` and then `DriftObserver`.
`advance_waypoint` runs only `WaypointLedger` and goes to `control`; `control`
goes to `plant`, `plant` goes to `log`, and `log` goes to `rg.terminate`.

## What the compiler verifies

```python
from examples.robots.omnibot import build_system

system = build_system(compensate=True)
print(system.compile_report.summary())
print(system.compile_report.check_counts)
```

```text
compile report: verified; checks: 13 verified, 0 not verified, 0 failed
  consistency                verified
  C-time                     verified
  continuous-phase-contract  verified
  C3:sense                   verified
  C1:sense                   verified
  C3:advance_waypoint        verified
  C1:advance_waypoint        verified
  C3:control                 verified
  C1:control                 verified
  C3:plant                   verified
  C1:plant                   verified
  C3:log                     verified
  C1:log                     verified
{'verified': 13, 'not_verified': 0, 'failed': 0}
```

The report has 13 verified checks, 0 not verified, and 0 failed.

- The guard check `C3:sense` proves that `arrived` and the else branch cover
  both valuations of the Boolean flag `arrived`; every tick enters exactly one
  of `advance_waypoint` and `control`.
- The consistency check verifies that every node name and every state path is
  unique and every input source resolves to one producer. Each state variable
  has one owner: `OmnibotODE` owns `position`, `ArrivalMonitor` owns `distance`
  and `arrived`, `DriftObserver` owns `estimate` and `previous_position`,
  `WaypointLedger` owns `index`, `complete`, and `arrivals`, `Controller` owns
  `command`, and `Logger` owns `history`.
- The phase schedule checks `C1:*` verify the within-phase read order.
  `sense` runs `('ArrivalMonitor', 'DriftObserver')`; both nodes read plant,
  ledger, or controller state from other phases or their own state, so no
  intra-phase read edge exists. Every other phase contains one node.
- The phase graph is acyclic: every path is `sense`, optionally
  `advance_waypoint`, then `control`, `plant`, `log`, and `terminate`. Every
  tick terminates.
- The continuous-phase contract verifies that every feasible guard route
  reaches the single continuous `plant` phase exactly once per tick. `C-time`
  verifies that every node step and the `ODESystem` step equal `base_dt` of
  `0.02` seconds.

## Run it

```bash
uv run python -m examples.robots.omnibot
```

```text
compile_ok = True, verified = True
phase schedules: sense=('ArrivalMonitor', 'DriftObserver') | advance_waypoint=('WaypointLedger',) | control=('Controller',) | plant=('ODESystem',) | log=('Logger',)

steps = 1000, dt = 0.02 s
waypoint arrival times with compensation:
  waypoint 1: t = 4.16 s
  waypoint 2: t = 7.68 s
  waypoint 3: t = 12.22 s
  waypoint 4: t = 15.48 s
waypoints visited with compensation = 4 / 4
waypoints visited without compensation = 0 / 4
final distance to the last waypoint with compensation = 0.000625 m
final distance to waypoint 1 without compensation = 0.226691 m
final drift estimate = (0.2200, -0.1600) m/s, true = (0.22, -0.16)
largest speed command = 1.000 m/s
figure = docs/assets/examples/robots/omnibot.svg
```

- `compile_ok = True, verified = True` states that the system compiled and all
  checks passed.
- `phase schedules` lists the resolved node order of every phase.
- `steps = 1000, dt = 0.02 s` reports the number of logged ticks and the step.
- `waypoint arrival times with compensation` lists the arrival time recorded by
  `WaypointLedger` for each of the four waypoints.
- `waypoints visited with compensation = 4 / 4` counts the ledger arrivals in
  the compensated run.
- `waypoints visited without compensation = 0 / 4` counts the ledger arrivals
  in the run with the compensation switched off, where the mission stalls
  outside waypoint 1.
- `final distance to the last waypoint with compensation` is the final logged
  distance to the active waypoint in the compensated run.
- `final distance to waypoint 1 without compensation` is the final logged
  distance to waypoint 1 in the uncompensated run, above the `0.15` m arrival
  radius.
- `final drift estimate` gives the last estimate of the compensated run beside
  the true `DRIFT` vector `(0.22, -0.16)`.
- `largest speed command` is the largest commanded velocity norm over the
  compensated run, equal to `U_MAX`.
- `figure` is the path of the saved SVG.

## Reading the figure

- The phase graph sits in the top band beside the map: `sense` starts the tick,
  the guard labels `arrived` and `en-route` select `advance_waypoint` or
  `control`, then `plant` and `log` follow to the end ring. The
  `advance_waypoint` branch uses its ribbon colour, and the verdict under the
  graph reads `13 compile checks verified`.
- The `Top view` map, in metres, shows the compensated path as a blue fading
  trajectory, pale arrow poses at the middle of each waypoint leg, and the solid
  final arrow at the end of the path. Waypoint rings are labelled `1` through `4`,
  the start is labelled `start`, the thin dark line is the uncompensated path,
  and its end is marked with an `x` and the note `stalls without compensation`.
- The branch ribbon is the first row of the signal stack: one cell per tick,
  coloured through `advance_waypoint` on ticks where `arrived` is true and
  neutral on other ticks, with a legend above it.
- The `Distance to the waypoint` panel, in metres, plots the distance to the
  active waypoint in blue for the compensated run and in dark ink for the
  uncompensated run, with a dashed reference line labelled `arrival radius` at
  `WAYPOINT_RADIUS` of `0.15` and a legend above.
- The `Drift estimate` panel, in metres per second, plots the blue `estimate, x`
  line and the violet `estimate, y` line of the compensated run against solid
  horizontal lines for the true drift components, with a legend above.
- The `Commanded velocity` panel, in metres per second, plots the blue `x` and
  violet `y` components of the compensated command over time, with a legend
  above and the time axis in seconds.

## Change it

The command-line options are:

- `--steps N` sets the number of ticks; the default is `1000`.
- `--output PATH` sets the saved figure path; the default is
  `docs/assets/examples/robots/omnibot.svg`.

`build_system(compensate=..., waypoints=..., drift=..., initial_position=...)`
and `run(compensate=..., steps=..., waypoints=..., drift=...)` accept the drift
vector, the waypoint list, and the initial position. Constants to edit at the
top of the file are `GAIN` for the proportional gain, `U_MAX` for the command
bound, `DRIFT` for the drift vector, `OBSERVER_GAIN` for the observer filter
gain, `WAYPOINTS` for the route, and `WAYPOINT_RADIUS` for the arrival radius.

??? example "Full source listing: examples/robots/omnibot.py"

    ```python
    --8<-- "examples/robots/omnibot.py"
    ```
