# Omnibot Waypoint Mission

An omnidirectional robot follows four waypoints under an unknown constant drift, using a drift observer to compensate and a guarded waypoint ledger to advance.

![Omnibot animation](../assets/examples/omnibot/omnibot.gif#only-light)
![Omnibot animation](../assets/examples/omnibot/omnibot-dark.gif#only-dark)

## What this example shows

The plant is a kinematic point that moves with the commanded velocity plus an unknown constant drift. An `ArrivalMonitor` raises `arrived` inside the arrival radius of the active waypoint, and the guarded phase `advance_waypoint` runs a `WaypointLedger` that owns the waypoint index and records arrival times. A `DriftObserver` estimates the drift from the motion the robot actually made, and a saturated proportional controller subtracts that estimate. The same mission without compensation stops where the controller balances the drift, outside the arrival radius of waypoint 1. The example exercises a guarded branch, a supervisor node, and an observer that feeds a controller.

## Where it comes from

- R. Siegwart, I. R. Nourbakhsh, D. Scaramuzza, "Introduction to Autonomous Mobile Robots", 2nd ed., MIT Press, 2011, ISBN 9780262015356. [https://openlibrary.org/isbn/9780262015356](https://openlibrary.org/isbn/9780262015356) - the kinematic model of an omnidirectional mobile robot as a point with a directly commanded velocity.
- The drift observer, the waypoint mission, the controller, the gains, the waypoints, the arrival radius and the observer filter gain are written for this example.

## Structure

![Phase graph of the omnibot](../assets/examples/omnibot/omnibot_graph.svg#only-light)
![Phase graph of the omnibot](../assets/examples/omnibot/omnibot_graph-dark.svg#only-dark)

Every tick runs `ArrivalMonitor` and `DriftObserver` in `sense`, optionally enters `advance_waypoint` for the ledger, then runs `control`, `plant` and `log`. All 13 compile checks are verified.

| Phase | Nodes | What happens |
| --- | --- | --- |
| `sense` | `ArrivalMonitor`, `DriftObserver` | Measures the distance to the active waypoint, raises `arrived`, and updates the drift estimate. |
| `advance_waypoint` | `WaypointLedger` | Records the arrival and moves the waypoint index on. |
| `control` | `Controller` | Computes the saturated proportional command minus the drift estimate. |
| `plant` | `ODESystem(OmnibotODE)` | Integrates the position with the command plus the drift. |
| `log` | `Logger` | Appends one sample per tick. |

| Guard | Condition | Next phase |
| --- | --- | --- |
| `arrived` | `rg.V(monitor.State.arrived)` | `advance_waypoint` |
| `en-route` | else, `~arrived` | `control` |

## Steps

### 1. Plant

`OmnibotODE` is a kinematic point with position \(p = (x, y)\), command \(u = (u_x, u_y)\) and constant drift \(d\):

\[
\dot{p} = u + d.
\]

It is an `rg.ODENode` inside `rg.ODESystem(nodes=(robot,), dt=DT, backend="casadi", method="cvodes")` with `DT = "0.02"` s and reads `Controller.State.command`.

### 2. Supervisor and controller

All discrete nodes run at `CONTROL_DT = "0.02"` s. `ArrivalMonitor` computes the distance \(\|p - w_{k}\|_2\) to the active waypoint \(w_{k}\) and sets `arrived` when the distance is below `WAYPOINT_RADIUS = 0.15` m and the mission is not complete. `WaypointLedger` owns `index`, `complete` and `arrivals`: in `advance_waypoint` it appends `(index, time)`, sets `index = min(index + 1, last)`, and marks the mission complete when the previous index had reached `last`.

`DriftObserver` measures the drift over one tick from the displacement and the previous command, then filters it with gain 0.03 (`OBSERVER_GAIN`):

\[
m_{k} = \frac{p_{k} - p_{k-1}}{\mathrm{DT}}, \qquad
\hat{d}_{k} = \hat{d}_{k-1} + 0.03\left(m_{k} - u_{k-1} - \hat{d}_{k-1}\right).
\]

With `compensate=False` the observer publishes a zero estimate. `Controller` computes the saturated proportional law with gain 1.2 s⁻¹ (`GAIN`) and bound 1.0 m/s (`U_MAX`):

\[
u = \operatorname{sat}_{\|u\| \le 1.0}\!\left(1.2\,(w_{k} - p) - \hat{d}\right),
\]

where the saturation scales the vector to norm 1.0 m/s when its norm exceeds the bound.

### 3. Scenario

The robot starts at the origin \(p = (0, 0)\) m under a constant unknown drift \(d = (0.22, -0.16)\) m/s and must visit four waypoints in order. The default run lasts 1000 ticks (20 s).

| Part | Value |
| --- | --- |
| Initial position | `(0.0, 0.0)` m |
| Constant drift | `(0.22, -0.16)` m/s |
| Waypoints (in order) | 1: `(4.0, 0.6)` m, 2: `(5.2, 3.0)` m, 3: `(2.2, 3.8)` m, 4: `(0.4, 2.2)` m |
| Default run | 1000 ticks (20 s) |

### 4. Logging

`Logger` reads `rg.Clock.tick`, `rg.Clock.time`, the position, the command, the waypoint index, `arrived`, the distance and the drift estimate, and appends one sample per tick.

## Result

What was run: the default 1000-tick run (20 s of simulated time), once with and once without drift compensation, no random seed:

```bash
uv run python -m examples.robots.omnibot
```

![Omnibot result figure](../assets/examples/omnibot/omnibot.svg#only-light)
![Omnibot result figure](../assets/examples/omnibot/omnibot-dark.svg#only-dark)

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
figure = docs/assets/examples/omnibot/omnibot.svg
```

With compensation the robot visits all four waypoints, and the final drift estimate `(0.2200, -0.1600)` m/s matches the true drift `(0.22, -0.16)` m/s. Without compensation it visits none and stalls `0.226691` m from waypoint 1, outside the `0.15` m arrival radius.

## Run it

```bash
uv run python -m examples.robots.omnibot
```

| Option | Default | Meaning |
| --- | --- | --- |
| `--steps` | `1000` | Number of ticks. |
| `--output-dir` | `docs/assets/examples/omnibot` | Where the figure, the structure graph and the animation are written. |

The default run regenerates `omnibot.svg`, `omnibot_graph.svg` and `omnibot.gif`, each with a dark twin, under the output directory.

## Source code

??? example "examples/robots/omnibot.py"

    ```python
    --8<-- "examples/robots/omnibot.py"
    ```
