# Multi-Robot Position Swap

Three kinematic robots swap places across a ring; a safety monitor switches the fleet between nominal go-to-goal controllers and avoidance controllers through a guarded branch.

![Multi-robot swap animation](../assets/examples/multi_robot/multi_robot.gif#only-light)
![Multi-robot swap animation](../assets/examples/multi_robot/multi_robot-dark.gif#only-dark)

## What this example shows

`n_robots` kinematic unicycles share one `rg.ODESystem`. The robots start on a ring, facing the centre, and every robot drives to the point opposite its start, so all straight paths cross near the centre. A `SafetyMonitor` computes the smallest distance between any two robots and latches the `conflict` flag with hysteresis. While `conflict` is set, the guarded `avoid` branch runs avoidance controllers that add a push away from neighbours rotated \(60^\circ\) to the right, so the fleet passes the centre as a roundabout; otherwise the `nominal` branch runs the go-to-goal controllers. One `FleetActuator` owns the command matrix read by the plant. The example exercises a guarded branch over a whole fleet, an acyclic phase schedule, single-owner state, and a continuous phase with several ODE nodes.

## Where it comes from

- R. Siegwart, I. R. Nourbakhsh, D. Scaramuzza, "Introduction to Autonomous Mobile Robots", 2nd ed., MIT Press, 2011, ISBN 9780262015356. [https://openlibrary.org/isbn/9780262015356](https://openlibrary.org/isbn/9780262015356) - the kinematic unicycle model.
- The ring scenario, the safety monitor and its hysteresis, the avoidance push law and roundabout angle, the steering gains, the distances and the scaling table are written for this example.

## Structure

![Phase graph of the multi-robot swap](../assets/examples/multi_robot/multi_robot_graph.svg#only-light)
![Phase graph of the multi-robot swap](../assets/examples/multi_robot/multi_robot_graph-dark.svg#only-dark)

Every tick runs `SafetyMonitor` in `sense`, enters one guarded branch with the branch controllers and `FleetActuator`, then integrates the plant in `plant` and logs in `log`. All 13 compile checks are verified for each fleet size in `(2, 3, 4, 6, 8)`.

| Phase | Nodes | What happens |
| --- | --- | --- |
| `sense` | `SafetyMonitor` | Computes the smallest pairwise distance, latches `conflict` and builds the avoidance pushes. |
| `avoid` | `avoid_0` ... `avoid_{n-1}`, `FleetActuator` | Computes and publishes the avoidance commands. |
| `nominal` | `nominal_0` ... `nominal_{n-1}`, `FleetActuator` | Computes and publishes the go-to-goal commands. |
| `plant` | `ODESystem(robot_0 ... robot_{n-1})` | Integrates every unicycle with its row of the command matrix. |
| `log` | `Logger` | Appends one sample per tick. |

| Guard | Condition | Next phase |
| --- | --- | --- |
| `conflict` | `rg.V(monitor.State.conflict)` | `avoid` |
| `clear` | else, `~conflict` | `nominal` |

## Steps

### 1. Plant

Each robot \(i\) is a kinematic unicycle with pose \((x_i, y_i, \theta_i)\) and command \((v_i, \omega_i)\):

\[
\dot{x}_i = v_i\cos\theta_i, \qquad
\dot{y}_i = v_i\sin\theta_i, \qquad
\dot{\theta}_i = \omega_i,
\qquad |v_i| \le 1.0\ \mathrm{m/s}, \quad |\omega_i| \le 3.0\ \mathrm{rad/s}.
\]

`RobotODE` is instantiated once per robot and reads row `index` of `FleetActuator.State.commands`. All robots share `rg.ODESystem(nodes=tuple(robots), dt=DT, backend="casadi", method="cvodes")` with `DT = "0.02"` s.

### 2. Supervisor and controllers

All discrete nodes run every `CONTROL_DT = "0.02"` s with these constants:

| Constant | Value | Meaning |
| --- | --- | --- |
| `V_MAX` | 1.0 m/s | Speed bound \(V_{\max}\) |
| `OMEGA_MAX` | 3.0 rad/s | Turn-rate bound \(\Omega_{\max}\) |
| `GAIN_DISTANCE` | 1.0 s⁻¹ | Gain on the distance to the goal |
| `GAIN_BEARING` | 3.0 s⁻¹ | Gain on the bearing error |
| `SAFETY_DISTANCE` | 0.6 m | Minimum separation; the push weight reaches 1 at this distance |
| `TRIGGER_DISTANCE` | 1.8 m | `conflict` rises below this distance |
| `RELEASE_DISTANCE` | 2.2 m | `conflict` clears at this distance |
| `INFLUENCE_DISTANCE` | 2.2 m | Range within which a neighbour pushes |
| `AVOID_GAIN` | 1.6 | Weight of the avoidance push |
| `ROUNDABOUT_ANGLE` | \(60^\circ\) | Rotation of the push to the right |

`SafetyMonitor` computes the Euclidean distance \(d_{ij} = \|p_i - p_j\|\) for every pair and publishes its minimum as `min_distance`. For each pair closer than `INFLUENCE_DISTANCE`, it builds the weight and unit direction

\[
w_{ij} = \frac{\text{INFLUENCE\_DISTANCE} - d_{ij}}
{\text{INFLUENCE\_DISTANCE} - \text{SAFETY\_DISTANCE}},
\qquad
a_{ij} = \frac{p_i - p_j}{\max(d_{ij}, 10^{-9})},
\]

and adds \(w_{ij} R a_{ij}\) to row \(i\) of `push` and subtracts it from row \(j\), where \(R\) rotates by `ROUNDABOUT_ANGLE` to the right. With avoidance enabled, `conflict` rises when the smallest distance is below `TRIGGER_DISTANCE` and clears when it reaches `RELEASE_DISTANCE`; with `avoidance_enabled=False` it stays false.

The steering law maps a direction \(d = (d_x, d_y)\) and a demand to a unicycle command:

\[
\beta = \operatorname{wrap}\!\left(\operatorname{atan2}(d_y, d_x) - \theta\right),
\qquad
v = V_{\max}\,\min(1, \text{demand})\,\max(\cos\beta, 0),
\qquad
\omega = \operatorname{sat}_{\Omega_{\max}}(\text{GAIN\_BEARING}\,\beta).
\]

`GoToGoalController` sets \(d = g_i - p_i\) and \(\text{demand} = \text{GAIN\_DISTANCE}\,\|d\| / V_{\max}\). `AvoidanceController` sets

\[
\text{pull} = \frac{g_i - p_i}{\max(\|g_i - p_i\|, 10^{-9})}
\min\!\left(1,\ \frac{\text{GAIN\_DISTANCE}\,\|g_i - p_i\|}{V_{\max}}\right),
\qquad
\text{desired} = \text{pull} + \text{AVOID\_GAIN}\,\text{push}_i,
\]

and steers along `desired` with demand \(\|\text{desired}\|\). `FleetActuator` is listed after the branch controllers in both `avoid` and `nominal` and publishes the matrix of the branch that ran.

### 3. Scenario

With \(\alpha_i = 2\pi i / n_{\text{robots}}\), the start ring has radius \(r_{\text{ring}}(n) = \max(3.0, 1.3 / \sin(\pi/n))\) (`RING_RADIUS = 3.0` m is the base radius). Robot \(i\) starts at radius \(r_i = r_{\text{ring}}(n) + 0.25((i \bmod 3) - 1)\), angle \(\alpha_i\), heading \(\operatorname{wrap}(\alpha_i + \pi)\) toward the centre, and its goal is the opposite point \((-x_i, -y_i)\), so all straight paths cross near the centre. The default run uses 3 robots (`DEFAULT_ROBOTS`) for 700 ticks (14 s).

| Part | Value |
| --- | --- |
| Fleet size | 3 robots by default |
| Start ring | radius \(r_{\text{ring}}(n) = \max(3.0, 1.3 / \sin(\pi/n))\) m; robot \(i\) at angle \(2\pi i/n\), radius \(r_{\text{ring}}(n) + 0.25((i \bmod 3) - 1)\) m |
| Start heading | toward the centre, \(\operatorname{wrap}(\alpha_i + \pi)\) rad |
| Goal | opposite point \((-x_i, -y_i)\) m |
| Default run | 700 ticks (14 s) |

### 4. Logging

`Logger` reads `rg.Clock.tick`, `rg.Clock.time`, `conflict`, `min_distance`, the command matrix and every robot pose, and appends one sample `(tick, time, conflict, min_distance, poses, commands)` per tick.

## Result

What was run: the default 700-tick run (14 s of simulated time) with three robots, the same run without avoidance, and one compilation of the fleets of 2, 3, 4, 6 and 8 robots; no random seed:

```bash
uv run python -m examples.robots.multi_robot
```

![Multi-robot swap result figure](../assets/examples/multi_robot/multi_robot.svg#only-light)
![Multi-robot swap result figure](../assets/examples/multi_robot/multi_robot-dark.svg#only-dark)

```text
compile_ok = True, verified = True
phase schedules: sense=('SafetyMonitor',) | avoid=('avoid_0', 'avoid_1', 'avoid_2', 'FleetActuator') | nominal=('nominal_0', 'nominal_1', 'nominal_2', 'FleetActuator') | plant=('ODESystem',) | log=('Logger',)

n_robots = 3, steps = 700, dt = 0.02 s
avoid ticks = 134
avoid branch from t = 1.86 s to t = 4.52 s
safety distance = 0.600 m
smallest distance with avoidance = 1.028303 m
smallest distance without avoidance = 0.125300 m
largest final goal distance = 0.000359 m

scaling with the number of robots:
n_robots | nodes | continuous_states | verified_checks | compile_time_s
       2 |    10 |                 6 |              13 |         0.0182
       3 |    13 |                 9 |              13 |         0.0140
       4 |    16 |                12 |              13 |         0.0153
       6 |    22 |                18 |              13 |         0.0185
       8 |    28 |                24 |              13 |         0.0215
figure = docs/assets/examples/multi_robot/multi_robot.svg
```

The `avoid` branch runs for `134` ticks from \(t = 1.86\) s to \(t = 4.52\) s. The smallest distance is `1.028303` m with avoidance, above the `0.600` m safety distance, and `0.125300` m without avoidance. Every robot ends within `0.000359` m of its goal. Each added robot adds its `RobotODE`, `GoToGoalController` and `AvoidanceController`, so the node count grows by three and `continuous_states = 3 * n_robots`; the compile checks stay at `13`. `compile_time_s` is the wall-clock time of one compilation in this run and varies between machines and runs.

### Random starts

`examples/robots/applicability.py` repeats the position swap 100 times for every group size from a perturbed ring. A run is solved when all robots are within 0.2 m of their goals after 30 s and the distance between two robots stays above 0.6 m.

| Robots | Smallest distance with avoidance, m | Solved | Smallest distance without avoidance, m | Solved |
| ---: | ---: | ---: | ---: | ---: |
| 2 | 0.85 | 100 | 0.005 | 0 |
| 3 | 0.96 | 100 | 0.004 | 0 |
| 4 | 0.95 | 100 | 0.002 | 0 |
| 6 | 0.71 | 100 | 0.001 | 0 |
| 8 | 0.63 | 78 | 0.001 | 0 |

The distance stays above 0.6 m in all 500 runs with avoidance. In 22 runs with eight robots the group stops at most 0.4 m from the goals, because neighbouring goals can be closer than the range of 2.2 m in which the avoidance acts.

```bash
uv run python -m examples.robots.applicability --runs 100 --workers 8
```

## Run it

```bash
uv run python -m examples.robots.multi_robot
```

| Option | Default | Meaning |
| --- | --- | --- |
| `--n-robots` | `3` | Number of robots in the fleet. |
| `--steps` | `700` | Number of ticks. |
| `--output-dir` | `docs/assets/examples/multi_robot` | Where the figure, the structure graph and the animation are written. |

The default run regenerates `multi_robot.svg`, `multi_robot_graph.svg` and `multi_robot.gif`, each with a dark twin, under the output directory, and prints the scaling table for fleet sizes `2`, `3`, `4`, `6` and `8`.

## Source code

??? example "examples/robots/multi_robot.py"

    ```python
    --8<-- "examples/robots/multi_robot.py"
    ```
