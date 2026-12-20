# Multi-Robot Position Swap

This example swaps the positions of `n_robots` kinematic three-wheeled robots.
The robots start on a ring and every robot drives to the point opposite to its
start, so all straight paths cross near the centre of the ring. One
`rg.ODESystem` holds all robots. The `SafetyMonitor` computes the smallest
distance between two robots and latches the `conflict` flag with hysteresis.
While `conflict` is set, the guarded `avoid` branch runs the avoidance
controllers: every robot adds to its go-to-goal direction a push away from its
neighbours rotated `60` degrees to the right, so the fleet passes the centre as
a roundabout. Otherwise the `nominal` branch runs the go-to-goal controllers.
One `FleetActuator` node owns the command matrix read by the plant. The
compiler verifies the guard partition, phase schedules, tick termination, the
single-owner state graph, and the continuous-phase contract.

![Multi-robot position swap phase graph, paths, and signal histories](../assets/examples/robots/multi_robot.svg#only-light)
![Multi-robot position swap phase graph, paths, and signal histories](../assets/examples/robots/multi_robot-dark.svg#only-dark)

## Model

Each robot is a non-holonomic unicycle with state \((x_i, y_i, \theta_i)\) and
command \((v_i, \omega_i)\):

\[
\dot{x}_i = v_i\cos\theta_i, \qquad
\dot{y}_i = v_i\sin\theta_i, \qquad
\dot{\theta}_i = \omega_i,
\]
\[
|v_i| \le 1.0\ \text{m/s}, \qquad |\omega_i| \le 3.0\ \text{rad/s}.
\]

The start poses come from `initial_poses(n_robots)`. With
\(\alpha_i = 2\pi i / n_{\text{robots}}\),

\[
r_{\text{ring}}(n) = \max\!\left(3.0,\ \frac{1.3}{\sin(\pi/n)}\right),
\]
\[
r_i = r_{\text{ring}}(n) + 0.25\,((i \bmod 3) - 1),
\]
\[
(x_i, y_i, \theta_i) =
\left(r_i\cos\alpha_i,\ r_i\sin\alpha_i,\
\operatorname{wrap}(\alpha_i + \pi)\right).
\]

The heading points toward the centre of the ring. `goal_positions` places the
goal of robot \(i\) at the opposite point \((-x_i, -y_i)\). The plant is
`rg.ODESystem(nodes=tuple(robots), dt=DT, backend="casadi", method="cvodes")`
with one `RobotODE` node per robot; every discrete node uses `CONTROL_DT`.

The constants at the top of the file are:

| Constant | Value | Unit and meaning |
| --- | --- | --- |
| `DT` | `"0.02"` | seconds; integration step of the plant `ODESystem` |
| `CONTROL_DT` | `"0.02"` | seconds; step of every discrete node |
| `V_MAX` | `1.0` | metres per second; speed command bound |
| `OMEGA_MAX` | `3.0` | radians per second; turn-rate command bound |
| `GAIN_DISTANCE` | `1.0` | per second; distance gain of the steering law |
| `GAIN_BEARING` | `3.0` | per second; bearing gain of the steering law |
| `SAFETY_DISTANCE` | `0.6` | metres; minimum separation used in the push weight |
| `TRIGGER_DISTANCE` | `1.8` | metres; conflict rises below this distance |
| `RELEASE_DISTANCE` | `2.2` | metres; conflict clears when `min_distance` reaches this distance |
| `INFLUENCE_DISTANCE` | `2.2` | metres; pairs closer than this contribute a push |
| `AVOID_GAIN` | `1.6` | dimensionless; weight of the push in the avoidance direction |
| `ROUNDABOUT_ANGLE` | `math.radians(60.0)` | radians; rotation of the push to the right |
| `RING_RADIUS` | `3.0` | metres; base radius of the start ring |

The `SafetyMonitor` computes `min_distance`, the smallest pairwise distance over
all pairs \(i < j\), and a push matrix. For each pair with distance
\(d_{ij} < \text{INFLUENCE\_DISTANCE}\), the weight and unit direction are

\[
w_{ij} = \frac{\text{INFLUENCE\_DISTANCE} - d_{ij}}
{\text{INFLUENCE\_DISTANCE} - \text{SAFETY\_DISTANCE}},
\qquad
a_{ij} = \frac{p_i - p_j}{\max(d_{ij}, 10^{-9})},
\]

and the push adds \(w_{ij}R a_{ij}\) to row \(i\) and subtracts it from row
\(j\), where \(R\) rotates the vector by `ROUNDABOUT_ANGLE` to the right:
`rotation = [[cos, sin], [-sin, cos]]` with the angle
`math.radians(60.0)`. The `conflict` flag uses hysteresis: with avoidance
enabled, a previous false flag rises when `min_distance < TRIGGER_DISTANCE` and
a previous true flag remains set while `min_distance < RELEASE_DISTANCE`. With
`avoidance_enabled=False` the flag stays false.

The steering law maps a desired direction vector to a unicycle command:

\[
\beta = \operatorname{wrap}\!\left(\operatorname{atan2}(d_y, d_x) - \theta\right),
\]
\[
v = V_{\max}\,\min(1, \text{demand})\,\max(\cos\beta, 0),
\qquad
\omega = \operatorname{sat}_{3.0}\!\left(3.0\,\beta\right).
\]

`GoToGoalController` sets `to_goal = goal - p`,
`demand = GAIN_DISTANCE * distance / V_MAX`, and steers along `to_goal`.
`AvoidanceController` sets

\[
\text{pull} =
\frac{\text{to\_goal}}{\max(\text{distance}, 10^{-9})}
\min\!\left(1,\ \frac{\text{GAIN\_DISTANCE}\cdot\text{distance}}{\text{V\_MAX}}\right),
\]
\[
\text{desired} = \text{pull} + \text{AVOID\_GAIN}\cdot\text{push}_i,
\]

and steers along `desired` with `demand = ||desired||`.

## Nodes

| Node | Phase | What it reads and writes |
| --- | --- | --- |
| `RobotODE` (`robot_0` .. `robot_{n-1}`) | `plant` | Reads `FleetActuator.State.commands` row `index`; owns and integrates `x`, `y`, `theta`. |
| `SafetyMonitor` | `sense` | Reads every robot's `x` and `y` and its own previous `conflict`; writes `min_distance`, `conflict`, and `push`. |
| `GoToGoalController` (`nominal_0` .. `nominal_{n-1}`) | `nominal` | Reads its robot's `x`, `y`, and `theta`; writes `command`. |
| `AvoidanceController` (`avoid_0` .. `avoid_{n-1}`) | `avoid` | Reads its robot's `x`, `y`, `theta` and `SafetyMonitor.State.push`; writes `command`. |
| `FleetActuator` | `avoid` and `nominal`, after the branch controllers | Reads `SafetyMonitor.State.conflict` and the branch controllers' `command`; writes the `(n_robots, 2)` matrix `commands`. |
| `Logger` | `log` | Reads `rg.Clock.tick`, `rg.Clock.time`, `SafetyMonitor.State.conflict` and `min_distance`, `FleetActuator.State.commands`, every robot's `x`, `y`, and `theta`, and its own `history`; appends one sample to `history`. |

The builder connects the instance ports with `rg.port(...).connect(...)`. Each
`RobotODE` declares the static source `rg.src("FleetActuator.commands")` and
slices its own row in `dstate`. The monitor's previous flag connects to itself
with `rg.port(monitor.Inputs.previous_conflict).connect(monitor.State.conflict)`.
`FleetActuator` is the only owner of `FleetActuator.State.commands`, and it
publishes the commands of the branch selected by `inputs.conflict`.

## Phases and guards

```text
sense (init) -+-[conflict]--> avoid ----+
              +-[clear]-----> nominal --+--> plant -> log -> terminate
```

| Guard | Condition | Target phase |
| --- | --- | --- |
| `conflict` | `rg.V(monitor.State.conflict)` | `avoid` |
| `clear` | else branch, `~conflict` | `nominal` |

The guarded branch is declared in the `sense` phase:

```python
            rg.Phase(
                "sense",
                nodes=(monitor,),
                transitions=(
                    rg.If(rg.V(monitor.State.conflict), "avoid", name="conflict"),
                    rg.Else("nominal", name="clear"),
                ),
                is_initial=True,
            ),
```

The `avoid` phase runs all avoidance controllers and then `FleetActuator`; the
`nominal` phase runs all go-to-goal controllers and then `FleetActuator`. Both
go to `plant`, which contains the single `ODESystem`, then `log`, then
`rg.terminate`.

## What the compiler verifies

```python
from examples.robots.multi_robot import build_system

system = build_system()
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
  C3:avoid                   verified
  C1:avoid                   verified
  C3:nominal                 verified
  C1:nominal                 verified
  C3:plant                   verified
  C1:plant                   verified
  C3:log                     verified
  C1:log                     verified
{'verified': 13, 'not_verified': 0, 'failed': 0}
```

The report for the default three-robot system has 13 verified checks, 0 not
verified, and 0 failed.

- The guard check `C3:sense` proves that `conflict` and the else branch cover
  both valuations of the Boolean flag `conflict`; every tick enters exactly one
  of `avoid` and `nominal`.
- The consistency check verifies that every node name and every state path is
  unique and every input source resolves to one producer. Each state variable
  has one owner: every `RobotODE` owns its own `x`, `y`, and `theta`,
  `SafetyMonitor` owns `min_distance`, `conflict`, and `push`, each branch
  controller owns its own `command`, `FleetActuator` owns `commands`, and
  `Logger` owns `history`.
- The phase schedule checks `C1:*` verify the within-phase read order. In
  `avoid` all avoidance controllers run before `FleetActuator` and in `nominal`
  all go-to-goal controllers run before `FleetActuator`; the schedules are
  `('avoid_0', 'avoid_1', 'avoid_2', 'FleetActuator')` and
  `('nominal_0', 'nominal_1', 'nominal_2', 'FleetActuator')` for three robots.
  `sense`, `plant`, and `log` each contain one node.
- The phase graph is acyclic: every path is `sense`, one of `avoid` or
  `nominal`, `plant`, `log`, then `terminate`. Every tick terminates.
- The continuous-phase contract verifies that every feasible guard route
  reaches the single continuous `plant` phase exactly once per tick. `C-time`
  verifies that every node step and the `ODESystem` step equal `base_dt` of
  `0.02` seconds.

## Run it

```bash
uv run python -m examples.robots.multi_robot
```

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
       2 |    10 |                 6 |              13 |         0.0144
       3 |    13 |                 9 |              13 |         0.0174
       4 |    16 |                12 |              13 |         0.0168
       6 |    22 |                18 |              13 |         0.0206
       8 |    28 |                24 |              13 |         0.0237
figure = docs/assets/examples/robots/multi_robot.svg
```

- `compile_ok = True, verified = True` states that the system compiled and all
  checks passed.
- `phase schedules` lists the resolved node order of every phase.
- `n_robots = 3, steps = 700, dt = 0.02 s` reports the fleet size, the number of
  logged ticks, and the step.
- `avoid ticks = 134` counts the samples with `conflict` set.
- `avoid branch from t = 1.86 s to t = 4.52 s` gives the time of the first and
  last sample with `conflict` set.
- `safety distance = 0.600 m` prints `SAFETY_DISTANCE`.
- `smallest distance with avoidance = 1.028303 m` is the minimum of
  `min_distance` over the run with avoidance.
- `smallest distance without avoidance = 0.125300 m` is the minimum of
  `min_distance` over the run with `avoidance_enabled=False`.
- `largest final goal distance = 0.000359 m` is the largest robot-to-goal
  distance at the last sample of the run with avoidance.
- The scaling table reports node count, continuous state count, verified check
  count, and `build_system` time for fleet sizes `2`, `3`, `4`, `6`, and `8`.
- `figure` is the path of the saved SVG.

## Reading the figure

- The phase graph sits in the top band beside the map: `sense` starts the tick,
  the guard labels `conflict` and `clear` select `avoid` or `nominal`, and
  `plant` and `log` follow to the end ring. The `avoid` branch uses its ribbon
  colour, `nominal` is neutral, and the verdict under the graph reads
  `13 compile checks verified`.
- The `Top view` map, in metres, shows each robot's path with avoidance in its
  series colour, pale start arrows labelled `robot 0`, `robot 1`, and
  `robot 2`, and solid final arrows. Thin grey lines are the paths of the run
  without avoidance, labelled `straight paths`; rings mark the `goals`. A pale
  circle of radius `SAFETY_DISTANCE / 2.0` in the robot colour marks the
  closest approach of each robot, and the legend below the map lists `goals`,
  `straight paths`, and `closest approach`.
- The branch ribbon is the first row of the signal stack: one coloured cell per
  tick for `avoid` when `conflict` is true and neutral otherwise, with a legend
  above it. Shaded bands behind the signal panels mark the `avoid` intervals.
- The `Smallest distance between two robots` panel, in metres, plots
  `min_distance` in blue with avoidance and in dark ink without avoidance, with
  a dashed reference line labelled `safety distance` at `SAFETY_DISTANCE` of
  `0.6`, a legend above, and the vertical axis starting at zero.
- The `Distance to the goal` panel, in metres, plots one line per robot in its
  series colour, labelled `robot 0`, `robot 1`, and `robot 2`, with a legend
  above.
- The `Speed commands` panel, in metres per second, plots the linear speed
  command of each robot in its series colour, with a dashed reference line
  labelled `speed limit` at `V_MAX` of `1.0` and the time axis in seconds.

## Scaling the fleet

`scaling_table()` builds `build_system(n)` for `n` in `(2, 3, 4, 6, 8)`,
times each build, and records the node count, `3 * n` continuous states, and
the number of verified checks. The table printed by the default run is:

| robots | nodes | continuous states | verified checks | compile time (s) |
| --- | --- | --- | --- | --- |
| 2 | 10 | 6 | 13 | 0.0144 |
| 3 | 13 | 9 | 13 | 0.0174 |
| 4 | 16 | 12 | 13 | 0.0168 |
| 6 | 22 | 18 | 13 | 0.0206 |
| 8 | 28 | 24 | 13 | 0.0237 |

The node count grows by three for each added robot: its `RobotODE`, its
`GoToGoalController`, and its `AvoidanceController`. `SafetyMonitor`,
`FleetActuator`, `Logger`, and the `ODESystem` remain single nodes, and the
phase graph keeps `13` verified checks for every listed fleet size.
`continuous_states` equals `3 * n_robots`, the pose of every unicycle.
`compile_time_s` is the wall time of `build_system`, which constructs and
compiles the system.

The six-robot run uses the same phase graph with six robots:

```bash
uv run python -m examples.robots.multi_robot --n-robots 6 --output docs/assets/examples/robots/multi_robot_6.svg
```

![Six-robot position swap phase graph, top view, and signal histories](../assets/examples/robots/multi_robot_6.svg#only-light)
![Six-robot position swap phase graph, top view, and signal histories](../assets/examples/robots/multi_robot_6-dark.svg#only-dark)

```text
n_robots = 6, steps = 700, dt = 0.02 s
avoid ticks = 250
avoid branch from t = 1.12 s to t = 6.10 s
safety distance = 0.600 m
smallest distance with avoidance = 0.786999 m
smallest distance without avoidance = 0.000000 m
largest final goal distance = 0.000585 m
```

With six robots the `avoid` branch is active for `250` ticks from `t = 1.12 s`
to `t = 6.10 s`. The smallest distance is `0.786999 m` with avoidance, above
the `0.600 m` safety distance, and `0.000000 m` without avoidance. The largest
final goal distance is `0.000585 m`.

## Change it

The command-line options are:

- `--steps N` sets the number of ticks; the default is `700`.
- `--n-robots N` sets the fleet size; the default is `3`.
- `--output PATH` sets the saved figure path; the default is
  `docs/assets/examples/robots/multi_robot.svg`.

`build_system(n_robots=3, avoidance_enabled=True, initial=None)` requires
`n_robots >= 2`, and an explicit `initial` tuple must provide one pose per
robot. `run(n_robots=3, avoidance_enabled=True, steps=700)` returns the logged
samples. Constants to edit at the top of the file are `V_MAX` and `OMEGA_MAX`
for the command bounds, `GAIN_DISTANCE` and `GAIN_BEARING` for the steering
gains, `SAFETY_DISTANCE` for the separation in the push weight,
`TRIGGER_DISTANCE` and `RELEASE_DISTANCE` for the conflict hysteresis,
`INFLUENCE_DISTANCE` for the push range, `AVOID_GAIN` for the push strength,
`ROUNDABOUT_ANGLE` for the rotation of the push, and `RING_RADIUS` for the
start ring.

??? example "Full source listing: examples/robots/multi_robot.py"

    ```python
    --8<-- "examples/robots/multi_robot.py"
    ```
