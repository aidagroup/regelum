# Three-Wheeled Robot Parking

This example parks a kinematic three-wheeled robot at the origin with zero
heading. The plant is a unicycle driven by a forward speed in metres per second
and a turn rate in radians per second. Regelum models the closed loop as a
`PhasedReactiveSystem`: an `rg.ODENode` integrates the plant, discrete `rg.Node`
classes read the pose, latch three hysteretic mode flags, run one of four mode
controllers, and publish a single command. Guards on the flags select the mode
phase in every tick, and the compiler verifies the guard partition, phase
schedules, tick termination, and the continuous-phase contract before the run
starts.

![Three-wheeled robot phase graph, top view, and signal histories](../assets/examples/robots/three_wheeled_robot.svg#only-light)
![Three-wheeled robot phase graph, top view, and signal histories](../assets/examples/robots/three_wheeled_robot-dark.svg#only-dark)

## Model

The plant state is the pose \((x, y, \theta)\), with command \((v, \omega)\):

\[
\dot{x} = v\cos\theta, \qquad
\dot{y} = v\sin\theta, \qquad
\dot{\theta} = \omega,
\]
\[
|v| \le 1.0\ \text{m/s}, \qquad |\omega| \le 2.0\ \text{rad/s}.
\]

The initial pose is \((1.8, 5.6, 0.6)\) and the goal is the origin with zero
heading. `RobotODE` is an `rg.ODENode` inside an `rg.ODESystem` integrated at
`dt="0.02"` with the CasADi `cvodes` backend. Every discrete node also uses
`dt="0.02"`.

The constants at the top of the file are:

| Constant | Value | Unit and meaning |
| --- | --- | --- |
| `DT` | `"0.02"` | seconds; integration step of the plant `ODESystem` |
| `CONTROL_DT` | `"0.02"` | seconds; step of every discrete node |
| `INITIAL_STATE` | `(1.8, 5.6, 0.6)` | metres, metres, radians; initial pose |
| `V_MAX` | `1.0` | metres per second; speed command bound |
| `OMEGA_MAX` | `2.0` | radians per second; turn-rate command bound |
| `GAIN_DISTANCE` | `0.8` | per second; distance gain of `DriveController` |
| `GAIN_BEARING` | `1.5` | per second; bearing gain of `DriveController` |
| `GAIN_TURN` | `3.0` | per second; pivot gain of `TurnToGoalController` and `FinalTurnController` |
| `AT_GOAL_ENTER` | `0.03` | metres; enter radius of `at_goal` |
| `AT_GOAL_EXIT` | `0.10` | metres; exit radius of `at_goal` |
| `FACING_ENTER` | `1.2` | radians; enter threshold of `facing` |
| `FACING_EXIT` | `1.6` | radians; exit threshold of `facing` |
| `HEADING_ENTER` | `0.01` | radians; enter threshold of `heading_zero` |
| `HEADING_EXIT` | `0.05` | radians; exit threshold of `heading_zero` |

The mode indices are integers `0` through `3`:
`MODE_TURN_TO_GOAL = 0`, `MODE_DRIVE = 1`, `MODE_FINAL_TURN = 2`, and
`MODE_HOLD = 3`. `MODE_NAMES` maps them to `turn_to_goal`, `drive`,
`final_turn`, and `hold`.

`ModeEstimator` reads the pose and latches three Boolean flags. The bearing
error is the angle from the current heading to the direction of the origin:

\[
e(x, y, \theta) =
\operatorname{wrap}\!\left(\operatorname{atan2}(-y, -x) - \theta\right).
\]

`_latch(previous, error, enter, exit_)` keeps a flag true while the error stays
at or below `exit_` and sets it true when the error falls below `enter`. The
flags are:

- `at_goal` latches on the distance \(\sqrt{x^2 + y^2}\) with `AT_GOAL_ENTER`
  and `AT_GOAL_EXIT`;
- `facing` latches on \(|e(x, y, \theta)|\) with `FACING_ENTER` and
  `FACING_EXIT`;
- `heading_zero` latches on \(|\operatorname{wrap}(\theta)|\) with
  `HEADING_ENTER` and `HEADING_EXIT`.

`ModeEstimator` also publishes `active_mode`: `hold` when `at_goal` and
`heading_zero` hold, `final_turn` when `at_goal` holds without `heading_zero`,
`drive` when `facing` holds, and `turn_to_goal` otherwise.

The four mode controllers produce these commands, with
\(\operatorname{sat}_{2}\) clipping to \([-2, 2]\) and
\(r = \sqrt{x^2 + y^2}\):

\[
\begin{aligned}
\text{turn\_to\_goal}:&\quad v = 0, &
\omega &= \operatorname{sat}_{2}\!\left(3.0\,e\right), \\
\text{drive}:&\quad v = \min(1.0, 0.8\,r)\max(\cos e, 0), &
\omega &= \operatorname{sat}_{2}\!\left(1.5\,e\right), \\
\text{final\_turn}:&\quad v = 0, &
\omega &= \operatorname{sat}_{2}\!\left(-3.0\,\operatorname{wrap}(\theta)\right), \\
\text{hold}:&\quad v = 0, &
\omega &= 0.
\end{aligned}
\]

## Nodes

| Node | Phase | What it reads and writes |
| --- | --- | --- |
| `RobotODE` | `plant` | Reads `Actuator.State.command`; owns and integrates `x`, `y`, `theta`. |
| `ModeEstimator` | `sense` | Reads `RobotODE.State.x`, `y`, `theta` and its own previous `at_goal`, `facing`, `heading_zero`; writes `at_goal`, `facing`, `heading_zero`, `active_mode`. |
| `TurnToGoalController` | `turn_to_goal` | Reads `RobotODE.State.x`, `y`, `theta`; writes `v`, `omega`. |
| `DriveController` | `drive` | Reads `RobotODE.State.x`, `y`, `theta`; writes `v`, `omega`. |
| `FinalTurnController` | `final_turn` | Reads `RobotODE.State.theta`; writes `v`, `omega`. |
| `HoldController` | `hold` | Reads no inputs; writes zero `v` and `omega`. |
| `Actuator` | every mode phase, after the mode controller | Reads `ModeEstimator.State.active_mode` and the four controllers' `v` and `omega`; writes the saturated two-vector `command`. |
| `Logger` | `log` | Reads `rg.Clock.tick`, `rg.Clock.time`, `RobotODE.State.x`, `y`, `theta`, `Actuator.State.command`, `ModeEstimator.State.active_mode`, and its own `history`; appends one sample to `history`. |

`Actuator` is the only owner of `Actuator.State.command`, the state read by
`RobotODE`. It is listed after the controller of the active mode in each mode
phase, so the command written in that phase is the one the plant integrates.

## Phases and guards

```text
sense (init) -+-[goal-behind]---> turn_to_goal --+
              +-[goal-ahead]----> drive ---------+
              +-[off-heading]---> final_turn ----+--> plant -> log -> terminate
              +-[parked]--------> hold ----------+
```

| Guard | Condition | Target phase |
| --- | --- | --- |
| `goal-behind` | `~at_goal & ~facing` | `turn_to_goal` |
| `goal-ahead` | `~at_goal & facing` | `drive` |
| `off-heading` | `at_goal & ~heading_zero` | `final_turn` |
| `parked` | else branch, `at_goal & heading_zero` | `hold` |

The guarded branch is declared in the `sense` phase:

```python
            "sense",
            nodes=(estimator,),
            transitions=(
                rg.If(~at_goal & ~facing, "turn_to_goal", name="goal-behind"),
                rg.Elif(~at_goal & facing, "drive", name="goal-ahead"),
                rg.Elif(at_goal & ~heading_zero, "final_turn", name="off-heading"),
                rg.Else("hold", name="parked"),
            ),
            is_initial=True,
```

The flags come from `rg.V(estimator.State.at_goal)`,
`rg.V(estimator.State.facing)`, and `rg.V(estimator.State.heading_zero)`. Each
mode phase goes to `plant`, `plant` goes to `log`, and `log` goes to
`rg.terminate`.

## What the compiler verifies

```python
from examples.robots.three_wheeled_robot import build_system

system = build_system()
print(system.compile_report.summary())
print(system.compile_report.check_counts)
```

```text
compile report: verified; checks: 17 verified, 0 not verified, 0 failed
  consistency                verified
  C-time                     verified
  continuous-phase-contract  verified
  C3:sense                   verified
  C1:sense                   verified
  C3:turn_to_goal            verified
  C1:turn_to_goal            verified
  C3:drive                   verified
  C1:drive                   verified
  C3:final_turn              verified
  C1:final_turn              verified
  C3:hold                    verified
  C1:hold                    verified
  C3:plant                   verified
  C1:plant                   verified
  C3:log                     verified
  C1:log                     verified
{'verified': 17, 'not_verified': 0, 'failed': 0}
```

The report has 17 verified checks, 0 not verified, and 0 failed.

- The guard check `C3:sense` proves with Z3 that the four outgoing predicates
  are mutually exclusive and cover every valuation of `at_goal`, `facing`, and
  `heading_zero`; every tick selects exactly one mode phase.
- The consistency check verifies that every node name and every state path is
  unique and every input source resolves to one producer. Each state variable
  has one owner: `RobotODE` owns the pose, `ModeEstimator` owns the flags and
  `active_mode`, each mode controller owns its own `v` and `omega`, `Actuator`
  owns `command`, and `Logger` owns `history`.
- The phase schedule checks `C1:*` verify the within-phase read order. In each
  mode phase the mode controller runs before `Actuator` (for example
  `turn_to_goal=('TurnToGoalController', 'Actuator')`), `sense` reads its own
  previous flags and the plant pose from the previous tick, and `plant` and
  `log` each contain one node.
- The phase graph is acyclic: every path is `sense`, one mode phase, `plant`,
  `log`, then `terminate`. Every tick terminates.
- The continuous-phase contract verifies that every feasible guard route
  reaches the single continuous `plant` phase exactly once per tick. `C-time`
  verifies that every node step and the `ODESystem` step equal `base_dt` of
  `0.02` seconds.

## Run it

```bash
uv run python -m examples.robots.three_wheeled_robot
```

```text
compile_ok = True, verified = True
phase schedules: sense=('ModeEstimator',) | turn_to_goal=('TurnToGoalController', 'Actuator') | drive=('DriveController', 'Actuator') | final_turn=('FinalTurnController', 'Actuator') | hold=('HoldController', 'Actuator') | plant=('ODESystem',) | log=('Logger',)

steps = 800, dt = 0.02 s
final pose = (x=0.012573, y=0.026855, theta=-0.009653)
final position error = 0.029653 m
final heading error = 0.009653 rad
largest speed command = 1.000 m/s
largest turn-rate command = 2.000 rad/s
parked at t = 12.38 s
ticks per mode:
  turn_to_goal 33
  drive        483
  final_turn   102
  hold         182
figure = docs/assets/examples/robots/three_wheeled_robot.svg
```

- `compile_ok = True, verified = True` states that the system compiled and all
  checks passed.
- `phase schedules` lists the resolved node order of every phase.
- `steps = 800, dt = 0.02 s` reports the number of logged ticks and the step.
- `final pose` gives the final `x`, `y`, and `theta` recorded by the logger.
- `final position error` is the distance from the final pose to the origin.
- `final heading error` is the wrapped final heading magnitude.
- `largest speed command` is the largest absolute `v` command over the run.
- `largest turn-rate command` is the largest absolute `omega` command over the
  run.
- `parked at t = 12.38 s` is the time of the first sample in the `hold` mode.
- `ticks per mode` counts the samples in each of the four modes.
- `figure` is the path of the saved SVG.

## Reading the figure

- The top band is the compiled phase graph of the system: `sense` starts the
  tick, the four mode phases sit side by side with the guard names
  `goal-behind`, `goal-ahead`, `off-heading`, and `parked`, `plant` and `log`
  follow, and the end ring closes the tick. The three branches `turn_to_goal`,
  `drive`, and `final_turn` use their ribbon colours, `hold` is neutral, and
  the verdict under the graph reads `17 compile checks verified`.
- The `Top view` panel shows the plane path in metres as a blue line that fades
  from pale at the start to full colour at the end. Pale arrow poses mark five
  sampled points along the path, the solid arrow is the final pose, the ring at
  the origin is labelled `goal`, and the start point is labelled `start`.
- The branch ribbon is the first row of the right-hand stack: one coloured cell
  per tick for the guarded branches `turn_to_goal`, `drive`, and `final_turn`,
  with a legend above it; ticks in `hold` use the neutral panel colour.
- The `Distance to the goal` panel, in metres, plots \(\sqrt{x^2+y^2}\) as a
  blue line over time, with shaded bands behind the coloured branch intervals.
- The `Angles` panel, in radians, plots the blue `bearing error` line on ticks
  in `turn_to_goal` or `drive` and the violet `heading` line as
  \(\operatorname{wrap}(\theta)\) for all ticks, with a legend above.
- The `Commanded speed` panel, in metres per second, plots the blue speed
  command with a dashed reference line labelled `speed limit` at `V_MAX` of
  `1.0`.
- The `Commanded turn rate` panel, in radians per second, plots the violet
  turn-rate command with dashed reference lines labelled `rate limit` at
  `OMEGA_MAX` and `-OMEGA_MAX`, and the time axis in seconds.

## Change it

The command-line options are:

- `--steps N` sets the number of ticks; the default is `800`.
- `--output PATH` sets the saved figure path; the default is
  `docs/assets/examples/robots/three_wheeled_robot.svg`.

`run(initial_state=..., steps=...)` and `build_system(initial_state=...)`
accept another initial pose. Constants to edit at the top of the file are
`INITIAL_STATE` for the default pose, `V_MAX` and `OMEGA_MAX` for the command
bounds, `GAIN_DISTANCE`, `GAIN_BEARING`, and `GAIN_TURN` for the gains, and
`AT_GOAL_ENTER`, `AT_GOAL_EXIT`, `FACING_ENTER`, `FACING_EXIT`,
`HEADING_ENTER`, and `HEADING_EXIT` for the hysteresis bands of the flags.

??? example "Full source listing: examples/robots/three_wheeled_robot.py"

    ```python
    --8<-- "examples/robots/three_wheeled_robot.py"
    ```
