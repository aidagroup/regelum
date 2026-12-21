# Three-Wheeled Robot Parking

A kinematic three-wheeled robot parks at the origin with zero heading using four guarded controller modes selected by hysteretic flags.

![Three-wheeled robot animation](../assets/examples/three_wheeled_robot/three_wheeled_robot.gif#only-light)
![Three-wheeled robot animation](../assets/examples/three_wheeled_robot/three_wheeled_robot-dark.gif#only-dark)

## What this example shows

The plant is a unicycle driven by a speed command and a turn rate. A `ModeEstimator` supervisor reads the pose and latches three Boolean flags with hysteresis, and the guards on those flags select one of four controller phases in every tick: `turn_to_goal`, `drive`, `final_turn` or `hold`. A single `Actuator` node owns the command read by the plant. The example exercises guarded branches, a Boolean guard partition, phase-local schedules and a continuous phase; the robot drives to the goal, turns to the parking heading and stays parked.

## Where it comes from

- R. Siegwart, I. R. Nourbakhsh, D. Scaramuzza, "Introduction to Autonomous Mobile Robots", 2nd ed., MIT Press, 2011, ISBN 9780262015356. [https://openlibrary.org/isbn/9780262015356](https://openlibrary.org/isbn/9780262015356) - the kinematic unicycle model.
- The mode supervisor, the four mode controllers, the hysteresis bands, the command bounds, the initial pose and the parking scenario are written for this example.

## Structure

![Phase graph of the three-wheeled robot](../assets/examples/three_wheeled_robot/three_wheeled_robot_graph.svg#only-light)
![Phase graph of the three-wheeled robot](../assets/examples/three_wheeled_robot/three_wheeled_robot_graph-dark.svg#only-dark)

Every tick starts with `ModeEstimator` in `sense`, enters exactly one guarded mode phase with its controller and `Actuator`, integrates the plant in `plant`, and logs in `log`. All 17 compile checks are verified.

| Phase | Nodes | What happens |
| --- | --- | --- |
| `sense` | `ModeEstimator` | Reads the pose and latches `at_goal`, `facing`, `heading_zero` and `active_mode`. |
| `turn_to_goal` | `TurnToGoalController`, `Actuator` | Pivots in place toward the goal. |
| `drive` | `DriveController`, `Actuator` | Drives forward and steers toward the goal. |
| `final_turn` | `FinalTurnController`, `Actuator` | Pivots at the goal to zero heading. |
| `hold` | `HoldController`, `Actuator` | Keeps the zero command at the parked pose. |
| `plant` | `ODESystem(RobotODE)` | Integrates the unicycle with the command of the active mode. |
| `log` | `Logger` | Appends one sample per tick. |

| Guard | Condition | Next phase |
| --- | --- | --- |
| `goal-behind` | `~at_goal & ~facing` | `turn_to_goal` |
| `goal-ahead` | `~at_goal & facing` | `drive` |
| `off-heading` | `at_goal & ~heading_zero` | `final_turn` |
| `parked` | else, `at_goal & heading_zero` | `hold` |

## Steps

### 1. Plant

`RobotODE` is the kinematic unicycle with pose \((x, y, \theta)\) and command \((v, \omega)\):

\[
\dot{x} = v\cos\theta, \qquad
\dot{y} = v\sin\theta, \qquad
\dot{\theta} = \omega,
\qquad |v| \le V_{\max} = 1.0\ \mathrm{m/s}, \quad |\omega| \le \Omega_{\max} = 2.0\ \mathrm{rad/s}.
\]

The node is an `rg.ODENode` inside `rg.ODESystem(nodes=(robot,), dt=DT, backend="casadi", method="cvodes")` with `DT = "0.02"` s. It reads `Actuator.State.command`.

### 2. Supervisor

`ModeEstimator` reads the pose and its previous flags. With the bearing error \(e = \operatorname{wrap}(\operatorname{atan2}(-y, -x) - \theta)\) and distance \(r = \sqrt{x^2 + y^2}\), it latches:

- `at_goal` on \(r\) with enter `0.03` m and exit `0.10` m;
- `facing` on \(|e|\) with enter `1.2` rad and exit `1.6` rad;
- `heading_zero` on \(|\operatorname{wrap}(\theta)|\) with enter `0.01` rad and exit `0.05` rad.

A flag rises below its enter threshold and stays set while its error is at or below the exit threshold. `active_mode` is `hold` when `at_goal` and `heading_zero` hold, `final_turn` when only `at_goal` holds, `drive` when `facing` holds, and `turn_to_goal` otherwise. The four mode controllers, with saturation to \([-2, 2]\), are:

\[
\begin{aligned}
\text{turn\_to\_goal}:&\quad v = 0, &
\omega &= \operatorname{sat}_{2}(3.0\,e), \\
\text{drive}:&\quad v = \min(1.0, 0.8\,r)\max(\cos e, 0), &
\omega &= \operatorname{sat}_{2}(1.5\,e), \\
\text{final\_turn}:&\quad v = 0, &
\omega &= \operatorname{sat}_{2}(-3.0\,\operatorname{wrap}(\theta)), \\
\text{hold}:&\quad v = 0, &
\omega &= 0.
\end{aligned}
\]

`Actuator` is listed after the mode controller in each mode phase and publishes the saturated command `(v, omega)` of the active mode; it is the only writer of `Actuator.State.command`. All discrete nodes run at `CONTROL_DT = "0.02"` s. `active_mode` stores one of the integer indices `MODE_TURN_TO_GOAL = 0`, `MODE_DRIVE = 1`, `MODE_FINAL_TURN = 2`, `MODE_HOLD = 3`, named by `MODE_NAMES`.

### 3. Scenario

The robot starts at \((x, y, \theta) = (1.8, 5.6, 0.6)\) m, m, rad, about \(5.88\) m from the origin with a heading of \(0.6\) rad. It must park at the origin \((0, 0)\) with heading \(0\) rad. The default run lasts 800 ticks, 16 s at the 0.02 s tick.

| Part | Value |
| --- | --- |
| Start pose | `(1.8, 5.6, 0.6)` m, m, rad |
| Goal | origin `(0, 0)`, heading `0` rad |
| Default run | 800 ticks (16 s) |

At the start `at_goal` and `facing` are false, so the robot first pivots in `turn_to_goal`, then drives toward the origin, turns to the parking heading and finally holds.

### 4. Logging

`Logger` reads `rg.Clock.tick`, `rg.Clock.time`, the pose, the command and `active_mode`, and appends one sample `(tick, time, x, y, theta, v, omega, active_mode)` per tick.

## Result

What was run: the default 800-tick run (16 s of simulated time), no random seed:

```bash
uv run python -m examples.robots.three_wheeled_robot
```

![Three-wheeled robot result figure](../assets/examples/three_wheeled_robot/three_wheeled_robot.svg#only-light)
![Three-wheeled robot result figure](../assets/examples/three_wheeled_robot/three_wheeled_robot-dark.svg#only-dark)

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
figure = docs/assets/examples/three_wheeled_robot/three_wheeled_robot.svg
```

The robot starts \(5.88\) m from the goal, pivots in `turn_to_goal`, drives in `drive`, turns to the parking heading in `final_turn`, and reaches `hold` at \(t = 12.38\) s. Its final position error is `0.029653` m, its heading error is `0.009653` rad, and both commands stay inside the bounds `1.000` m/s and `2.000` rad/s.

## Run it

```bash
uv run python -m examples.robots.three_wheeled_robot
```

| Option | Default | Meaning |
| --- | --- | --- |
| `--steps` | `800` | Number of ticks. |
| `--output-dir` | `docs/assets/examples/three_wheeled_robot` | Where the figure, the structure graph and the animation are written. |

The default run regenerates `three_wheeled_robot.svg`, `three_wheeled_robot_graph.svg` and `three_wheeled_robot.gif`, each with a dark twin, under the output directory.

## Source code

??? example "examples/robots/three_wheeled_robot.py"

    ```python
    --8<-- "examples/robots/three_wheeled_robot.py"
    ```
