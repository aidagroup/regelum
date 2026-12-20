# Mobile Robot Examples

Three runnable classical-control examples built from Regelum nodes, phases, and
one continuous `ODESystem` each. All models are simulated kinematics with
NumPy/CasADi only.

- `three_wheeled_robot.py`: a kinematic unicycle parks at the origin with zero
  heading using four guarded modes (`turn_to_goal`, `drive`, `final_turn`,
  `hold`). The `ModeEstimator` latches the hysteresis flags, and the single
  `Actuator` owns the command read by `RobotODE`. The system has 17 verified
  compile checks.
- `omnibot.py`: a kinematic point drives the four waypoints in `WAYPOINTS`
  under a constant unknown drift. `ArrivalMonitor` raises `arrived`, the guarded
  phase `advance_waypoint` runs `WaypointLedger` that owns the waypoint index,
  and `DriftObserver` estimates the drift subtracted by `Controller`. The same
  mission without compensation stalls outside the arrival radius of waypoint 1.
  The system has 13 verified compile checks.
- `multi_robot.py`: `n_robots` unicycles (default 3) share one `ODESystem` and
  swap positions across a ring. `SafetyMonitor` latches `conflict` with
  hysteresis; the `avoid` branch adds a push away from neighbours rotated 60
  degrees to the right so the fleet passes the centre as a roundabout, while
  the `nominal` branch runs go-to-goal controllers. `FleetActuator` owns the
  command matrix. The system has 13 verified compile checks, and a scaling
  table reports nodes, continuous states, verified checks, and build time for
  fleet sizes 2, 3, 4, 6, and 8.

Run each example from the repository root:

```bash
uv run python -m examples.robots.three_wheeled_robot
uv run python -m examples.robots.omnibot
uv run python -m examples.robots.multi_robot
```

`multi_robot` also accepts `--n-robots N`; the six-robot figure uses
`--n-robots 6 --output docs/assets/examples/robots/multi_robot_6.svg`. Each
command prints the compile status, the phase schedules, a short result table,
and saves its figure under `docs/assets/examples/robots/` as a light and dark
SVG pair (`<name>.svg` and `<name>-dark.svg`).

Documentation pages:
[three-wheeled robot](../../docs/examples/three_wheeled_robot.md),
[omnibot](../../docs/examples/omnibot.md), and
[multi-robot position swap](../../docs/examples/multi_robot.md).
