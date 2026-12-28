# Mobile Robot Examples

Four classical-control examples built from Regelum nodes, phases and one continuous `ODESystem` each. All models are simulated kinematics with NumPy and CasADi only.

- `three_wheeled_robot.py`: a kinematic unicycle parks at the origin with zero heading through four guarded modes (`turn_to_goal`, `drive`, `final_turn`, `hold`); 17 verified compile checks.
- `omnibot.py`: an omnidirectional point follows four waypoints under an unknown drift with a drift observer and a guarded waypoint ledger; 13 verified compile checks.
- `multi_robot.py`: a fleet of unicycles swaps positions across a ring; a safety monitor switches the whole fleet between nominal and avoidance controllers; 13 verified compile checks.
- `underwater_vehicle.py`: the planar vehicle of the `auv` benchmark goes around the contaminated zone and surfaces under a boat; guards select one of three guidance laws.

Run each example from the repository root (each accepts `--steps` and `--output-dir`, and `multi_robot` also accepts `--n-robots`):

```bash
uv run python -m examples.robots.three_wheeled_robot
uv run python -m examples.robots.omnibot
uv run python -m examples.robots.multi_robot
uv run python -m examples.robots.underwater_vehicle
```

Documentation: [three-wheeled robot](../../docs/examples/three_wheeled_robot.md), [omnibot](../../docs/examples/omnibot.md), [multi-robot swap](../../docs/examples/multi_robot.md), [underwater vehicle](../../docs/examples/underwater_vehicle.md).

## Applicability of the models

`applicability.py` repeats the four examples from random initial conditions and
counts the solved runs. The stored table is
`docs/assets/examples/multi_robot/applicability.json` (100 runs per row).

```bash
uv run python -m examples.robots.applicability --runs 100 --workers 8
```
