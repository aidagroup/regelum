# Benchmarks

The package `examples/rl/benchmarks` holds seven control problems in plain
numpy.
They are the benchmarks of the CALF papers
([Critic as Lyapunov Function](https://doi.org/10.1109/CDC56724.2024.10886034),
[A Universal Policy Wrapper With Guarantees](https://doi.org/10.1109/ACCESS.2026.3747895),
[Critic Monotone Envelope](https://doi.org/10.2139/ssrn.6899837)),
ported with their dynamics, costs, initial-state distributions, and terminal
sets.
Every benchmark runs with every algorithm of the package: the nodes `Plant`,
`Task`, and `Episode` of the [overview page](rl.md) take the benchmark as a
constructor argument, and `--benchmark NAME` selects it on the command line.

![Learning curves of TD3, SAC and PPO on the seven benchmarks](../assets/examples/rl/benchmarks.svg#only-light)
![Learning curves of TD3, SAC and PPO on the seven benchmarks](../assets/examples/rl/benchmarks-dark.svg#only-dark)

Each panel shows the mean return of the last ten episodes against the number
of ticks; one tick is one environment step.
The matrix on the right gives the share of the last ten episodes that end in
the goal set.

## The seven problems

| `--benchmark` | Plant | State | Action | Control period | Time limit | Goal set |
| --- | --- | --- | --- | --- | --- | --- |
| `pendulum` | Rod pendulum with a weak motor | angle, angular velocity | torque, \(\lvert u \rvert \le 0.1\) N m | 0.01 s | 1002 steps | upright within 0.1 rad and slower than 0.5 rad/s |
| `cartpole` | Cart with a jointed pole | cart position and velocity, pole angle and angular velocity | force, \(\lvert u \rvert \le 10\) N | 0.02 s | 1000 steps | cart near the centre at rest, pole upright at rest |
| `two_tank` | Two coupled tanks with one pump | two levels | inflow, \(u \in [0, 1]\) | 0.1 s | 1500 steps | both levels within 0.05 of the set point 0.4 |
| `three_wheeled_robot` | Unicycle at constant speed 0.15 in the unit square, with a drifting treasure | robot pose, treasure position, radius and velocity | turn rate, \(\lvert u \rvert \le \pi\) | 0.05 s | 1000 steps | exit point \((0, 0.5)\) within 0.05 |
| `omnibot` | Omnidirectional kinematic point | position | velocity, \(u \in [-10, 10]^2\) | 0.01 s | 2000 steps | disc of radius 0.2 around the origin |
| `lunar_lander` | Planar lander with two supports | position, attitude, linear and angular velocity | lateral force \(\lvert F_l \rvert \le 30\), thrust \(\lvert F_t \rvert \le 25\) | 0.01 s | 2000 steps | both supports on the ground, attitude within 0.2 rad |
| `auv` | Planar underwater vehicle | position, attitude, linear and angular velocity | body-frame thrusts in \([-1, 1] \times [-0.5, 0.5]\) | 0.02 s | 1500 steps | hole in the surface, \(\lvert x \rvert \le 0.4\), \(y \ge 4\) |

The pendulum, the two tanks, the omnibot, and the lander integrate one control
period with ten explicit Euler sub-steps.
The cart-pole and the robot use one Euler step, and the underwater vehicle a
semi-implicit Euler step, as in their reference implementations.
The two tanks, the omnibot, and the lander have a workspace; leaving it ends
the episode with a failure penalty.

## A benchmark is a dataclass

A benchmark is a frozen dataclass with the right-hand side of the dynamics,
the running cost, the observation map, the initial-state distribution, the
action bounds, and the terminal sets.
It contains no Regelum code.

```python
@dataclass(frozen=True)
class PendulumSwingUp(Benchmark):
    name: str = "pendulum"
    dt: float = 0.01
    max_episode_steps: int = 1002
    reward_scale: float = 0.5
    torque_max: float = 0.1

    def dynamics(self, x: Array, u: Array) -> Array:
        torque_gravity = self.gravity * self.mass * self.length * np.sin(x[0]) / 2.0
        return np.array([x[1], (torque_gravity + u[0]) / self.inertia])

    def cost(self, x: Array, u: Array) -> float:
        return angle_normalize(x[0]) ** 2 + 0.1 * x[1] ** 2 + 0.001 * u[0] ** 2

    def observe(self, x: Array) -> Array:
        return np.array([np.cos(x[0]), np.sin(x[0]), x[1]])

    def goal(self, x: Array) -> bool:
        return bool(abs(angle_normalize(x[0])) <= self.angle_tol and abs(x[1]) <= self.velocity_tol)
```

A new control problem is a new dataclass and one line in the registry
`BENCHMARKS` of `examples/rl/benchmarks/__init__.py`.
The training systems of TD3, SAC, and PPO take it without a change.

Every port was compared with its reference implementation on 1000 random
states and actions.
The transitions, the rewards, and the observations agree to single precision,
and the goal and failure flags agree in every sample.

## Short training runs

Every algorithm ran once on every benchmark with seed 1 on a CPU: TD3 and SAC
for 100 000 ticks with `--learning-starts 5000`, PPO for 300 000 ticks.

```sh
uv run --group torch python -m examples.rl.td3 --benchmark cartpole --total-steps 100000 --learning-starts 5000 \
    --log docs/assets/examples/rl/runs/td3_cartpole.json
uv run --group torch python -m examples.rl.sac --benchmark cartpole --total-steps 100000 --learning-starts 5000 \
    --log docs/assets/examples/rl/runs/sac_cartpole.json
uv run --group torch python -m examples.rl.ppo --benchmark cartpole --total-steps 300000 \
    --log docs/assets/examples/rl/runs/ppo_cartpole.json
uv run python -m examples.rl.report
```

The last command reads the saved records, draws the figure above, and writes
this table.

--8<-- "docs/assets/examples/rl/results.md"

The runs are short checks that every training system learns on every plant;
they are single seeds with the default hyperparameters of the reference
implementations.

- **Two tanks.** All three algorithms bring both levels to the set point in
  every one of the last ten episodes.
- **Cart-pole.** TD3 and SAC swing the pole up and hold it in all of the last
  ten episodes.
  PPO raises its return from \(-16452\) to \(-5518\) in 300 000 ticks.
- **Pendulum.** SAC reaches the goal set in all of the last ten episodes and
  TD3 in four of them.
  PPO keeps its return near \(-3544\) in this budget.
- **Omnibot.** SAC and PPO reach the goal disc in all of the last ten
  episodes.
- **Lunar lander.** TD3 and SAC land in eight of the last ten episodes, and
  PPO in all ten.
- **Three-wheeled robot.** SAC reaches the exit in six of the last ten
  episodes.
- **Underwater vehicle.** The return of TD3 rises from \(-7646\) to \(-4414\)
  and that of SAC from \(-6735\) to \(-3532\) in 100 000 ticks.

The on-policy system runs about 1000 ticks per second, because most ticks
carry no update; TD3 runs about 140 and SAC about 75 ticks per second with one
critic step per tick.

??? example "Full source: `examples/rl/benchmarks/base.py`"

    ```python
    --8<-- "examples/rl/benchmarks/base.py"
    ```

??? example "Full source: `examples/rl/report.py`"

    ```python
    --8<-- "examples/rl/report.py"
    ```
