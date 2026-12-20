# Reinforcement learning on Regelum

Reinforcement-learning algorithms written as phased reactive systems: the plant,
the controller, the critic and actor updates, the replay buffer, and the loggers
are nodes; an environment step, a training step, and the episode boundary are
phases with guarded transitions. One tick is one environment step.

The implementations follow the single-file algorithms of CleanRL and the
conventions of Stable-Baselines3; the control problems are those of the CALF
papers.

| Module | Content |
| --- | --- |
| `benchmarks/` | Seven control problems in plain numpy (dynamics, cost, observation, initial states, goal and failure sets): pendulum, cart-pole, two tanks, three-wheeled robot, omnibot, lunar lander, AUV. |
| `environment.py` | Generic nodes `Plant`, `Task`, `Episode`, `EpisodeLog` and the episode-boundary phases `reset` and `rearm`. |
| `replay.py` | `ReplayBuffer` and `BatchSampler` nodes of the off-policy algorithms. |
| `td3.py` | Twin Delayed DDPG in PyTorch, after CleanRL `td3_continuous_action.py`. |
| `td3_jax.py` | The same TD3 system with JAX, Flax, and Optax networks. |
| `sac.py` | Soft Actor-Critic, after CleanRL `sac_continuous_action.py`. |
| `ppo.py` | Proximal Policy Optimization, after CleanRL `ppo_continuous_action.py`. |
| `training.py` | Runner, summary, and the storyboard figure shared by the algorithms. |
| `figure.py` | Redraws the figure of one run from its `--log` file. |
| `report.py` | Learning curves and the results table over all recorded runs. |

PyTorch and JAX are optional dependencies of the repository (dependency groups
`torch` and `jax`); the Regelum core imports neither.

```sh
uv run --group torch python -m examples.rl.td3 --benchmark pendulum --total-steps 100000 --learning-starts 5000
uv run --group torch python -m examples.rl.sac --benchmark pendulum --total-steps 100000
uv run --group torch python -m examples.rl.ppo --benchmark omnibot --total-steps 300000
uv run --group jax python -m examples.rl.td3_jax --benchmark pendulum --total-steps 100000 --learning-starts 5000
```

Each command prints the compile status and the node schedule of every phase,
then the mean episode return every 10 000 ticks, and a summary.
`--output FILE.svg` writes the figure in a light and a dark variant and
`--log FILE.json` the episode records.

```sh
uv run python -m examples.rl.figure docs/assets/examples/rl/runs/td3_pendulum.json --output td3_pendulum.svg
uv run python -m examples.rl.report
```

The documentation pages are under `docs/examples/`: `rl.md` (overview),
`rl_td3.md`, `rl_sac.md`, `rl_ppo.md`, and `rl_benchmarks.md`.
