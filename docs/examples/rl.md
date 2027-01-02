# Reinforcement Learning on Regelum

The package `examples/rl` writes reinforcement-learning training loops as phased reactive systems: one tick is one environment step, and `system.run(n)` is the training loop.

![Greedy rollouts of the trained policies on the seven benchmarks](../assets/examples/rl_benchmarks/rl_benchmarks.gif#only-light)
![Greedy rollouts of the trained policies on the seven benchmarks](../assets/examples/rl_benchmarks/rl_benchmarks-dark.gif#only-dark)

## What this example shows

We train TD3, SAC and PPO, and CALF (the Critic Monotone Envelope on top of TD3), on the seven goal-reaching control problems of the Critic Monotone Envelope benchmark suite and record the result of every run. The plant, the task, the episode boundary, the replay buffer, the networks, the learner steps, the nominal policy, the critic certificate and the logger are nodes, and the guarded branches between them — warm-up or learning, critic-only or delayed actor update, rollout or update, learned or nominal action — are phases that the compiler proves exhaustive and terminating. One tick is one environment step; an episode boundary is a guarded branch to two ephemeral phases, so the training loop is the runtime itself.

## Where it comes from

- S. Huang, R. F. J. Dossa, C. Ye, J. Braga, D. Chakraborty, K. Mehta, J. G. M. Araújo, "CleanRL: High-quality Single-file Implementations of Deep Reinforcement Learning Algorithms", Journal of Machine Learning Research 23(274):1-18, 2022. [JMLR](https://jmlr.org/papers/v23/21-1342.html) - the single-file implementations whose networks, hyperparameters and update rules are followed; exact files [td3_continuous_action.py](https://github.com/vwxyzjn/cleanrl/blob/master/cleanrl/td3_continuous_action.py), [td3_continuous_action_jax.py](https://github.com/vwxyzjn/cleanrl/blob/master/cleanrl/td3_continuous_action_jax.py), [sac_continuous_action.py](https://github.com/vwxyzjn/cleanrl/blob/master/cleanrl/sac_continuous_action.py) and [ppo_continuous_action.py](https://github.com/vwxyzjn/cleanrl/blob/master/cleanrl/ppo_continuous_action.py).
- A. Raffin, A. Hill, A. Gleave, A. Kanervisto, M. Ernestus, N. Dormann, "Stable-Baselines3: Reliable Reinforcement Learning Implementations", Journal of Machine Learning Research 22(268):1-8, 2021. [JMLR](https://jmlr.org/papers/v22/20-1364.html) - the convention for the normalised action box and entropy target (SAC) and for bootstrapping through the time limit: the replay buffer stores `terminated`, not `truncated`.
- A. Bolychev, G. Malaniya, P. Osinenko, "Critic Monotone Envelope for Assisting Reinforcement Learning Agents", SSRN Electronic Journal, 2026. [DOI](https://doi.org/10.2139/ssrn.6899837) - the seven benchmark tasks, their dynamics, costs, initial states, goal and failure sets and time limits, and the CALF decision rule with its nominal policies, fallback sets and per-task constants. The implementation is in [aidagroup/calf-envelope](https://github.com/aidagroup/calf-envelope) under `code/calf_envelope/`; the nominal policies and task constants are ported to `examples/rl/nominal.py` and `examples/rl/presets.py`.
- G. Malaniya, A. Bolychev, P. Osinenko, "A Universal Policy Wrapper With Guarantees", IEEE Access, 2026. [DOI](https://doi.org/10.1109/ACCESS.2026.3747895) - the cart-pole swing-up, contaminated-zone AUV and treasure-collecting robot formulations (Appendix E.2-E.4), from which the corresponding `calf_envelope` modules are transcribed.
- M. Towers et al., "Gymnasium: A Standard Interface for Reinforcement Learning Environments", arXiv:2407.17032, 2024. [arXiv](https://arxiv.org/abs/2407.17032) - the form of the pendulum observation and reward, and the running mean and variance update of Gymnasium's observation and reward normalisation wrappers used by PPO.
- The phased-reactive formulation, the nodes `Plant`, `Task`, `Episode`, `EpisodeLog`, `ReplayBuffer` and `BatchSampler`, the learner nodes and their wiring are written for this example; no hardware results are reported.

## Structure

Every tick of a training system is one environment step: `step` integrates the plant, `judge` evaluates the task and updates the episode counters, the phases of the algorithm store the transition and update the learners, and `log` records the tick. After `log` comes the part that all algorithms share, the episode boundary:

```mermaid
flowchart LR
    log -->|"Episode.done"| reset
    log -->|else| done([⊥])
    reset --> rearm
    rearm --> done
```

The environment is three nodes, `Plant`, `Task` and `Episode`, and the `EpisodeLog` that records finished episodes. Every algorithm takes them from `examples/rl/common/environment.py`:

| Node | Phases | What it does | State |
| --- | --- | --- | --- |
| `Plant` | `step`, `reset` | One control period \(x^+ = F(x, u)\); a fresh initial state at the episode boundary | `state`, `observation`, `previous_state`, `previous_observation`, `applied_action` |
| `Task` | `judge` | Reward and terminal flags of the transition of this tick | `reward`, `terminated`, `success` |
| `Episode` | `judge`, `rearm` | Step counter, return, time limit, and the flag `done` | `index`, `step`, `episode_return`, `truncated`, `done` |
| `EpisodeLog` | `reset` | One record per finished episode | `episodes` |

`episode_boundary` returns the two guards of the graph above:

| Guard | Condition | Next phase |
| --- | --- | --- |
| `episode-ended` | `Episode.done` | `reset`, then `rearm`, then terminate |
| `episode-continues` | else | terminate |

In `reset`, `Plant` draws the next initial state and `EpisodeLog` appends the record of the episode that ended; in `rearm`, `Episode` increments the index, clears the counters and lowers `done`.

## The seven benchmarks

A benchmark is a frozen dataclass of plain numpy in `examples/rl/benchmarks/`: right-hand side \(f(x, u)\), running cost \(c(x, u)\), observation map, initial-state distribution, action bounds, goal set \(\mathcal G\) and failure set. The nodes are generic and take the benchmark as a constructor argument; `--benchmark NAME` selects it on the command line.

| `--benchmark` | Plant | State | Action | Goal set | Source |
| --- | --- | --- | --- | --- | --- |
| [`pendulum`](rl_benchmarks.md#the-seven-environments) | Quanser-like rod pendulum with a weak motor | angle, angular velocity | torque, \(\lvert u\rvert \le 0.1\) N m | upright within 0.1 rad and slower than 0.5 rad/s | Critic Monotone Envelope, `Pendulum` and `pendulum_goal` |
| [`cartpole`](rl_benchmarks.md#the-seven-environments) | Cart with a jointed pole | cart position and velocity, pole angle and angular velocity | horizontal force, \(\lvert u\rvert \le 10\) N | observation within \((0.3, 0.3, 0.05, 0.05, 0.05)\) of the upright rest | Critic Monotone Envelope, `CartPoleSwingup` and `cartpole_goal` |
| [`two_tank`](rl_benchmarks.md#the-seven-environments) | Two coupled tanks with one inflow pump | two levels | inflow, \(u \in [0, 1]\) | both levels within 0.05 of 0.4 | Critic Monotone Envelope, `TwoTank` and `twotank_goal` |
| [`three_wheeled_robot`](rl_benchmarks.md#the-seven-environments) | Constant-speed robot catching a drifting treasure in the unit square | robot pose, treasure position, radius and velocity | turn rate, \(\lvert u\rvert \le \pi\) | exit \((0, 0.5)\) within 0.05 | Critic Monotone Envelope, `RobotNavCatch` |
| [`omnibot`](rl_benchmarks.md#the-seven-environments) | Omnidirectional kinematic point | position | velocity, \(u \in [-10, 10]^2\) | disc of radius 0.2 around the origin | Critic Monotone Envelope, `Omnibot` and `omnibot_goal` |
| [`lunar_lander`](rl_benchmarks.md#the-seven-environments) | Planar lander with two supports | position, attitude, linear and angular velocity | lateral force \(\lvert F_l\rvert \le 30\), thrust \(\lvert F_t\rvert \le 25\) | both supports on the ground, \(y > 0\), \(\lvert\operatorname{wrap}(\theta)\rvert \le 0.2\) | Critic Monotone Envelope, `LunarLander` and `lander_goal` |
| [`auv`](rl_benchmarks.md#the-seven-environments) | Planar underwater vehicle with a contaminated zone | position, attitude, linear and angular velocity | body-frame thrusts in \([-1, 1] \times [-0.5, 0.5]\) | hole in the surface, \(\lvert x\rvert \le 0.4\), \(y \ge 4\) | Critic Monotone Envelope, `AUV` and `auv_goal` |

The [benchmarks page](rl_benchmarks.md) describes the seven problems in detail and holds the results table, learning curves and the gallery of the trained policies.

## Shared modules

| Module | Content |
| --- | --- |
| `examples/rl/common/environment.py` | `Plant`, `Task`, `Episode`, `EpisodeLog`, `EpisodeRecord`, `episode_boundary` |
| `examples/rl/common/replay.py` | `ReplayStorage`, `Batch`, `ReplayBuffer`, `BatchSampler`, `RolloutStorage` |
| `examples/rl/common/networks.py` | the PyTorch networks of TD3, SAC and PPO, `polyak_update`, `layer_init` |
| `examples/rl/common/networks_jax.py` | the Flax networks and jitted critic and actor steps of TD3-JAX |
| `examples/rl/common/training.py` | `train`, `TrainingResult`, the JSON log, the summary, `RunningMeanStd` |
| `examples/rl/common/evaluation.py` | the greedy rollout of a trained policy on a fresh seeded episode |
| `examples/rl/common/figures.py` | the training storyboard, the learning-curve report and paper figures, the saved run assets |
| `examples/rl/common/render.py` | one drawing per benchmark and the rollout GIF scenes |
| `examples/rl/benchmarks/` | the seven control problems in plain numpy, unchanged in dynamics |
| `examples/rl/{td3,td3_jax,sac,ppo,calf}.py` | one algorithm each: its nodes, `build_system`, `Options` and `main` |
| `examples/rl/nominal.py` | the nominal policies, goal distances and fallback sets of the seven benchmarks (ports of the CALF repository) |
| `examples/rl/presets.py` | the per-benchmark budgets, seeds and hyperparameters selected by `--benchmark`, and the CALF task constants |
| `examples/rl/report.py` | the results table, learning curves (return and success), structure graphs, rollout GIFs, gallery and the single-column paper PDF |

## Run it

PyTorch and JAX are optional dependency groups of the repository; the Regelum core imports neither. The default run of each algorithm is a short smoke run under three minutes on a CPU, and it writes its smoke-run figure, structure graph and rollout GIF to `outputs/rl_td3`, `outputs/rl_td3_jax`, `outputs/rl_sac`, `outputs/rl_ppo` or `outputs/rl_calf` (`outputs/` is git-ignored); the full commands behind the results are on the algorithm pages. When flags are present, `--benchmark NAME` selects the per-benchmark preset from `examples/rl/presets.py` (budget, seed, hyperparameters and, for CALF, the task constants); the explicit flags still override every field, and `--smoke` forces the short smoke run.

```bash
uv run --group torch python -m examples.rl.td3
uv run --group jax python -m examples.rl.td3_jax
uv run --group torch python -m examples.rl.sac
uv run --group torch python -m examples.rl.ppo
uv run --group torch python -m examples.rl.calf
```

Every module prints the compile status and the phase schedules, the mean episode return while training, the summary and the greedy rollout at the end. `--output-dir DIR` redirects `<page>.svg`, `<page>_graph.svg` and `<page>.gif` with their dark twins; `--log FILE.json` saves the episode records and the rollout trajectory.

The page assets under `docs/assets/examples/` are produced only by `examples.rl.report`, which rebuilds all figures, the table and the GIFs from `docs/assets/examples/rl_benchmarks/runs/`. A full-budget command with `--log` (for example `--benchmark pendulum --seed 1 --log docs/assets/examples/rl_benchmarks/runs/td3_pendulum.json` for TD3; the exact commands are on the algorithm pages) followed by the report regenerates them:

```bash
uv run --group torch --group jax python -m examples.rl.report
```

| Option | Default | Meaning |
| --- | --- | --- |
| `--benchmark` | `pendulum` | One of the seven benchmark names; selects the preset when other flags are present |
| `--total-steps` | short (algorithm page) | Number of environment steps (ticks); the preset sets the saved-run budget |
| `--seed` | `1` | Seed of the plant, the numerical library and the samplers; the preset gives the saved-run seed |
| `--smoke` | false | Force the short smoke run even when other flags are present |
| `--learning-starts` | shortened for the smoke run (TD3, TD3-JAX, SAC) | Tick from which updates run; CleanRL defaults stay in `TD3Config` and `SACConfig` |
| `--output-dir` | `outputs/rl_td3`, `outputs/rl_td3_jax`, `outputs/rl_sac`, `outputs/rl_ppo` | Where the smoke-run figure, structure graph and rollout GIF are written |
| `--log` | none | Write the episode records and the rollout trajectory to this JSON file |
| `--eval-every` | `50_000` (PPO `250_000`) | Frozen-learner goal-reaching checks; 0 disables them |
| `--eval-episodes` | `50` | Fixed initial states per checkpoint (horizon is 10x the training episode length) |
| `--report-every` | `10_000` | Print the running return every this many ticks |

## Source code

??? example "examples/rl/common/environment.py"

    ```python
    --8<-- "examples/rl/common/environment.py"
    ```

??? example "examples/rl/common/replay.py"

    ```python
    --8<-- "examples/rl/common/replay.py"
    ```

??? example "examples/rl/common/training.py"

    ```python
    --8<-- "examples/rl/common/training.py"
    ```

??? example "examples/rl/common/evaluation.py"

    ```python
    --8<-- "examples/rl/common/evaluation.py"
    ```
