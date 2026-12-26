# Benchmarks

The package `examples/rl/benchmarks` holds seven goal-reaching control problems in plain numpy, and `examples/rl/report.py` collects the runs of TD3, SAC and PPO on all of them into one table, learning curves and a rollout gallery.

![Greedy rollouts of the trained policies on the seven benchmarks](../assets/examples/rl_benchmarks/rl_benchmarks.gif#only-light)
![Greedy rollouts of the trained policies on the seven benchmarks](../assets/examples/rl_benchmarks/rl_benchmarks-dark.gif#only-dark)

## What this example shows

The figure above shows, for each benchmark, the greedy rollout of the trained policy of the algorithm with the best last-10 success on that benchmark; the panels are labelled with the benchmark and the algorithm. Every benchmark runs with every algorithm of the package: the [shared environment nodes](rl.md) take the benchmark as a constructor argument and `--benchmark NAME` selects it. The report reads the JSON logs, draws the learning curves, writes the results table and renders the rollouts with the same benchmark drawings as the GIFs.

## Where it comes from

- A. Bolychev, G. Malaniya, P. Osinenko, "Critic Monotone Envelope for Assisting Reinforcement Learning Agents", SSRN Electronic Journal, 2026. [DOI](https://doi.org/10.2139/ssrn.6899837) - all seven environments: their dynamics, costs and rewards, observation maps, initial-state distributions, goal and failure sets and time limits, ported from `code/calf_envelope/envs/` of [aidagroup/calf-envelope](https://github.com/aidagroup/calf-envelope) (`systems.py`, `goal_tasks.py`, `cartpole.py`, `cartpole_goal.py`, `auv.py`, `auv_goal.py`, `robot_nav.py`, `tasks.py`). The nominal policies and fallback regions of that package are not part of these benchmark dataclasses.
- G. Malaniya, A. Bolychev, P. Osinenko, "A Universal Policy Wrapper With Guarantees", IEEE Access, 2026. [DOI](https://doi.org/10.1109/ACCESS.2026.3747895) - the cart-pole swing-up, contaminated-zone AUV and treasure-collecting robot formulations (Appendix E.2-E.4 of the preprint and the `calf-wrapper` files from which `code/calf_envelope/envs/cartpole.py`, `auv.py` and `robot_nav.py` are transcribed: dynamics, rewards, initial distributions, goals and time limits).
- M. Towers et al., "Gymnasium: A Standard Interface for Reinforcement Learning Environments", arXiv:2407.17032, 2024. [arXiv](https://arxiv.org/abs/2407.17032) - the pendulum observation and reward form and the running normalisation statistics reused by PPO (see the [PPO page](rl_ppo.md)).
- The numpy ports, the `Benchmark` protocol and the report are written for this example.

## Structure

A benchmark is a frozen dataclass in `examples/rl/benchmarks/` with the right-hand side \(f(x, u)\) of the continuous-time dynamics, the running cost \(c(x, u)\), the observation map, the initial-state distribution, the action bounds, and the goal and failure sets. It contains no Regelum code. One control period of length \(\Delta t\) is integrated by \(n\) explicit Euler substeps,

\[
x_{j+1} = x_j + \frac{\Delta t}{n} f(x_j, u), \qquad j = 0, \dots, n - 1,
\]

or by the semi-implicit step of the AUV. The reward of a transition \((x, u, x^+)\) is

\[
r = -\rho\,c(x, u) + b\cdot[x^+ \in \mathcal G] - p\cdot[x^+ \notin \mathcal W],
\]

with reward scale \(\rho\), goal bonus \(b\), failure penalty \(p\), goal set \(\mathcal G\) and workspace \(\mathcal W\). Several benchmarks evaluate the reward at the state after the transition, as their reference implementations do; the `reward` override documents this. An episode terminates with success when the state enters \(\mathcal G\) and with failure when it leaves \(\mathcal W\); otherwise it is truncated at the time limit. The plant, task and episode nodes are described on the [overview page](rl.md#structure).

### The seven environments

| `--benchmark` | State | Observation | Action | Goal set | Source |
| --- | --- | --- | --- | --- | --- |
| `pendulum` | \((\theta, \omega)\), \(\theta = 0\) upright | \((\cos\theta, \sin\theta, \omega)\) | torque \(\tau \in [-0.1, 0.1]\) N m | \(\lvert\operatorname{wrap}(\theta)\rvert \le 0.1\), \(\lvert\omega\rvert \le 0.5\) | `Pendulum` and `pendulum_goal` |
| `cartpole` | \((x, \dot x, \theta, \dot\theta)\), \(\theta = 0\) upright | \((x, \dot x, \cos\theta, \sin\theta, \dot\theta)\) | force \(F \in [-10, 10]\) N | observation within \((0.3, 0.3, 0.05, 0.05, 0.05)\) of \((0, 0, 1, 0, 0)\) | `CartPoleSwingup` and `cartpole_goal` (CALF-Wrapper E.2) |
| `two_tank` | levels \((h_1, h_2)\) | \((h_1 - 0.4, h_2 - 0.4)\) | inflow \(u \in [0, 1]\) | \(\max_i \lvert h_i - 0.4\rvert \le 0.05\) | `TwoTank` and `twotank_goal` |
| `three_wheeled_robot` | robot pose, treasure position, radius and velocity, noise seed, step | robot \((x, y, \cos\theta, \sin\theta)\), exit, treasure \((x, y, r)\) | turn rate \(\omega \in [-\pi, \pi]\) | distance to \((0, 0.5)\) at most 0.05 | `RobotNavCatch` (CALF-Wrapper E.4) |
| `omnibot` | \((x, y)\) | \((x, y)\) | velocity \(u \in [-10, 10]^2\) | \(\lVert x\rVert \le 0.2\) | `Omnibot` and `omnibot_goal` |
| `lunar_lander` | \((x, y, \theta, v_x, v_y, \omega)\) | state minus \((0, 1, 0, 0, 0, 0)\) | lateral force \(F_l \in [-30, 30]\), thrust \(F_t \in [-25, 25]\) | both supports on the ground, \(y > 0\), \(\lvert\operatorname{wrap}(\theta)\rvert \le 0.2\) | `LunarLander` and `lander_goal` |
| `auv` | \((x, y, \theta, v_x, v_y, \omega)\) | \((x, y, \cos\theta, \sin\theta, v_x, v_y, \omega)\) | body-frame thrusts \((F_{\parallel}, F_{\perp}) \in [-1, 1] \times [-0.5, 0.5]\) | \(\lvert x\rvert \le 0.4\), \(y \ge 4\) | `AUV` and `auv_goal` (CALF-Wrapper E.3) |

The two tanks, the omnibot and the lander have a workspace: leaving it ends the episode with the failure penalty. The robot catches a drifting treasure before reaching the exit; the underwater vehicle pays an extra cost in the contaminated zone. The full reward and cost expressions are in the docstrings of the benchmark modules below.

## Steps

### 1. Environment

The shared environment nodes in `examples/rl/common/environment.py` turn a benchmark into the phase graph of every training system: `Plant` owns the state and integrates the benchmark in `step` or draws a fresh initial state in `reset`; `Task` evaluates `reward` and the terminal flags; `Episode` counts steps, accumulates the return, truncates at `max_episode_steps` and raises `done`; `EpisodeLog` appends the episode record. In the off-policy algorithms the replay buffer stores `terminated` but not `truncated`, so the critics bootstrap through the time limit; GAE uses the episode-end flag of the rollout.

### 2. Training

Every algorithm ran once on every benchmark with seed 1 on a CPU: TD3 and SAC for 100 000 ticks with `--learning-starts 5000`, PPO for 300 000 ticks, with two longer budgets: TD3 on the pendulum for 200 000 ticks, and the underwater vehicle for 400 000 ticks (TD3, SAC) and 3 000 000 ticks (PPO); TD3-JAX ran on the pendulum with the same settings as TD3. The logs are in `docs/assets/examples/rl_benchmarks/runs/`.

```bash
uv run --group torch python -m examples.rl.td3 --benchmark cartpole --total-steps 100000 --learning-starts 5000 --seed 1 \
    --log docs/assets/examples/rl_benchmarks/runs/td3_cartpole.json
uv run --group torch python -m examples.rl.sac --benchmark cartpole --total-steps 100000 --learning-starts 5000 --seed 1 \
    --log docs/assets/examples/rl_benchmarks/runs/sac_cartpole.json
uv run --group torch python -m examples.rl.ppo --benchmark cartpole --total-steps 300000 --seed 1 \
    --log docs/assets/examples/rl_benchmarks/runs/ppo_cartpole.json
uv run --group torch --group jax python -m examples.rl.report
```

The last command reads the saved records, draws the learning curves and the gallery, rebuilds the per-page figures and structure graphs, and writes the results table.

### 3. What we get

The report writes `rl_benchmarks/results.md`, `rl_benchmarks/rl_benchmarks.svg` and `rl_benchmarks/rl_benchmarks.gif` (with dark twins), the storyboard figures `rl_td3/rl_td3.svg`, `rl_td3/rl_td3_jax.svg`, `rl_sac/rl_sac.svg`, `rl_ppo/rl_ppo.svg`, their structure graphs `rl_*/rl_*_graph.svg`, and the rollout GIFs `rl_td3/rl_td3.gif`, `rl_td3/rl_td3_jax.gif`, `rl_sac/rl_sac.gif` and `rl_ppo/rl_ppo.gif`.

## Result

What was run: 21 full runs, one per algorithm and benchmark, each with seed 1; the budget of every run is in the column Ticks of the table. The report below is rebuilt from their logs in `docs/assets/examples/rl_benchmarks/runs/`.

![Learning curves of TD3, SAC and PPO on the seven benchmarks](../assets/examples/rl_benchmarks/rl_benchmarks.svg#only-light)
![Learning curves of TD3, SAC and PPO on the seven benchmarks](../assets/examples/rl_benchmarks/rl_benchmarks-dark.svg#only-dark)

Each panel shows the mean return of the last ten episodes against thousand ticks; the matrix on the right gives the share of the last ten episodes that end in the goal set. One tick is one environment step.

--8<-- "docs/assets/examples/rl_benchmarks/results.md"

The runs are single seeds with the hyperparameters of the reference implementations, except the budget and the 5 000 warm-up ticks of TD3 (CleanRL: 25 000); they are short checks of the training systems on every plant, not a comparison of the algorithms. All runs shared one CPU, so the wall times in the table include that load.

- **Two tanks.** All three algorithms bring both levels to the set point in every one of the last ten episodes.
- **Cart-pole.** TD3 and SAC swing the pole up and hold it in all of the last ten episodes; PPO raises its return from \(-16451.8\) to \(-5518.5\) in 300 000 ticks.
- **Pendulum.** TD3 and SAC reach the goal set in all of the last ten episodes; PPO keeps its return near \(-3544\) in this budget.
- **Omnibot.** SAC and PPO reach the goal disc in all of the last ten episodes.
- **Lunar lander.** TD3 and SAC land in eight of the last ten episodes, and PPO in all ten.
- **Three-wheeled robot.** SAC reaches the exit in six of the last ten episodes.
- **Underwater vehicle.** TD3 reaches the opening in nine of the last ten episodes, and its return rises from \(-7645.7\) to \(-1590.4\). The return of SAC rises from \(-6735.4\) to \(-2441.1\) and that of PPO from \(-7541.4\) to \(-6698.6\). This benchmark depends on the seed: with seed 2 and the same budgets TD3 reaches the opening in ten, PPO in nine and SAC in two of the last ten episodes.

### Selected rollouts

The same rollouts at full size: TD3 steers the underwater vehicle around the tip of the zone to the boat, PPO lands the lunar lander upright, and SAC drives the robot to the exit. The arrows on the vehicle are its two thrusts.

![Underwater vehicle, TD3](../assets/examples/rl_benchmarks/auv.gif#only-light){ width="32%" }
![Lunar lander, PPO](../assets/examples/rl_benchmarks/lunar_lander.gif#only-light){ width="32%" }
![Three-wheeled robot, SAC](../assets/examples/rl_benchmarks/three_wheeled_robot.gif#only-light){ width="32%" }
![Underwater vehicle, TD3](../assets/examples/rl_benchmarks/auv-dark.gif#only-dark){ width="32%" }
![Lunar lander, PPO](../assets/examples/rl_benchmarks/lunar_lander-dark.gif#only-dark){ width="32%" }
![Three-wheeled robot, SAC](../assets/examples/rl_benchmarks/three_wheeled_robot-dark.gif#only-dark){ width="32%" }

In these runs the on-policy system makes about 900 ticks per second, because most ticks carry no update; TD3 makes 100 to 140 and SAC 70 to 90 ticks per second with one critic step per tick. The gallery GIF shows, for every benchmark, the greedy rollout of the algorithm with the best last-10 success (ties broken by the last-10 mean return): TD3 on the pendulum and the underwater vehicle, SAC on the cart-pole and three-wheeled robot, PPO on the two tanks, omnibot and lunar lander.

## Run it

Run one algorithm on one benchmark with `--benchmark NAME`. Without flags each algorithm runs a short smoke run that writes its smoke-run figure, structure graph and rollout GIF to `outputs/rl_td3`, `outputs/rl_td3_jax`, `outputs/rl_sac` or `outputs/rl_ppo` (`outputs/` is git-ignored; see the algorithm pages for the full option tables). `--output-dir DIR` redirects the smoke-run outputs.

```bash
uv run --group torch python -m examples.rl.td3 --benchmark pendulum
uv run --group jax python -m examples.rl.td3_jax --benchmark pendulum
uv run --group torch python -m examples.rl.sac --benchmark pendulum
uv run --group torch python -m examples.rl.ppo --benchmark omnibot
```

The page assets are produced only by `examples.rl.report` from the saved JSON logs in `docs/assets/examples/rl_benchmarks/runs/`; rerun a full-budget command with `--log` (see the algorithm pages) followed by `uv run --group torch --group jax python -m examples.rl.report` to regenerate them.

| Option | Default | Meaning |
| --- | --- | --- |
| `--benchmark` | `pendulum` | One of the seven benchmark names in the table above |
| `--runs` (report) | `docs/assets/examples/rl_benchmarks/runs` | Directory of the JSON logs |
| `--assets-dir` (report) | `docs/assets/examples` | Root of the per-page assets; `rl_td3`, `rl_sac`, `rl_ppo` and `rl_benchmarks` are written below it |

## Source code

??? example "examples/rl/benchmarks/base.py"

    ```python
    --8<-- "examples/rl/benchmarks/base.py"
    ```

??? example "examples/rl/report.py"

    ```python
    --8<-- "examples/rl/report.py"
    ```

??? example "examples/rl/common/figures.py"

    ```python
    --8<-- "examples/rl/common/figures.py"
    ```

??? example "examples/rl/common/render.py"

    ```python
    --8<-- "examples/rl/common/render.py"
    ```
