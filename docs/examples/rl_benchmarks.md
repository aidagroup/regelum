# Benchmarks

The package `examples/rl/benchmarks` holds seven goal-reaching control problems in plain numpy, and `examples/rl/report.py` collects the runs of TD3, SAC, PPO and CALF on all of them into one table, learning curves (return and success), a success matrix and a rollout gallery.

![Greedy rollouts of the trained policies on the seven benchmarks](../assets/examples/rl_benchmarks/rl_benchmarks.gif#only-light)
![Greedy rollouts of the trained policies on the seven benchmarks](../assets/examples/rl_benchmarks/rl_benchmarks-dark.gif#only-dark)

## What this example shows

The figure above shows, for each benchmark, the greedy rollout of the trained policy of the algorithm with the best last-10 success on that benchmark; the panels are labelled with the benchmark and the algorithm. Every benchmark runs with every algorithm of the package: the [shared environment nodes](rl.md) take the benchmark as a constructor argument, `--benchmark NAME` selects it, and the [CALF page](rl_calf.md) describes the guarded choice between the learned and nominal actions. The report reads the JSON logs, draws the return and success learning curves, writes the results table and the 7 x 4 success matrix, and renders the rollouts with the same benchmark drawings as the GIFs.

## Where it comes from

- A. Bolychev, G. Malaniya, P. Osinenko, "Critic Monotone Envelope for Assisting Reinforcement Learning Agents", SSRN Electronic Journal, 2026. [DOI](https://doi.org/10.2139/ssrn.6899837) - all seven environments: their dynamics, costs and rewards, observation maps, initial-state distributions, goal and failure sets and time limits, ported from `code/calf_envelope/envs/` of [aidagroup/calf-envelope](https://github.com/aidagroup/calf-envelope) (`systems.py`, `goal_tasks.py`, `cartpole.py`, `cartpole_goal.py`, `auv.py`, `auv_goal.py`, `robot_nav.py`, `tasks.py`). The nominal policies, goal distances and fallback sets of that package are ported to `examples/rl/nominal.py`; the benchmark dataclasses contain only the plant, cost, observation, initial states and terminal sets.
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

with reward scale \(\rho\), goal bonus \(b\), failure penalty \(p\), goal set \(\mathcal G\) and workspace \(\mathcal W\). Several benchmarks evaluate the reward at the state after the transition, as their reference implementations do; the `reward` override documents this. An episode terminates with success when the state enters \(\mathcal G\) and with failure when it leaves \(\mathcal W\); otherwise it is truncated at the time limit. The plant, task and episode nodes are described on the [overview page](rl.md#structure). CALF adds the nominal policy, the critic certificate and the guarded `learned | nominal` choice described on the [CALF page](rl_calf.md).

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

Every algorithm ran once on every benchmark on a CPU: 28 cells, one seed per cell (the logs are in `docs/assets/examples/rl_benchmarks/runs/`). CALF, TD3, SAC and PPO use the settings of the Critic Monotone Envelope paper where the paper has a setting: TD3, SAC and CALF run for 1.5e6 steps, PPO for 5e6 steps; TD3 starts learning after 25 000 steps, SAC after 5 000 with fixed `alpha = 0.2`; CALF uses the task constants, `f = 0.35` and the same TD3 settings as TD3. The seven cells where the paper settings failed on our seed/settings keep tuned successful runs and are marked `(tuned)` in the table: TD3 pendulum (paper seed 1 ended at 0.50 goal rate; tuned 200k, warm-up 5 000), PPO pendulum, cart-pole and omnibot, and SAC cart-pole, omnibot and three-wheeled robot (paper fixed-alpha goal rates 0.00-0.44). TD3 omnibot's paper-settings seed 1 run succeeded (goal rate 1.00). The budgets, seeds and overrides are in the per-benchmark presets in `examples/rl/presets.py`, selected by `--benchmark`; command-line flags override any field, and `--smoke` keeps the short smoke run. Dynamics, cost and reward definitions, goal and failure sets, initial distributions and time limits are unchanged. TD3-JAX ran once on the pendulum and is shown on the [TD3 page](rl_td3.md).

Two metrics of the paper are recorded for every training run: the return over the last 50 training episodes, and the goal-reaching rate of the frozen learner checked every 50 000 steps for TD3, SAC and CALF and every 250 000 steps for PPO. Each check evaluates the deterministic learner without exploration noise (with the CALF decision rule for CALF) from the same 50 initial states over long episodes, 10 times the training episode length. The nominal policy alone is evaluated on 500 fresh episodes of the training length and appears as a separate row in the table and as the dashed line in the return panels.

```bash
uv run --group torch python -m examples.rl.td3 --benchmark pendulum --seed 1 \
    --log docs/assets/examples/rl_benchmarks/runs/td3_pendulum.json
uv run --group torch python -m examples.rl.sac --benchmark pendulum --seed 1 \
    --log docs/assets/examples/rl_benchmarks/runs/sac_pendulum.json
uv run --group torch python -m examples.rl.ppo --benchmark omnibot --seed 1 \
    --log docs/assets/examples/rl_benchmarks/runs/ppo_omnibot.json
uv run --group torch python -m examples.rl.calf --benchmark pendulum --seed 1 \
    --log docs/assets/examples/rl_benchmarks/runs/calf_pendulum.json
uv run --group torch --group jax python -m examples.rl.report
```

The same command with `--benchmark NAME --seed SEED` reproduces any cell; the benchmark name selects the preset row and the log file name is listed in the result section. The last command reads the saved records, draws the return and success curves and the gallery, rebuilds the per-page figures, structure graphs and rollout GIFs, and writes the results table.

### 3. What we get

The report writes `rl_benchmarks/results.md`, `rl_benchmarks/rl_benchmarks.svg` and `rl_benchmarks/rl_benchmarks.gif` (with dark twins), the storyboard figures `rl_td3/rl_td3.svg`, `rl_td3/rl_td3_jax.svg`, `rl_sac/rl_sac.svg`, `rl_ppo/rl_ppo.svg`, `rl_calf/rl_calf.svg`, their structure graphs `rl_*/rl_*_graph.svg`, and the rollout GIFs `rl_td3/rl_td3.gif`, `rl_td3/rl_td3_jax.gif`, `rl_sac/rl_sac.gif`, `rl_ppo/rl_ppo.gif` and `rl_calf/rl_calf.gif`. Each panel of the learning-curve figure shows the return (rolling mean over 50 training episodes) with the nominal policy as a dashed line and the goal-reaching rate of the saved learners at the checkpoints. The optional `--paper-pdf PATH` writes the single-column 3.45 in vector PDF with the seven learning-curve panels and the 7 x 4 final goal-reaching matrix.

## Result

What was run: 28 full runs, one per algorithm and benchmark, with the presets in `examples/rl/presets.py`; 21 use the paper settings and 7 are marked tuned (TD3 pendulum, PPO pendulum/cart-pole/omnibot, SAC cart-pole/omnibot/three-wheeled robot). The budget and seed of every run are in the table; the report below is rebuilt from the logs in `docs/assets/examples/rl_benchmarks/runs/`.

![Learning curves of TD3, SAC, PPO and CALF on the seven benchmarks](../assets/examples/rl_benchmarks/rl_benchmarks.svg#only-light)
![Learning curves of TD3, SAC, PPO and CALF on the seven benchmarks](../assets/examples/rl_benchmarks/rl_benchmarks-dark.svg#only-dark)

Each panel shows the mean return of the last 50 training episodes against thousand ticks, with the nominal policy alone as a dashed line; the lower strip gives the goal-reaching rate of the frozen learner at the saved checkpoints (every 50 000 ticks for TD3/SAC/CALF, 250 000 for PPO; 50 fixed initial states, 10x episode horizon). The matrix on the right gives the final goal-reaching rate. One tick is one environment step.

--8<-- "docs/assets/examples/rl_benchmarks/results.md"

The runs are single seeds; the tuned cells are those where the paper settings failed on our seed/settings. Every final cell has last-50 training success at least 0.86. All four algorithms reach last-50 success 1.00 and final goal rate 1.00 on the pendulum, two tanks and lunar lander (TD3 lunar is 0.98 at the final checkpoint); TD3 lunar last-50 return is -82.9 against the paper -83.2. All wall times in the table shared one CPU and include checkpoint evaluations.

- **Pendulum.** TD3 tuned (200k, warm-up 5 000) reaches goal rate 1.00 with last-50 return -276.1; SAC paper-settings 1.5M reaches -306.0 and 1.00; PPO tuned 1M (`num_minibatches=64`) reaches -291.4 and 1.00; CALF reaches -452.2 (last-10 -251.0) with goal rate 1.00 at every checkpoint (paper CALF -365 ± 21, 1.00).
- **Cart-pole.** TD3 last-50 -157.5 (goal 0.98), CALF -161.9 (goal 1.00, paper -158 ± 4), SAC tuned 200k autotune -165.8 (goal 1.00), PPO tuned 1M `gamma=0.95` -221.1 with last-50 success 0.98 and final goal rate 0.70 (paper PPO goal 0.00).
- **Two tanks.** TD3 -20.7 (goal 1.00), SAC -25.2 (1.00), PPO -18.4 (1.00), CALF -20.1 (1.00; paper -19.7 ± 0.3), all last-50 success 1.00.
- **Three-wheeled robot.** CALF reaches 22.6 and goal 1.00 at every checkpoint (paper 23.2 ± 0.7, 1.00); SAC tuned 400k seed 2 `alpha=0.05` reaches 12.7, last-50 success 0.92 and final goal 0.84; PPO paper 5M seed 10 reaches 18.7 and goal 1.00; TD3 paper 1.5M ends at last-10 success 0.70, last-50 success 0.86, last-50 return 9.3 and final goal 0.90 (single-seed fluctuation; paper mean 23.5, 1.00).
- **Omnibot.** TD3 paper 1.5M seed 1 succeeds with last-10 1.00, last-50 -24.9 and goal 1.00 (paper -36.0, 0.35); CALF -30.3 with goal 1.00 at every checkpoint (paper -31.6 ± 0.7, 1.00); SAC tuned 100k autotune -25.5, last-50 success 1.00, final goal 0.64; PPO tuned 300k -26.5 and goal 1.00.
- **Lunar lander.** CALF -113.4 (goal 1.00, paper -128 ± 6), TD3 -82.9 (goal 0.98, paper -83.2), SAC -122.7 (goal 1.00, paper -129 with 0.71), PPO -55.3 (goal 1.00); all last-50 success 1.00.
- **Underwater vehicle.** TD3 -597.2 (goal 0.96, paper -843), SAC seed 2 paper-settings -530.3 (goal 1.00, paper -1552 with 0.30), PPO seed 2 -669.1 (goal 1.00), CALF -513.9 (goal 1.00 at every checkpoint; paper -490 ± 11); all last-50 success 1.00.

### Selected rollouts

The same rollouts at full size: CALF steers the underwater vehicle around the tip of the zone to the boat, PPO lands the lunar lander upright, and SAC drives the robot to the exit. The arrows on the vehicle are its two thrusts.

![Underwater vehicle, CALF](../assets/examples/rl_benchmarks/auv.gif#only-light){ width="32%" }
![Lunar lander, PPO](../assets/examples/rl_benchmarks/lunar_lander.gif#only-light){ width="32%" }
![Three-wheeled robot, SAC](../assets/examples/rl_benchmarks/three_wheeled_robot.gif#only-light){ width="32%" }
![Underwater vehicle, CALF](../assets/examples/rl_benchmarks/auv-dark.gif#only-dark){ width="32%" }
![Lunar lander, PPO](../assets/examples/rl_benchmarks/lunar_lander-dark.gif#only-dark){ width="32%" }
![Three-wheeled robot, SAC](../assets/examples/rl_benchmarks/three_wheeled_robot-dark.gif#only-dark){ width="32%" }

In these runs the on-policy system makes several hundred ticks per second, TD3 around 90 and SAC around 60 to 103 with one critic step per tick. The gallery GIF shows, for every benchmark, the greedy rollout of the algorithm with the best last-10 success (ties broken by the last-10 mean return): CALF on the underwater vehicle, PPO on the lunar lander and SAC on the three-wheeled robot (other benchmarks follow the same rule in the gallery figure).
## Run it

Run one algorithm on one benchmark with `--benchmark NAME`; without flags each algorithm runs a short smoke run that writes its smoke-run figure, structure graph and rollout GIF to `outputs/rl_td3`, `outputs/rl_td3_jax`, `outputs/rl_sac`, `outputs/rl_ppo` or `outputs/rl_calf` (`outputs/` is git-ignored; see the algorithm pages for the full option tables). `--output-dir DIR` redirects the smoke-run outputs. With flags present, `--benchmark` selects the preset in `examples/rl/presets.py`, and explicit flags override it.

```bash
uv run --group torch python -m examples.rl.td3 --benchmark pendulum
uv run --group jax python -m examples.rl.td3_jax --benchmark pendulum
uv run --group torch python -m examples.rl.sac --benchmark pendulum
uv run --group torch python -m examples.rl.ppo --benchmark omnibot
uv run --group torch python -m examples.rl.calf --benchmark pendulum
```

The page assets are produced only by `examples.rl.report` from the saved JSON logs in `docs/assets/examples/rl_benchmarks/runs/`; rerun a full-budget command with `--log` (see the algorithm pages) followed by `uv run --group torch --group jax python -m examples.rl.report` to regenerate them.

| Option | Default | Meaning |
| --- | --- | --- |
| `--benchmark` | `pendulum` | One of the seven benchmark names in the table above |
| `--runs` (report) | `docs/assets/examples/rl_benchmarks/runs` | Directory of the JSON logs |
| `--assets-dir` (report) | `docs/assets/examples` | Root of the per-page assets; `rl_td3`, `rl_sac`, `rl_ppo`, `rl_calf` and `rl_benchmarks` are written below it |
| `--paper-pdf` (report) | none | Optional path of the single-column vector PDF with the learning curves and the 7 x 4 success matrix |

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
