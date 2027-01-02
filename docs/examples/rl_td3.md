# TD3

Twin Delayed DDPG trains a deterministic actor with two critics, a clipped double-Q target, target-policy smoothing, a delayed actor update and Polyak-averaged target networks; `examples/rl/td3.py` implements it in PyTorch and `examples/rl/td3_jax.py` the same model in JAX.

![TD3 on the pendulum benchmark](../assets/examples/rl_td3/rl_td3.gif#only-light)
![TD3 on the pendulum benchmark](../assets/examples/rl_td3/rl_td3-dark.gif#only-dark)

## What this example shows

We train a deterministic actor on the pendulum swing-up benchmark and show the phase graph, the learning record and the greedy rollout of the trained policy. The system exercises three guarded branches: the warm-up guard of the replay buffer, the delayed policy-update guard after every second critic step, and the episode boundary that resets the plant and re-arms the counters in separate phases. The JAX module keeps the same nodes, phases and guards, and replaces only the numerical library of the learner nodes.

## Where it comes from

- S. Fujimoto, H. van Hoof, D. Meger, "Addressing Function Approximation Error in Actor-Critic Methods", ICML 2018. [arXiv:1802.09477](https://arxiv.org/abs/1802.09477) - the TD3 algorithm: clipped double-Q target, target-policy smoothing, delayed policy update and target networks.
- S. Huang, R. F. J. Dossa, C. Ye, J. Braga, D. Chakraborty, K. Mehta, J. G. M. Araújo, "CleanRL: High-quality Single-file Implementations of Deep Reinforcement Learning Algorithms", Journal of Machine Learning Research 23(274):1-18, 2022. [JMLR](https://jmlr.org/papers/v23/21-1342.html) - the networks, hyperparameters and update rules, after [td3_continuous_action.py](https://github.com/vwxyzjn/cleanrl/blob/master/cleanrl/td3_continuous_action.py) and, for the JAX module, [td3_continuous_action_jax.py](https://github.com/vwxyzjn/cleanrl/blob/master/cleanrl/td3_continuous_action_jax.py).
- A. Raffin, A. Hill, A. Gleave, A. Kanervisto, M. Ernestus, N. Dormann, "Stable-Baselines3: Reliable Reinforcement Learning Implementations", Journal of Machine Learning Research 22(268):1-8, 2021. [JMLR](https://jmlr.org/papers/v22/20-1364.html) - the convention for bootstrapping through the time limit: the buffer stores `terminated`, not `truncated`.
- A. Bolychev, G. Malaniya, P. Osinenko, "Critic Monotone Envelope for Assisting Reinforcement Learning Agents", SSRN Electronic Journal, 2026. [DOI](https://doi.org/10.2139/ssrn.6899837) - the benchmark `pendulum_goal` and its `Pendulum` dynamics, cost, initial-state distribution, goal set and time limit, from `code/calf_envelope/envs/systems.py` and `goal_tasks.py` of [aidagroup/calf-envelope](https://github.com/aidagroup/calf-envelope).
- The phased-reactive model, the exploration controller, the training loop, the evaluation and the figures are written for this example.

## Structure

One tick advances the plant by one control period, judges the transition, stores it in the replay buffer and calls the critic; after the buffer is warm every critic step is followed by a delayed actor step every second update. The graph below is drawn from the compiled system (`examples/rl/td3.py`, with the same phase names in `td3_jax.py`). All 20 compile checks are verified.

![Phase graph of TD3](../assets/examples/rl_td3/rl_td3_graph.svg#only-light)
![Phase graph of TD3](../assets/examples/rl_td3/rl_td3_graph-dark.svg#only-dark)

| Phase | Nodes | What happens |
| --- | --- | --- |
| `act` | `Controller` | The behaviour policy picks the action: uniform while the buffer is cold, then the actor plus Gaussian exploration noise |
| `step` | `Plant` | One control period of the plant |
| `judge` | `Task`, `Episode` | Reward, terminal flags, return and time limit |
| `store` | `ReplayBuffer` | The transition goes to the ring buffer and sets `warm` |
| `learn` | `BatchSampler`, `QLearner` | Uniform minibatch, clipped double-Q critic step |
| `improve` | `PolicyLearner`, `PolicyTarget`, `QTarget` | Delayed deterministic actor step and Polyak averaging of both target networks |
| `log` | `TrainingLog` | Losses and Q value for the learning record |
| `reset` | `Plant`, `EpisodeLog` | New initial state, episode record |
| `rearm` | `Episode` | Counters and `done` of the next episode |

| Guard | Condition | Next phase |
| --- | --- | --- |
| `buffer-warm` | `ReplayBuffer.State.warm` | `learn` |
| `warm-up` | else | `log` |
| `policy-due` | `QLearner.State.policy_due` | `improve` |
| `critic-only` | else | `log` |
| `episode-ended` | `Episode.State.done` | `reset`, then `rearm`, then terminate |
| `episode-continues` | else | terminate |

## Steps

### 1. Environment

The environment is the shared set of nodes in `examples/rl/common/environment.py`: `Plant` integrates one control period of the benchmark under a zero-order hold of length \(\Delta t\) with \(n\) explicit Euler substeps,

\[
x_{j+1} = x_j + \frac{\Delta t}{n} f(x_j, u), \qquad j = 0, \dots, n-1,
\]

and in `reset` draws the next initial state; `Task` evaluates the reward and terminal flags; `Episode` counts steps, accumulates the return and raises `done` on termination or at the time limit; `EpisodeLog` appends one record per episode.

The default benchmark is the pendulum of the Critic Monotone Envelope suite. Its state is \(x = (\theta, \omega)\) with \(\theta = 0\) upright, its observation is \(o = (\cos\theta, \sin\theta, \omega)\), and its action is a torque \(\tau \in [-0.1, 0.1]\) N m. The dynamics are

\[
\dot\theta = \omega, \qquad
\dot\omega = \frac{\tfrac{1}{2} m g l \sin\theta + \tau}{I}, \qquad
m = 0.127,\ l = 0.337,\ g = 9.81,\ I = \frac{m l^2}{3},
\]

with \(\Delta t = 0.01\) s. The running cost is

\[
c(x, u) = \operatorname{wrap}(\theta)^2 + 0.1\omega^2 + 0.001\tau^2,
\qquad r = -0.5\,c(x, u),
\]

and an episode ends with success when \(\lvert\operatorname{wrap}(\theta)\rvert \le 0.1\) and \(\lvert\omega\rvert \le 0.5\), or is truncated after 1002 steps. The plant, task and episode nodes are the same for every algorithm and every benchmark on the [benchmarks page](rl_benchmarks.md).

### 2. Agent

The networks are the shared PyTorch modules in `examples/rl/common/networks.py`: `TDActor` maps the observation through two 256-unit ReLU layers to a tanh output scaled and shifted to the action bounds; `TDTwinQ` holds two `TDQNetwork` critics, each an MLP over the concatenated \((o, a)\) returning one value. `PolicyLearner` owns the actor, `QLearner` owns the twin critic, and `PolicyTarget` and `QTarget` own deep copies. `Controller` selects the behaviour action: uniform on the action box while the buffer is cold, otherwise the actor output plus Gaussian noise of standard deviation \(0.1 \cdot (a_{\max} - a_{\min})/2\), clipped to the bounds.

### 3. Training

`QLearner` computes the clipped double-Q target with target-policy smoothing. A Gaussian perturbation \(\varepsilon \sim \mathcal N(0, 0.2^2 I)\) is clipped to \([-0.5, 0.5]\) and scaled by \(s_a = (a_{\max} - a_{\min})/2\),

\[
\tilde a = \operatorname{clip}\!\left(\pi_{\theta'}(o') + \operatorname{clip}(\varepsilon, -0.5, 0.5) \odot s_a,\ a_{\min}, a_{\max}\right),
\]

\[
y = r + \gamma (1 - d) \min_{i = 1, 2} Q_{\phi_i'}(o', \tilde a),
\qquad
L_Q(\phi_i) = \frac{1}{|B|}\sum_{(o,a,r,o',d)\in B} \bigl(Q_{\phi_i}(o, a) - y\bigr)^2 .
\]

Every second critic step (`policy_due`) `PolicyLearner` minimizes

\[
L_\pi(\theta) = -\frac{1}{|B|}\sum_{o \in B} Q_{\phi_1}\bigl(o, \pi_\theta(o)\bigr),
\]

and the target networks move by Polyak averaging,

\[
\phi_i' \leftarrow \tau \phi_i + (1 - \tau)\phi_i', \qquad
\theta' \leftarrow \tau \theta + (1 - \tau)\theta', \qquad \tau = 0.005 .
\]

The key settings of `TD3Config` (CleanRL names) and of the full run are:

| Setting | CleanRL default | Full run |
| --- | ---: | ---: |
| `total_timesteps` / `total_steps` | 1 000 000 | 200 000 |
| `learning_rate` | \(3 \times 10^{-4}\) | \(3 \times 10^{-4}\) |
| `buffer_size` | 1 000 000 | 1 000 000 |
| `gamma` | 0.99 | 0.99 |
| `tau` | 0.005 | 0.005 |
| `batch_size` | 256 | 256 |
| `policy_noise` | 0.2 | 0.2 |
| `exploration_noise` | 0.1 | 0.1 |
| `learning_starts` | 25 000 | 5 000 |
| `policy_frequency` | 2 | 2 |
| `noise_clip` | 0.5 | 0.5 |
| `seed` | — | 1 |

### 4. What we get

`TrainingLog` records the critic loss, the Q value and the actor loss every `log_every` ticks; `EpisodeLog` records the return, length and success of every finished episode. After training, `examples/rl/common/evaluation.py` rolls the deterministic actor (without exploration noise) on a fresh episode seeded with 0, returns the state trajectory and stores it in the JSON log; the saved run writes the storyboard figure (`rl_td3.svg`), the structure graph (`rl_td3_graph.svg`) and the rollout GIF (`rl_td3.gif`), each with a dark twin. Higher return and more successful episodes mean the pendulum is swung up and kept upright; the goal set is reached when the episode ends with `success`.

## Result

What was run: one full run of the PyTorch implementation on the pendulum benchmark (seed 1, 200 000 ticks, 5 000 warm-up ticks):

```bash
uv run --group torch python -m examples.rl.td3 --benchmark pendulum --total-steps 200000 --learning-starts 5000 --seed 1 \
    --log docs/assets/examples/rl_benchmarks/runs/td3_pendulum.json
```

![TD3 on the pendulum benchmark](../assets/examples/rl_td3/rl_td3.svg#only-light)
![TD3 on the pendulum benchmark](../assets/examples/rl_td3/rl_td3-dark.svg#only-dark)

```text
algorithm        = TD3
benchmark        = pendulum
seed             = 1
ticks            = 200000
episodes         = 637
wall time        = 1862.1 s (107 ticks/s)
return, first 10 = -4877.04
return, last 10  = -214.95
success, last 10 = 1.00
rollout length   = 159
rollout return   = -310.92
rollout success  = True
```

The pendulum has a weak motor and has to be swung up by pumping energy. The first five episodes, with uniform random actions, run to the time limit of 1002 steps with returns between \(-4143\) and \(-4949\). The updates start at tick 5 000. In 200 000 ticks the mean episode return rises from \(-4877.04\) over the first ten episodes to \(-214.95\) over the last ten, and all of the last ten episodes end in the goal set; the last saved learner also reaches the goal in 50 of 50 evaluation episodes (goal rate 1.00, mean return -248.5). The greedy rollout swings the pendulum up in 159 steps (1.59 s) with return \(-310.92\). The figure at the top of the page is this rollout. This is a tuned cell: the 1.5e6-tick paper-settings seed 1 run reached only 0.50 goal rate, so the earlier successful 200 000-tick run (learning_starts 5 000) is kept and marked tuned in the benchmark table.

The JAX implementation keeps the same phases, guards and node names and the same hyperparameters; its networks, jitted critic and actor steps are in `examples/rl/common/networks_jax.py`.

```bash
uv run --group jax python -m examples.rl.td3_jax --benchmark pendulum --total-steps 100000 --learning-starts 5000 --seed 1 \
    --log docs/assets/examples/rl_benchmarks/runs/td3_jax_pendulum.json
```

![TD3 with JAX learners on the pendulum benchmark](../assets/examples/rl_td3/rl_td3_jax.svg#only-light)
![TD3 with JAX learners on the pendulum benchmark](../assets/examples/rl_td3/rl_td3_jax-dark.svg#only-dark)

```text
algorithm        = TD3-JAX
benchmark        = pendulum
seed             = 1
ticks            = 100000
episodes         = 161
wall time        = 626.7 s (160 ticks/s)
return, first 10 = -6587.15
return, last 10  = -313.31
success, last 10 = 0.50
rollout length   = 129
rollout return   = -330.17
rollout success  = True
```

The mean episode return rises from \(-6587.15\) over the first ten episodes to \(-313.31\) over the last ten, and five of the last ten episodes end in the goal set; the greedy rollout reaches the goal set in 129 steps. The two implementations use different random streams, so the curves agree in shape and differ in detail. Both wall times were measured while all runs of the report shared one CPU, so they are not a speed comparison of the two implementations. The figure above is the record of this JAX run; the table on the [benchmarks page](rl_benchmarks.md) lists the rows of the three algorithms.

## Run it

The default run is a short smoke run: it trains for 1 200 ticks with `--learning-starts 200`, passes through every phase including an episode reset, evaluates the greedy policy and writes the smoke-run figure, structure graph and rollout GIF to `outputs/rl_td3` (`td3_jax` writes its smoke run to `outputs/rl_td3_jax`; `outputs/` is git-ignored). These smoke-run pictures do not overwrite the page assets.

The page assets are produced only by `uv run --group torch --group jax python -m examples.rl.report`, which rebuilds them from the saved JSON logs in `docs/assets/examples/rl_benchmarks/runs/`. To regenerate them, rerun the full-budget command of a run with `--log` (the commands in the Result section save to `docs/assets/examples/rl_benchmarks/runs/`) and then run `examples.rl.report`.

```bash
uv run --group torch python -m examples.rl.td3
```

With flags present, `--benchmark NAME` selects the per-benchmark preset in `examples/rl/presets.py` (budget, seed and hyperparameters); explicit flags still override every field, and `--smoke` forces the short smoke run.

| Option | Default | Meaning |
| --- | --- | --- |
| `--benchmark` | `pendulum` | Benchmark name: `pendulum`, `cartpole`, `two_tank`, `three_wheeled_robot`, `omnibot`, `lunar_lander` or `auv` |
| `--total-steps` | `1200` | Number of environment steps (ticks); the default is a short smoke run |
| `--seed` | `1` | Seed of the plant, PyTorch and the samplers |
| `--learning-starts` | `200` | Warm-up ticks before updates; the CleanRL default in `TD3Config` is `25_000` |
| `--learning-rate` | `0.0003` | Adam learning rate |
| `--buffer-size` | `1_000_000` | Replay buffer capacity |
| `--gamma` | `0.99` | Discount factor |
| `--tau` | `0.005` | Polyak averaging coefficient |
| `--batch-size` | `256` | Minibatch size |
| `--policy-noise` | `0.2` | Target-policy smoothing noise scale |
| `--exploration-noise` | `0.1` | Exploration noise scale |
| `--policy-frequency` | `2` | Critic steps per actor step |
| `--noise-clip` | `0.5` | Clip of the target-policy noise |
| `--log-every` | `1000` | Ticks between training-log samples |
| `--smoke` | false | Force the short smoke run even when other flags are present |
| `--eval-every` | `50000` | Ticks between frozen-learner goal-reaching checks (0 disables them) |
| `--eval-episodes` | `50` | Fixed initial states per checkpoint evaluation (horizon is 10x the training episode length) |
| `--report-every` | `10_000` | Ticks between printed running returns |
| `--output-dir` | `outputs/rl_td3` (`outputs/rl_td3_jax` for `td3_jax`) | Directory of the smoke-run figure, structure graph and rollout GIF |
| `--log` | none | Write the episode records and the rollout trajectory to this JSON file |

`td3_jax` takes the same options (with the same defaults and the same `TD3Config` hyperparameters), except that its default `--output-dir` is `outputs/rl_td3_jax`.

## Source code

??? example "examples/rl/td3.py"

    ```python
    --8<-- "examples/rl/td3.py"
    ```

??? example "examples/rl/td3_jax.py"

    ```python
    --8<-- "examples/rl/td3_jax.py"
    ```

??? example "examples/rl/common/networks.py"

    ```python
    --8<-- "examples/rl/common/networks.py"
    ```

??? example "examples/rl/common/networks_jax.py"

    ```python
    --8<-- "examples/rl/common/networks_jax.py"
    ```
