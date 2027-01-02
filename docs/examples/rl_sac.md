# SAC

Soft Actor-Critic trains a stochastic policy that maximises the return together with the entropy of the policy; the model follows CleanRL's `sac_continuous_action.py`. The paper settings use a fixed entropy coefficient `alpha = 0.2`; automatic tuning is available with `--autotune` for the tuned cells.

![SAC on the pendulum benchmark](../assets/examples/rl_sac/rl_sac.gif#only-light)
![SAC on the pendulum benchmark](../assets/examples/rl_sac/rl_sac-dark.gif#only-dark)

## What this example shows

We train SAC on the pendulum swing-up benchmark and show the phase graph, the learning record and the greedy rollout of the trained policy. The policy step reads the entropy coefficient and the temperature step reads the updated policy; putting both in one phase would be a read cycle that the compiler rejects (condition C1). The model therefore alternates the two nodes in the two-phase chain `improve_k -> temper_k`, repeated `policy_frequency` times, which is also the order of CleanRL and a bounded loop written as phases.

## Where it comes from

- T. Haarnoja, A. Zhou, P. Abbeel, S. Levine, "Soft Actor-Critic: Off-Policy Maximum Entropy Deep Reinforcement Learning with a Stochastic Actor", ICML 2018. [arXiv:1801.01290](https://arxiv.org/abs/1801.01290) - the soft actor-critic objective, the twin soft Q networks and the reparameterised policy.
- T. Haarnoja, A. Zhou, K. Hartikainen, G. Tucker, S. Ha, J. Tan, V. Kumar, H. Zhu, A. Gupta, P. Abbeel, S. Levine, "Soft Actor-Critic Algorithms and Applications", arXiv:1812.05905, 2018. [arXiv](https://arxiv.org/abs/1812.05905) - the automatic tuning of the temperature \(\alpha\) toward the target entropy.
- S. Huang, R. F. J. Dossa, C. Ye, J. Braga, D. Chakraborty, K. Mehta, J. G. M. Araújo, "CleanRL: High-quality Single-file Implementations of Deep Reinforcement Learning Algorithms", Journal of Machine Learning Research 23(274):1-18, 2022. [JMLR](https://jmlr.org/papers/v23/21-1342.html) - the networks, hyperparameters and update rules, after [sac_continuous_action.py](https://github.com/vwxyzjn/cleanrl/blob/master/cleanrl/sac_continuous_action.py).
- A. Raffin, A. Hill, A. Gleave, A. Kanervisto, M. Ernestus, N. Dormann, "Stable-Baselines3: Reliable Reinforcement Learning Implementations", Journal of Machine Learning Research 22(268):1-8, 2021. [JMLR](https://jmlr.org/papers/v22/20-1364.html) - the convention for the entropy target and log-probability in the unit action box \([-1, 1]^{\dim A}\), so the target entropy is \(-\dim A\) for every actuator range, and for bootstrapping through the time limit.
- A. Bolychev, G. Malaniya, P. Osinenko, "Critic Monotone Envelope for Assisting Reinforcement Learning Agents", SSRN Electronic Journal, 2026. [DOI](https://doi.org/10.2139/ssrn.6899837) - the benchmark `pendulum_goal` and its `Pendulum` dynamics, cost, initial-state distribution, goal set and time limit, from `code/calf_envelope/envs/systems.py` and `goal_tasks.py` of [aidagroup/calf-envelope](https://github.com/aidagroup/calf-envelope).
- The phased-reactive model, the controller, the training loop, the evaluation and the figures are written for this example.

## Structure

One tick advances the plant, judges the transition, stores it and makes one soft critic step; after the warm-up, every second critic step is followed by a policy step and a temperature step, and the target critics move at the end of the learning branch. The graph below is drawn from the compiled system. All 28 compile checks are verified.

![Phase graph of SAC](../assets/examples/rl_sac/rl_sac_graph.svg#only-light)
![Phase graph of SAC](../assets/examples/rl_sac/rl_sac_graph-dark.svg#only-dark)

| Phase | Nodes | What happens |
| --- | --- | --- |
| `act` | `Controller` | The behavioural policy samples the action: uniform during warm-up, then a sample of the actor |
| `step` | `Plant` | One control period of the plant |
| `judge` | `Task`, `Episode` | Reward, terminal flags, return and time limit |
| `store` | `ReplayBuffer` | The transition goes to the buffer and sets `warm` |
| `learn` | `BatchSampler`, `QLearner` | Uniform minibatch, soft Bellman step of the twin critic |
| `improve_k` | `PolicyLearner` | Entropy-regularised actor step against the current critic |
| `temper_k` | `TemperatureLearner` | Step of the entropy coefficient \(\alpha\) |
| `targets` | `QTarget` | Polyak averaging of the target critics |
| `log` | `TrainingLog` | Losses and \(\alpha\) for the learning record |
| `reset` | `Plant`, `EpisodeLog` | New initial state, episode record |
| `rearm` | `Episode` | Counters and `done` of the next episode |

| Guard | Condition | Next phase |
| --- | --- | --- |
| `buffer-warm` | `ReplayBuffer.State.warm` | `learn` |
| `warm-up` | else | `log` |
| `policy-due` | `QLearner.State.policy_due` | `improve_0`, then `temper_0 -> improve_1 -> temper_1` |
| `critic-only` | else | `targets` |
| `episode-ended` | `Episode.State.done` | `reset`, then `rearm`, then terminate |
| `episode-continues` | else | terminate |

## Steps

### 1. Environment

The environment is the shared set of nodes in `examples/rl/common/environment.py`: `Plant` integrates one control period of the benchmark under a zero-order hold of length \(\Delta t\) with \(n\) explicit Euler substeps,

\[
x_{j+1} = x_j + \frac{\Delta t}{n} f(x_j, u), \qquad j = 0, \dots, n-1,
\]

and in `reset` draws the next initial state; `Task` evaluates the reward and terminal flags; `Episode` counts steps, accumulates the return and raises `done` on termination or at the time limit; `EpisodeLog` appends one record per episode.

The default benchmark is the pendulum of the Critic Monotone Envelope suite: state \(x = (\theta, \omega)\) with \(\theta = 0\) upright, observation \(o = (\cos\theta, \sin\theta, \omega)\), action a torque \(\tau \in [-0.1, 0.1]\) N m. Its dynamics are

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

and an episode ends with success when \(\lvert\operatorname{wrap}(\theta)\rvert \le 0.1\) and \(\lvert\omega\rvert \le 0.5\), or is truncated after 1002 steps. The nodes are shared by every algorithm and every benchmark on the [benchmarks page](rl_benchmarks.md).

### 2. Agent

The networks are the shared PyTorch modules in `examples/rl/common/networks.py`: `SACActor` has two 256-unit ReLU layers followed by a mean head and a log-standard-deviation head bounded through \(\tanh\) to \([10^{-5}, \mathrm{e}^2]\); a sample is taken by reparameterisation and squashed by \(\tanh\), then scaled to the action bounds. `SACTwinQ` holds two soft Q networks over \((o, a)\). `Controller` samples the actor during learning and uses uniform actions during warm-up.

### 3. Training

`QLearner` makes the soft Bellman step. With a next action \(a' \sim \pi_\theta(\cdot \mid o')\) and its log-probability, the target is

\[
y = r + \gamma (1 - d)\left(\min_{i = 1, 2} Q_{\phi_i'}(o', a') - \alpha \log \pi_\theta(a' \mid o')\right),
\]

and the critic loss is the sum of the two mean-squared errors,

\[
L_Q(\phi_i) = \frac{1}{|B|}\sum_{(o,a,r,o',d)\in B}\bigl(Q_{\phi_i}(o, a) - y\bigr)^2 .
\]

`PolicyLearner` minimizes the entropy-regularised objective against the minimum critic,

\[
L_\pi(\theta) = \mathbb E_{\substack{o \sim B \\ a \sim \pi_\theta(\cdot\mid o)}}
\left[\alpha \log \pi_\theta(a \mid o) - \min_{i = 1, 2} Q_{\phi_i}(o, a)\right].
\]

The sampled action and its log-probability in the unit box are

\[
a = a_{\mathrm{bias}} + s_a \tanh(x), \qquad x = \mu + \sigma \odot \epsilon, \qquad \epsilon \sim \mathcal N(0, I),
\]

\[
\log \pi_\theta(a \mid o) = \sum_{j} \left(\log \mathcal N(x_j; \mu_j, \sigma_j) - \log\bigl(s_{a,j}(1 - \tanh^2 x_j) + 10^{-6}\bigr)\right),
\]

with \(s_a = (a_{\max} - a_{\min})/2\) and \(a_{\mathrm{bias}} = (a_{\max} + a_{\min})/2\). `TemperatureLearner` tunes \(\alpha = \exp(\ell)\) by gradient descent on

\[
L(\alpha) = \mathbb E_{\substack{o \sim B \\ a \sim \pi_\theta}}
\left[-\alpha\bigl(\log\pi_\theta(a\mid o) + \bar{\mathcal H}\bigr)\right],
\qquad \bar{\mathcal H} = -\dim A,
\]

and `QTarget` moves the target critics by Polyak averaging,

\[
\phi_i' \leftarrow \tau \phi_i + (1 - \tau)\phi_i', \qquad \tau = 0.005 .
\]

The key settings of `SACConfig` (CleanRL names) and of the full run are:

| Setting | CleanRL default | Full run |
| --- | ---: | ---: |
| `total_timesteps` / `total_steps` | 1 000 000 | 1 500 000 |
| `buffer_size` | 1 000 000 | 1 000 000 |
| `gamma` | 0.99 | 0.99 |
| `tau` | 0.005 | 0.005 |
| `batch_size` | 256 | 256 |
| `learning_starts` | 5 000 | 5 000 |
| `policy_lr` | \(3 \times 10^{-4}\) | \(3 \times 10^{-4}\) |
| `q_lr` | \(1 \times 10^{-3}\) | \(1 \times 10^{-3}\) |
| `policy_frequency` | 2 | 2 |
| `alpha` | 0.2 | 0.2 |
| `autotune` | false (fixed `alpha = 0.2`) | fixed `alpha = 0.2` |
| `log_every` | 1 000 | 1 000 |
| `seed` | — | 1 |

### 4. What we get

`TrainingLog` records the critic loss, the Q value, the actor loss and `alpha` every `log_every` ticks; `EpisodeLog` records the return, length and success of every finished episode. After training, `examples/rl/common/evaluation.py` rolls the deterministic actor — the mean passed through the tanh squashing and action scaling, without sampling — on a fresh episode seeded with 0, stores the state trajectory in the JSON log and the saved run writes the storyboard figure (`rl_sac.svg`), the structure graph (`rl_sac_graph.svg`) and the rollout GIF (`rl_sac.gif`), each with a dark twin.

## Result

What was run: one full paper-settings run on the pendulum benchmark (seed 1, 1 500 000 ticks, 5 000 warm-up ticks, fixed `alpha = 0.2`):

```bash
REGELUM_NUM_THREADS=8 OMP_NUM_THREADS=8 uv run --group torch python -m examples.rl.sac --benchmark pendulum --seed 1 \
    --log docs/assets/examples/rl_benchmarks/runs/sac_pendulum.json
```

![SAC on the pendulum benchmark](../assets/examples/rl_sac/rl_sac.svg#only-light)
![SAC on the pendulum benchmark](../assets/examples/rl_sac/rl_sac-dark.svg#only-dark)

```text
algorithm        = SAC
benchmark        = pendulum
seed             = 1
ticks            = 1500000
episodes         = 14464
wall time        = 14506.2 s (103 ticks/s)
return, first 10 = -4317.98
return, last 10  = -316.47
success, last 10 = 1.00
rollout length   = 119
rollout return   = -312.27
rollout success  = True
```

The updates start at tick 5 000. In 1 500 000 ticks the mean episode return rises from \(-4317.98\) over the first ten episodes to \(-316.47\) over the last ten (last-50 mean \(-306.0\)), and all of the last ten episodes end in the goal set. The last saved learner reaches the goal in 50 of 50 evaluation episodes with mean return -233.6; earlier checkpoints also have goal rate 1.00 from the first saved learner. The greedy rollout reaches the goal set in 119 steps with return \(-312.27\). The paper reports -402 ± 13 and goal rate 0.90 for SAC on the pendulum (10 seeds); this single seed reaches a better goal rate and a similar return. The run took 14 506 s, 103 ticks per second, on a CPU shared with the other runs of the report.

Seven cells are marked tuned in the benchmark table: TD3 pendulum (200 000 ticks, warm-up 5 000), PPO pendulum (1M, `num_minibatches=64`), PPO cart-pole (1M, `gamma=0.95`), PPO omnibot (300 000), SAC cart-pole (200 000, autotune), SAC omnibot (100 000, autotune) and SAC three-wheeled robot (400 000, seed 2, `alpha = 0.05`). The tuned SAC omnibot and robot logs keep the earlier `log_prob_action_scale=False` correction; the paper-linked cells include the action scale in the correction, as in the source.

The page assets are produced only by `uv run --group torch --group jax python -m examples.rl.report`, which rebuilds them from the saved JSON logs in `docs/assets/examples/rl_benchmarks/runs/`. To regenerate them, rerun the full-budget command of a run with `--log` (the command in the Result section saves to `docs/assets/examples/rl_benchmarks/runs/sac_pendulum.json`) and then run `examples.rl.report`.

```bash
uv run --group torch python -m examples.rl.sac
```

With flags present, `--benchmark NAME` selects the per-benchmark preset in `examples/rl/presets.py` (budget, seed and hyperparameters); explicit flags still override every field, and `--smoke` forces the short smoke run.
## Run it

The default run is a short smoke run: 1 200 ticks with `--learning-starts 200`, passing through every phase including an episode reset, then evaluating the greedy policy and writing the smoke-run figure, structure graph and rollout GIF to `outputs/rl_sac` (`outputs/` is git-ignored). These smoke-run pictures do not overwrite the page assets.

The paper cells use fixed `alpha = 0.2`; the cart-pole, omnibot and three-wheeled-robot cells are marked tuned in the benchmark table. The tuned omnibot and robot runs keep the earlier `log_prob_action_scale=False` correction; the paper cells include the action scale in the correction, as in the source.

The page assets are produced only by `uv run --group torch --group jax python -m examples.rl.report`, which rebuilds them from the saved JSON logs in `docs/assets/examples/rl_benchmarks/runs/`. To regenerate them, rerun the full-budget command of a run with `--log` (the command in the Result section saves to `docs/assets/examples/rl_benchmarks/runs/sac_pendulum.json`) and then run `examples.rl.report`.

```bash
uv run --group torch python -m examples.rl.sac
```

With flags present, `--benchmark NAME` selects the per-benchmark preset in `examples/rl/presets.py` (budget, seed and hyperparameters); explicit flags still override every field, and `--smoke` forces the short smoke run.

| Option | Default | Meaning |
| --- | --- | --- |
| `--benchmark` | `pendulum` | Benchmark name: `pendulum`, `cartpole`, `two_tank`, `three_wheeled_robot`, `omnibot`, `lunar_lander` or `auv` |
| `--total-steps` | `1200` | Number of environment steps (ticks); the default is a short smoke run |
| `--seed` | `1` | Seed of the plant, PyTorch and the samplers |
| `--learning-starts` | `200` | Warm-up ticks before updates; the CleanRL default in `SACConfig` is `5_000` |
| `--buffer-size` | `1_000_000` | Replay buffer capacity |
| `--gamma` | `0.99` | Discount factor |
| `--tau` | `0.005` | Polyak averaging coefficient |
| `--batch-size` | `256` | Minibatch size |
| `--policy-lr` | `0.0003` | Adam learning rate of the actor |
| `--q-lr` | `0.001` | Adam learning rate of the critics and the temperature |
| `--policy-frequency` | `2` | Critic steps per policy and temperature step |
| `--alpha` | `0.2` | Entropy coefficient when `--no-autotune` |
| `--autotune`, `--no-autotune` | false | Tune the entropy coefficient toward \(-\dim A\); the paper uses a fixed `alpha = 0.2` |
| `--log-prob-action-scale`, `--no-log-prob-action-scale` | true | Include action scale in the tanh log-probability correction; paper cells use true, tuned omnibot/robot logs use false |
| `--log-every` | `1000` | Ticks between training-log samples |
| `--smoke` | false | Force the short smoke run even when other flags are present |
| `--eval-every` | `50000` | Ticks between frozen-learner goal-reaching checks (0 disables them) |
| `--eval-episodes` | `50` | Fixed initial states per checkpoint evaluation (horizon is 10x the training episode length) |
| `--report-every` | `10_000` | Ticks between printed running returns |
| `--output-dir` | `outputs/rl_sac` | Directory of the smoke-run figure, structure graph and rollout GIF |
| `--log` | none | Write the episode records and the rollout trajectory to this JSON file |

## Source code

??? example "examples/rl/sac.py"

    ```python
    --8<-- "examples/rl/sac.py"
    ```
