# PPO

Proximal Policy Optimization collects a rollout with the current policy, estimates generalized advantages, and makes several epochs of clipped minibatch updates over that rollout; the model follows CleanRL's `ppo_continuous_action.py` with one environment.

![PPO on the omnibot benchmark](../assets/examples/rl_ppo/rl_ppo.gif#only-light)
![PPO on the omnibot benchmark](../assets/examples/rl_ppo/rl_ppo-dark.gif#only-dark)

## What this example shows

We train PPO on the omnibot navigation benchmark and show the phase graph, the learning record and the greedy rollout of the trained policy. The policy update happens once per rollout on the tick that follows a full rollout, and its `update_epochs` passes are written as a chain of phases that all hold the same learner node, so the bounded loop is visible in the graph and the tick provably terminates (C2*). The observation and reward normalisation that CleanRL takes from Gymnasium wrappers are two ordinary nodes in the `observe` and `judge` phases.

## Where it comes from

- J. Schulman, F. Wolski, P. Dhariwal, A. Radford, O. Klimov, "Proximal Policy Optimization Algorithms", arXiv:1707.06347, 2017. [arXiv](https://arxiv.org/abs/1707.06347) - the clipped surrogate objective, the clipped value loss, minibatch epochs and entropy bonus.
- J. Schulman, P. Moritz, S. Levine, M. Jordan, P. Abbeel, "High-Dimensional Continuous Control Using Generalized Advantage Estimation", arXiv:1506.02438, 2015. [arXiv](https://arxiv.org/abs/1506.02438) - generalized advantage estimation (GAE) over the rollout.
- S. Huang, R. F. J. Dossa, C. Ye, J. Braga, D. Chakraborty, K. Mehta, J. G. M. Araújo, "CleanRL: High-quality Single-file Implementations of Deep Reinforcement Learning Algorithms", Journal of Machine Learning Research 23(274):1-18, 2022. [JMLR](https://jmlr.org/papers/v23/21-1342.html) - the networks, hyperparameters, update rules and learning-rate annealing, after [ppo_continuous_action.py](https://github.com/vwxyzjn/cleanrl/blob/master/cleanrl/ppo_continuous_action.py).
- A. Raffin, A. Hill, A. Gleave, A. Kanervisto, M. Ernestus, N. Dormann, "Stable-Baselines3: Reliable Reinforcement Learning Implementations", Journal of Machine Learning Research 22(268):1-8, 2021. [JMLR](https://jmlr.org/papers/v22/20-1364.html) - the convention for the normalised action box \([-1, 1]\) mapped to the actuator bounds and for the treatment of the time limit.
- M. Towers et al., "Gymnasium: A Standard Interface for Reinforcement Learning Environments", arXiv:2407.17032, 2024. [arXiv](https://arxiv.org/abs/2407.17032) - the running mean and variance update of the observation and reward normalisation wrappers, implemented as `RunningMeanStd` in `examples/rl/common/training.py`.
- A. Bolychev, G. Malaniya, P. Osinenko, "Critic Monotone Envelope for Assisting Reinforcement Learning Agents", SSRN Electronic Journal, 2026. [DOI](https://doi.org/10.2139/ssrn.6899837) - the benchmark `omnibot_goal` and its `Omnibot` dynamics, cost, initial-state distribution, goal and failure sets and time limit, from `code/calf_envelope/envs/systems.py` and `goal_tasks.py` of [aidagroup/calf-envelope](https://github.com/aidagroup/calf-envelope).
- The phased-reactive model, the normalizer nodes, the rollout storage, the evaluation and the figures are written for this example.

## Structure

Most ticks take the short route `observe, act, step, judge, collect, log`; the tick that follows a full rollout takes the branch through `advantage` and the `update_epochs` epoch phases before it acts again. The graph below is drawn from the compiled system; the ten epoch phases are collapsed into one stacked box. All 40 compile checks are verified.

![Phase graph of PPO](../assets/examples/rl_ppo/rl_ppo_graph.svg#only-light)
![Phase graph of PPO](../assets/examples/rl_ppo/rl_ppo_graph-dark.svg#only-dark)

| Phase | Nodes | What happens |
| --- | --- | --- |
| `observe` | `ObservationNormalizer` | Updates the running statistics and normalises the plant observation |
| `advantage` | `Advantage` | Bootstrap value and GAE over the full rollout |
| `epoch_k` | `PPOLearner` | One optimisation epoch over the rollout minibatches |
| `act` | `Controller` | Samples the policy and maps the action to the actuator bounds |
| `step` | `Plant` | One control period of the plant |
| `judge` | `Task`, `Episode`, `RewardNormalizer` | Reward, terminal flags, return, normalised reward |
| `collect` | `Rollout` | The transition goes to the rollout storage; raises `full` at the last step |
| `log` | `TrainingLog` | Policy loss, value loss, entropy and approximate KL |
| `reset` | `Plant`, `EpisodeLog` | New initial state, episode record |
| `rearm` | `Episode` | Counters and `done` of the next episode |

| Guard | Condition | Next phase |
| --- | --- | --- |
| `rollout-full` | `Rollout.State.full` | `advantage`, then `epoch_0` |
| `collecting` | else | `act` |
| `kl-limit` | `PPOLearner.State.stop` in `epoch_k` | `act` |
| `next-epoch` | else | `epoch_{k+1}` |
| last epoch | always from `epoch_{K-1}` | `act` |
| `episode-ended` | `Episode.State.done` | `reset`, then `rearm`, then terminate |
| `episode-continues` | else | terminate |

## Steps

### 1. Environment

The environment is the shared set of nodes in `examples/rl/common/environment.py`: `Plant` integrates one control period of the benchmark under a zero-order hold with \(n\) explicit Euler substeps,

\[
x_{j+1} = x_j + \frac{\Delta t}{n} f(x_j, u), \qquad j = 0, \dots, n-1,
\]

and in `reset` draws the next initial state; `Task` evaluates the reward and terminal flags; `Episode` counts steps, accumulates the return and raises `done` on termination or at the time limit; `EpisodeLog` appends one record per episode. Two PPO-specific nodes sit in the environment phases: `ObservationNormalizer` maintains a running mean and variance of the raw observation and clips the normalised value to \([-10, 10]\),

\[
\bar o = \operatorname{clip}\!\left(\frac{o - \mu_o}{\sqrt{\sigma_o^2 + 10^{-8}}},\ -10, 10\right),
\]

and `RewardNormalizer` divides the raw reward by the running standard deviation of the discounted return (clipped to \([-10, 10]\)) and resets the discounted return when an episode ends; `RunningMeanStd` is the update rule of Gymnasium's normalisation wrappers.

The result benchmark is omnibot: state \(x = (x, y)\), observation \(o = x\), action the velocity \(u \in [-10, 10]^2\) with \(\Delta t = 0.01\) s and ten substeps of \(\dot x = u\). The running cost is \(c(x, u) = 10 (x^2 + y^2)\), the reward is \(r = -0.0015\,c(x, u)\) and the reward is also penalised by \(-50\) when the state leaves the workspace \([-20, 20]^2\). The goal set is the disc \(\lVert x\rVert \le 0.2\), which terminates the episode with success; the time limit is 2000 steps. Every other benchmark on the [benchmarks page](rl_benchmarks.md) runs with the same nodes and a different dataclass.

### 2. Agent

The network is `PPOAgent` in `examples/rl/common/networks.py`: two 64-unit tanh layers with orthogonal initialisation (std 2 for the hidden layers, 1.0 for the value head and 0.01 for the action head) for the state-value critic and for the mean of a Gaussian policy with a state-independent log-standard-deviation parameter; the value head outputs one scalar. The policy acts in the normalised action box \([-1, 1]\), and `Controller` maps its sample to the physical bound \(u = \tfrac{1}{2}(u_{\max} + u_{\min}) + \tfrac{1}{2}(u_{\max} - u_{\min}) \operatorname{clip}(a, -1, 1)\); the rollout stores the raw action and its log-probability.

### 3. Training

`Rollout` stores `num_steps` transitions of the normalised observation, raw action, log-probability, value, normalised reward and episode-end flag. `Advantage` computes generalized advantage estimation over the rollout,

\[
\delta_t = r_t + \gamma (1 - e_t) V_\phi(o_{t+1}) - V_\phi(o_t),
\qquad
A_t = \delta_t + \gamma \lambda (1 - e_t) A_{t+1},
\qquad
R_t = A_t + V_\phi(o_t),
\]

where \(e_t = 1\) if the episode ended at step \(t\), and \(V_\phi(o_{t+1})\) of the last stored state is computed from the current observation of the tick. Each `PPOLearner` call is one optimisation epoch over the shuffled rollout: it minimises the clipped surrogate

\[
\rho_t(\theta) = \frac{\pi_\theta(a_t \mid o_t)}{\pi_{\theta_{\mathrm{old}}}(a_t \mid o_t)},
\qquad
L^{\mathrm{clip}}(\theta) = -\frac{1}{|B|}\sum_{t \in B} \min\!\left(\rho_t(\theta)\hat A_t,\ \operatorname{clip}(\rho_t(\theta), 1 - \epsilon, 1 + \epsilon)\hat A_t\right),
\]

where the advantages \(\hat A_t\) are normalised per minibatch, and the clipped value loss

\[
L^V(\phi) = \frac{1}{2|B|}\sum_{t \in B} \max\!\left(\bigl(V_\phi(o_t) - R_t\bigr)^2,\ \bigl(V_{\phi_{\mathrm{old}}}(o_t) + \operatorname{clip}(V_\phi(o_t) - V_{\phi_{\mathrm{old}}}(o_t), -\epsilon, \epsilon) - R_t\bigr)^2\right).
\]

The total loss is \(L = L^{\mathrm{clip}} - c_{\mathrm{ent}} \mathcal H + c_{\mathrm{vf}} L^V\), clipped to a global gradient norm of `max_grad_norm`; the learning rate is annealed linearly from \(\eta\) to \(0\) over `num_iterations = total_timesteps // num_steps` rollouts,

\[
\eta_k = \eta \max\!\left(1 - \frac{k - 1}{N},\ 0\right).
\]

The key settings of `PPOConfig` (CleanRL names) and of the full run are:

| Setting | CleanRL default | Full run |
| --- | ---: | ---: |
| `total_timesteps` / `total_steps` | 1 000 000 | 300 000 |
| `learning_rate` | \(3 \times 10^{-4}\) | \(3 \times 10^{-4}\) |
| `num_steps` | 2 048 | 2 048 |
| `anneal_lr` | true | true |
| `gamma` | 0.99 | 0.99 |
| `gae_lambda` | 0.95 | 0.95 |
| `num_minibatches` | 32 | 32 |
| `update_epochs` | 10 | 10 |
| `norm_adv` | true | true |
| `clip_coef` | 0.2 | 0.2 |
| `clip_vloss` | true | true |
| `ent_coef` | 0.0 | 0.0 |
| `vf_coef` | 0.5 | 0.5 |
| `max_grad_norm` | 0.5 | 0.5 |
| `target_kl` | none | none |
| `seed` | — | 1 |

### 4. What we get

`TrainingLog` records the last update's policy loss, value loss, entropy and approximate KL divergence once per rollout; `EpisodeLog` records the return, length and success of every finished episode. After training, `examples/rl/common/evaluation.py` rolls the deterministic mean of the Gaussian policy, normalised with the frozen running statistics and mapped to the action bounds, on a fresh episode seeded with 0, stores the state trajectory in the JSON log, and the saved run writes the storyboard figure (`rl_ppo.svg`), the structure graph (`rl_ppo_graph.svg`) and the rollout GIF (`rl_ppo.gif`), each with a dark twin.

## Result

What was run: one full run on the omnibot benchmark (seed 1, 300 000 ticks):

```bash
uv run --group torch python -m examples.rl.ppo --benchmark omnibot --total-steps 300000 --seed 1 \
    --log docs/assets/examples/rl_benchmarks/runs/ppo_omnibot.json
```

![PPO on the omnibot benchmark](../assets/examples/rl_ppo/rl_ppo.svg#only-light)
![PPO on the omnibot benchmark](../assets/examples/rl_ppo/rl_ppo-dark.svg#only-dark)

```text
algorithm        = PPO
benchmark        = omnibot
seed             = 1
ticks            = 300000
episodes         = 1360
wall time        = 397.0 s (756 ticks/s)
return, first 10 = -2542.44
return, last 10  = -16.20
success, last 10 = 1.00
rollout length   = 46
rollout return   = -6.13
rollout success  = True
```

In 300 000 ticks the mean episode return rises from \(-2542.44\) over the first ten episodes to \(-16.20\) over the last ten, and all of the last ten episodes end in the goal set; the greedy rollout reaches the goal disc in 46 steps with return \(-6.13\). The episodes get shorter as the policy improves: the run holds 1360 episodes, and the last 100 000 ticks hold most of them. The default smoke run performs one rollout update in 4 096 ticks and is not meant to be compared with this full run.

## Run it

The default run is a short smoke run: 4 096 ticks with the default `num_steps = 2048`, so it performs one full rollout update and passes through the episode reset, then evaluates the greedy policy and writes the smoke-run figure, structure graph and rollout GIF to `outputs/rl_ppo` (`outputs/` is git-ignored). These smoke-run pictures do not overwrite the page assets.

The page assets are produced only by `uv run --group torch --group jax python -m examples.rl.report`, which rebuilds them from the saved JSON logs in `docs/assets/examples/rl_benchmarks/runs/`. To regenerate them, rerun the full-budget command of a run with `--log` (the command in the Result section saves to `docs/assets/examples/rl_benchmarks/runs/ppo_omnibot.json`) and then run `examples.rl.report`.

```bash
uv run --group torch python -m examples.rl.ppo
```

With flags present, `--benchmark NAME` selects the per-benchmark preset in `examples/rl/presets.py` (budget, seed and hyperparameters); explicit flags still override every field, and `--smoke` forces the short smoke run.

| Option | Default | Meaning |
| --- | --- | --- |
| `--benchmark` | `pendulum` | Benchmark name: `pendulum`, `cartpole`, `two_tank`, `three_wheeled_robot`, `omnibot`, `lunar_lander` or `auv` |
| `--total-steps` | `4096` | Number of environment steps (ticks); also sets `total_timesteps` |
| `--seed` | `1` | Seed of the plant, PyTorch, the policy and the minibatch sampler |
| `--learning-rate` | `0.0003` | Initial Adam learning rate |
| `--num-steps` | `2048` | Steps collected per rollout |
| `--anneal-lr`, `--no-anneal-lr` | true | Linear learning-rate annealing |
| `--gamma` | `0.99` | Discount factor |
| `--gae-lambda` | `0.95` | GAE parameter \(\lambda\) |
| `--num-minibatches` | `32` | Minibatches per epoch |
| `--update-epochs` | `10` | Optimisation epochs per rollout |
| `--norm-adv`, `--no-norm-adv` | true | Normalise advantages per minibatch |
| `--clip-coef` | `0.2` | Clipping coefficient \(\epsilon\) of the policy and value losses |
| `--clip-vloss`, `--no-clip-vloss` | true | Clip the value loss |
| `--ent-coef` | `0.0` | Entropy bonus coefficient |
| `--vf-coef` | `0.5` | Value-loss coefficient |
| `--max-grad-norm` | `0.5` | Global gradient-norm clip |
| `--target-kl` | none | Optional early-exit threshold of the approximate KL |
| `--normalize-observation`, `--no-normalize-observation` | true | Running observation normalisation clipped to `[-10, 10]` |
| `--normalize-reward`, `--no-normalize-reward` | true | Reward normalisation by the running return standard deviation |
| `--standardize-reward` | false | Subtract the running mean of the raw reward before normalising |
| `--hidden-size` | `64` | Hidden width of the actor and critic networks |
| `--log-std-init` | `0.0` | Initial state-independent policy log-standard-deviation |
| `--squash-actions` | false | Map the Gaussian sample through tanh with the log-probability correction |
| `--activation` | `tanh` | Hidden activation: `tanh`, `relu` or `silu` |
| `--bootstrap-on-truncation` | false | Bootstrap the value through the time limit instead of treating truncation as terminal |
| `--smoke` | false | Force the short smoke run even when other flags are present |
| `--eval-every` | `250000` | Ticks between frozen-learner goal-reaching checks (0 disables them) |
| `--eval-episodes` | `50` | Fixed initial states per checkpoint evaluation (horizon is 10x the training episode length) |
| `--report-every` | `10_000` | Ticks between printed running returns |
| `--output-dir` | `outputs/rl_ppo` | Directory of the smoke-run figure, structure graph and rollout GIF |
| `--log` | none | Write the episode records and the rollout trajectory to this JSON file |

## Source code

??? example "examples/rl/ppo.py"

    ```python
    --8<-- "examples/rl/ppo.py"
    ```
