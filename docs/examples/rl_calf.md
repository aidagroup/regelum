# CALF

CALF (Critic Monotone Envelope) wraps a TD3 learner with a nominal (fallback) policy and a critic certificate. At every step a certificate compares the score of the learned candidate with the current record and the ceiling, and a guarded branch chooses between the learned action and the nominal action; `examples/rl/calf.py` implements the training system and `examples/rl/nominal.py` the nominal policies of the seven benchmarks.

![CALF on the pendulum benchmark](../assets/examples/rl_calf/rl_calf.gif#only-light)
![CALF on the pendulum benchmark](../assets/examples/rl_calf/rl_calf-dark.gif#only-dark)

## What this example shows

We train CALF-TD3 on the pendulum swing-up benchmark and show the phase graph, the learning record and the greedy rollout of the trained system. The TD3 learner is unchanged from the [TD3 page](rl_td3.md). Four nodes add the decision rule: `NominalPolicy` computes the nominal action and the goal distance, `CriticCertificate` scores the candidate with the target critics and keeps the record and the critic test, `Gate` draws the relaxation and sets the Boolean `use_learned`, and `Actuator` applies the selected action in the phase chosen by the guarded transition `gate -> learned | nominal`. The share of steps on which the nominal policy acted is saved in the run log as `nominal_share` and describes how the method works: the learner acts where the critic certifies progress or by relaxation, and the nominal policy completes the episode where it does not.

The setup follows Algorithm 1 of the Critic Monotone Envelope paper. The system is a phased reactive system, so the episode-free fields of the decision rule (`Q_dagger`, the relaxation probability and the start distance) are state variables of `CriticCertificate` updated at every episode start.

## Where it comes from

- A. Bolychev, G. Malaniya, P. Osinenko, "Critic Monotone Envelope for Assisting Reinforcement Learning Agents", SSRN Electronic Journal, 2026. [DOI](https://doi.org/10.2139/ssrn.6899837) - the CALF decision rule, its comparison functions and the per-task constants from `code/calf_envelope/agents/calf_td3_ar.py`, `kappa.py` and `presets.py`, and the nominal policies, goal distances and fallback sets from `code/calf_envelope/envs/` of [aidagroup/calf-envelope](https://github.com/aidagroup/calf-envelope).
- S. Fujimoto, H. van Hoof, D. Meger, "Addressing Function Approximation Error in Actor-Critic Methods", ICML 2018. [arXiv:1802.09477](https://arxiv.org/abs/1802.09477) - the TD3 learner that CALF wraps.
- S. Huang, R. F. J. Dossa, C. Ye, J. Braga, D. Chakraborty, K. Mehta, J. G. M. Araújo, "CleanRL: High-quality Single-file Implementations of Deep Reinforcement Learning Algorithms", Journal of Machine Learning Research 23(274):1-18, 2022. [JMLR](https://jmlr.org/papers/v23/21-1342.html) - the networks, hyperparameters and update rules of the TD3 learner, after `td3_continuous_action.py`.
- The phased-reactive model, the nominal-policy ports, the certificate and actuator nodes, the evaluation and the figures are written for this example.

## Structure

A tick first proposes the TD3 candidate and computes the nominal action and goal distance (`propose`), then the certificate evaluates the score and the critic test (`certify`), and the gate sets `use_learned` (`gate`). The guard selects the phase `learned` or `nominal`; both hold the same `Actuator` node, which applies the selected action to the plant. After the plant step and the task judge, the applied transition goes to the replay buffer and the TD3 learner steps as on the TD3 page. The graph below is drawn from the compiled system. All 28 compile checks are verified.

![Phase graph of CALF](../assets/examples/rl_calf/rl_calf_graph.svg#only-light)
![Phase graph of CALF](../assets/examples/rl_calf/rl_calf_graph-dark.svg#only-dark)

| Phase | Nodes | What happens |
| --- | --- | --- |
| `propose` | `Controller`, `NominalPolicy` | TD3 behaviour candidate (uniform during warm-up, otherwise actor plus exploration noise); nominal action `pi_0`, goal distance `d` and fallback indicator |
| `certify` | `CriticCertificate` | Score `q = min(Q_1', Q_2')(o, candidate)`, record `Q_dagger`, critic test and fallback set |
| `gate` | `Gate` | Relaxation draw, the Boolean `use_learned` and the nominal-step counter |
| `learned` | `Actuator` | Applied action is the learned candidate |
| `nominal` | `Actuator` | Applied action is the nominal action |
| `step` | `Plant` | One control period of the plant |
| `judge` | `Task`, `Episode` | Reward, terminal flags, return and time limit |
| `store` | `ReplayBuffer` | The applied transition goes to the ring buffer and sets `warm` |
| `learn` | `BatchSampler`, `QLearner` | Uniform minibatch, clipped double-Q critic step |
| `improve` | `PolicyLearner`, `PolicyTarget`, `QTarget` | Delayed actor step and Polyak averaging of both target networks |
| `log` | `TrainingLog` | Losses and Q value for the learning record |
| `reset` | `Plant`, `EpisodeLog` | New initial state, episode record |
| `rearm` | `Episode` | Counters and `done` of the next episode |

| Guard | Condition | Next phase |
| --- | --- | --- |
| `use-learned` | `Gate.State.use_learned` | `learned` |
| `use-nominal` | else | `nominal` |
| `buffer-warm` | `ReplayBuffer.State.warm` | `learn` |
| `warm-up` | else | `log` |
| `policy-due` | `QLearner.State.policy_due` | `improve` |
| `critic-only` | else | `log` |
| `episode-ended` | `Episode.State.done` | `reset`, then `rearm`, then terminate |
| `episode-continues` | else | terminate |

## Steps

### 1. Environment

The environment is the shared set of nodes in `examples/rl/common/environment.py`, described on the [overview page](rl.md#structure): `Plant` integrates one control period of the benchmark, `Task` evaluates the reward and the terminal flags, `Episode` counts the steps and raises `done`, and `EpisodeLog` records every finished episode. The default benchmark is the pendulum of the Critic Monotone Envelope suite (state `x = (theta, omega)`, observation `(cos theta, sin theta, omega)`, torque bound `0.1 N m`, goal `|wrap(theta)| <= 0.1` and `|omega| <= 0.5`, time limit 1002 steps); the other six benchmarks are on the [benchmarks page](rl_benchmarks.md#the-seven-environments).

The CALF-specific geometry of each task is ported in `examples/rl/nominal.py`: the nominal action `pi_0(x)`, the goal distance `d(x)` and the fallback set `S_0`, with the source file cited in the module docstring. For the pendulum the nominal policy is the energy-based swing-up with the PD stabiliser near the top (`Pendulum.nominal_action` of `calf_envelope/envs/systems.py`).

### 2. Agent

`NominalPolicy` reads the plant state and observation and returns `pi_0(x)`, `d(x)` and the indicator `x in S_0`. `Controller` is the TD3 behaviour policy of `td3.py`. `CriticCertificate` holds the record `Q_dagger`, the episode-start distance `d_0`, the critic test result and the fallback indicator; `Gate` holds the relaxation probability, the Boolean `use_learned` and the step counters; `Actuator` owns the applied action and is placed in both branch phases, and the guard `use_learned` selects whether the learned candidate or the nominal action is applied.

### 3. Training

At every episode start (`Episode.State.step == 0`) the gate resets the relaxation probability to `p_relax = 1` and the certificate sets the record and the start distance from the nominal action at the initial state,

\[
q_0 = \min_{i=1,2} Q'_i(o_0, \pi_0(x_0)), \qquad
Q_{\mathrm{dagger}} = \bar Q - \operatorname{clip}\!\left(\bar Q - q_0,\ \kappa_{\mathrm{low}}(d_0),\ \kappa_{\mathrm{up}}(d_0)\right).
\]

At every step the score is the minimum of the target critics at the TD3 candidate `a~`, `q = min_i Q'_i(o, a~)`, and the decision rule is

\[
S_0^\kappa = S_0 \cup \{x : \kappa_{\mathrm{low}}(d(x)) > \kappa_{\mathrm{up}}(d_0)\},
\]
\[
\mathrm{CE} = \bigl(q > Q_{\mathrm{dagger}} + \nu\bigr) \wedge \bigl(\bar Q - q \ge \kappa_{\mathrm{low}}(d)\bigr) \wedge x \notin S_0^\kappa,
\]
\[
\text{accept} = \bigl(\mathrm{CE} \lor U(0,1) < \mathrm{relax}\bigr) \wedge x \notin S_0^\kappa, \qquad
\mathrm{relax} \leftarrow \mathrm{relax}\cdot\lambda .
\]

When `CE` holds, `Q_dagger` becomes `q`. The applied action is the candidate if `accept` and the nominal action otherwise; the replay buffer receives the applied transition, so the TD3 critic, actor and target updates are exactly those of `td3.py`. The comparison functions are `kappa_low(d) = k_low d^2` and `kappa_up(d) = k_up d^(1/2)`, and `lambda` solves `(1/T_ref) sum_{t<T_ref} lambda^t = 0.35` for the reference horizon `T_ref` of the task.

The per-task constants are in `examples/rl/presets.py` (`CALF_TASKS`, copied from `calf_envelope/presets.py` and the paper configs):

| Benchmark | `T_ref` | `nu` | `k_low` | `k_up` | `Q_bar` |
| --- | ---: | ---: | ---: | ---: | ---: |
| `pendulum` | 1000 | 0.1558 | 0.5335 | 1068.0 | 0 |
| `cartpole` | 172 | 0.1990 | \(7.253\times10^{-6}\) | 672.5 | 0 |
| `two_tank` | 540 | 0.01980 | 1.439 | 65.72 | 0 |
| `three_wheeled_robot` | 1000 | 0.01 | 0.08767 | 542.8 | 50 |
| `omnibot` | 700 | 0.02160 | 0.01541 | 87.97 | 0 |
| `lunar_lander` | 320 | 0.5971 | 0.04001 | 249.5 | 0 |
| `auv` | 881 | 0.08056 | 0.2495 | 865.5 | 0 |

The TD3 settings are the same as on the TD3 page (`learning_starts = 25000` in the runs, CleanRL defaults otherwise). The training budget and the per-benchmark overrides are in `examples/rl/presets.py`; a command with `--benchmark` and `--seed` uses the preset, and explicit flags override any field.

### 4. What we get

`TrainingLog` records the TD3 losses and the Q value; `EpisodeLog` records the return, length and success of every finished episode; `Gate` counts the steps on which the nominal policy acted and the run log stores their share as `nominal_share`. At regular checkpoints the frozen learner is evaluated with the CALF decision rule from 50 fixed initial states over long episodes (10 times the training length), and the checkpoints, their returns and goal-reaching rates are saved in the log. After training, the greedy rollout is computed in two modes selected by `--rollout`: `envelope` (default) applies the same decision rule with the frozen trained critic and the nominal policy to the deterministic trained actor, which is the post-hoc evaluation of the paper; `policy` rolls the bare trained actor as in TD3. The saved run writes the storyboard (`rl_calf.svg`), the structure graph (`rl_calf_graph.svg`) and the rollout GIF (`rl_calf.gif`), each with a dark twin.

### Nominal policy alone

The deterministic nominal policy is evaluated on 500 fresh episodes of the training length
from the initial-state distribution (same protocol as the last row of Table 3 of the paper):

| Benchmark | Nominal policy return | Goal-reaching rate |
| --- | ---: | ---: |
| Pendulum | -726.0 | 1.00 |
| Cart-pole | -376.9 | 1.00 |
| Two tanks | -37.2 | 1.00 |
| Three-wheeled robot | -39.9 | 1.00 |
| Omnibot | -102.4 | 1.00 |
| Lunar lander | -162.9 | 1.00 |
| Underwater vehicle | -1164.3 | 1.00 |

The nominal policy reaches the goal in every episode on every problem; it is the dashed
reference line in the return panels of the benchmarks figure. On all seven benchmarks every
CALF checkpoint from 50 000 ticks to 1 500 000 ticks reaches the goal in all 50 evaluation
episodes (goal-reaching rate 1.00), and the return improves as the critic certifies learned
actions.

## Result

What was run: one CALF-TD3 run on each of the seven benchmarks, seed 1, 1 500 000 ticks with 25 000 warm-up ticks, the settings and task constants of the Critic Monotone Envelope paper; the command below reproduces the pendulum run from the preset:

```bash
uv run --group torch python -m examples.rl.calf --benchmark pendulum --seed 1 \
    --log docs/assets/examples/rl_benchmarks/runs/calf_pendulum.json
```

![CALF on the pendulum benchmark](../assets/examples/rl_calf/rl_calf.svg#only-light)
![CALF on the pendulum benchmark](../assets/examples/rl_calf/rl_calf-dark.svg#only-dark)

```text
algorithm        = CALF
benchmark        = pendulum
seed             = 1
ticks            = 1500000
episodes         = 6522
wall time        = 17778.1 s (84 ticks/s)
return, first 10 = -1156.52
return, last 10  = -251.03
success, last 10 = 1.00
nominal share    = 0.4665
rollout length   = 236
rollout return   = -312.09
rollout success  = True
```

The last saved learner reaches the goal in 50 of 50 evaluation episodes with mean return -499.3; the earlier checkpoints also have goal-reaching rate 1.00 from 50 000 ticks on. Across all seven benchmarks the last-50 training returns are -452.2 (pendulum), -161.9 (cart-pole), -20.1 (two tanks), 22.6 (three-wheeled robot), -30.3 (omnibot), -113.4 (lunar lander) and -513.9 (underwater vehicle), all with last-50 success 1.00 and final goal rate 1.00. The paper reports -365 ± 21, -158 ± 4, -19.7 ± 0.3, 23.2 ± 0.7, -31.6 ± 0.7, -128 ± 6 and -490 ± 11 for the same seven tasks, all at goal rate 1.00. The [benchmarks page](rl_benchmarks.md) holds the full table, the learning curves, the goal-reaching evaluations and the gallery of the four algorithms. The CALF runs use the settings of the Critic Monotone Envelope paper (TD3 CleanRL defaults, 1.5e6 steps, `f = 0.35` and the per-task constants above).

## Run it

The default run is a short smoke run: 1 200 ticks with `--learning-starts 200`, then the greedy rollout and the smoke-run figure, structure graph and rollout GIF in `outputs/rl_calf` (`outputs/` is git-ignored). The page assets are produced only by `uv run --group torch --group jax python -m examples.rl.report` from the saved JSON logs in `docs/assets/examples/rl_benchmarks/runs/`.

```bash
uv run --group torch python -m examples.rl.calf
```

| Option | Default | Meaning |
| --- | --- | --- |
| `--benchmark` | `pendulum` | Benchmark name: `pendulum`, `cartpole`, `two_tank`, `three_wheeled_robot`, `omnibot`, `lunar_lander` or `auv` |
| `--total-steps` | `1200` | Number of environment steps (ticks); the preset sets the paper budget 1 500 000 when the command has flags |
| `--seed` | `1` | Seed of the plant, PyTorch, the samplers and the relaxation draws |
| `--rollout` | `envelope` | Greedy rollout in the log: `envelope` applies the frozen-critic CALF gate, `policy` the bare actor |
| `--smoke` | false | Force the short smoke run even when other flags are present |
| `--learning-starts` | `200` | Warm-up ticks before updates; the preset uses the paper value `25 000` |
| `--learning-rate` | `0.0003` | Adam learning rate of the actor and the critic |
| `--buffer-size` | `1_000_000` | Replay buffer capacity |
| `--gamma` | `0.99` | Discount factor |
| `--tau` | `0.005` | Polyak averaging coefficient |
| `--batch-size` | `256` | Minibatch size |
| `--policy-noise` | `0.2` | Target-policy smoothing noise scale |
| `--exploration-noise` | `0.1` | Exploration noise scale |
| `--policy-frequency` | `2` | Critic steps per actor step |
| `--noise-clip` | `0.5` | Clip of the target-policy noise |
| `--nu` | preset | Margin of the critic test |
| `--kappa-low`, `--kappa-up` | preset | Comparison functions `(k, p)` |
| `--q-upper` | preset | Ceiling `Q_bar` of the score |
| `--horizon` | preset | Reference horizon `T_ref` of the relaxation |
| `--relaxation-fraction` | `0.35` | Average share of relaxed steps over `T_ref` |
| `--p-relax` | `1.0` | Initial relaxation probability at an episode start |
| `--log-every` | `1000` | Ticks between training-log samples |
| `--eval-every` | `50000` | Ticks between frozen-learner goal-reaching checks (0 disables them) |
| `--eval-episodes` | `50` | Fixed initial states per checkpoint evaluation (horizon is 10x the training episode length) |
| `--report-every` | `10_000` | Ticks between printed running returns |
| `--output-dir` | `outputs/rl_calf` | Directory of the smoke-run figure, structure graph and rollout GIF |
| `--log` | none | Write the episode records and the rollout to this JSON file |

## Source code

??? example "examples/rl/calf.py"

    ```python
    --8<-- "examples/rl/calf.py"
    ```

??? example "examples/rl/nominal.py"

    ```python
    --8<-- "examples/rl/nominal.py"
    ```

??? example "examples/rl/presets.py"

    ```python
    --8<-- "examples/rl/presets.py"
    ```
