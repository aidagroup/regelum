# PPO

Proximal Policy Optimization (PPO) is an on-policy method: it collects a
rollout with the current policy, estimates advantages, and makes several
passes of minibatch updates over that rollout.
The model follows the CleanRL implementation `ppo_continuous_action.py` with
one environment: the same networks, hyperparameters, generalized advantage
estimation, clipped objectives, and learning-rate annealing.
The observation and reward normalisation, which CleanRL takes from Gymnasium
wrappers, are two nodes.

![PPO on the omnibot benchmark](../assets/examples/rl/ppo_omnibot.svg#only-light)
![PPO on the omnibot benchmark](../assets/examples/rl/ppo_omnibot-dark.svg#only-dark)

The figure pairs the phase graph of the training tick, drawn from the compiled
system, with the record of the run: the return of every episode and its mean
over the last ten episodes, the share of the last ten episodes that end in the
goal set, and the episode length.
The ten epoch phases are drawn as one stacked box.

The environment nodes and the episode boundary are described on the
[overview page](rl.md).

## Phase graph

```mermaid
flowchart LR
    observe([observe]) -->|"Rollout.full"| advantage
    observe -->|else| act
    advantage --> epoch_0 --> epoch_1 --> more["..."] --> epoch_last["epoch_{K-1}"] --> act
    epoch_0 -.->|stop| act
    epoch_1 -.->|stop| act
    act --> step --> judge --> collect --> log
    log -->|"Episode.done"| reset --> rearm --> done([⊥])
    log -->|else| done
```

| Phase | Nodes | What happens |
| --- | --- | --- |
| `observe` | `ObservationNormalizer` | Running normalisation of the observation |
| `advantage` | `Advantage` | Bootstrap value and GAE of the rollout |
| `epoch_k` | `PPOLearner` | One pass over the minibatches |
| `act` | `Controller` | The policy samples the action |
| `step` | `Plant` | One control period of the plant |
| `judge` | `Task`, `Episode`, `RewardNormalizer` | Reward, terminal flags, return |
| `collect` | `Rollout` | The transition goes to the rollout |
| `log` | `TrainingLog` | Statistics of the last update |
| `reset` | `Plant`, `EpisodeLog` | New initial state, episode record |
| `rearm` | `Episode` | Counters of the next episode |

Most ticks take the short route `observe, act, step, judge, collect, log`.
The tick that follows a full rollout takes the branch
`advantage, epoch_0, ..., epoch_{K-1}` before it acts, so the policy update
happens once per `num_steps` ticks and the next action is already sampled
from the updated policy.

## Nodes

| Node | Reads | Owns |
| --- | --- | --- |
| `ObservationNormalizer` | `Plant.observation` | running mean and variance, normalised `observation` |
| `Controller` | normalised observation, `PPOLearner.agent` | `raw_action`, `action`, `log_prob`, `value` |
| `RewardNormalizer` | `Task.reward`, `Episode.done` | running variance of the discounted return, normalised `reward` |
| `Rollout` | observation, `raw_action`, `log_prob`, `value`, `reward`, `Episode.done` | `storage`, `position`, `full`, `iteration` |
| `Advantage` | `Rollout.storage`, current observation, `PPOLearner.agent` | `advantages`, `returns` |
| `PPOLearner` | `Rollout.storage`, `Rollout.iteration`, `advantages`, `returns` | `agent` (policy and value networks), `stop`, loss statistics |
| `TrainingLog` | loss statistics, `Clock.tick` | `samples` |

The policy works in the normalised action range \([-1, 1]\).
`Controller` publishes the sample of the policy as `raw_action` and the
physical command
\(u = \tfrac{1}{2}(u_{\max} + u_{\min}) + \tfrac{1}{2}(u_{\max} - u_{\min}) \operatorname{clip}(a, -1, 1)\)
as `action`; the plant reads `action`, and the rollout stores `raw_action`.

`Advantage` computes generalized advantage estimation over the rollout,

\[
\delta_t = r_t + \gamma (1 - e_t) V(o_{t+1}) - V(o_t),
\qquad
A_t = \delta_t + \gamma \lambda (1 - e_t) A_{t+1},
\]

where \(e_t = 1\) when the episode ended at step \(t\), and the value of the
observation after the last step of the rollout is computed from the current
observation of the tick.

## A bounded loop as a chain of phases

PPO makes `update_epochs` passes over the rollout.
The loop has a fixed bound, and the model writes it as a chain of phases
that all hold the same `PPOLearner` instance:

```python
epoch_phases: list[rg.Phase] = []
for k in range(config.update_epochs):
    if k == config.update_epochs - 1:
        transitions: tuple[rg.Transition, ...] = (rg.Goto("act"),)
    else:
        transitions = (
            rg.If(rg.V(learner.State.stop), "act", name="kl-limit"),
            rg.Else(f"epoch_{k + 1}", name="next-epoch"),
        )
    epoch_phases.append(rg.Phase(f"epoch_{k}", nodes=(learner,), transitions=transitions))
```

Each call of `PPOLearner.update` is one epoch: it shuffles the rollout,
makes one gradient step per minibatch on the clipped surrogate objective
with the clipped value loss, and publishes the approximate KL divergence.
The flag `stop` is true when `target_kl` is set and the divergence exceeds
it; the early exit is then a guarded transition to `act`.

The termination check C2\* does not look inside `update` bodies, so a phase
cycle that relies on a counter stays unproven.
The chain needs no proof: the phase graph is acyclic, and the bound
`update_epochs` is the number of phases.
See [Tick termination](../concepts/termination.md) and the
[bounded loop example](compile_checks.md).

## The rollout hands over at the tick boundary

`Rollout` raises `full` in the `collect` phase of the tick that stores the
last transition.
The guard of the next tick's `observe` phase reads this flag:

```python
rg.Phase(
    "observe",
    nodes=(observation_normalizer,),
    transitions=(
        rg.If(rg.V(rollout.State.full), "advantage", name="rollout-full"),
        rg.Else("act", name="collecting"),
    ),
    is_initial=True,
),
```

After the update, the `collect` phase of the same tick sees `full` and starts
the next rollout at position zero.
The flag therefore marks exactly one tick per rollout.

## Compile checks

- **C1.** `judge` is scheduled as `Task, Episode, RewardNormalizer`.
  `Controller`, `Advantage`, and `PPOLearner` exchange the agent network
  across phases, never inside one.
- **C3.** The pairs `If(full) / Else`, `If(stop) / Else` in every epoch
  phase, and `If(Episode.done) / Else` are partitions.
- **C2\*.** The phase graph is acyclic; with `update_epochs = 10` a tick
  executes at most 19 phases.

## Run

```sh
uv run --group torch python -m examples.rl.ppo --benchmark omnibot --total-steps 300000 \
    --log docs/assets/examples/rl/runs/ppo_omnibot.json --output docs/assets/examples/rl/ppo_omnibot.svg
```

```text
compile_ok = True, verified = True
  observe    ObservationNormalizer
  advantage  Advantage
  epoch_0    PPOLearner
  epoch_1    PPOLearner
  epoch_2    PPOLearner
  epoch_3    PPOLearner
  epoch_4    PPOLearner
  epoch_5    PPOLearner
  epoch_6    PPOLearner
  epoch_7    PPOLearner
  epoch_8    PPOLearner
  epoch_9    PPOLearner
  act        Controller
  step       Plant
  judge      Task, Episode, RewardNormalizer
  collect    Rollout
  log        TrainingLog
  reset      Plant, EpisodeLog
  rearm      Episode
tick    10000 | episodes     5 | mean return (last 10)   -2355.29 |    11.9 s
tick    20000 | episodes    10 | mean return (last 10)   -2542.44 |    22.3 s
tick    30000 | episodes    16 | mean return (last 10)   -2120.16 |    32.6 s
tick    40000 | episodes    22 | mean return (last 10)   -3579.40 |    42.9 s
tick    50000 | episodes    28 | mean return (last 10)   -3394.07 |    53.5 s
tick    60000 | episodes    36 | mean return (last 10)   -2829.66 |    63.9 s
tick    70000 | episodes    42 | mean return (last 10)   -2030.72 |    74.3 s
tick    80000 | episodes    49 | mean return (last 10)    -307.49 |    84.5 s
tick    90000 | episodes    63 | mean return (last 10)     -49.24 |    93.9 s
tick   100000 | episodes    89 | mean return (last 10)     -34.32 |   104.1 s
tick   110000 | episodes   138 | mean return (last 10)     -46.08 |   114.2 s
tick   120000 | episodes   177 | mean return (last 10)     -23.66 |   124.2 s
tick   130000 | episodes   195 | mean return (last 10)     -28.07 |   134.2 s
tick   140000 | episodes   228 | mean return (last 10)     -25.79 |   144.2 s
tick   150000 | episodes   288 | mean return (last 10)     -28.77 |   154.0 s
tick   160000 | episodes   324 | mean return (last 10)     -18.47 |   163.9 s
tick   170000 | episodes   350 | mean return (last 10)     -25.50 |   173.8 s
tick   180000 | episodes   399 | mean return (last 10)     -28.72 |   183.2 s
tick   190000 | episodes   443 | mean return (last 10)     -23.80 |   193.0 s
tick   200000 | episodes   465 | mean return (last 10)     -22.42 |   202.9 s
tick   210000 | episodes   523 | mean return (last 10)     -24.16 |   212.9 s
tick   220000 | episodes   599 | mean return (last 10)     -31.98 |   222.8 s
tick   230000 | episodes   654 | mean return (last 10)     -28.06 |   232.7 s
tick   240000 | episodes   729 | mean return (last 10)     -23.19 |   242.6 s
tick   250000 | episodes   808 | mean return (last 10)     -35.51 |   252.6 s
tick   260000 | episodes   893 | mean return (last 10)     -21.72 |   261.9 s
tick   270000 | episodes   993 | mean return (last 10)     -25.82 |   271.6 s
tick   280000 | episodes  1113 | mean return (last 10)     -26.06 |   281.4 s
tick   290000 | episodes  1232 | mean return (last 10)     -27.53 |   291.3 s
tick   300000 | episodes  1360 | mean return (last 10)     -16.20 |   301.1 s

algorithm        = PPO
benchmark        = omnibot
seed             = 1
ticks            = 300000
episodes         = 1360
wall time        = 301.1 s (996 ticks/s)
return, first 10 = -2542.44
return, last 10  = -16.20
success, last 10 = 1.00
```

In 300 000 ticks the mean return of the last ten episodes rises from
\(-2542\) to \(-16\), and all of the last ten episodes end in the goal
set.
The episodes get shorter as the policy improves: the run holds 1360
episodes, and the last 100 000 ticks hold most of them.
A tick between two updates runs the six phases from `observe` to `log`, and
the run takes 301 s on a CPU, 996 ticks per second.
The figure at the top of the page is the record of this run.

`--gamma`, `--gae-lambda`, and `--ent-coef` set the discount factor, the
parameter of the generalized advantage estimate, and the entropy bonus.

??? example "Full source: `examples/rl/ppo.py`"

    ```python
    --8<-- "examples/rl/ppo.py"
    ```
