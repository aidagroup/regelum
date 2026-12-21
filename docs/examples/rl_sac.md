# SAC

Soft Actor-Critic (SAC) trains a stochastic policy that maximises the return
together with the entropy of the policy.
The model follows the CleanRL implementation `sac_continuous_action.py`:
the same networks, hyperparameters, update rules, and automatic tuning of the
entropy coefficient \(\alpha\).

![SAC on the pendulum benchmark](../assets/examples/rl/sac_pendulum.svg#only-light)
![SAC on the pendulum benchmark](../assets/examples/rl/sac_pendulum-dark.svg#only-dark)

The figure pairs the phase graph of the training tick, drawn from the compiled
system, with the record of the run: the return of every episode and its mean
over the last ten episodes, the share of the last ten episodes that end in the
goal set, and the episode length.

The environment nodes and the episode boundary are described on the
[overview page](rl.md); the replay buffer and the sampler are the nodes of
[TD3](rl_td3.md).

## Phase graph

```mermaid
flowchart LR
    act([act]) --> step --> judge --> store
    store -->|warm| learn
    store -->|else| log
    learn -->|policy_due| improve_0
    learn -->|else| targets
    improve_0 --> temper_0 --> improve_1 --> temper_1 --> targets
    targets --> log
    log -->|"Episode.done"| reset --> rearm --> done([⊥])
    log -->|else| done
```

| Phase | Nodes | What happens |
| --- | --- | --- |
| `act` | `Controller` | The stochastic policy samples the action |
| `step` | `Plant` | One control period of the plant |
| `judge` | `Task`, `Episode` | Reward, terminal flags, return |
| `store` | `ReplayBuffer` | The transition goes to the buffer |
| `learn` | `BatchSampler`, `QLearner` | Soft Bellman step of the twin critic |
| `improve_k` | `PolicyLearner` | Policy step against the current critic |
| `temper_k` | `TemperatureLearner` | Step of the entropy coefficient |
| `targets` | `QTarget` | Polyak averaging of the target critics |
| `log` | `TrainingLog` | Losses and \(\alpha\) for the learning record |
| `reset` | `Plant`, `EpisodeLog` | New initial state, episode record |
| `rearm` | `Episode` | Counters of the next episode |

## Nodes

| Node | Reads | Owns |
| --- | --- | --- |
| `Controller` | `Plant.observation`, `PolicyLearner.actor`, `ReplayBuffer.warm` | `action` |
| `QLearner` | `batch`, `PolicyLearner.actor`, `QTarget.critic`, `TemperatureLearner.alpha` | `critic`, `loss`, `q_value`, `updates`, `policy_due` |
| `PolicyLearner` | `batch`, `QLearner.critic`, `TemperatureLearner.alpha` | `actor`, `loss` |
| `TemperatureLearner` | `batch`, `PolicyLearner.actor` | `alpha`, `loss` |
| `QTarget` | `QLearner.critic` | `critic` (target copy) |
| `TrainingLog` | losses, `alpha`, `Clock.tick` | `samples` |

The update rules are those of CleanRL.
The critic target is

\[
y = r + \gamma (1 - d)\left(\min_{i=1,2} Q_i'(o', a') - \alpha \log \pi(a' \mid o')\right),
\qquad a' \sim \pi(\cdot \mid o'),
\]

the policy minimises \(\alpha \log \pi(a \mid o) - \min_i Q_i(o, a)\), and
the entropy coefficient minimises
\(-\alpha\,(\log \pi(a \mid o) + \bar{\mathcal H})\) with the target entropy
\(\bar{\mathcal H} = -\dim(a)\).

## A mutual read, resolved by phases

The policy step reads \(\alpha\), and the temperature step reads the updated
policy:

```python
class PolicyLearner(rg.Node):
    class Inputs(rg.NodeInputs):
        batch: Batch = rg.src(BatchSampler.State.batch)
        critic: TwinQ = rg.src(QLearner.State.critic)
        alpha: float = rg.src(lambda: TemperatureLearner.State.alpha)


class TemperatureLearner(rg.Node):
    class Inputs(rg.NodeInputs):
        batch: Batch = rg.src(BatchSampler.State.batch)
        actor: Actor = rg.src(PolicyLearner.State.actor)
```

If both nodes were in one phase, each would have to run before the other.
That is a cycle in the read relation of the phase, and the compiler rejects
it (condition C1).
CleanRL performs the two updates one after the other, and it repeats the pair
`policy_frequency` times to compensate for the delayed policy update.
The model states this order as phases:

```python
policy_phases: list[rg.Phase] = []
for k in range(config.policy_frequency):
    last = k == config.policy_frequency - 1
    policy_phases += [
        rg.Phase(f"improve_{k}", nodes=(policy_learner,), transitions=(rg.Goto(f"temper_{k}"),)),
        rg.Phase(
            f"temper_{k}",
            nodes=(temperature,),
            transitions=(rg.Goto("targets" if last else f"improve_{k + 1}"),),
        ),
    ]
```

In `improve_k` the policy reads the value of \(\alpha\) committed by
`temper_{k-1}`.
In `temper_k` the temperature reads the actor committed by `improve_k`.
The same two node instances appear in `policy_frequency` phases each; the
loop has a fixed bound and is a chain in the phase graph.

## Action scaling and the entropy target

The policy samples in the unit box \([-1, 1]^m\), and the controller scales
the sample to the action bounds of the benchmark.
The log-probability and the entropy target \(-m\) refer to the unit box,
which is the convention of Stable-Baselines3.
The entropy target is then reachable for every action range, including a
narrow one such as the torque bound of the pendulum benchmark.

## Compile checks

- **C1.** No phase contains both `PolicyLearner` and `TemperatureLearner`.
  `learn` is scheduled as `BatchSampler, QLearner`.
- **C3.** The pairs `If(warm) / Else`, `If(policy_due) / Else`, and
  `If(Episode.done) / Else` are partitions.
- **C2\*.** The phase graph is acyclic; with `policy_frequency = 2` a tick
  executes at most thirteen phases.

## Run

```sh
uv run --group torch python -m examples.rl.sac --benchmark pendulum --total-steps 100000 \
    --log docs/assets/examples/rl/runs/sac_pendulum.json --output docs/assets/examples/rl/sac_pendulum.svg
```

```text
compile_ok = True, verified = True
  act        Controller
  step       Plant
  judge      Task, Episode
  store      ReplayBuffer
  learn      BatchSampler, QLearner
  improve_0  PolicyLearner
  temper_0   TemperatureLearner
  improve_1  PolicyLearner
  temper_1   TemperatureLearner
  targets    QTarget
  log        TrainingLog
  reset      Plant, EpisodeLog
  rearm      Episode
tick    10000 | episodes     9 | mean return (last 10)   -4386.68 |    57.6 s
tick    20000 | episodes    30 | mean return (last 10)    -458.12 |   165.2 s
tick    30000 | episodes    41 | mean return (last 10)    -302.91 |   268.5 s
tick    40000 | episodes    58 | mean return (last 10)    -306.76 |   388.2 s
tick    50000 | episodes    80 | mean return (last 10)    -268.16 |   528.6 s
tick    60000 | episodes   101 | mean return (last 10)    -306.44 |   673.8 s
tick    70000 | episodes   112 | mean return (last 10)    -261.74 |   822.0 s
tick    80000 | episodes   124 | mean return (last 10)    -323.50 |   972.0 s
tick    90000 | episodes   165 | mean return (last 10)    -308.81 |  1116.2 s
tick   100000 | episodes   228 | mean return (last 10)    -232.25 |  1244.9 s

algorithm        = SAC
benchmark        = pendulum
seed             = 1
ticks            = 100000
episodes         = 228
wall time        = 1244.9 s (80 ticks/s)
return, first 10 = -4319.52
return, last 10  = -232.25
success, last 10 = 1.00
```

The updates start at tick 5 000.
In 100 000 ticks the mean return of the last ten episodes rises from
\(-4320\) to \(-232\), and all of the last ten episodes end in the goal
set.
The run takes 1245 s on a CPU, 80 ticks per second.
The figure at the top of the page is the record of this run.

??? example "Full source: `examples/rl/sac.py`"

    ```python
    --8<-- "examples/rl/sac.py"
    ```
