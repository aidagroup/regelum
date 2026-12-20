# TD3

Twin Delayed DDPG (TD3) trains a deterministic policy with two critics, a
delayed policy update, and target networks.
The model follows the CleanRL implementation `td3_continuous_action.py`:
the same networks, hyperparameters, and update rules.
The module `examples/rl/td3.py` uses PyTorch; `examples/rl/td3_jax.py` is the
same Regelum model with JAX, Flax, and Optax in the learner nodes.

![TD3 on the pendulum benchmark](../assets/examples/rl/td3_pendulum.svg#only-light)
![TD3 on the pendulum benchmark](../assets/examples/rl/td3_pendulum-dark.svg#only-dark)

The figure pairs the phase graph of the training tick, drawn from the compiled
system, with the record of the run: the return of every episode and its mean
over the last ten episodes, the share of the last ten episodes that end in the
goal set, and the episode length.
The dashed line marks the tick from which the guard `buffer-warm` holds and
the `learn` branch runs.

The environment nodes `Plant`, `Task`, `Episode`, `EpisodeLog` and the
episode boundary are described on the [overview page](rl.md).

## Phase graph

One tick is one environment step.

```mermaid
flowchart LR
    act([act]) --> step --> judge --> store
    store -->|warm| learn
    store -->|else| log
    learn -->|policy_due| improve
    learn -->|else| log
    improve --> log
    log -->|"Episode.done"| reset --> rearm --> done([⊥])
    log -->|else| done
```

| Phase | Nodes | What happens |
| --- | --- | --- |
| `act` | `Controller` | The behaviour policy picks the action |
| `step` | `Plant` | One control period of the plant |
| `judge` | `Task`, `Episode` | Reward, terminal flags, return |
| `store` | `ReplayBuffer` | The transition goes to the buffer |
| `learn` | `BatchSampler`, `QLearner` | Critic step on a minibatch |
| `improve` | `PolicyLearner`, `PolicyTarget`, `QTarget` | Delayed actor step and Polyak averaging of the targets |
| `log` | `TrainingLog` | Losses for the learning record |
| `reset` | `Plant`, `EpisodeLog` | New initial state, episode record |
| `rearm` | `Episode` | Counters of the next episode |

A tick takes one of three routes through the learning part.
During warm-up it goes from `store` to `log`.
After the buffer holds `learning_starts` transitions it passes through
`learn`, and every `policy_frequency`-th critic step it also passes through
`improve`.

## Nodes

| Node | Reads | Owns |
| --- | --- | --- |
| `Controller` | `Plant.observation`, `PolicyLearner.actor`, `ReplayBuffer.warm` | `action` |
| `ReplayBuffer` | the transition from `Plant` and `Task` | `storage`, `size`, `warm` |
| `BatchSampler` | `ReplayBuffer.storage` | `batch` |
| `QLearner` | `batch`, `PolicyTarget.actor`, `QTarget.critic` | `critic` (two Q networks), `loss`, `q_value`, `updates`, `policy_due` |
| `PolicyLearner` | `batch`, `QLearner.critic` | `actor`, `loss` |
| `PolicyTarget` | `PolicyLearner.actor` | `actor` (target copy) |
| `QTarget` | `QLearner.critic` | `critic` (target copy) |
| `TrainingLog` | losses, `Clock.tick` | `samples` |

Every network has one owner node.
A learner reads the networks of the other nodes through declared inputs and
writes only its own.

```mermaid
flowchart LR
    buffer[ReplayBuffer] --> sampler[BatchSampler]
    sampler --> q[QLearner]
    sampler --> pi[PolicyLearner]
    q --> pi
    pi --> pit[PolicyTarget]
    q --> qt[QTarget]
    pit -.-> q
    qt -.-> q
    pi -.-> ctrl[Controller]
    ctrl --> plant[Plant]
    plant --> buffer
```

Solid arrows are reads within the tick; dashed arrows are reads of a value
committed in an earlier tick.

## The critic step

`QLearner` forms the clipped double-Q target with target-policy smoothing,

\[
\tilde a = \operatorname{clip}\left(\pi'(o') + \operatorname{clip}(\varepsilon, -c, c),\ a_{\min}, a_{\max}\right),
\qquad
y = r + \gamma (1 - d) \min_{i = 1, 2} Q_i'(o', \tilde a),
\]

and minimises \(\sum_i (Q_i(o, a) - y)^2\) over the minibatch.
It reads the target networks from `PolicyTarget` and `QTarget`:

```python
class QLearner(rg.Node):
    class Inputs(rg.NodeInputs):
        batch: Batch = rg.src(BatchSampler.State.batch)
        target_actor: Actor = rg.src(lambda: PolicyTarget.State.actor)
        target_critic: TwinQ = rg.src(lambda: QTarget.State.critic)

    class State(rg.NodeState):
        critic: TwinQ = rg.var(init=lambda self: self.initial_critic)
        loss: float = rg.var(init=0.0)
        q_value: float = rg.var(init=0.0)
        updates: int = rg.var(init=0)
        policy_due: bool = rg.var(init=False)
```

`policy_due` is true after every `policy_frequency`-th update.
It is a Boolean state variable so that the transition after `learn` is a
symbolic guard.

## The delayed policy update is a branch

```python
rg.Phase(
    "store",
    nodes=(buffer,),
    transitions=(
        rg.If(rg.V(buffer.State.warm), "learn", name="buffer-warm"),
        rg.Else("log", name="warm-up"),
    ),
),
rg.Phase(
    "learn",
    nodes=(sampler, q_learner),
    transitions=(
        rg.If(rg.V(q_learner.State.policy_due), "improve", name="policy-due"),
        rg.Else("log", name="critic-only"),
    ),
),
rg.Phase(
    "improve",
    nodes=(policy_learner, policy_target, q_target),
    transitions=(rg.Goto("log"),),
),
```

In `improve`, `PolicyLearner` minimises \(-Q_1(o, \pi(o))\), then
`PolicyTarget` and `QTarget` move the target networks toward the learned
ones, \(\theta' \leftarrow \tau \theta + (1 - \tau)\theta'\).
The compiler places `PolicyLearner` before `PolicyTarget` because the target
node reads the actor that the learner writes in the same phase.

## Compile checks

- **C1.** `learn` is scheduled as `BatchSampler, QLearner` and `improve` as
  `PolicyLearner, PolicyTarget, QTarget`.
  `QLearner` reads the target networks, and the target nodes read the learned
  networks; the two directions are in different phases, so no phase has a
  cycle.
- **C3.** The pairs `If(warm) / Else`, `If(policy_due) / Else`, and
  `If(Episode.done) / Else` are partitions, proved before the first tick.
- **C2\*.** The phase graph is acyclic; a tick executes at most nine phases.

## Run

```sh
uv run --group torch python -m examples.rl.td3 --benchmark pendulum --total-steps 100000 --learning-starts 5000 \
    --log docs/assets/examples/rl/runs/td3_pendulum.json --output docs/assets/examples/rl/td3_pendulum.svg
```

```text
compile_ok = True, verified = True
  act        Controller
  step       Plant
  judge      Task, Episode
  store      ReplayBuffer
  learn      BatchSampler, QLearner
  improve    PolicyLearner, PolicyTarget, QTarget
  log        TrainingLog
  reset      Plant, EpisodeLog
  rearm      Episode
tick    10000 | episodes     9 | mean return (last 10)   -4946.48 |    32.9 s
tick    20000 | episodes    24 | mean return (last 10)   -2383.77 |    94.3 s
tick    30000 | episodes    35 | mean return (last 10)   -2584.22 |   157.5 s
tick    40000 | episodes    52 | mean return (last 10)    -465.51 |   220.2 s
tick    50000 | episodes    71 | mean return (last 10)    -651.94 |   284.3 s
tick    60000 | episodes    83 | mean return (last 10)    -269.31 |   350.3 s
tick    70000 | episodes    97 | mean return (last 10)    -371.76 |   422.8 s
tick    80000 | episodes   120 | mean return (last 10)    -358.48 |   496.5 s
tick    90000 | episodes   187 | mean return (last 10)    -247.97 |   573.7 s
tick   100000 | episodes   210 | mean return (last 10)    -396.58 |   652.7 s

algorithm        = TD3
benchmark        = pendulum
seed             = 1
ticks            = 100000
episodes         = 210
wall time        = 652.7 s (153 ticks/s)
return, first 10 = -4877.04
return, last 10  = -396.58
success, last 10 = 0.40
```

The pendulum has a weak motor and must be swung up by pumping energy.
The first episodes, with uniform random actions, end at the time limit with a
return near \(-4900\) (the pendulum hangs down).
The updates start at tick 5 000.
In 100 000 ticks the mean return of the last ten episodes rises from
\(-4877\) to \(-397\), and four of the last ten episodes end in the goal
set.
The run takes 653 s on a CPU, 153 ticks per second.
The figure at the top of the page is the record of this run.

## The same model in JAX

`examples/rl/td3_jax.py` keeps the phases, the guards, and the node names of
`td3.py`.
The learner nodes hold Flax parameters and Optax optimizer states as state
variables and return new values from `update`; the jitted update functions
are pure.
`ReplayBuffer`, `BatchSampler`, and the environment nodes are shared: they
depend on numpy only, and `BatchSampler` takes the array conversion of the
learner's library as an argument.

```sh
uv run --group jax python -m examples.rl.td3_jax --benchmark pendulum --total-steps 100000 --learning-starts 5000
```

```text
compile_ok = True, verified = True
  act        Controller
  step       Plant
  judge      Task, Episode
  store      ReplayBuffer
  learn      BatchSampler, QLearner
  improve    PolicyLearner, PolicyTarget, QTarget
  log        TrainingLog
  reset      Plant, EpisodeLog
  rearm      Episode
tick    10000 | episodes     9 | mean return (last 10)   -6919.38 |    33.0 s
tick    20000 | episodes    21 | mean return (last 10)   -2780.94 |    95.3 s
tick    30000 | episodes    32 | mean return (last 10)   -2958.37 |   157.8 s
tick    40000 | episodes    45 | mean return (last 10)   -2192.11 |   219.9 s
tick    50000 | episodes    71 | mean return (last 10)    -555.84 |   279.2 s
tick    60000 | episodes    83 | mean return (last 10)    -617.98 |   338.9 s
tick    70000 | episodes   105 | mean return (last 10)    -288.60 |   399.4 s
tick    80000 | episodes   121 | mean return (last 10)    -397.78 |   460.8 s
tick    90000 | episodes   138 | mean return (last 10)    -314.64 |   519.8 s
tick   100000 | episodes   161 | mean return (last 10)    -313.31 |   580.0 s

algorithm        = TD3-JAX
benchmark        = pendulum
seed             = 1
ticks            = 100000
episodes         = 161
wall time        = 580.0 s (172 ticks/s)
return, first 10 = -6587.15
return, last 10  = -313.31
success, last 10 = 0.50
```

The mean return of the last ten episodes rises from \(-6587\) to \(-313\),
and five of the last ten episodes end in the goal set.
The run takes 580 s on the same CPU, 172 ticks per second.
The two runs use different random streams, so the curves agree in shape and
differ in detail.

![TD3 with JAX learners on the pendulum benchmark](../assets/examples/rl/td3_jax_pendulum.svg#only-light)
![TD3 with JAX learners on the pendulum benchmark](../assets/examples/rl/td3_jax_pendulum-dark.svg#only-dark)

??? example "Full source: `examples/rl/td3.py`"

    ```python
    --8<-- "examples/rl/td3.py"
    ```

??? example "Full source: `examples/rl/td3_jax.py`"

    ```python
    --8<-- "examples/rl/td3_jax.py"
    ```
