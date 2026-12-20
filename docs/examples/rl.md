# Reinforcement Learning on Regelum

The package `examples/rl` writes reinforcement-learning training loops as
phased reactive systems.
The plant, the controller, the critic and actor updates, the replay buffer,
and the loggers are nodes.
An environment step, a training step, and the episode boundary are phases
with guarded transitions.
One tick is one environment step, and `system.run(n)` is the whole training
loop.

The algorithms are ported from two reference libraries.
The networks, the hyperparameters, and the update rules follow the
single-file implementations of [CleanRL](https://github.com/vwxyzjn/cleanrl).
The conventions for action scaling and for the treatment of the time limit
(the off-policy learners bootstrap through a truncation and stop at a
termination) follow [Stable-Baselines3](https://github.com/DLR-RM/stable-baselines3).
The control problems are the seven benchmarks of the CALF papers.

![Learning curves of TD3, SAC and PPO on the seven benchmarks](../assets/examples/rl/benchmarks.svg#only-light)
![Learning curves of TD3, SAC and PPO on the seven benchmarks](../assets/examples/rl/benchmarks-dark.svg#only-dark)

The figure shows the short training runs of the three algorithms on the seven
benchmarks; the [benchmark page](rl_benchmarks.md) lists the numbers.

| Page | Content |
| --- | --- |
| this page | The environment as nodes, the episode boundary as phases, how to run |
| [TD3](rl_td3.md) | Twin Delayed DDPG in PyTorch and in JAX; delayed policy update as a guarded branch |
| [SAC](rl_sac.md) | Soft Actor-Critic; the policy and temperature updates alternate in a chain of phases |
| [PPO](rl_ppo.md) | Proximal Policy Optimization; the update epochs are a bounded loop unrolled into phases |
| [Benchmarks](rl_benchmarks.md) | The seven control problems and the results of the short training runs |

## Install and run

PyTorch and JAX are optional dependency groups of the repository.
The Regelum library itself imports neither.

```sh
uv run --group torch python -m examples.rl.td3 --benchmark pendulum --total-steps 100000 --learning-starts 5000
uv run --group torch python -m examples.rl.sac --benchmark pendulum --total-steps 100000
uv run --group torch python -m examples.rl.ppo --benchmark omnibot --total-steps 300000
uv run --group jax   python -m examples.rl.td3_jax --benchmark pendulum --total-steps 100000 --learning-starts 5000
```

Every command prints the compile status and the node schedule of each phase,
then the mean episode return every 10 000 ticks, and a summary.
`--benchmark` selects one of `pendulum`, `cartpole`, `two_tank`,
`three_wheeled_robot`, `omnibot`, `lunar_lander`, `auv`.
`--log FILE.json` writes the episode records.
`--output FILE.svg` writes the figure of the run: the phase graph of the
training tick, drawn from the compiled system, beside the learning record.
A dark twin `FILE-dark.svg` is written with it, and the documentation shows
the twin that matches the colour scheme of the reader.

Two helper modules work on the saved records and need neither PyTorch nor JAX:

```sh
uv run python -m examples.rl.figure docs/assets/examples/rl/runs/td3_pendulum.json --output td3_pendulum.svg
uv run python -m examples.rl.report
```

`examples.rl.figure` redraws the figure of one run, and `examples.rl.report`
draws the learning curves of all saved runs and writes the results table.

## The environment is three nodes

A Gymnasium environment is one object with the methods `reset()` and
`step()`, and the training script decides when to call which.
Here the environment is three nodes with declared reads, and the decision
"step or reset" is a guarded transition that the compiler checks.

| Node | Phase | Role | State it owns |
| --- | --- | --- | --- |
| `Plant` | `step`, `reset` | One control period of the plant \(x^+ = F(x, u)\); a fresh initial state at the episode boundary | `state`, `observation`, `previous_state`, `previous_observation`, `applied_action` |
| `Task` | `judge` | Reward and terminal flags of the transition of this tick | `reward`, `terminated`, `success` |
| `Episode` | `judge`, `rearm` | Step counter, return, time limit, and the flag `done`; opens the next episode | `index`, `step`, `episode_return`, `truncated`, `done` |
| `EpisodeLog` | `reset` | One record per finished episode | `episodes` |

The physics of a control problem is a `Benchmark` object in plain numpy:
right-hand side \(f(x, u)\), running cost \(c(x, u)\), observation map,
initial-state distribution, action bounds, goal set, and failure set.
The nodes are generic and take the benchmark as a constructor argument.

The plant is the continuous-time system \(\dot x = f(x, u)\) under a
zero-order hold of length \(\Delta t\).
One control period is integrated by \(n\) explicit Euler sub-steps,

\[
x_{j+1} = x_j + \frac{\Delta t}{n} f(x_j, u), \qquad j = 0, \dots, n - 1 ,
\]

which is the scheme of the CALF benchmark suite.
The reward of a transition \((x, u, x^+)\) is

\[
r = -\rho\, c(x, u) + b \cdot [x^+ \in \mathcal G] - p \cdot [x^+ \notin \mathcal W],
\]

with the reward scale \(\rho\), the goal set \(\mathcal G\) with bonus \(b\),
and the workspace \(\mathcal W\) with failure penalty \(p\).
The episode terminates when the state enters the goal set or leaves the
workspace, and it is truncated at the time limit.

### One owner for the plant state

A state variable has exactly one owner.
The plant state is written in two situations, by the dynamics and by the
reset, so both writes come from the same node.
The `Plant` instance is listed in two phases, and its `update` selects the
branch by the flag `Episode.State.done`:

```python
class Plant(rg.Node):
    class Inputs(rg.NodeInputs):
        action: np.ndarray  # connected by the algorithm to its controller
        done: bool = rg.src(lambda: Episode.State.done)

    def update(self, inputs: Inputs, state: State) -> State:
        benchmark = self.benchmark
        if inputs.done:  # reset phase: open a new episode
            x0 = benchmark.sample_initial_state(self.rng)
            ...
        action = benchmark.clip_action(inputs.action)
        x_next = benchmark.integrate(state.state, action)
        ...
```

`Episode` is not a member of the phases `step` and `reset`, so the read of
`Episode.State.done` takes the committed value and adds no edge to the
dependency graph of these phases.
In the `step` phase the flag is false, because the `rearm` phase of the
previous episode cleared it.
In the `reset` phase the flag is true, because the guard that leads there
requires it.

### The episode boundary is a guarded branch

```mermaid
flowchart LR
    log -->|"Episode.done"| reset
    log -->|else| done([⊥])
    reset --> rearm
    rearm --> done
```

```python
transitions = (
    rg.If(rg.V(episode.State.done), "reset", name="episode-ended"),
    rg.Else(rg.terminate, name="episode-continues"),
)
phases = (
    rg.Phase("reset", nodes=(plant, episode_log), transitions=(rg.Goto("rearm"),)),
    rg.Phase("rearm", nodes=(episode,), transitions=(rg.Goto(rg.terminate),)),
)
```

The helper `episode_boundary(plant, episode, episode_log)` returns these
transitions and phases, and every algorithm appends them to its own phases.
In `reset`, `EpisodeLog` records the return and the length of the episode
that ended and `Plant` draws the next initial state.
In `rearm`, `Episode` sees its own flag `done`, clears the counters, and
increments the episode index.
The next tick starts in the new episode.

### One open port

`Plant.Inputs.action` has no source in the class declaration.
Each algorithm has its own controller node and connects it after
instantiation:

```python
rg.port(plant.Inputs.action).connect(controller.State.action)
```

The replay buffer needs no such connection.
It reads `Plant.State.previous_observation` (the observation the controller
acted on), `Plant.State.applied_action`, `Task.State.reward`,
`Plant.State.observation`, and `Task.State.terminated`.

## What the compiler verifies

Every training system of this package compiles in the default strict mode
with `compile_report.ok` and `compile_report.verified` both true.

- **C1 (acyclic reads within a phase).**
  The order inside a phase comes from the declared reads:
  `Task` before `Episode` in `judge`, `BatchSampler` before `QLearner` in
  `learn`, `PolicyLearner` before `PolicyTarget` in `improve`.
  A learner that read a network which is updated later in the same phase
  would be reported as a cycle.
  SAC has such a mutual read between the policy and the entropy coefficient;
  the [SAC page](rl_sac.md) shows how phases resolve it.
- **C3 (guards form a partition).**
  All guards are symbolic expressions over Boolean state variables
  (`ReplayBuffer.warm`, `QLearner.policy_due`, `Rollout.full`,
  `PPOLearner.stop`, `Episode.done`), written as `rg.If` / `rg.Else` pairs.
  The compiler proves with the SMT solver that exactly one transition is
  enabled after every phase.
- **C2\* (tick termination).**
  The phase graphs are acyclic.
  Bounded loops, namely the update epochs of PPO and the compensating policy
  steps of SAC, are chains of phases that hold the same node instance, so the
  number of phases of a tick has a fixed bound that is visible in the graph.

## Long runs

A training run has hundreds of thousands of ticks.
The systems are built with `history_limit=0`, so the runtime keeps no step
records and the memory of a run is that of the replay buffer and the
networks.
See [Step history](../concepts/compilation.md#step-history).

??? example "Full source: `examples/rl/environment.py`"

    ```python
    --8<-- "examples/rl/environment.py"
    ```

??? example "Full source: `examples/rl/benchmarks/base.py`"

    ```python
    --8<-- "examples/rl/benchmarks/base.py"
    ```

??? example "Full source: `examples/rl/replay.py`"

    ```python
    --8<-- "examples/rl/replay.py"
    ```

??? example "Full source: `examples/rl/training.py`"

    ```python
    --8<-- "examples/rl/training.py"
    ```
