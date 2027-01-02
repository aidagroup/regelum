"""Twin Delayed DDPG (TD3) in JAX, as a phased reactive system.

The algorithm follows the CleanRL implementation
``td3_continuous_action_jax.py`` (Flax networks, ``TrainState``, Optax,
hyperparameters, update rules).  It has the same nodes and phases as
``td3.py``; only the numerical library of the learner nodes changed.  One tick
is one environment step.

Steps (the sections of this file and of the documentation page):

1. Environment - ``Plant``, ``Task``, ``Episode``, ``EpisodeLog`` (shared)
2. Agent       - ``Actor``, ``QNetwork`` (shared Flax networks) and ``Controller``
3. Training    - ``QLearner``, ``PolicyLearner``, ``PolicyTarget``, ``QTarget``
4. What we get - ``TrainingLog``, the greedy rollout and the saved run

Phase graph of a tick (the same as ``td3.py``)::

    act (init) -> step -> judge -> store -+-[warm]--> learn -+-[policy_due]--> improve --+
                                          |                  +-[else]--------------------+
                                          +-[else]---------------------------------------+--> log
    log -+-[Episode.done]--> reset -> rearm -> terminate
         +-[else]----------------------------> terminate

JAX arrays and Flax ``TrainState`` objects are immutable: a learner node keeps
its parameters and optimizer state in its own state variables and returns new
values from ``update``.  The pure update functions are jitted once in the node
constructors.
"""

from __future__ import annotations

import copy
import os
import sys
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Annotated

os.environ.setdefault("JAX_PLATFORMS", "cpu")

import jax  # noqa: E402
import jax.numpy as jnp  # noqa: E402
import numpy as np  # noqa: E402
import optax  # noqa: E402
import tyro  # noqa: E402
from flax.training.train_state import TrainState  # noqa: E402

import regelum as rg  # noqa: E402
from examples.rl.benchmarks import Benchmark, make_benchmark  # noqa: E402
from examples.rl.common import figures  # noqa: E402
from examples.rl.common.environment import (  # noqa: E402
    Episode,
    EpisodeLog,
    Plant,
    Task,
    episode_boundary,
)
from examples.rl.common.evaluation import evaluate  # noqa: E402
from examples.rl.common.networks_jax import (  # noqa: E402
    Actor,
    Params,
    QNetwork,
    make_actor,
    make_actor_step,
    make_critic_step,
)
from examples.rl.common.replay import Batch, BatchSampler, ReplayBuffer  # noqa: E402
from examples.rl.common.training import train  # noqa: E402
from examples.rl.presets import resolve_run
from examples.utils import cli, console  # noqa: E402


@dataclass(frozen=True)
class TD3Config:
    """Hyperparameters, named as in CleanRL."""

    learning_rate: float = 3e-4
    """Learning rate of Adam used for actor and critic."""
    buffer_size: int = 1_000_000
    """Capacity of the replay buffer."""
    gamma: float = 0.99
    """Discount factor."""
    tau: float = 0.005
    """Polyak averaging coefficient of the target networks."""
    batch_size: int = 256
    """Minibatch size."""
    policy_noise: float = 0.2
    """Scale of the Gaussian noise added to the target action."""
    exploration_noise: float = 0.1
    """Scale of the Gaussian exploration noise."""
    learning_starts: int = 25_000
    """Number of warm-up transitions before updates start."""
    policy_frequency: int = 2
    """Critic updates per actor update."""
    noise_clip: float = 0.5
    """Clipping bound of the target-action noise."""
    log_every: int = 1_000
    """Ticks between training-log samples."""


# ---------------------------------------------------------------------------
# 1. Environment
# ---------------------------------------------------------------------------
# Shared by every algorithm: Plant, Task, Episode and EpisodeLog in
# examples.rl.common.environment, and the episode boundary returned by
# episode_boundary(plant, episode, episode_log).


# ---------------------------------------------------------------------------
# 2. Agent
# ---------------------------------------------------------------------------
class Controller(rg.Node):
    """Behaviour policy: uniform actions during warm-up, then the actor plus Gaussian noise."""

    def __init__(
        self,
        benchmark: Benchmark,
        exploration_noise: float,
        *,
        seed: int = 0,
        name: str | None = None,
    ) -> None:
        super().__init__(name=name)
        self.low = benchmark.action_low
        self.high = benchmark.action_high
        self.noise_scale = exploration_noise * (self.high - self.low) / 2.0
        self.rng = np.random.default_rng(seed)

    class Inputs(rg.NodeInputs):
        observation: np.ndarray = rg.src(Plant.State.observation)
        actor: TrainState = rg.src(lambda: PolicyLearner.State.actor)
        warm: bool = rg.src(ReplayBuffer.State.warm)

    class State(rg.NodeState):
        action: np.ndarray

    def update(self, inputs: Inputs) -> State:
        if not inputs.warm:
            return self.State(action=self.rng.uniform(self.low, self.high))
        observation = jnp.asarray(inputs.observation, dtype=jnp.float32)[None, :]
        action = np.asarray(inputs.actor.apply_fn(inputs.actor.params, observation))[0]
        action = action.astype(np.float64) + self.rng.normal(0.0, self.noise_scale)
        return self.State(action=np.clip(action, self.low, self.high))


# ---------------------------------------------------------------------------
# 3. Training
# ---------------------------------------------------------------------------
class QLearner(rg.Node):
    """Owns the twin critic and makes one clipped double-Q step per call."""

    def __init__(
        self,
        actor: Actor,
        critic: QNetwork,
        benchmark: Benchmark,
        config: TD3Config,
        *,
        keys: tuple[jax.Array, jax.Array],
        key: jax.Array,
        name: str | None = None,
    ) -> None:
        super().__init__(name=name)
        self.config = config
        self.low = jnp.asarray(benchmark.action_low, dtype=jnp.float32)
        self.high = jnp.asarray(benchmark.action_high, dtype=jnp.float32)
        observation = jnp.zeros((1, benchmark.observation_dim), dtype=jnp.float32)
        action = jnp.zeros((1, benchmark.action_dim), dtype=jnp.float32)
        tx = optax.adam(config.learning_rate)
        qf1_key, qf2_key = keys
        self.initial_critic = (
            TrainState.create(
                apply_fn=jax.jit(critic.apply),
                params=critic.init(qf1_key, observation, action),
                tx=tx,
            ),
            TrainState.create(
                apply_fn=jax.jit(critic.apply),
                params=critic.init(qf2_key, observation, action),
                tx=tx,
            ),
        )
        self.initial_key = key
        self.critic_step = make_critic_step(actor, critic, config, self.low, self.high)

    class Inputs(rg.NodeInputs):
        batch: Batch = rg.src(BatchSampler.State.batch)
        target_actor: Params = rg.src(lambda: PolicyTarget.State.actor)
        target_critic: tuple[Params, Params] = rg.src(lambda: QTarget.State.critic)

    class State(rg.NodeState):
        critic: tuple[TrainState, TrainState] = rg.var(init=lambda self: self.initial_critic)
        loss: float | jax.Array = rg.var(init=0.0)
        q_value: float | jax.Array = rg.var(init=0.0)
        updates: int = rg.var(init=0)
        policy_due: bool = rg.var(init=False)
        key: jax.Array = rg.var(init=lambda self: self.initial_key)

    def update(self, inputs: Inputs, state: State) -> State:
        batch = inputs.batch
        critic, loss, q_value, key = self.critic_step(
            state.critic[0],
            state.critic[1],
            inputs.target_actor,
            inputs.target_critic[0],
            inputs.target_critic[1],
            batch.observations,
            batch.actions,
            batch.rewards,
            batch.next_observations,
            batch.terminations,
            state.key,
        )
        updates = state.updates + 1
        return self.State(
            critic=critic,
            loss=loss,
            q_value=q_value,
            updates=updates,
            policy_due=updates % self.config.policy_frequency == 0,
            key=key,
        )


class PolicyLearner(rg.Node):
    """Owns the actor and makes one deterministic policy-gradient step per call."""

    def __init__(
        self,
        actor: Actor,
        critic: QNetwork,
        benchmark: Benchmark,
        config: TD3Config,
        *,
        key: jax.Array,
        name: str | None = None,
    ) -> None:
        super().__init__(name=name)
        observation = jnp.zeros((1, benchmark.observation_dim), dtype=jnp.float32)
        self.initial_actor = TrainState.create(
            apply_fn=jax.jit(actor.apply),
            params=actor.init(key, observation),
            tx=optax.adam(config.learning_rate),
        )
        self.actor_step = make_actor_step(actor, critic)

    class Inputs(rg.NodeInputs):
        batch: Batch = rg.src(BatchSampler.State.batch)
        critic: tuple[TrainState, TrainState] = rg.src(QLearner.State.critic)

    class State(rg.NodeState):
        actor: TrainState = rg.var(init=lambda self: self.initial_actor)
        loss: float | jax.Array = rg.var(init=0.0)

    def update(self, inputs: Inputs, state: State) -> State:
        actor, loss = self.actor_step(state.actor, inputs.critic[0], inputs.batch.observations)
        return self.State(actor=actor, loss=loss)


class PolicyTarget(rg.Node):
    """Owns the target actor: a Polyak average of the actor."""

    def __init__(self, actor: Params, tau: float, *, name: str | None = None) -> None:
        super().__init__(name=name)
        self.initial_actor = copy.deepcopy(actor)
        self.tau = tau
        self.polyak = jax.jit(lambda target, source: optax.incremental_update(source, target, tau))

    class Inputs(rg.NodeInputs):
        source: TrainState = rg.src(PolicyLearner.State.actor)

    class State(rg.NodeState):
        actor: Params = rg.var(init=lambda self: self.initial_actor)

    def update(self, inputs: Inputs, state: State) -> State:
        return self.State(actor=self.polyak(state.actor, inputs.source.params))


class QTarget(rg.Node):
    """Owns the target critics: a Polyak average of the twin critic."""

    def __init__(
        self, critic: tuple[Params, Params], tau: float, *, name: str | None = None
    ) -> None:
        super().__init__(name=name)
        self.initial_critic = copy.deepcopy(critic)
        self.tau = tau
        self.polyak = jax.jit(lambda target, source: optax.incremental_update(source, target, tau))

    class Inputs(rg.NodeInputs):
        source: tuple[TrainState, TrainState] = rg.src(QLearner.State.critic)

    class State(rg.NodeState):
        critic: tuple[Params, Params] = rg.var(init=lambda self: self.initial_critic)

    def update(self, inputs: Inputs, state: State) -> State:
        critic = (
            self.polyak(state.critic[0], inputs.source[0].params),
            self.polyak(state.critic[1], inputs.source[1].params),
        )
        return self.State(critic=critic)


# ---------------------------------------------------------------------------
# 4. What we get
# ---------------------------------------------------------------------------
class TrainingLog(rg.Node):
    """Records the losses every ``every`` ticks."""

    Sample = tuple[int, float, float, float]

    def __init__(self, every: int, *, name: str | None = None) -> None:
        super().__init__(name=name)
        self.every = every

    class Inputs(rg.NodeInputs):
        tick: int = rg.src(rg.Clock.tick)
        q_loss: float | jax.Array = rg.src(QLearner.State.loss)
        q_value: float | jax.Array = rg.src(QLearner.State.q_value)
        actor_loss: float | jax.Array = rg.src(PolicyLearner.State.loss)

    class State(rg.NodeState):
        samples: list[tuple[int, float, float, float]] = rg.var(init=list)

    def update(self, inputs: Inputs, state: State) -> State:
        if inputs.tick % self.every == 0:
            state.samples.append(
                (
                    inputs.tick,
                    float(inputs.q_loss),
                    float(inputs.q_value),
                    float(inputs.actor_loss),
                )
            )
        return self.State(samples=state.samples)


def build_system(
    benchmark: Benchmark | str = "pendulum",
    *,
    seed: int = 1,
    config: TD3Config | None = None,
) -> rg.PhasedReactiveSystem:
    """Assemble the TD3 training system for a benchmark."""
    if isinstance(benchmark, str):
        benchmark = make_benchmark(benchmark)
    config = config or TD3Config()
    _, actor_key, qf1_key, qf2_key, noise_key = jax.random.split(jax.random.PRNGKey(seed), 5)
    actor = make_actor(benchmark)
    critic = QNetwork()

    # 1. Environment
    plant = Plant(benchmark, seed=seed)
    task = Task(benchmark)
    episode = Episode(benchmark.max_episode_steps)
    episode_log = EpisodeLog()
    # 2. Agent
    controller = Controller(benchmark, config.exploration_noise, seed=seed + 1)
    # 3. Training
    buffer = ReplayBuffer(
        config.buffer_size,
        benchmark.observation_dim,
        benchmark.action_dim,
        config.learning_starts,
    )
    sampler = BatchSampler(config.batch_size, convert=jnp.asarray, seed=seed + 2)
    policy_learner = PolicyLearner(actor, critic, benchmark, config, key=actor_key)
    q_learner = QLearner(actor, critic, benchmark, config, keys=(qf1_key, qf2_key), key=noise_key)
    q_target = QTarget(tuple(state.params for state in q_learner.initial_critic), config.tau)
    policy_target = PolicyTarget(policy_learner.initial_actor.params, config.tau)
    # 4. What we get
    training_log = TrainingLog(config.log_every)

    rg.port(plant.Inputs.action).connect(controller.State.action)
    closing_transitions, boundary_phases = episode_boundary(plant, episode, episode_log)

    return rg.PhasedReactiveSystem(
        phases=[
            rg.Phase("act", nodes=(controller,), transitions=(rg.Goto("step"),), is_initial=True),
            rg.Phase("step", nodes=(plant,), transitions=(rg.Goto("judge"),)),
            rg.Phase("judge", nodes=(task, episode), transitions=(rg.Goto("store"),)),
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
            rg.Phase("log", nodes=(training_log,), transitions=closing_transitions),
            *boundary_phases,
        ],
        history_limit=0,
    )


@dataclass(frozen=True)
class Options:
    """TD3 in JAX on a CALF benchmark, as a Regelum system."""

    benchmark: str = "pendulum"
    """Benchmark name: pendulum, cartpole, two_tank, three_wheeled_robot, omnibot, lunar_lander or auv."""
    total_steps: int = 1_200
    """Number of environment steps (ticks); the default is a short smoke run."""
    seed: int = 1
    """Seed of the plant, the JAX keys and the samplers."""
    config: Annotated[TD3Config, tyro.conf.OmitArgPrefixes] = field(
        default_factory=lambda: TD3Config(learning_starts=200)
    )
    """Hyperparameters, named as in CleanRL; the default learning_starts is shortened for the smoke run."""
    smoke: bool = False
    """Force the short smoke run even when other flags are present."""
    report_every: int = 10_000
    """Print the running return every this many ticks."""
    output_dir: Path = Path("outputs/rl_td3_jax")
    """Directory of the smoke-run figure, structure graph and rollout GIF (git-ignored; the page assets come from examples.rl.report)."""
    log: Path | None = None
    """Write the episode records and the rollout to this JSON file."""


def main() -> None:
    argv = sys.argv[1:]
    options = cli.parse(Options)
    seed, total_steps, config = options.seed, options.total_steps, options.config
    if not (options.smoke or not argv):
        seed, total_steps, config = resolve_run("td3_jax", options.benchmark, options, argv, config)
    system = build_system(options.benchmark, seed=seed, config=config)
    console.print_compile_summary(system)
    result = train(
        system,
        algorithm="TD3-JAX",
        benchmark=options.benchmark,
        seed=seed,
        total_steps=total_steps,
        report_every=options.report_every,
        learning_starts=config.learning_starts,
    )
    result = replace(result, rollout=evaluate(system, options.benchmark, "TD3-JAX"))
    print()
    print(result.summary())
    if options.log is not None:
        result.save(options.log)
        print(f"episode records  -> {options.log}")
    written = figures.save_run(
        system, result, options.output_dir, page="rl_td3_jax", algorithm="TD3-JAX"
    )
    print("wrote            -> " + ", ".join(str(path) for path in written))


if __name__ == "__main__":
    main()
