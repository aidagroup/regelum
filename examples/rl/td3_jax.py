"""Twin Delayed DDPG (TD3) in JAX, as a phased reactive system.

The algorithm follows the CleanRL implementation
``td3_continuous_action_jax.py`` (Flax networks, ``TrainState``, Optax,
hyperparameters, update rules).  It has the same nodes and phases as
``td3.py``; only the numerical library of the learner nodes changed.  One tick
is one environment step.

Phase graph of a tick::

    act (init) -> step -> judge -> store -+-[warm]--> learn -+-[policy_due]--> improve --+
                                          |                  +-[else]--------------------+
                                          +-[else]---------------------------------------+--> log
    log -+-[Episode.done]--> reset -> rearm -> terminate
         +-[else]----------------------------> terminate

==========  ============================================  ===================================
Phase       Nodes                                         What happens
==========  ============================================  ===================================
``act``     ``Controller``                                behaviour policy picks the action
``step``    ``Plant``                                     one control period of the plant
``judge``   ``Task``, ``Episode``                         reward, terminal flags, return
``store``   ``ReplayBuffer``                              transition goes to the buffer
``learn``   ``BatchSampler``, ``QLearner``                critic step on a minibatch
``improve`` ``PolicyLearner``, ``PolicyTarget``,          delayed actor step and Polyak
            ``QTarget``                                   averaging of the target networks
``log``     ``TrainingLog``                               losses for the learning record
``reset``   ``Plant``, ``EpisodeLog``                     new initial state, episode record
``rearm``   ``Episode``                                   counters of the next episode
==========  ============================================  ===================================

JAX arrays and Flax ``TrainState`` objects are immutable: a learner node keeps
its parameters and optimizer state in its own state variables and returns new
values from ``update``.  The pure update functions are jitted once in the node
constructors.
"""

from __future__ import annotations

import copy
import os
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

os.environ.setdefault("JAX_PLATFORMS", "cpu")

import flax.linen as nn  # noqa: E402
import jax  # noqa: E402
import jax.numpy as jnp  # noqa: E402
import numpy as np  # noqa: E402
import optax  # noqa: E402
from flax.training.train_state import TrainState  # noqa: E402

import regelum as rg  # noqa: E402
from examples.rl.benchmarks import Benchmark, make_benchmark  # noqa: E402
from examples.rl.environment import Episode, EpisodeLog, Plant, Task, episode_boundary  # noqa: E402
from examples.rl.replay import Batch, BatchSampler, ReplayBuffer  # noqa: E402
from examples.rl.training import describe, finish, train, training_arguments  # noqa: E402

Params = Any


@dataclass(frozen=True)
class TD3Config:
    """Hyperparameters, named as in CleanRL."""

    learning_rate: float = 3e-4
    buffer_size: int = 1_000_000
    gamma: float = 0.99
    tau: float = 0.005
    batch_size: int = 256
    policy_noise: float = 0.2
    exploration_noise: float = 0.1
    learning_starts: int = 25_000
    policy_frequency: int = 2
    noise_clip: float = 0.5
    log_every: int = 1_000


class Actor(nn.Module):
    """Deterministic policy ``o -> a`` with a tanh output scaled to the action bounds."""

    action_dim: int
    action_scale: jnp.ndarray
    action_bias: jnp.ndarray

    @nn.compact
    def __call__(self, observation: jnp.ndarray) -> jnp.ndarray:
        x = nn.relu(nn.Dense(256)(observation))
        x = nn.relu(nn.Dense(256)(x))
        x = nn.Dense(self.action_dim)(x)
        return nn.tanh(x) * self.action_scale + self.action_bias


class QNetwork(nn.Module):
    """Action-value function ``(o, a) -> Q``."""

    @nn.compact
    def __call__(self, observation: jnp.ndarray, action: jnp.ndarray) -> jnp.ndarray:
        x = jnp.concatenate([observation, action], axis=-1)
        x = nn.relu(nn.Dense(256)(x))
        x = nn.relu(nn.Dense(256)(x))
        return nn.Dense(1)(x)


def make_actor(benchmark: Benchmark) -> Actor:
    """The actor network with the action bounds of a benchmark."""
    low, high = benchmark.action_low, benchmark.action_high
    return Actor(
        action_dim=benchmark.action_dim,
        action_scale=jnp.asarray((high - low) / 2.0, dtype=jnp.float32),
        action_bias=jnp.asarray((high + low) / 2.0, dtype=jnp.float32),
    )


def make_critic_step(
    actor: Actor,
    qf: QNetwork,
    config: TD3Config,
    low: jnp.ndarray,
    high: jnp.ndarray,
) -> Callable[..., Any]:
    """Return the jitted twin-critic step of CleanRL's ``update_critic``."""

    @jax.jit
    def critic_step(
        qf1_state: TrainState,
        qf2_state: TrainState,
        target_actor_params: Params,
        target_qf1_params: Params,
        target_qf2_params: Params,
        observations: jnp.ndarray,
        actions: jnp.ndarray,
        rewards: jnp.ndarray,
        next_observations: jnp.ndarray,
        terminations: jnp.ndarray,
        key: jax.Array,
    ):
        key, noise_key = jax.random.split(key, 2)
        clipped_noise = (
            jnp.clip(
                jax.random.normal(noise_key, actions.shape) * config.policy_noise,
                -config.noise_clip,
                config.noise_clip,
            )
            * actor.action_scale
        )
        next_actions = jnp.clip(
            actor.apply(target_actor_params, next_observations) + clipped_noise, low, high
        )
        qf1_next_target = qf.apply(target_qf1_params, next_observations, next_actions).reshape(-1)
        qf2_next_target = qf.apply(target_qf2_params, next_observations, next_actions).reshape(-1)
        min_qf_next_target = jnp.minimum(qf1_next_target, qf2_next_target)
        next_q_value = (
            rewards.reshape(-1) + (1 - terminations.reshape(-1)) * config.gamma * min_qf_next_target
        )

        def mse_loss(params: Params):
            qf_a_values = qf.apply(params, observations, actions).reshape(-1)
            return ((qf_a_values - next_q_value) ** 2).mean(), qf_a_values.mean()

        (qf1_loss_value, qf1_a_value), grads1 = jax.value_and_grad(mse_loss, has_aux=True)(
            qf1_state.params
        )
        (qf2_loss_value, _), grads2 = jax.value_and_grad(mse_loss, has_aux=True)(qf2_state.params)
        qf1_state = qf1_state.apply_gradients(grads=grads1)
        qf2_state = qf2_state.apply_gradients(grads=grads2)
        loss = qf1_loss_value + qf2_loss_value
        return (qf1_state, qf2_state), loss, qf1_a_value, key

    return critic_step


def make_actor_step(actor: Actor, qf: QNetwork) -> Callable[..., Any]:
    """Return the jitted actor step of CleanRL's ``update_actor``."""

    @jax.jit
    def actor_step(
        actor_state: TrainState,
        qf1_state: TrainState,
        observations: jnp.ndarray,
    ):
        def actor_loss(params: Params):
            actions = actor.apply(params, observations)
            return -qf.apply(qf1_state.params, observations, actions).mean()

        actor_loss_value, grads = jax.value_and_grad(actor_loss)(actor_state.params)
        actor_state = actor_state.apply_gradients(grads=grads)
        return actor_state, actor_loss_value

    return actor_step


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

    plant = Plant(benchmark, seed=seed)
    task = Task(benchmark)
    episode = Episode(benchmark.max_episode_steps)
    episode_log = EpisodeLog()
    controller = Controller(benchmark, config.exploration_noise, seed=seed + 1)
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


def graph_style(system: rg.PhasedReactiveSystem) -> dict[str, Any]:
    """Colours of the guarded branches for :func:`examples.utils.figstyle.phase_graph`."""
    from examples.utils import figstyle

    del system
    series = figstyle.theme().series
    return {
        "colors": {
            "learn": series[7],
            "improve": series[1],
            "reset": series[2],
            "rearm": series[2],
        }
    }


def main() -> None:
    parser = training_arguments(
        "TD3 in JAX on a CALF benchmark, as a Regelum system.", total_steps=100_000
    )
    parser.add_argument("--learning-starts", type=int, default=TD3Config.learning_starts)
    args = parser.parse_args()

    config = TD3Config(learning_starts=args.learning_starts)
    system = build_system(args.benchmark, seed=args.seed, config=config)
    print(describe(system))
    result = train(
        system,
        algorithm="TD3-JAX",
        benchmark=args.benchmark,
        seed=args.seed,
        total_steps=args.total_steps,
        report_every=args.report_every,
        learning_starts=config.learning_starts,
    )
    finish(result, args, system, graph=graph_style(system))


if __name__ == "__main__":
    main()
