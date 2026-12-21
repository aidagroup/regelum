"""Flax networks and jitted update steps of the JAX TD3 example.

The networks and both update functions follow CleanRL's
``td3_continuous_action_jax.py``: ``Actor`` and ``QNetwork`` are flax modules,
``make_critic_step`` is the jitted twin critic step with target-policy
smoothing, and ``make_actor_step`` the jitted actor step.
"""

from __future__ import annotations

import os
from collections.abc import Callable
from typing import Any

os.environ.setdefault("JAX_PLATFORMS", "cpu")

import flax.linen as nn  # noqa: E402
import jax  # noqa: E402
import jax.numpy as jnp  # noqa: E402
from flax.training.train_state import TrainState  # noqa: E402

from examples.rl.benchmarks import Benchmark  # noqa: E402

Params = Any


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
    config: Any,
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
