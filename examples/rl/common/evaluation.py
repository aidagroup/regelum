"""Greedy rollout of a trained policy on a fresh episode (seeded).

The policy of one algorithm is read from the state of its last learner node;
the rollout starts from a fresh initial state drawn with the given seed and
applies the deterministic (mean) action until the episode terminates or hits
the time limit.  The returned :class:`Rollout` holds the state trajectory,
which the JSON log stores and the report draws.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

import numpy as np

from examples.rl.benchmarks import Benchmark, make_benchmark


@dataclass(frozen=True)
class Rollout:
    """Trajectory of one greedy evaluation episode."""

    seed: int
    states: list[list[float]]
    length: int
    total_return: float
    success: bool


def greedy_rollout(
    benchmark: Benchmark | str,
    act: Callable[[np.ndarray], np.ndarray],
    *,
    seed: int = 0,
) -> Rollout:
    """Roll the deterministic policy ``act(observation) -> action`` on a fresh episode."""
    if isinstance(benchmark, str):
        benchmark = make_benchmark(benchmark)
    rng = np.random.default_rng(seed)
    state = benchmark.sample_initial_state(rng)
    states: list[list[float]] = []
    total_return = 0.0
    length = 0
    success = False
    for step in range(benchmark.max_episode_steps):
        states.append(state.tolist())
        observation = benchmark.observe(state)
        action = benchmark.clip_action(act(observation))
        next_state = benchmark.integrate(state, action)
        reward, terminated, success = benchmark.reward(state, action, next_state)
        total_return += float(reward)
        length = step + 1
        state = next_state
        if terminated:
            states.append(state.tolist())
            break
    else:
        states.append(state.tolist())
    return Rollout(
        seed=seed,
        states=states,
        length=length,
        total_return=total_return,
        success=bool(success),
    )


def _policy(
    system: Any, benchmark: Benchmark, algorithm: str
) -> Callable[[np.ndarray], np.ndarray]:
    if algorithm == "TD3":
        import torch

        from examples.rl.td3 import PolicyLearner

        actor = system.read(PolicyLearner.State.actor)

        def td3_act(observation: np.ndarray) -> np.ndarray:
            with torch.no_grad():
                tensor = torch.as_tensor(observation, dtype=torch.float32).unsqueeze(0)
                return actor(tensor).squeeze(0).numpy().astype(np.float64)

        return td3_act
    if algorithm == "TD3-JAX":
        import jax.numpy as jnp

        from examples.rl.td3_jax import PolicyLearner

        actor = system.read(PolicyLearner.State.actor)

        def td3_jax_act(observation: np.ndarray) -> np.ndarray:
            observation_array = jnp.asarray(observation, dtype=jnp.float32)[None, :]
            return np.asarray(actor.apply_fn(actor.params, observation_array))[0].astype(np.float64)

        return td3_jax_act
    if algorithm == "CALF":
        import torch

        from examples.rl.td3 import PolicyLearner

        actor = system.read(PolicyLearner.State.actor)

        def calf_act(observation: np.ndarray) -> np.ndarray:
            with torch.no_grad():
                tensor = torch.as_tensor(observation, dtype=torch.float32).unsqueeze(0)
                return actor(tensor).squeeze(0).numpy().astype(np.float64)

        return calf_act
    if algorithm == "SAC":
        import torch

        from examples.rl.sac import PolicyLearner

        actor = system.read(PolicyLearner.State.actor)

        def sac_act(observation: np.ndarray) -> np.ndarray:
            with torch.no_grad():
                tensor = torch.as_tensor(observation, dtype=torch.float32).unsqueeze(0)
                mean, _ = actor(tensor)
                action = torch.tanh(mean) * actor.action_scale + actor.action_bias
                return action.squeeze(0).numpy().astype(np.float64)

        return sac_act
    if algorithm == "PPO":
        import torch

        from examples.rl.ppo import ObservationNormalizer, PPOLearner

        agent = system.read(PPOLearner.State.agent)
        statistics = system.read(ObservationNormalizer.State.statistics)
        mean_obs = np.array(statistics.mean)
        var_obs = np.array(statistics.var)
        scale = (benchmark.action_high - benchmark.action_low) / 2.0
        bias = (benchmark.action_high + benchmark.action_low) / 2.0

        def ppo_act(observation: np.ndarray) -> np.ndarray:
            normalized = (observation - mean_obs) / np.sqrt(var_obs + 1e-8)
            normalized = np.clip(normalized, -10.0, 10.0)
            with torch.no_grad():
                tensor = torch.as_tensor(normalized, dtype=torch.float32).unsqueeze(0)
                raw = agent.actor_mean(tensor).squeeze(0).numpy().astype(np.float64)
            if getattr(agent, "squash_actions", False):
                return bias + scale * np.tanh(raw)
            return bias + scale * np.clip(raw, -1.0, 1.0)

        return ppo_act
    raise ValueError(f"unknown algorithm {algorithm!r}")


def evaluate(
    system: Any,
    benchmark: Benchmark | str,
    algorithm: str,
    *,
    seed: int = 0,
) -> Rollout:
    """Greedy rollout of ``system`` on a fresh ``benchmark`` episode."""
    resolved = make_benchmark(benchmark) if isinstance(benchmark, str) else benchmark
    return greedy_rollout(resolved, _policy(system, resolved, algorithm), seed=seed)


def fixed_initial_states(
    benchmark: Benchmark, *, episodes: int = 50, seed: int = 2026
) -> list[np.ndarray]:
    """The fixed evaluation initial states shared by every agent and checkpoint."""
    rng = np.random.default_rng(seed)
    return [benchmark.sample_initial_state(rng) for _ in range(episodes)]


def evaluate_episodes(
    system: Any,
    benchmark: Benchmark | str,
    algorithm: str,
    *,
    episodes: int = 50,
    horizon: int | None = None,
    seed: int = 2026,
    states: list[np.ndarray] | None = None,
) -> tuple[float, float]:
    """Mean return and goal-reaching rate of the frozen learner on long episodes.

    The deterministic action of the learner is rolled out from the shared fixed
    initial states without exploration noise; for CALF the decision rule with
    the frozen critic is applied.  Episodes are not truncated at the training
    length: the default horizon is ten times the training episode length.
    """
    resolved = make_benchmark(benchmark) if isinstance(benchmark, str) else benchmark
    if algorithm == "CALF":
        from examples.rl.calf import evaluate_envelope_episodes

        return evaluate_envelope_episodes(
            system,
            resolved,
            episodes=episodes,
            horizon=horizon,
            seed=seed,
            states=states,
        )
    policy = _policy(system, resolved, algorithm)
    initial_states = states or fixed_initial_states(resolved, episodes=episodes, seed=seed)
    steps = horizon or 10 * resolved.max_episode_steps
    returns: list[float] = []
    successes: list[float] = []
    for state0 in initial_states:
        state = np.asarray(state0, dtype=np.float64).copy()
        total = 0.0
        success = False
        for _ in range(steps):
            observation = resolved.observe(state)
            action = resolved.clip_action(policy(observation))
            next_state = resolved.integrate(state, action)
            reward, terminated, success = resolved.reward(state, action, next_state)
            total += float(reward)
            state = next_state
            if terminated:
                break
        returns.append(total)
        successes.append(float(success))
    return float(np.mean(returns)), float(np.mean(successes))


def make_checkpoint_evaluator(
    system: Any,
    benchmark: Benchmark | str,
    algorithm: str,
    *,
    episodes: int = 50,
    horizon_factor: int = 10,
):
    """Return ``tick -> EvaluationRecord`` for the frozen-learner checkpoint protocol."""
    from examples.rl.common.training import EvaluationRecord

    resolved = make_benchmark(benchmark) if isinstance(benchmark, str) else benchmark
    states = fixed_initial_states(resolved, episodes=episodes, seed=2026)
    horizon = horizon_factor * resolved.max_episode_steps

    def evaluate(tick: int) -> EvaluationRecord:
        mean_return, success_rate = evaluate_episodes(
            system,
            resolved,
            algorithm,
            episodes=episodes,
            horizon=horizon,
            seed=2026,
            states=states,
        )
        return EvaluationRecord(
            tick=int(tick), mean_return=float(mean_return), success_rate=float(success_rate)
        )

    return evaluate
