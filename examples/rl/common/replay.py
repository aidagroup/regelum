"""Replay buffer and minibatch sampler nodes for the off-policy algorithms.

The module depends on numpy only.  ``BatchSampler`` takes the array conversion
of the learner's library as an argument (``torch.from_numpy`` for the PyTorch
algorithms, ``jax.numpy.asarray`` for the JAX one), so the same two nodes serve
both.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

import numpy as np

import regelum as rg
from examples.rl.common.environment import Plant, Task


class ReplayStorage:
    """Ring buffer of transitions ``(o, a, r, o', terminated)`` in numpy arrays."""

    def __init__(self, capacity: int, observation_dim: int, action_dim: int) -> None:
        self.capacity = capacity
        self.observations = np.zeros((capacity, observation_dim), dtype=np.float32)
        self.actions = np.zeros((capacity, action_dim), dtype=np.float32)
        self.rewards = np.zeros((capacity, 1), dtype=np.float32)
        self.next_observations = np.zeros((capacity, observation_dim), dtype=np.float32)
        self.terminations = np.zeros((capacity, 1), dtype=np.float32)
        self.position = 0
        self.size = 0

    def add(
        self,
        observation: np.ndarray,
        action: np.ndarray,
        reward: float,
        next_observation: np.ndarray,
        terminated: bool,
    ) -> None:
        i = self.position
        self.observations[i] = observation
        self.actions[i] = action
        self.rewards[i] = reward
        self.next_observations[i] = next_observation
        self.terminations[i] = float(terminated)
        self.position = (i + 1) % self.capacity
        self.size = min(self.size + 1, self.capacity)


@dataclass(frozen=True)
class Batch:
    """A minibatch of transitions, as arrays of the learner's library."""

    observations: Any
    actions: Any
    rewards: Any
    next_observations: Any
    terminations: Any


class ReplayBuffer(rg.Node):
    """Stores the transition of the tick and reports when learning may start.

    The transition is read from the plant and the task, so the buffer needs no
    connection to the algorithm: ``previous_observation`` is the observation
    the controller acted on, ``applied_action`` is the action after clipping.
    Only ``terminated`` is stored, not ``truncated``, so the learner bootstraps
    through the time limit.
    """

    def __init__(
        self,
        capacity: int,
        observation_dim: int,
        action_dim: int,
        learning_starts: int,
        *,
        name: str | None = None,
    ) -> None:
        super().__init__(name=name)
        self.capacity = capacity
        self.observation_dim = observation_dim
        self.action_dim = action_dim
        self.learning_starts = learning_starts

    class Inputs(rg.NodeInputs):
        observation: np.ndarray = rg.src(Plant.State.previous_observation)
        action: np.ndarray = rg.src(Plant.State.applied_action)
        reward: float = rg.src(Task.State.reward)
        next_observation: np.ndarray = rg.src(Plant.State.observation)
        terminated: bool = rg.src(Task.State.terminated)

    class State(rg.NodeState):
        storage: ReplayStorage = rg.var(
            init=lambda self: ReplayStorage(self.capacity, self.observation_dim, self.action_dim)
        )
        size: int = rg.var(init=0)
        warm: bool = rg.var(init=False)

    def update(self, inputs: Inputs, state: State) -> State:
        storage = state.storage
        storage.add(
            inputs.observation,
            inputs.action,
            inputs.reward,
            inputs.next_observation,
            inputs.terminated,
        )
        return self.State(
            storage=storage, size=storage.size, warm=storage.size >= self.learning_starts
        )


class BatchSampler(rg.Node):
    """Draws a uniform minibatch from the replay storage."""

    def __init__(
        self,
        batch_size: int,
        *,
        convert: Callable[[np.ndarray], Any] = np.asarray,
        seed: int = 0,
        name: str | None = None,
    ) -> None:
        super().__init__(name=name)
        self.batch_size = batch_size
        self.convert = convert
        self.rng = np.random.default_rng(seed)

    class Inputs(rg.NodeInputs):
        storage: ReplayStorage = rg.src(ReplayBuffer.State.storage)

    class State(rg.NodeState):
        batch: Batch

    def update(self, inputs: Inputs) -> State:
        storage, convert = inputs.storage, self.convert
        indices = self.rng.integers(0, storage.size, size=self.batch_size)
        return self.State(
            batch=Batch(
                observations=convert(storage.observations[indices]),
                actions=convert(storage.actions[indices]),
                rewards=convert(storage.rewards[indices]),
                next_observations=convert(storage.next_observations[indices]),
                terminations=convert(storage.terminations[indices]),
            )
        )


class RolloutStorage:
    """Arrays of one rollout of ``num_steps`` transitions (PPO)."""

    def __init__(self, num_steps: int, observation_dim: int, action_dim: int) -> None:
        self.observations = np.zeros((num_steps, observation_dim), dtype=np.float32)
        self.actions = np.zeros((num_steps, action_dim), dtype=np.float32)
        self.log_probs = np.zeros(num_steps, dtype=np.float32)
        self.rewards = np.zeros(num_steps, dtype=np.float32)
        self.values = np.zeros(num_steps, dtype=np.float32)
        self.ends = np.zeros(num_steps, dtype=np.float32)  # 1 if the episode ended at this step
