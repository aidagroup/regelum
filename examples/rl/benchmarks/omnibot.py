"""Omnidirectional kinematic point in a bounded square (CALF benchmark).

Source: ``OmnibotGoalTask`` and ``omnibot_goal`` in
``calf_envelope/envs/goal_tasks.py``, with the dynamics and cost of
``Omnibot`` in ``calf_envelope/envs/systems.py``.  Preset ``omnibot_g`` with
``env_kw = dict(dt=0.01, umax=10, init=10, n_steps=2000, nom_gain=0.5,
reward_scale=0.0015, s0_radius=1, box=20, fail_penalty=50)`` (``nom_gain`` and
``s0_radius`` only configure the nominal policy and its fallback region).

State ``x = (x, y)``, input the velocity ``u in [-10, 10]^2``.  The dynamics
are ``dx/dt = u``, integrated with ten explicit Euler substeps per control
period of ``dt = 0.01 s``.  The goal is the disc of radius ``0.2`` around the
origin; leaving the workspace ``[-20, 20]^2`` is a failure.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from examples.rl.benchmarks.base import Array, Benchmark


@dataclass(frozen=True)
class Omnibot(Benchmark):
    """Kinematic point, state ``(x, y)``, input the velocity ``u in [-10, 10]^2``.

    Goal: ``||x|| <= 0.2``.  Failure: ``|x| > 20`` or ``|y| > 20``.
    The observation is the state.
    """

    name: str = "omnibot"
    dt: float = 0.01
    n_substeps: int = 10
    max_episode_steps: int = 2000
    reward_scale: float = 0.0015
    fail_penalty: float = 50.0
    goal_bonus: float = 0.0

    umax: float = 10.0
    init_radius: float = 10.0
    box: float = 20.0
    goal_radius: float = 0.2
    position_weight: float = 10.0

    @property
    def state_dim(self) -> int:
        return 2

    @property
    def action_low(self) -> Array:
        return np.array([-self.umax, -self.umax])

    @property
    def action_high(self) -> Array:
        return np.array([self.umax, self.umax])

    def dynamics(self, x: Array, u: Array) -> Array:
        return np.asarray(u, dtype=np.float64)

    def cost(self, x: Array, u: Array) -> float:
        return self.position_weight * float(np.sum(np.asarray(x, dtype=np.float64) ** 2))

    def sample_initial_state(self, rng: np.random.Generator) -> Array:
        return rng.uniform(-self.init_radius, self.init_radius, size=self.state_dim)

    def goal(self, x: Array) -> bool:
        return bool(np.linalg.norm(x) <= self.goal_radius)

    def failure(self, x: Array) -> bool:
        return bool(np.any(x < -self.box) or np.any(x > self.box))
