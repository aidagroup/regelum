"""Two coupled tanks driven by one inflow pump (CALF benchmark).

Source: ``TwoTankGoalTask`` and ``twotank_goal`` in
``calf_envelope/envs/goal_tasks.py``, with the dynamics and cost of
``TwoTank`` in ``calf_envelope/envs/systems.py``.  Preset ``2tank_g`` with
``env_kw = dict(fb_umax=0.35, s0_radius=0.05, box=0.5, s0_level=0.45)``
(``fb_umax``, ``s0_radius`` and ``s0_level`` only configure the nominal policy
and its fallback region and are not part of the benchmark).

State ``x = (h1, h2)``: ``h1`` is the level of the tank fed by the inflow pump
and ``h2`` the level of the second tank.  Input is the inflow ``u in [0, 1]``.
The dynamics are integrated by ten explicit Euler substeps per control period
of ``dt = 0.1 s``.  The goal is the set point ``(0.4, 0.4)`` within ``0.05``
in both levels; leaving the workspace ``[-0.5, 0.5]^2`` is a failure.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from examples.rl.benchmarks.base import Array, Benchmark


@dataclass(frozen=True)
class TwoTank(Benchmark):
    """Two-tank system, state ``(h1, h2)``, input the inflow ``u in [0, 1]``.

    Goal: ``max(|h1 - 0.4|, |h2 - 0.4|) <= 0.05``.  Failure: either level leaves
    ``[-0.5, 0.5]``.  Observation: ``(h1 - 0.4, h2 - 0.4)``.
    """

    name: str = "two_tank"
    dt: float = 0.1
    n_substeps: int = 10
    max_episode_steps: int = 1500
    reward_scale: float = 0.1
    fail_penalty: float = 50.0
    goal_bonus: float = 0.0

    tau1: float = 18.4
    tau2: float = 24.4
    k1: float = 1.3
    k2: float = 1.0
    k3: float = 0.2
    setpoint: float = 0.4
    goal_tol: float = 0.05
    box: float = 0.5
    init_low: float = 0.0
    init_high: float = 0.1
    level_weight: float = 10.0
    u_weight: float = 0.0

    @property
    def state_dim(self) -> int:
        return 2

    @property
    def action_low(self) -> Array:
        return np.array([0.0])

    @property
    def action_high(self) -> Array:
        return np.array([1.0])

    @property
    def _setpoint(self) -> Array:
        return np.array([self.setpoint, self.setpoint])

    def dynamics(self, x: Array, u: Array) -> Array:
        h1, h2 = float(x[0]), float(x[1])
        inflow = float(u[0])
        return np.array(
            [
                (-h1 + self.k1 * inflow) / self.tau1,
                (-h2 + self.k2 * h1 + self.k3 * h2**2) / self.tau2,
            ]
        )

    def cost(self, x: Array, u: Array) -> float:
        deviation = x - self._setpoint
        quadratic = self.level_weight * float(np.sum(deviation**2))
        return quadratic + self.u_weight * float(np.sum(u**2))

    def observe(self, x: Array) -> Array:
        return np.asarray(x, dtype=np.float64) - self._setpoint

    def sample_initial_state(self, rng: np.random.Generator) -> Array:
        return rng.uniform(self.init_low, self.init_high, size=self.state_dim)

    def goal(self, x: Array) -> bool:
        return bool(np.max(np.abs(x - self._setpoint)) <= self.goal_tol)

    def failure(self, x: Array) -> bool:
        return bool(np.any(x < -self.box) or np.any(x > self.box))
