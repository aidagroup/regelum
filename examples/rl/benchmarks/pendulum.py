"""Pendulum swing-up with a weak motor (Quanser-like rotary pendulum).

Source: ``Pendulum`` and ``pendulum_goal`` of the CALF benchmark suite
(``calf_envelope/envs/systems.py``, ``goal_tasks.py``).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from examples.rl.benchmarks.base import Array, Benchmark, angle_normalize


@dataclass(frozen=True)
class PendulumSwingUp(Benchmark):
    """Rod pendulum, state ``(angle, angular velocity)``, ``angle = 0`` is upright.

    The torque bound ``0.1 N m`` is below the gravity torque at the horizontal
    position, so the pendulum has to be swung up by pumping energy.  The
    episode ends with success when the pendulum is upright and slow.
    """

    name: str = "pendulum"
    dt: float = 0.01
    max_episode_steps: int = 1002
    reward_scale: float = 0.5

    mass: float = 0.127
    length: float = 0.337
    gravity: float = 9.81
    torque_max: float = 0.1
    angle_tol: float = 0.1
    velocity_tol: float = 0.5

    @property
    def state_dim(self) -> int:
        return 2

    @property
    def action_low(self) -> Array:
        return np.array([-self.torque_max])

    @property
    def action_high(self) -> Array:
        return np.array([self.torque_max])

    @property
    def inertia(self) -> float:
        return self.mass * self.length**2 / 3.0

    def dynamics(self, x: Array, u: Array) -> Array:
        torque_gravity = self.gravity * self.mass * self.length * np.sin(x[0]) / 2.0
        return np.array([x[1], (torque_gravity + u[0]) / self.inertia])

    def cost(self, x: Array, u: Array) -> float:
        return angle_normalize(x[0]) ** 2 + 0.1 * x[1] ** 2 + 0.001 * u[0] ** 2

    def observe(self, x: Array) -> Array:
        return np.array([np.cos(x[0]), np.sin(x[0]), x[1]])

    def sample_initial_state(self, rng: np.random.Generator) -> Array:
        return np.array([rng.uniform(-np.pi, np.pi), rng.uniform(-1.0, 1.0)])

    def goal(self, x: Array) -> bool:
        return bool(abs(angle_normalize(x[0])) <= self.angle_tol and abs(x[1]) <= self.velocity_tol)
