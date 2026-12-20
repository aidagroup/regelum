"""Cart-pole swing-up with a jointed pole and a force-limited cart (CALF-wrapper benchmark).

Source: ``CartPoleGoalTask`` and ``cartpole_goal`` in
``calf_envelope/envs/cartpole_goal.py``, with the dynamics, reward and
observation of ``CartPoleSwingup`` in ``calf_envelope/envs/cartpole.py``.

State ``x = (cart_position, cart_velocity, angle, angular_velocity)``,
``angle = 0`` is upright.  Input is the horizontal force ``F`` in
``[-10, 10] N``.  The dynamics are one explicit Euler step of length
``dt = 0.02 s``.  The reward is evaluated at the state after the transition;
there is no failure condition.  The episode ends with success when the
observation enters the goal set around the upright resting state.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from examples.rl.benchmarks.base import Array, Benchmark, angle_normalize

GRAVITY = 9.8
CART_MASS = 1.0
POLE_MASS = 0.1
TOTAL_MASS = CART_MASS + POLE_MASS
HALF_LENGTH = 0.5
POLE_MASS_LENGTH = POLE_MASS * HALF_LENGTH
TAU = 0.02
FORCE_MAG = 10.0
REWARD_POSITION_CLIP = 5.0

TARGET = np.array([0.0, 0.0, 1.0, 0.0, 0.0])
TOLERANCE = np.array([0.3, 0.3, 0.05, 0.05, 0.05])


@dataclass(frozen=True)
class CartPoleSwingUp(Benchmark):
    """Cart-pole swing-up, state ``(x, x_dot, theta, theta_dot)``.

    Inputs: horizontal force ``F in [-10, 10]``.  Goal: the observation
    ``(x, x_dot, cos(theta), sin(theta), theta_dot)`` is within
    ``(0.3, 0.3, 0.05, 0.05, 0.05)`` of ``(0, 0, 1, 0, 0)`` (componentwise).
    There is no failure set.
    """

    name: str = "cartpole"
    dt: float = TAU
    n_substeps: int = 1
    max_episode_steps: int = 1000
    reward_scale: float = 1.0
    fail_penalty: float = 0.0
    goal_bonus: float = 0.0

    force_mag: float = FORCE_MAG
    position_clip: float = REWARD_POSITION_CLIP

    @property
    def state_dim(self) -> int:
        return 4

    @property
    def action_low(self) -> Array:
        return np.array([-self.force_mag])

    @property
    def action_high(self) -> Array:
        return np.array([self.force_mag])

    def dynamics(self, x: Array, u: Array) -> Array:
        """Explicit Euler step ``dx/dt = f(x, u)`` of the cart-pole."""
        _, x_dot, theta, theta_dot = x[0], x[1], x[2], x[3]
        force = float(np.clip(u[0], -self.force_mag, self.force_mag))
        cos_t, sin_t = np.cos(theta), np.sin(theta)
        temp = (force + POLE_MASS_LENGTH * theta_dot**2 * sin_t) / TOTAL_MASS
        theta_acc = (GRAVITY * sin_t - cos_t * temp) / (
            HALF_LENGTH * (4.0 / 3.0 - POLE_MASS * cos_t**2 / TOTAL_MASS)
        )
        x_acc = temp - POLE_MASS_LENGTH * theta_acc * cos_t / TOTAL_MASS
        return np.array([x_dot, x_acc, theta_dot, theta_acc])

    def cost(self, x: Array, u: Array) -> float:
        """Running cost of the state; the reference reward is evaluated after the step."""
        clipped_pos = float(np.clip(x[0], -self.position_clip, self.position_clip))
        return (
            0.5 * angle_normalize(float(x[2])) ** 2
            + 0.5 * clipped_pos**2
            + 0.05 * float(x[3]) ** 2
            + 0.05 * float(x[1]) ** 2
        )

    def observe(self, x: Array) -> Array:
        return np.array([x[0], x[1], np.cos(x[2]), np.sin(x[2]), x[3]])

    def sample_initial_state(self, rng: np.random.Generator) -> Array:
        centre = np.array([0.0, 0.0, np.pi, 0.0])
        half_width = np.array([1.0, 1.0, np.pi, 1.0])
        return centre + rng.uniform(-half_width, half_width)

    def goal(self, x: Array) -> bool:
        error = np.abs(self.observe(x) - TARGET) / TOLERANCE
        return bool(np.max(error) < 1.0)

    def reward(self, x: Array, u: Array, x_next: Array) -> tuple[float, bool, bool]:
        """Reward of the transition, evaluated at ``x_next`` as in the reference."""
        success = bool(self.goal(x_next))
        value = -self.reward_scale * max(float(self.cost(x_next, u)), 0.0)
        value += self.goal_bonus * float(success)
        return value, success, success
