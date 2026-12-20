"""Planar lunar lander with two landing supports (CALF benchmark).

Source: ``LanderGoalTask`` and ``lander_goal`` in
``calf_envelope/envs/goal_tasks.py``, with the dynamics of ``LunarLander`` in
``calf_envelope/envs/systems.py``.  Preset ``lander_g`` with the preset
options of the paper: ``nominal="thrust"``, ``climb=False``, ``umax_l=30``,
``umax_t=25``, ``reward_scale=0.04``, ``fail_penalty=100``, ``x_weight=0``,
``y_weight=1.0``, ``n_steps=2000``, ``th_weight=30``, and the fallback
parameters (``s0_*``, ``v_land``, ``v_desc_gain``, ``angle_pd_high``,
``k_vy``, ``nom_x_pd``) that only shape the nominal policy and its fallback
region.

State ``x = (x, y, theta, vx, vy, omega)``: position, attitude (``theta = 0``
is upright), linear and angular velocity.  Input ``u = (F_l, F_t)`` is the
lateral force ``F_l in [-30, 30]`` and the thrust ``F_t in [-25, 25]``.
The dynamics are integrated by ten explicit Euler substeps per control period
of ``dt = 0.01 s``.  A support touching the ground cuts the thrust and the
body swings about it; the body freezes when both supports or its vertex touch
the ground.  Success: both supports on the ground with ``y > 0`` and
``|wrap(theta)| <= 0.2``.  Failure: leaving the workspace or freezing in a
non-upright attitude.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from examples.rl.benchmarks.base import Array, Benchmark, angle_normalize


@dataclass(frozen=True)
class LunarLander(Benchmark):
    """Planar lander, state ``(x, y, theta, vx, vy, omega)``.

    Inputs: ``(F_l, F_t) in [-30, 30] x [-25, 25]``.  Goal: both supports on
    the ground, ``y > 0`` and ``|wrap(theta)| <= 0.2``.  Failure: leaving
    ``|x| <= 10``, ``-1 <= y <= 20`` (velocities bounded by ``1e6``) or
    touching down in a non-upright attitude (crash).  Observation: the state
    minus ``(0, 1, 0, 0, 0, 0)``.
    """

    name: str = "lunar_lander"
    dt: float = 0.01
    n_substeps: int = 10
    max_episode_steps: int = 2000
    reward_scale: float = 0.04
    fail_penalty: float = 100.0
    goal_bonus: float = 0.0

    mass: float = 10.0
    inertia: float = 3.0
    gravity: float = 1.625
    a: float = 1.0
    r: float = 1.0
    torque_arm: float = 4.0
    umax_l: float = 30.0
    umax_t: float = 25.0

    x_weight: float = 0.0
    y_weight: float = 1.0
    th_weight: float = 30.0
    v_weight: float = 0.1
    omega_weight: float = 0.1
    u_weight: float = 0.0

    max_angle: float = 0.2
    pad: float = 0.0
    box: float = 10.0
    big: float = 1e6
    init_angle: float = 2.0 * np.pi / 3.0

    @property
    def state_dim(self) -> int:
        return 6

    @property
    def action_low(self) -> Array:
        return np.array([-self.umax_l, -self.umax_t])

    @property
    def action_high(self) -> Array:
        return np.array([self.umax_l, self.umax_t])

    @property
    def alpha(self) -> float:
        return float(np.arctan(self.a / self.r))

    @property
    def arm(self) -> float:
        return float(np.sqrt(self.a**2 + self.r**2))

    def supports(self, x: Array) -> tuple[Array, Array]:
        """World positions of the left and right landing supports."""
        theta = float(x[2])
        cos_t, sin_t = np.cos(theta), np.sin(theta)
        rotation = np.array([[cos_t, -sin_t], [sin_t, cos_t]])
        position = np.asarray(x[:2], dtype=np.float64)
        left = position + rotation @ np.array([-self.a, -self.r])
        right = position + rotation @ np.array([self.a, -self.r])
        return left, right

    def _pendulum(self, angle: float, angle_dot: float) -> Array:
        gravity, length = self.gravity, self.arm
        px = length * np.sin(angle)
        py = length * np.cos(angle)
        acc = gravity / length**2 * px
        return np.array(
            [
                angle_dot * py,
                -angle_dot * px,
                -angle_dot,
                py * acc - angle_dot**2 * px,
                -px * acc - angle_dot**2 * py,
                acc,
            ]
        )

    def dynamics(self, x: Array, u: Array) -> Array:
        theta, theta_dot = float(x[2]), float(x[5])
        left, right = self.supports(x)
        landed_left = 1.0 if left[1] <= 0.0 else 0.0
        landed_right = 1.0 if right[1] <= 0.0 else 0.0
        landed_vertex = 1.0 if x[1] <= 0.0 else 0.0
        landed_supports = 1.0 if landed_left + landed_right > 0.0 else 0.0
        force_l = float(u[0]) * (1.0 - landed_supports)
        force_t = float(u[1]) * (1.0 - landed_supports)
        frozen = 1.0 if landed_left * landed_right + landed_vertex > 0.0 else 0.0
        landed = 1.0 if landed_left + landed_right + landed_vertex > 0.0 else 0.0

        cos_t, sin_t = np.cos(theta), np.sin(theta)
        flight = np.array(
            [
                x[3],
                x[4],
                theta_dot,
                (force_l * cos_t - force_t * sin_t) / self.mass,
                (force_l * sin_t + force_t * cos_t) / self.mass - self.gravity,
                self.torque_arm * force_l / self.inertia,
            ]
        )
        right_swing = self._pendulum(-theta - self.alpha, theta_dot)
        left_swing = self._pendulum(self.alpha - theta, theta_dot)
        return (1.0 - frozen) * (
            (1.0 - landed) * flight
            + landed * (landed_right * right_swing + landed_left * left_swing)
        )

    def cost(self, x: Array, u: Array) -> float:
        wrapped = np.array(x, dtype=np.float64)
        wrapped[2] = angle_normalize(wrapped[2])
        deviation = wrapped - np.array([0.0, 1.0, 0.0, 0.0, 0.0, 0.0])
        weights = np.array(
            [
                self.x_weight,
                self.y_weight,
                self.th_weight,
                self.v_weight,
                self.v_weight,
                self.omega_weight,
            ]
        )
        quadratic = float(np.sum(weights * deviation**2))
        return quadratic + self.u_weight * (float(u[0]) / self.umax_l) ** 2

    def observe(self, x: Array) -> Array:
        return np.asarray(x, dtype=np.float64) - np.array([0.0, 1.0, 0.0, 0.0, 0.0, 0.0])

    def sample_initial_state(self, rng: np.random.Generator) -> Array:
        low = np.array([-5.0, 2.0, -self.init_angle, 0.0, 0.0, 0.0])
        high = np.array([5.0, 6.0, self.init_angle, 0.0, 0.0, 0.0])
        return rng.uniform(low, high)

    def goal(self, x: Array) -> bool:
        left, right = self.supports(x)
        on_pad = abs(float(x[0])) <= self.pad if self.pad > 0.0 else True
        return bool(
            left[1] <= 0.0
            and right[1] <= 0.0
            and x[1] > 0.0
            and abs(angle_normalize(float(x[2]))) <= self.max_angle
            and on_pad
        )

    def failure(self, x: Array) -> bool:
        box_low = np.array([-self.box, -1.0, -self.big, -self.big, -self.big, -self.big])
        box_high = np.array([self.box, 2.0 * self.box, self.big, self.big, self.big, self.big])
        out = bool(np.any(x < box_low) or np.any(x > box_high))
        left, right = self.supports(x)
        frozen = bool((left[1] <= 0.0 and right[1] <= 0.0) or x[1] <= 0.0)
        return out or (frozen and not self.goal(x))
