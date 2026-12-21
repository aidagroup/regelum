"""Autonomous underwater vehicle steering through a contaminated zone to a surface hole.

Source: ``AUVGoalTask`` and ``auv_goal`` in ``calf_envelope/envs/auv_goal.py``,
with the dynamics and reward of ``AUV`` in ``calf_envelope/envs/auv.py``.
Preset ``auv_g`` with ``env_kw = dict(kp_y=0.22, x_gate_y=2.6, s0_radius=0.16)``
(``kp_y`` and ``x_gate_y`` only configure the nominal controller and
``s0_radius`` its fallback region).

State ``x = (x, y, theta, vx, vy, omega)``, input the body-frame thrusts
``(F_long, F_lat) in [-1, 1] x [-0.5, 0.5]``.  The reference integrates one
control period of ``dt = 0.02 s`` by semi-implicit Euler (velocities first,
then positions with the new velocities).  The reward is evaluated at the state
after the transition.  The goal is the hole in the surface ``|x| <= 0.4,
y >= 4``; there is no failure set (entering the contaminated zone only
reduces the reward).
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from examples.rl.benchmarks.base import Array, Benchmark

DT = 0.02
MASS = 1.0
INERTIA = 0.1
RADIUS = 0.2
DRAG = 0.05
OFFSET_LATERAL = 0.2
MAX_F_LONG = 1.0
MAX_F_LAT = 0.5
GRAVITY = 0.5
TOP_Y = 4.0
HOLE_WIDTH = 4.0 * RADIUS
MAX_X = 2.5
SEMIMAJOR = 0.9
SEMIMINOR = 0.6


@dataclass(frozen=True)
class AUV(Benchmark):
    """Underwater vehicle, state ``(x, y, theta, vx, vy, omega)``.

    Inputs: body-frame thrusts ``(F_long, F_lat) in [-1, 1] x [-0.5, 0.5]``.
    Goal: ``|x| <= 0.4`` and ``y >= 4``.  There is no failure termination; the
    contaminated zone ``x / 0.81 + (y - 2)^2 / 0.36 <= 1`` adds ``-5`` to the
    reward.  Observation: ``(x, y, cos(theta), sin(theta), vx, vy, omega)``.
    """

    name: str = "auv"
    dt: float = DT
    n_substeps: int = 1
    max_episode_steps: int = 1500
    reward_scale: float = 1.0
    fail_penalty: float = 0.0
    goal_bonus: float = 0.0

    mass: float = MASS
    inertia: float = INERTIA
    drag: float = DRAG
    offset_lateral: float = OFFSET_LATERAL
    max_f_long: float = MAX_F_LONG
    max_f_lat: float = MAX_F_LAT
    gravity: float = GRAVITY
    top_y: float = TOP_Y
    hole_half_width: float = HOLE_WIDTH / 2.0
    max_x: float = MAX_X
    semimajor: float = SEMIMAJOR
    semiminor: float = SEMIMINOR

    init_low: tuple[float, ...] = (
        -MAX_X / 2.0,
        0.0,
        math.pi / 2.0 - math.pi / 20.0,
        -0.2,
        -0.2,
        -0.2,
    )
    init_high: tuple[float, ...] = (
        MAX_X / 2.0,
        TOP_Y / 3.0,
        math.pi / 2.0 + math.pi / 20.0,
        0.2,
        0.2,
        0.2,
    )

    @property
    def state_dim(self) -> int:
        return 6

    @property
    def action_low(self) -> Array:
        return np.array([-self.max_f_long, -self.max_f_lat])

    @property
    def action_high(self) -> Array:
        return np.array([self.max_f_long, self.max_f_lat])

    def in_hole(self, x: Array) -> bool:
        return bool(x[1] >= self.top_y and abs(float(x[0])) <= self.hole_half_width)

    def in_high_cost_area(self, x: Array) -> bool:
        return bool(
            x[0] / self.semimajor**2 + (x[1] - self.top_y / 2.0) ** 2 / self.semiminor**2 <= 1.0
        )

    def dynamics(self, x: Array, u: Array) -> Array:
        """Continuous-time drift; the reference integrates it by semi-implicit Euler."""
        x_pos, y_pos, theta, vx, vy, omega = (float(value) for value in x)
        f_long = float(np.clip(u[0], -self.max_f_long, self.max_f_long))
        f_lat = float(np.clip(u[1], -self.max_f_lat, self.max_f_lat))
        cos_t, sin_t = np.cos(theta), np.sin(theta)
        thrust_x = cos_t * f_long - sin_t * f_lat
        thrust_y = sin_t * f_long + cos_t * f_lat
        speed = math.hypot(vx, vy)
        if speed > 1e-6:
            drag_x = -self.drag * speed * vx
            drag_y = -self.drag * speed * vy
        else:
            drag_x = drag_y = 0.0
        force_x = thrust_x + drag_x
        force_y = thrust_y + drag_y - self.gravity
        alpha = self.offset_lateral * f_lat / self.inertia
        return np.array([vx, vy, omega, force_x / self.mass, force_y / self.mass, alpha])

    def integrate(self, x: Array, u: Array) -> Array:
        """One reference control period: semi-implicit Euler, then freeze in the hole."""
        x_pos, y_pos, theta, vx, vy, omega = (float(value) for value in x)
        f_long = float(np.clip(u[0], -self.max_f_long, self.max_f_long))
        f_lat = float(np.clip(u[1], -self.max_f_lat, self.max_f_lat))
        cos_t, sin_t = np.cos(theta), np.sin(theta)
        thrust_x = cos_t * f_long - sin_t * f_lat
        thrust_y = sin_t * f_long + cos_t * f_lat
        speed = math.hypot(vx, vy)
        if speed > 1e-6:
            drag_x = -self.drag * speed * vx
            drag_y = -self.drag * speed * vy
        else:
            drag_x = drag_y = 0.0
        force_x = thrust_x + drag_x
        force_y = thrust_y + drag_y - self.gravity
        alpha = self.offset_lateral * f_lat / self.inertia
        vx_new = vx + force_x / self.mass * self.dt
        vy_new = vy + force_y / self.mass * self.dt
        omega_new = omega + alpha * self.dt
        x_new = float(np.clip(x_pos + vx_new * self.dt, -self.max_x - 0.01, self.max_x + 0.01))
        y_new = float(np.clip(y_pos + vy_new * self.dt, -0.01, self.top_y + 0.01))
        theta_new = theta + omega_new * self.dt
        if y_new < 0.0:
            vy_new = max(vy_new, 0.0)
        if y_new > self.top_y:
            vy_new = min(vy_new, 0.0)
        if x_new < -self.max_x:
            vx_new = max(vx_new, 0.0)
        if x_new > self.max_x:
            vx_new = min(vx_new, 0.0)
        result = np.array([x_new, y_new, theta_new, vx_new, vy_new, omega_new])
        if self.in_hole(result):
            result[3:] = 0.0
        return result

    def _reward_at(self, x: Array) -> float:
        return (
            -0.25 * (float(x[1]) - self.top_y) ** 2
            - 0.25 * float(x[0]) ** 2
            - 0.05 * float(x[3]) ** 2
            - 0.05 * float(x[4]) ** 2
            - 0.01 * float(x[5]) ** 2
            - 5.0 * float(self.in_high_cost_area(x))
        )

    def cost(self, x: Array, u: Array) -> float:
        """Negative of the state reward, as a nonnegative cost."""
        return -self._reward_at(x)

    def observe(self, x: Array) -> Array:
        return np.array(
            [
                x[0],
                x[1],
                np.cos(x[2]),
                np.sin(x[2]),
                x[3],
                x[4],
                x[5],
            ]
        )

    def sample_initial_state(self, rng: np.random.Generator) -> Array:
        return rng.uniform(np.array(self.init_low), np.array(self.init_high))

    def goal(self, x: Array) -> bool:
        return self.in_hole(x)

    def reward(self, x: Array, u: Array, x_next: Array) -> tuple[float, bool, bool]:
        """Reward of the transition, evaluated at ``x_next`` as in the reference."""
        success = self.goal(x_next)
        value = self.reward_scale * self._reward_at(x_next)
        return value, success, success
