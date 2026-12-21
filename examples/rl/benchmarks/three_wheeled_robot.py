"""Treasure-collecting mobile robot navigation (CALF-wrapper benchmark).

Source: ``RobotNavCatch`` in ``calf_envelope/envs/robot_nav.py``, built by
``make_task("robot_nav_pen0.1")`` with ``post_catch_penalty = 0.1``
(``calf_envelope/envs/tasks.py``).  The preset has no further options and the
horizon and margin parameters of the paper are not part of the environment.

The unicycle robot moves at constant speed ``0.15`` in the unit square and
steers with angular velocity ``omega in [-pi, pi]``, control period
``dt = 0.05 s``.  A treasure of radius ``0.05`` drifts at speed at most
``0.12`` with Gaussian velocity noise of standard deviation ``0.03`` and
bounces off the walls; both the robot position and the treasure position are
clipped to the square.  The episode ends with success when the robot reaches
the exit ``(0, 0.5)`` within ``0.05``; there is no failure set.  The reward is
``-d - 0.2 |e| / pi`` (distance and heading error to the treasure), ``+50``
on the step that catches the treasure, and ``-0.1`` per step thereafter
(``post_catch_penalty``).

State vector (10 entries)::

    x = (robot_x, robot_y, robot_theta,
         target_x, target_y, target_r, target_vx, target_vy,
         noise_seed, step)

The seed and the step counter drive a counter-based generator for the target
velocity noise, so that ``integrate`` is a deterministic function of the
state.  The observation (9 entries) is ``(robot_x, robot_y, cos(robot_theta),
sin(robot_theta), 0, 0.5, target_x, target_y, target_r)``.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from examples.rl.benchmarks.base import Array, Benchmark

SPEED = 0.15
DT = 0.05
MAX_OMEGA = math.pi
GOAL = (0.0, 0.5)
SUCCESS_RADIUS = 0.05
TARGET_RADIUS = 0.05
TARGET_SPEED = 0.12
NOISE_STD = 0.25 * TARGET_SPEED
CAPTURE_EPS = 0.08
TARGET_REWARD = 50.0
HEADING_PENALTY = 0.2
PADDING = 0.005


def wrap_angle(angle: float) -> float:
    """Wrap an angle to ``[-pi, pi)``."""
    return float((angle + np.pi) % (2.0 * np.pi) - np.pi)


@dataclass(frozen=True)
class RobotNavigation(Benchmark):
    """Constant-speed robot catching a drifting treasure and reaching an exit.

    State is the 10-vector documented in the module docstring; input is the
    angular velocity ``omega in [-pi, pi]``.  Goal: the robot is within
    ``0.05`` of the exit ``(0, 0.5)``.  There is no failure set.
    """

    name: str = "three_wheeled_robot"
    dt: float = DT
    n_substeps: int = 1
    max_episode_steps: int = 1000
    reward_scale: float = 1.0
    fail_penalty: float = 0.0
    goal_bonus: float = 0.0

    speed: float = SPEED
    max_omega: float = MAX_OMEGA
    goal_xy: tuple[float, float] = GOAL
    success_radius: float = SUCCESS_RADIUS
    target_radius: float = TARGET_RADIUS
    target_speed: float = TARGET_SPEED
    noise_std: float = NOISE_STD
    capture_eps: float = CAPTURE_EPS
    target_reward: float = TARGET_REWARD
    heading_penalty: float = HEADING_PENALTY
    padding: float = PADDING
    post_catch_penalty: float = 0.1

    @property
    def state_dim(self) -> int:
        return 10

    @property
    def action_low(self) -> Array:
        return np.array([-self.max_omega])

    @property
    def action_high(self) -> Array:
        return np.array([self.max_omega])

    def dynamics(self, x: Array, u: Array) -> Array:
        """Continuous drift of the robot and the treasure (no noise, walls or catch)."""
        theta = float(x[2])
        omega = float(np.clip(u[0], -self.max_omega, self.max_omega))
        return np.array(
            [
                self.speed * np.cos(theta),
                self.speed * np.sin(theta),
                omega,
                x[6],
                x[7],
                0.0,
                0.0,
                0.0,
                0.0,
                0.0,
            ]
        )

    def step_noise(self, seed: float, step: float) -> Array:
        """Gaussian target-velocity noise drawn from ``(seed, step)``."""
        generator = np.random.Generator(np.random.PCG64([int(seed), int(step)]))
        return generator.standard_normal(2) * self.noise_std

    def integrate(self, x: Array, u: Array) -> Array:
        """One discrete reference transition: move the treasure, then the robot."""
        robot_x, robot_y, theta = float(x[0]), float(x[1]), float(x[2])
        target_x, target_y, target_r = float(x[3]), float(x[4]), float(x[5])
        target_vx, target_vy = float(x[6]), float(x[7])
        seed, step = float(x[8]), float(x[9])

        alive = target_r > 0.0
        noise = self.step_noise(seed, step)
        velocity = np.array([target_vx, target_vy]) + noise
        speed = float(np.linalg.norm(velocity))
        if speed > self.target_speed:
            velocity = velocity / max(speed, 1e-12) * self.target_speed
        moved_target = np.array([target_x, target_y]) + velocity * self.dt
        low = moved_target < target_r
        high = moved_target > 1.0 - target_r
        moved_target = np.where(low, target_r, np.where(high, 1.0 - target_r, moved_target))
        velocity = np.where(low | high, -velocity, velocity)
        if alive:
            next_target_x, next_target_y = float(moved_target[0]), float(moved_target[1])
            next_target_vx, next_target_vy = float(velocity[0]), float(velocity[1])
        else:
            next_target_x, next_target_y = target_x, target_y
            next_target_vx, next_target_vy = target_vx, target_vy

        omega = float(np.clip(u[0], -self.max_omega, self.max_omega))
        position = np.array([robot_x, robot_y]) + np.array([np.cos(theta), np.sin(theta)]) * (
            self.speed * self.dt
        )
        position = np.clip(position, 0.0, 1.0)
        next_robot_x, next_robot_y = float(position[0]), float(position[1])
        next_theta = wrap_angle(theta + omega * self.dt)

        target_xy = np.array([next_target_x, next_target_y])
        caught = alive and float(np.linalg.norm(position - target_xy)) <= max(
            target_r, self.capture_eps
        )
        next_target_r = 0.0 if caught else target_r
        if caught:
            next_target_vx = 0.0
            next_target_vy = 0.0
        return np.array(
            [
                next_robot_x,
                next_robot_y,
                next_theta,
                next_target_x,
                next_target_y,
                next_target_r,
                next_target_vx,
                next_target_vy,
                seed,
                step + 1.0,
            ]
        )

    def _distance_and_error(
        self, robot_xy: Array, theta: float, target_xy: Array
    ) -> tuple[float, float]:
        vector = target_xy - robot_xy
        distance = float(np.linalg.norm(vector))
        if float(vector @ vector) >= 1e-12:
            error = wrap_angle(float(np.arctan2(vector[1], vector[0])) - theta)
        else:
            error = 0.0
        return distance, error

    def cost(self, x: Array, u: Array) -> float:
        """Distance and heading penalty of the state (the reference evaluates it after the step)."""
        if x[5] <= 0.0:
            return 0.0
        distance, error = self._distance_and_error(
            np.asarray(x[:2], dtype=np.float64), float(x[2]), np.asarray(x[3:5], dtype=np.float64)
        )
        return distance + self.heading_penalty * abs(error) / np.pi

    def observe(self, x: Array) -> Array:
        theta = float(x[2])
        return np.array(
            [
                x[0],
                x[1],
                np.cos(theta),
                np.sin(theta),
                self.goal_xy[0],
                self.goal_xy[1],
                x[3],
                x[4],
                x[5],
            ]
        )

    def sample_initial_state(self, rng: np.random.Generator) -> Array:
        robot_x = float(rng.uniform(0.7, 0.9))
        robot_y = float(rng.uniform(0.1, 0.9))
        robot_theta = float(np.pi)
        while True:
            candidate_x = rng.uniform(0.1 + self.target_radius, 0.9 - self.target_radius, 64)
            candidate_y = rng.uniform(self.target_radius, 1.0 - self.target_radius, 64)
            ok = (
                np.hypot(candidate_x - robot_x, candidate_y - robot_y)
                >= self.target_radius + self.padding
            )
            if np.any(ok):
                index = int(np.argmax(ok))
                break
        angle = float(rng.uniform(0.0, 2.0 * np.pi))
        target_vx = self.target_speed * np.cos(angle)
        target_vy = self.target_speed * np.sin(angle)
        seed = float(rng.integers(0, 2**31 - 1))
        return np.array(
            [
                robot_x,
                robot_y,
                robot_theta,
                float(candidate_x[index]),
                float(candidate_y[index]),
                self.target_radius,
                target_vx,
                target_vy,
                seed,
                0.0,
            ]
        )

    def goal(self, x: Array) -> bool:
        distance = float(
            np.linalg.norm(np.asarray(x[:2], dtype=np.float64) - np.array(self.goal_xy))
        )
        return distance <= self.success_radius

    def reward(self, x: Array, u: Array, x_next: Array) -> tuple[float, bool, bool]:
        """Reward of the transition (catch bonus and post-catch penalty included)."""
        success = bool(self.goal(x_next))
        alive = float(x[5]) > 0.0
        if alive:
            distance, error = self._distance_and_error(
                np.asarray(x_next[:2], dtype=np.float64),
                float(x_next[2]),
                np.asarray(x_next[3:5], dtype=np.float64),
            )
        else:
            distance, error = 0.0, 0.0
        caught = alive and float(x_next[5]) <= 0.0
        value = -distance - self.heading_penalty * abs(error) / np.pi
        value += self.target_reward * float(caught)
        value -= self.post_catch_penalty * float(float(x[5]) <= 0.0)
        value *= self.reward_scale
        value += self.goal_bonus * float(success)
        return value, success, success
