"""Nominal (fallback) policies, goal distances and fallback regions of the CALF suite.

The functions port the nominal controllers``pi_0`` and the fallback sets ``S_0``
of the Critic Monotone Envelope repository
(``code/calf_envelope/envs/`` of aidagroup/calf-envelope):

* ``pendulum``: ``Pendulum.nominal_action`` in ``systems.py`` and
  ``PendulumGoalTask`` in ``goal_tasks.py``;
* ``cartpole``: ``CartPoleSwingup.fallback`` in ``cartpole.py`` and
  ``CartPoleGoalTask`` in ``cartpole_goal.py``;
* ``two_tank``: ``TwoTank.nominal_action`` in ``systems.py`` and
  ``TwoTankGoalTask`` / ``twotank_goal`` in ``goal_tasks.py``;
* ``three_wheeled_robot``: ``RobotNavCatch.fallback`` and ``kappa_dist`` in
  ``robot_nav.py``;
* ``omnibot``: ``Omnibot.nominal_action`` in ``systems.py`` and
  ``OmnibotGoalTask`` / ``omnibot_goal`` in ``goal_tasks.py``;
* ``lunar_lander``: ``LunarLander.nominal_action`` in ``systems.py`` and
  ``LanderGoalTask`` / ``lander_goal`` (the ``thrust`` variant with the preset
  options of ``presets.py``) in ``goal_tasks.py``;
* ``auv``: ``AUVGoalTask.fallback`` in ``auv_goal.py`` (the PD controller of
  the CALF-Wrapper paper with the ``auv_g`` preset gains).

The functions take the benchmark, the full state ``x`` and the observation
``o`` and return plain numpy values.  They do not change the benchmark
dataclasses.
"""

from __future__ import annotations

import math
from functools import lru_cache

import numpy as np

from examples.rl.benchmarks import Benchmark
from examples.rl.benchmarks.base import angle_normalize

# --- cart-pole fallback constants (cartpole.py, configuration "cartpole") -----
_CART_PD_COEFS = (77.76, 8.07, 20.72, 11.18)
_CART_GAIN = 2.2
_CART_GAIN_POS_VEL = 0.6
_CART_GAIN_POS = 0.8
_CART_SWING_POS_REF_GAIN = 4.10
_CART_SWITCH_LOC = 0.82
_CART_BLEND_WIDTH = 0.05
_CART_BRAKE_VEL = 4.5
_CART_BRAKE_POS = 0.75
_CART_M_POLE = 0.1
_CART_LENGTH = 0.5
_CART_GRAV = 9.8
_CART_PML = _CART_M_POLE * _CART_LENGTH
_CART_TOTAL_MASS = 1.0 + _CART_M_POLE
_CART_INERTIA = 4.0 / 3.0 * _CART_M_POLE * _CART_LENGTH**2
_CART_FORCE = 10.0

# --- pendulum nominal policy constants (systems.py, Pendulum defaults) --------
_PEND_NOM_GAIN = 0.03
_PEND_SWITCH_LOC = math.cos(math.pi / 10.0)
_PEND_SWITCH_VEL_LOC = 0.2
_PEND_PD = (0.6, 0.2)

# --- two-tank nominal policy constants (systems.py / twotank_goal) ------------
_TANK_P = 6.5
_TANK_D = 2.0
_TANK_FB_UMAX = 0.35

# --- lunar lander preset options of lander_g (presets.py / configs) -----------
_LANDER_NOM_ANGLE_PD = (80.0, 20.0)
_LANDER_NOM_X_PD = (3.0, 15.0)
_LANDER_ANGLE_PD_HIGH = (10.0, 20.0)
_LANDER_SCHED_HEIGHT = 2.0
_LANDER_UMAX_T = 25.0
_LANDER_V_LAND = 1.0
_LANDER_V_DESC_GAIN = 0.5
_LANDER_K_VY = 1.0

# --- AUV preset gains of auv_g (auv_goal.py / presets.py) ---------------------
_AUV_KP_Y = 0.22
_AUV_KD_Y = 1.2
_AUV_KP_X = 1.5
_AUV_KD_X = 0.8
_AUV_Y_MARGIN = 0.1
_AUV_X_GATE_Y = 2.6

# --- goal sets and fallback radii of the presets ------------------------------
_S0_RADIUS = {
    "pendulum": 0.2,
    "cartpole": 1.0,
    "two_tank": 0.05,
    "three_wheeled_robot": 0.0,
    "omnibot": 1.0,
    "lunar_lander": 0.5,
    "auv": 0.16,
}


def _pendulum_nominal(x: np.ndarray) -> np.ndarray:
    angle = math.atan2(math.sin(float(x[0])), math.cos(float(x[0])))
    vel = float(x[1])
    mass, length, gravity, inertia = 0.127, 0.337, 9.81, 0.127 * 0.337**2 / 3.0
    energy = mass * gravity * length * (math.cos(angle) - 1.0) / 2.0 + 0.5 * inertia * vel**2
    product = vel * energy
    u_energy = -_PEND_NOM_GAIN * (1.0 if product > 0.0 else (-1.0 if product < 0.0 else 0.0))
    u_pd = -_PEND_PD[0] * math.sin(angle) - _PEND_PD[1] * vel
    swing = math.cos(angle) <= _PEND_SWITCH_LOC or abs(vel) > _PEND_SWITCH_VEL_LOC
    return np.array([np.clip(u_energy if swing else u_pd, -0.1, 0.1)], dtype=np.float64)


def _cartpole_nominal(o: np.ndarray) -> np.ndarray:
    pos, pos_vel, cos_a, sin_a, ang_vel = (float(value) for value in o)
    angle = math.atan2(sin_a, cos_a)
    energy = 0.5 * _CART_INERTIA * ang_vel**2 + _CART_PML * _CART_GRAV * (cos_a - 1.0)
    swing_ref = _CART_SWING_POS_REF_GAIN * sin_a
    target_acc = _CART_GAIN * (energy * cos_a * ang_vel - _CART_GAIN_POS_VEL * pos_vel) - (
        _CART_GAIN_POS * (pos - swing_ref)
    )
    energy_action = (
        _CART_TOTAL_MASS * target_acc
        - _CART_PML * sin_a * ang_vel**2
        + cos_a * _CART_PML * (_CART_GRAV * sin_a - target_acc) / _CART_INERTIA
    )
    k = _CART_PD_COEFS
    pd_action = angle * k[0] + pos * k[1] + ang_vel * k[2] + pos_vel * k[3]
    raw = (cos_a - (_CART_SWITCH_LOC - _CART_BLEND_WIDTH)) / (2.0 * _CART_BLEND_WIDTH)
    blend = float(np.clip(raw, 0.0, 1.0))
    blend = blend**2 * (3.0 - 2.0 * blend)
    action = (1.0 - blend) * energy_action + blend * pd_action
    brake = -_CART_FORCE if pos_vel > 0.0 else _CART_FORCE
    brake_on = abs(pos_vel) > _CART_BRAKE_VEL and abs(pos) > _CART_BRAKE_POS
    if brake_on:
        action = brake
    return np.array([np.clip(action, -_CART_FORCE, _CART_FORCE)], dtype=np.float64)


def _two_tank_nominal(x: np.ndarray) -> np.ndarray:
    h1, h2 = float(x[0]), float(x[1])
    tau1, k1, k2, k3, setpoint = 18.4, 1.3, 1.0, 0.2, 0.4
    p, d = _TANK_P, _TANK_D
    value = (
        1.0
        / (1.0 + d * k1 / tau1)
        * (
            -p * (h1 - setpoint)
            + d * h1 / tau1
            - p * (h2 - setpoint)
            - d * (-h1 + k2 * h1 + k3 * h2**2)
        )
    )
    value = min(value, _TANK_FB_UMAX)
    return np.array([np.clip(value, 0.0, 1.0)], dtype=np.float64)


def _robot_nominal(o: np.ndarray) -> np.ndarray:
    delta = np.asarray(o[4:6], dtype=np.float64) - np.asarray(o[0:2], dtype=np.float64)
    heading = math.atan2(float(o[3]), float(o[2]))
    desired = (
        heading
        if float(np.linalg.norm(delta)) < 1e-8
        else math.atan2(float(delta[1]), float(delta[0]))
    )
    return np.array(
        [np.clip(angle_normalize(desired - heading), -math.pi, math.pi)], dtype=np.float64
    )


def _omnibot_nominal(x: np.ndarray) -> np.ndarray:
    return np.clip(-0.5 * np.asarray(x, dtype=np.float64), -10.0, 10.0)


def _lander_nominal(x: np.ndarray) -> np.ndarray:
    state = np.asarray(x, dtype=np.float64).copy()
    theta = angle_normalize(float(state[2]))
    state[2] = theta
    kp_a, kd_a = _LANDER_NOM_ANGLE_PD
    kp_x, kd_x = _LANDER_NOM_X_PD
    fx = -(
        theta * kp_a
        + float(state[5]) * kd_a
        - math.cos(theta) ** 2 * (float(state[0]) * kp_x + float(state[3]) * kd_x)
    )
    kp_h, kd_h = _LANDER_ANGLE_PD_HIGH
    fx_high = fx - (theta * (kp_h - kp_a) + float(state[5]) * (kd_h - kd_a))
    if float(state[1]) - 1.0 > _LANDER_SCHED_HEIGHT:
        fx = fx_high
    vy_ref = -(_LANDER_V_LAND + _LANDER_V_DESC_GAIN * max(float(state[1]) - 2.0, 0.0))
    cos_t = math.cos(theta)
    ft = (
        10.0 * (1.625 + _LANDER_K_VY * (vy_ref - float(state[4]))) / max(cos_t, 0.3)
        if cos_t > 0.3
        else 0.0
    )
    ft = float(np.clip(ft, 0.0, _LANDER_UMAX_T))
    return np.array(
        [np.clip(fx, -30.0, 30.0), ft],
        dtype=np.float64,
    )


def _auv_nominal(o: np.ndarray) -> np.ndarray:
    x_pos, y_pos, cos_t, sin_t, vx, vy = (float(value) for value in o[:6])
    fy = 0.5 * 1.0 + _AUV_KP_Y * (4.0 + _AUV_Y_MARGIN - y_pos) - _AUV_KD_Y * vy
    if y_pos > _AUV_X_GATE_Y:
        fx = -_AUV_KP_X * x_pos - _AUV_KD_X * vx
    else:
        fx = -_AUV_KD_X * vx
    f_long = float(np.clip(cos_t * fx + sin_t * fy, -1.0, 1.0))
    f_lat = float(np.clip(-sin_t * fx + cos_t * fy, -0.5, 0.5))
    return np.array([f_long, f_lat], dtype=np.float64)


def nominal_action(benchmark: Benchmark, state: np.ndarray, observation: np.ndarray) -> np.ndarray:
    """Nominal control action of the CALF suite for ``benchmark``, clipped to its bounds."""
    x = np.asarray(state, dtype=np.float64)
    o = np.asarray(observation, dtype=np.float64)
    name = benchmark.name
    if name == "pendulum":
        action = _pendulum_nominal(x)
    elif name == "cartpole":
        action = _cartpole_nominal(o)
    elif name == "two_tank":
        action = _two_tank_nominal(x)
    elif name == "three_wheeled_robot":
        action = _robot_nominal(o)
    elif name == "omnibot":
        action = _omnibot_nominal(x)
    elif name == "lunar_lander":
        action = _lander_nominal(x)
    elif name == "auv":
        action = _auv_nominal(o)
    else:
        raise KeyError(f"unknown benchmark {name!r}")
    return benchmark.clip_action(action)


def goal_distance(benchmark: Benchmark, state: np.ndarray, observation: np.ndarray) -> float:
    """CALF goal distance ``d(x)`` of the benchmark (zero in the goal set)."""
    x = np.asarray(state, dtype=np.float64)
    o = np.asarray(observation, dtype=np.float64)
    name = benchmark.name
    if name == "pendulum":
        err = max(abs(angle_normalize(float(x[0]))) / 0.1, abs(float(x[1])) / 0.5)
        return max(err - 1.0, 0.0) * 0.1
    if name == "cartpole":
        target = np.array([0.0, 0.0, 1.0, 0.0, 0.0])
        tolerance = np.array([0.3, 0.3, 0.05, 0.05, 0.05])
        err = float(np.max(np.abs(o - target) / tolerance))
        return max(err - 1.0, 0.0)
    if name == "two_tank":
        err = max(abs(float(x[0]) - 0.4), abs(float(x[1]) - 0.4))
        return max(err - 0.05, 0.0)
    if name == "three_wheeled_robot":
        return max(float(np.linalg.norm(x[:2] - np.array([0.0, 0.5]))) - 0.05, 0.0)
    if name == "omnibot":
        return max(float(np.linalg.norm(x)) - 0.2, 0.0)
    if name == "lunar_lander":
        down = max(-float(x[4]), 0.0)
        brake = down**2 / (2.0 * 0.7)
        return max(float(x[1]) - 1.0 - 0.5 * down - brake, 0.0)
    if name == "auv":
        return math.hypot(max(abs(float(x[0])) - 0.4, 0.0), max(4.0 - float(x[1]), 0.0))
    raise KeyError(f"unknown benchmark {name!r}")


def in_fallback_region(benchmark: Benchmark, state: np.ndarray, observation: np.ndarray) -> bool:
    """Whether ``state`` belongs to the fallback set ``S_0`` of the CALF preset."""
    name = benchmark.name
    x = np.asarray(state, dtype=np.float64)
    if name == "three_wheeled_robot":
        return bool(benchmark.goal(x))
    radius = _S0_RADIUS.get(name, 0.0)
    if radius <= 0.0:
        return False
    if name == "lunar_lander":
        inside = goal_distance(benchmark, x, observation) <= radius
        if abs(angle_normalize(float(x[2]))) > 1.5:
            inside = True
        if abs(float(x[5])) > 2.0:
            inside = True
        if float(x[4]) > 1.5:
            inside = True
        return bool(inside)
    inside = goal_distance(benchmark, x, observation) <= radius
    if name == "two_tank":
        inside = inside or bool(np.any(x >= 0.45))
    return bool(inside)


def q_upper(benchmark: Benchmark) -> float:
    """Ceiling ``Q_bar`` of the score: the one-time catch reward of the robot, else zero."""
    if benchmark.name == "three_wheeled_robot":
        return 50.0
    return 0.0


def evaluate_nominal(
    benchmark: Benchmark, *, episodes: int = 500, seed: int = 12345
) -> tuple[float, float]:
    """Mean return and success share of the nominal policy alone on fresh episodes.

    The episodes use the benchmark initial-state distribution with seeds
    ``seed, ..., seed + episodes - 1`` and the deterministic nominal action.
    """
    returns: list[float] = []
    successes: list[float] = []
    for index in range(episodes):
        rng = np.random.default_rng(seed + index)
        state = benchmark.sample_initial_state(rng)
        total = 0.0
        success = False
        for _ in range(benchmark.max_episode_steps):
            observation = benchmark.observe(state)
            action = nominal_action(benchmark, state, observation)
            next_state = benchmark.integrate(state, action)
            reward, terminated, success = benchmark.reward(state, action, next_state)
            total += float(reward)
            state = next_state
            if terminated:
                break
        returns.append(total)
        successes.append(float(success))
    return float(np.mean(returns)), float(np.mean(successes))


@lru_cache(maxsize=None)
def nominal_statistics(
    benchmark: str, *, episodes: int = 500, seed: int = 12345
) -> tuple[float, float]:
    """Cached nominal-policy return and goal-reaching rate for ``benchmark`` by name."""
    from examples.rl.benchmarks import make_benchmark

    return evaluate_nominal(make_benchmark(benchmark), episodes=episodes, seed=seed)


__all__ = [
    "evaluate_nominal",
    "goal_distance",
    "in_fallback_region",
    "nominal_action",
    "nominal_statistics",
    "q_upper",
]
