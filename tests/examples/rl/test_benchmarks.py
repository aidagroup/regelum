"""Tests of the numpy benchmark ports: dimensions, states, goals, failures, physics."""

from __future__ import annotations

import math

import numpy as np
import pytest

from examples.rl.benchmarks import BENCHMARKS, make_benchmark

INITIAL_CHECKS = {
    "pendulum": lambda x: abs(x[0]) <= math.pi and abs(x[1]) <= 1.0,
    "cartpole": lambda x: (
        abs(x[0]) <= 1.0 and abs(x[1]) <= 1.0 and 0.0 <= x[2] <= 2.0 * math.pi and abs(x[3]) <= 1.0
    ),
    "two_tank": lambda x: 0.0 <= x[0] <= 0.1 and 0.0 <= x[1] <= 0.1,
    "omnibot": lambda x: abs(x[0]) <= 10.0 and abs(x[1]) <= 10.0,
    "lunar_lander": lambda x: (
        -5.0 <= x[0] <= 5.0
        and 2.0 <= x[1] <= 6.0
        and -2.0 * math.pi / 3.0 <= x[2] <= 2.0 * math.pi / 3.0
        and np.allclose(x[3:], 0.0)
    ),
    "auv": lambda x: (
        -1.25 <= x[0] <= 1.25
        and 0.0 <= x[1] <= 4.0 / 3.0
        and 9.0 * math.pi / 20.0 <= x[2] <= 11.0 * math.pi / 20.0
        and np.all(np.abs(x[3:]) <= 0.2)
    ),
    "three_wheeled_robot": lambda x: (
        0.7 <= x[0] <= 0.9
        and 0.1 <= x[1] <= 0.9
        and x[2] == pytest.approx(math.pi)
        and 0.15 <= x[3] <= 0.85
        and 0.05 <= x[4] <= 0.95
        and x[5] == pytest.approx(0.05)
        and np.linalg.norm(x[6:8]) == pytest.approx(0.12, rel=1e-6)
        and 0.0 <= x[8] < 2.0**31
        and x[8] == int(x[8])
        and x[9] == 0.0
        and math.hypot(x[3] - x[0], x[4] - x[1]) >= 0.05
    ),
}

GOAL_STATES = {
    "pendulum": np.array([0.0, 0.0]),
    "cartpole": np.array([0.0, 0.0, 0.0, 0.0]),
    "two_tank": np.array([0.4, 0.4]),
    "omnibot": np.array([0.0, 0.0]),
    "lunar_lander": np.array([0.0, 0.5, 0.0, 0.0, 0.0, 0.0]),
    "auv": np.array([0.0, 4.0, 0.0, 0.0, 0.0, 0.0]),
    "three_wheeled_robot": np.array([0.0, 0.5, 0.0, 0.5, 0.5, 0.05, 0.12, 0.0, 1234.0, 0.0]),
}

OUTSIDE_STATES = {
    "two_tank": np.array([0.6, 0.4]),
    "omnibot": np.array([21.0, 0.0]),
    "lunar_lander": np.array([11.0, 5.0, 0.0, 0.0, 0.0, 0.0]),
}

DYNAMICS_REGRESSIONS = {
    "pendulum": [
        ([0.7, -0.4], [0.05], [-0.4, 38.52943042]),
        ([2.1, 1.3], [-0.1], [1.3, 16.89203639]),
    ],
    "cartpole": [
        ([0.1, -0.2, 0.3, -0.4], [2.5], [-0.2, 2.22466991, -0.4, 1.15618453]),
        ([-0.7, 0.4, 2.4, 0.8], [-7.5], [0.4, -6.71466062, 0.8, 2.50228594]),
    ],
    "two_tank": [
        ([0.3, 0.5], [0.4], [0.01195652, -0.00614754]),
        ([0.1, 0.2], [0.8], [0.05108696, -0.00377049]),
    ],
    "omnibot": [
        ([1.5, -2.0], [3.0, -1.0], [3.0, -1.0]),
        ([-4.0, 2.5], [-6.0, 5.0], [-6.0, 5.0]),
    ],
    "lunar_lander": [
        (
            [0.5, 3.0, 0.2, -0.3, -1.2, 0.4],
            [4.0, 10.0],
            [-0.3, -1.2, 0.4, 0.1933573, -0.56546569, 5.33333333],
        ),
        (
            [2.0, 0.5, 0.6, 0.7, -0.4, -0.8],
            [-8.0, 5.0],
            [-1.11198247, 0.20855451, 0.8, 0.12757206, -0.94480422, 0.21181318],
        ),
    ],
    "auv": [
        (
            [0.3, 1.5, 0.4, -0.2, 0.5, -0.3],
            [0.6, -0.25],
            [-0.2, 0.5, -0.3, 0.65537635, -0.51007716, -0.5],
        ),
        (
            [-1.0, 3.0, 1.2, 0.4, -0.6, 0.5],
            [-0.4, 0.3],
            [0.4, -0.6, 0.5, -0.43897703, -0.742475, 0.6],
        ),
    ],
    "three_wheeled_robot": [
        (
            [0.2, 0.8, 0.5, 0.5, 0.5, 0.05, 0.08, -0.06, 1234.0, 7.0],
            [0.7],
            [0.13163738, 0.07191383, 0.7, 0.08, -0.06, 0.0, 0.0, 0.0, 0.0, 0.0],
        ),
        (
            [0.9, 0.1, -1.2, 0.2, 0.7, 0.05, -0.05, 0.1, 99.0, 0.0],
            [-1.5],
            [0.05435366, -0.13980586, -1.5, -0.05, 0.1, 0.0, 0.0, 0.0, 0.0, 0.0],
        ),
    ],
}


def test_registry_is_complete() -> None:
    assert sorted(BENCHMARKS) == sorted(
        [
            "pendulum",
            "cartpole",
            "two_tank",
            "three_wheeled_robot",
            "omnibot",
            "lunar_lander",
            "auv",
        ]
    )
    with pytest.raises(KeyError):
        make_benchmark("no-such-benchmark")


@pytest.mark.parametrize("name", sorted(BENCHMARKS))
def test_dimensions_and_initial_states(name: str) -> None:
    benchmark = BENCHMARKS[name]()
    rng = np.random.default_rng(0)
    x0 = benchmark.sample_initial_state(rng)
    assert x0.shape == (benchmark.state_dim,)
    assert np.all(np.isfinite(x0))
    assert INITIAL_CHECKS[name](x0)
    for _ in range(50):
        initial = benchmark.sample_initial_state(rng)
        assert INITIAL_CHECKS[name](initial)

    assert benchmark.action_low.shape == (benchmark.action_dim,)
    assert benchmark.action_high.shape == (benchmark.action_dim,)
    assert np.all(benchmark.action_low < benchmark.action_high)
    observation = benchmark.observe(x0)
    assert observation.shape == (benchmark.observation_dim,)
    assert np.all(np.isfinite(observation))
    u = 0.5 * (benchmark.action_low + benchmark.action_high)
    derivative = benchmark.dynamics(x0, u)
    assert derivative.shape == (benchmark.state_dim,)
    assert np.all(np.isfinite(derivative))


@pytest.mark.parametrize("name", sorted(BENCHMARKS))
def test_integrate_and_reward_stay_finite_over_200_steps(name: str) -> None:
    benchmark = BENCHMARKS[name]()
    rng = np.random.default_rng(1)
    x = benchmark.sample_initial_state(rng)
    for _ in range(200):
        u = rng.uniform(benchmark.action_low, benchmark.action_high)
        x_next = benchmark.integrate(x, u)
        assert x_next.shape == (benchmark.state_dim,)
        assert np.all(np.isfinite(x_next))
        value, terminated, success = benchmark.reward(x, u, x_next)
        assert isinstance(value, float)
        assert math.isfinite(value)
        assert isinstance(terminated, bool)
        assert isinstance(success, bool)
        x = x_next


@pytest.mark.parametrize("name", sorted(BENCHMARKS))
def test_goal_state_gives_success(name: str) -> None:
    benchmark = BENCHMARKS[name]()
    goal_state = GOAL_STATES[name]
    assert goal_state.shape == (benchmark.state_dim,)
    assert benchmark.goal(goal_state)
    assert not benchmark.failure(goal_state)
    action = 0.5 * (benchmark.action_low + benchmark.action_high)
    value, terminated, success = benchmark.reward(goal_state, action, goal_state)
    assert isinstance(value, float) and math.isfinite(value)
    assert terminated is True
    assert success is True


@pytest.mark.parametrize("name", sorted(BENCHMARKS))
def test_failure_states(name: str) -> None:
    benchmark = BENCHMARKS[name]()
    outside = OUTSIDE_STATES.get(name)
    if outside is None:
        state = GOAL_STATES[name].copy()
        state[0] = state[0] + 1e3
        assert not benchmark.failure(state)
        action = 0.5 * (benchmark.action_low + benchmark.action_high)
        _, terminated, success = benchmark.reward(state, action, state)
        assert terminated is False
        assert success is False
        return
    assert benchmark.failure(outside)
    assert not benchmark.goal(outside)
    action = 0.5 * (benchmark.action_low + benchmark.action_high)
    _, terminated, success = benchmark.reward(outside, action, outside)
    assert terminated is True
    assert success is False


def test_lunar_lander_crash_in_workspace_is_failure() -> None:
    benchmark = make_benchmark("lunar_lander")
    crash = np.array([0.0, -0.5, 0.0, 0.0, 0.0, 0.0])
    assert not benchmark.goal(crash)
    assert benchmark.failure(crash)
    action = 0.5 * (benchmark.action_low + benchmark.action_high)
    _, terminated, success = benchmark.reward(crash, action, crash)
    assert terminated is True
    assert success is False


@pytest.mark.parametrize("name", sorted(BENCHMARKS))
def test_dynamics_regression_values(name: str) -> None:
    benchmark = BENCHMARKS[name]()
    for x, u, expected in DYNAMICS_REGRESSIONS[name]:
        derivative = benchmark.dynamics(
            np.array(x, dtype=np.float64), np.array(u, dtype=np.float64)
        )
        np.testing.assert_allclose(derivative, np.array(expected), rtol=1e-6, atol=1e-7)
