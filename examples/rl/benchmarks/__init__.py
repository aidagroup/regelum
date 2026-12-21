"""Benchmark control problems of the CALF papers, in plain numpy."""

from __future__ import annotations

from collections.abc import Callable

from examples.rl.benchmarks.auv import AUV
from examples.rl.benchmarks.base import Benchmark
from examples.rl.benchmarks.cartpole import CartPoleSwingUp
from examples.rl.benchmarks.lunar_lander import LunarLander
from examples.rl.benchmarks.omnibot import Omnibot
from examples.rl.benchmarks.pendulum import PendulumSwingUp
from examples.rl.benchmarks.three_wheeled_robot import RobotNavigation
from examples.rl.benchmarks.two_tank import TwoTank

BENCHMARKS: dict[str, Callable[[], Benchmark]] = {
    "pendulum": PendulumSwingUp,
    "cartpole": CartPoleSwingUp,
    "two_tank": TwoTank,
    "three_wheeled_robot": RobotNavigation,
    "omnibot": Omnibot,
    "lunar_lander": LunarLander,
    "auv": AUV,
}


def make_benchmark(name: str) -> Benchmark:
    """Return the benchmark registered under ``name``."""
    try:
        return BENCHMARKS[name]()
    except KeyError as exc:
        raise KeyError(f"unknown benchmark {name!r}; available: {sorted(BENCHMARKS)}") from exc


__all__ = ["BENCHMARKS", "Benchmark", "make_benchmark"]
