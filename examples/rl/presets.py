"""Per-benchmark presets of the RL examples.

One readable table for every algorithm: the budget, the default seed and the
hyperparameter overrides that produced the saved run in
``docs/assets/examples/rl_benchmarks/runs``.  ``--benchmark NAME`` selects the
row and the command line still overrides every field.  A command with the
benchmark name and the seed reproduces the saved run; running a script with no
flags keeps the short smoke run.

The CALF task constants (``horizon``, ``nu``, ``kappa_low``, ``kappa_up`` and
``q_upper``) are the fixed parameters of the Critic Monotone Envelope paper
(``code/calf_envelope/presets.py``, ``configs/FN8_*.json`` and
``artifacts/tables/appendix_tasks.tex`` of aidagroup/calf-envelope).  They do
not depend on the learner; the CALF runs use the TD3 values of ``kappa_up``.
"""

from __future__ import annotations

from dataclasses import replace
from typing import Any, TypeVar

T = TypeVar("T")

# --- CALF task constants of the paper -----------------------------------------
CALF_TASKS: dict[str, dict[str, Any]] = {
    "pendulum": dict(
        horizon=1000,
        nu=0.15583881735801697,
        kappa_low=(0.5335, 2.0),
        kappa_up=(1068.0, 0.5),
        q_upper=0.0,
    ),
    "cartpole": dict(
        horizon=172,
        nu=0.19898220896720886,
        kappa_low=(7.253e-06, 2.0),
        kappa_up=(672.5, 0.5),
        q_upper=0.0,
    ),
    "two_tank": dict(
        horizon=540,
        nu=0.01979532465338707,
        kappa_low=(1.439, 2.0),
        kappa_up=(65.72, 0.5),
        q_upper=0.0,
    ),
    "three_wheeled_robot": dict(
        horizon=1000,
        nu=0.01,
        kappa_low=(0.08767, 2.0),
        kappa_up=(542.8, 0.5),
        q_upper=50.0,
    ),
    "omnibot": dict(
        horizon=700,
        nu=0.021598931401968002,
        kappa_low=(0.01541, 2.0),
        kappa_up=(87.97, 0.5),
        q_upper=0.0,
    ),
    "lunar_lander": dict(
        horizon=320,
        nu=0.5971397161483765,
        kappa_low=(0.04001, 2.0),
        kappa_up=(249.5, 0.5),
        q_upper=0.0,
    ),
    "auv": dict(
        horizon=881,
        nu=0.08055830001831055,
        kappa_low=(0.2495, 2.0),
        kappa_up=(865.5, 0.5),
        q_upper=0.0,
    ),
}

# --- training presets ----------------------------------------------------------
# ``config`` holds overrides of the algorithm's Config dataclass (and, for CALF,
# of the task constants above; the run may still override them by flags).
PRESETS: dict[str, dict[str, dict[str, Any]]] = {
    "td3": {
        "pendulum": dict(total_steps=200_000, seed=1, config=dict(learning_starts=5_000)),
        **{
            benchmark: dict(
                total_steps=1_500_000,
                seed=1,
                config=dict(learning_starts=25_000),
            )
            for benchmark in (
                "cartpole",
                "two_tank",
                "three_wheeled_robot",
                "omnibot",
                "lunar_lander",
                "auv",
            )
        },
    },
    "sac": {
        "pendulum": dict(total_steps=1_500_000, seed=1, config=dict(learning_starts=5_000)),
        "cartpole": dict(
            total_steps=200_000,
            seed=1,
            config=dict(learning_starts=5_000, autotune=True),
        ),
        "two_tank": dict(total_steps=1_500_000, seed=1, config=dict(learning_starts=5_000)),
        "three_wheeled_robot": dict(
            total_steps=400_000,
            seed=2,
            config=dict(learning_starts=5_000, alpha=0.05, log_prob_action_scale=False),
        ),
        "omnibot": dict(
            total_steps=100_000,
            seed=1,
            config=dict(learning_starts=5_000, autotune=True, log_prob_action_scale=False),
        ),
        "lunar_lander": dict(total_steps=1_500_000, seed=1, config=dict(learning_starts=5_000)),
        "auv": dict(total_steps=1_500_000, seed=2, config=dict(learning_starts=5_000)),
    },
    "ppo": {
        "pendulum": dict(total_steps=1_000_000, seed=1, config=dict(num_minibatches=64)),
        "cartpole": dict(total_steps=1_000_000, seed=1, config=dict(gamma=0.95)),
        "two_tank": dict(total_steps=5_000_000, seed=1, config={}),
        "three_wheeled_robot": dict(total_steps=5_000_000, seed=10, config={}),
        "omnibot": dict(total_steps=300_000, seed=1, config={}),
        "lunar_lander": dict(total_steps=5_000_000, seed=1, config={}),
        "auv": dict(total_steps=5_000_000, seed=2, config={}),
    },
    "td3_jax": {
        benchmark: dict(total_steps=100_000, seed=1, config=dict(learning_starts=5_000))
        for benchmark in (
            "pendulum",
            "cartpole",
            "two_tank",
            "three_wheeled_robot",
            "omnibot",
            "lunar_lander",
            "auv",
        )
    },
    "calf": {
        benchmark: dict(
            total_steps=1_500_000,
            seed=1,
            config=dict(learning_starts=25_000, **task),
        )
        for benchmark, task in CALF_TASKS.items()
    },
}


def preset_config(algorithm: str, benchmark: str, config: T) -> T:
    """Return ``config`` with the per-benchmark preset overrides applied."""
    preset = PRESETS[algorithm][benchmark]
    return replace(config, **preset["config"])


def flag_supplied(argv: list[str], field: str) -> bool:
    """Whether a tyro flag for ``field`` appears in ``argv`` (also ``--flag=value``)."""
    flag = "--" + field.replace("_", "-")
    no_flag = "--no-" + field.replace("_", "-")
    for arg in argv:
        if arg in (flag, no_flag) or arg.startswith(flag + "="):
            return True
    return False


def resolve_run(
    algorithm: str,
    benchmark: str,
    options: Any,
    argv: list[str],
    config: T,
) -> tuple[int, int, T]:
    """Apply the benchmark preset and let explicit command-line flags win."""
    preset = PRESETS[algorithm].get(benchmark)
    if preset is None:
        return options.seed, options.total_steps, config
    seed = options.seed if flag_supplied(argv, "seed") else preset["seed"]
    total_steps = (
        options.total_steps if flag_supplied(argv, "total-steps") else preset["total_steps"]
    )
    updates = {
        key: value for key, value in preset["config"].items() if not flag_supplied(argv, key)
    }
    return seed, total_steps, replace(config, **updates)


__all__ = ["CALF_TASKS", "PRESETS", "flag_supplied", "preset_config", "resolve_run"]
