"""Tests of the JAX TD3 example: compile status, phase paths, short run, imports."""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

jax = pytest.importorskip("jax")
pytest.importorskip("flax")
pytest.importorskip("optax")

import regelum as rg  # noqa: E402
from examples.rl import td3_jax  # noqa: E402
from examples.rl.common.environment import EpisodeLog, Plant, Task  # noqa: E402
from examples.rl.common.evaluation import evaluate  # noqa: E402
from examples.rl.common.replay import ReplayBuffer  # noqa: E402

ROOT = Path(__file__).resolve().parents[3]


def _td3_jax(benchmark: str) -> rg.PhasedReactiveSystem:
    config = td3_jax.TD3Config(buffer_size=2_000, batch_size=16, learning_starts=20)
    return td3_jax.build_system(benchmark, seed=3, config=config)


def _phase_path(records: tuple[rg.StepRecord, ...]) -> list[str]:
    path: list[str] = []
    for record in records:
        if not path or path[-1] != record.phase:
            path.append(record.phase)
    return path


def _assert_finite(tree: object, what: str) -> None:
    for leaf in jax.tree_util.tree_leaves(tree):
        array = np.asarray(leaf)
        assert np.all(np.isfinite(array)), f"{what} has a non-finite value"


def test_system_compiles_verified_and_runs() -> None:
    system = _td3_jax("pendulum")
    report = system.compile_report
    assert report.ok
    assert report.verified, report.summary()

    system.run(60)
    snapshot = system.snapshot()
    assert np.all(np.isfinite(snapshot["Plant.state"]))
    assert np.all(np.isfinite(snapshot["Plant.observation"]))
    assert np.isfinite(snapshot["Task.reward"])
    assert np.isfinite(snapshot["QLearner.loss"])
    assert np.isfinite(snapshot["PolicyLearner.loss"])
    assert system.history == ()


def test_td3_jax_phase_paths() -> None:
    system = _td3_jax("pendulum")
    warm_up = _phase_path(system.step())
    assert warm_up == ["act", "step", "judge", "store", "log"]

    system.run(18)
    assert not system.read(ReplayBuffer.State.warm)
    # The 20th transition makes the buffer warm; the actor follows every second critic step.
    paths = [_phase_path(system.step()) for _ in range(4)]
    critic_only = ["act", "step", "judge", "store", "learn", "log"]
    delayed = ["act", "step", "judge", "store", "learn", "improve", "log"]
    assert paths == [critic_only, delayed, critic_only, delayed]
    assert system.read(ReplayBuffer.State.warm)


def test_td3_jax_learning_changes_the_actor_and_keeps_state_finite() -> None:
    system = _td3_jax("pendulum")
    actor_state = system.read(td3_jax.PolicyLearner.State.actor)
    before = [np.array(leaf) for leaf in jax.tree_util.tree_leaves(actor_state.params)]

    system.run(40)
    assert system.read(td3_jax.QLearner.State.updates) == 21

    actor_state = system.read(td3_jax.PolicyLearner.State.actor)
    after = jax.tree_util.tree_leaves(actor_state.params)
    assert any(not np.array_equal(a, b) for a, b in zip(before, after, strict=True))

    critic = system.read(td3_jax.QLearner.State.critic)
    _assert_finite([state.params for state in critic], "critic")
    _assert_finite(system.read(td3_jax.QTarget.State.critic), "target critic")
    _assert_finite(actor_state.params, "actor")
    _assert_finite(system.read(td3_jax.PolicyTarget.State.actor), "target actor")
    _assert_finite(system.read(Plant.State.state), "plant state")
    _assert_finite(system.read(Plant.State.observation), "plant observation")
    assert np.isfinite(system.read(Task.State.reward))
    assert np.isfinite(system.read(td3_jax.QLearner.State.loss))
    assert np.isfinite(system.read(td3_jax.QLearner.State.q_value))
    assert np.isfinite(system.read(td3_jax.PolicyLearner.State.loss))
    assert system.read(EpisodeLog.State.episodes) == []


def test_import_does_not_import_torch() -> None:
    code = (
        "import sys\n"
        "import examples.rl.td3_jax\n"
        "assert 'torch' not in sys.modules, [m for m in sys.modules if 'torch' in m]\n"
        "assert 'examples.rl.td3' not in sys.modules\n"
        "print('ok')\n"
    )
    env = {**os.environ, "JAX_PLATFORMS": "cpu"}
    result = subprocess.run(
        [sys.executable, "-c", code],
        cwd=ROOT,
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 0, result.stderr
    assert result.stdout.strip() == "ok"


def test_td3_jax_greedy_evaluation() -> None:
    system = _td3_jax("pendulum")
    system.run(20)
    rollout = evaluate(system, "pendulum", "TD3-JAX", seed=0)
    assert len(rollout.states) == rollout.length + 1
    assert all(len(state) == 2 for state in rollout.states)
    assert np.all(np.isfinite(np.asarray(rollout.states)))
