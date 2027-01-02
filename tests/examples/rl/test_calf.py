"""Tests of the CALF-TD3 system and the ported nominal policies."""

from __future__ import annotations

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from examples.rl import calf, nominal  # noqa: E402
from examples.rl.benchmarks import BENCHMARKS, make_benchmark  # noqa: E402
from examples.rl.common.replay import ReplayBuffer  # noqa: E402
from examples.rl.presets import preset_config  # noqa: E402


def _calf(benchmark: str):
    config = preset_config(
        "calf",
        benchmark,
        calf.CALFConfig(buffer_size=2_000, batch_size=16, learning_starts=20),
    )
    return calf.build_system(benchmark, seed=3, config=config)


def _phase_path(records) -> list[str]:
    path: list[str] = []
    for record in records:
        if not path or path[-1] != record.phase:
            path.append(record.phase)
    return path


@pytest.mark.parametrize("benchmark", sorted(BENCHMARKS))
def test_calf_compiles_verified_and_runs(benchmark: str) -> None:
    system = _calf(benchmark)
    report = system.compile_report
    assert report.ok
    assert report.verified, report.summary()
    system.run(60)
    snapshot = system.snapshot()
    assert np.all(np.isfinite(snapshot["Plant.state"]))
    assert np.isfinite(snapshot["Task.reward"])
    assert system.read(replay_buffer_warm(system)) is not None
    assert system.read(calf.Gate.State.steps) == 60
    assert 0.0 <= (system.read(calf.Gate.State.nominal_steps) / snapshot_steps(system)) <= 1.0


def replay_buffer_warm(system):
    return ReplayBuffer.State.warm


def snapshot_steps(system) -> int:
    return int(system.read(calf.Gate.State.steps))


def test_calf_phase_path_branches_on_the_gate() -> None:
    system = _calf("pendulum")
    path = _phase_path(system.step())
    assert path[:3] == ["propose", "certify", "gate"]
    assert path[3] in ("learned", "nominal")
    assert path[4:7] == ["step", "judge", "store"]
    assert path[7] == "log"


@pytest.mark.parametrize("benchmark", sorted(BENCHMARKS))
def test_nominal_policy_reaches_the_goal(benchmark: str) -> None:
    benchmark_object = make_benchmark(benchmark)
    rng = np.random.default_rng(7)
    state = benchmark_object.sample_initial_state(rng)
    success = False
    for _ in range(benchmark_object.max_episode_steps):
        observation = benchmark_object.observe(state)
        action = nominal.nominal_action(benchmark_object, state, observation)
        assert action.shape == (benchmark_object.action_dim,)
        assert np.all(action >= benchmark_object.action_low - 1e-9)
        assert np.all(action <= benchmark_object.action_high + 1e-9)
        next_state = benchmark_object.integrate(state, action)
        _, terminated, success = benchmark_object.reward(state, action, next_state)
        state = next_state
        if terminated:
            break
    assert success


def test_calf_envelope_rollout_is_finite() -> None:
    system = _calf("pendulum")
    system.run(60)
    rollout, share = calf.evaluate_envelope(system, "pendulum", seed=0)
    assert len(rollout.states) == rollout.length + 1
    assert np.all(np.isfinite(np.asarray(rollout.states)))
    assert 0.0 <= share <= 1.0
