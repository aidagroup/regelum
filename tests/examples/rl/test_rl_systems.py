"""Smoke tests of the RL example systems: compile status, phase paths, short runs."""

from __future__ import annotations

from collections.abc import Callable

import numpy as np
import pytest

torch = pytest.importorskip("torch")

import regelum as rg  # noqa: E402
from examples.rl import ppo, sac, td3  # noqa: E402
from examples.rl.benchmarks import BENCHMARKS  # noqa: E402
from examples.rl.common.environment import Episode, EpisodeLog, Plant  # noqa: E402
from examples.rl.common.evaluation import evaluate  # noqa: E402
from examples.rl.common.replay import ReplayBuffer  # noqa: E402

Builder = Callable[[str], rg.PhasedReactiveSystem]


def _td3(benchmark: str) -> rg.PhasedReactiveSystem:
    config = td3.TD3Config(buffer_size=2_000, batch_size=16, learning_starts=20)
    return td3.build_system(benchmark, seed=3, config=config)


def _sac(benchmark: str) -> rg.PhasedReactiveSystem:
    config = sac.SACConfig(buffer_size=2_000, batch_size=16, learning_starts=20)
    return sac.build_system(benchmark, seed=3, config=config)


def _ppo(benchmark: str) -> rg.PhasedReactiveSystem:
    config = ppo.PPOConfig(total_timesteps=64, num_steps=16, num_minibatches=4, update_epochs=3)
    return ppo.build_system(benchmark, seed=3, config=config)


BUILDERS: dict[str, Builder] = {"td3": _td3, "sac": _sac, "ppo": _ppo}


def _phase_path(records: tuple[rg.StepRecord, ...]) -> list[str]:
    path: list[str] = []
    for record in records:
        if not path or path[-1] != record.phase:
            path.append(record.phase)
    return path


@pytest.mark.parametrize("benchmark", sorted(BENCHMARKS))
@pytest.mark.parametrize("algorithm", sorted(BUILDERS))
def test_system_compiles_verified_and_runs(algorithm: str, benchmark: str) -> None:
    system = BUILDERS[algorithm](benchmark)
    report = system.compile_report
    assert report.ok
    assert report.verified, report.summary()

    system.run(60)
    snapshot = system.snapshot()
    assert np.all(np.isfinite(snapshot["Plant.state"]))
    assert np.all(np.isfinite(snapshot["Plant.observation"]))
    assert np.isfinite(snapshot["Task.reward"])
    assert system.history == ()


def test_td3_phase_paths() -> None:
    system = _td3("pendulum")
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


def test_sac_phase_paths() -> None:
    system = _sac("pendulum")
    system.run(19)
    paths = [_phase_path(system.step()) for _ in range(2)]
    head = ["act", "step", "judge", "store", "learn"]
    policy = ["improve_0", "temper_0", "improve_1", "temper_1"]
    assert paths == [[*head, "targets", "log"], [*head, *policy, "targets", "log"]]


def test_ppo_update_runs_once_per_rollout() -> None:
    system = _ppo("pendulum")
    collecting = ["observe", "act", "step", "judge", "collect", "log"]
    for _ in range(16):
        assert _phase_path(system.step()) == collecting
    update = ["observe", "advantage", "epoch_0", "epoch_1", "epoch_2", *collecting[1:]]
    assert _phase_path(system.step()) == update
    assert _phase_path(system.step()) == collecting


def test_episode_boundary_resets_the_plant() -> None:
    benchmark = BENCHMARKS["pendulum"]()
    system = _td3("pendulum")
    paths = [_phase_path(system.step()) for _ in range(benchmark.max_episode_steps + 5)]
    ended = [index for index, path in enumerate(paths) if path[-2:] == ["reset", "rearm"]]
    assert ended, "an episode ends within the time limit"
    first = ended[0]
    assert first + 1 <= benchmark.max_episode_steps
    assert all("reset" not in path for path in paths[:first])

    episodes = system.read(EpisodeLog.State.episodes)
    assert episodes[0].length == first + 1
    assert episodes[0].tick == first
    assert system.read(Episode.State.index) == len(episodes)
    assert not system.read(Episode.State.done)
    assert np.all(np.isfinite(system.read(Plant.State.state)))


def test_td3_learning_changes_the_actor() -> None:
    system = _td3("pendulum")
    actor = system.read(td3.PolicyLearner.State.actor)
    before = [param.detach().clone() for param in actor.parameters()]
    system.run(40)
    after = list(actor.parameters())
    assert any(not torch.equal(a, b) for a, b in zip(before, after, strict=True))
    assert system.read(td3.QLearner.State.updates) == 21


@pytest.mark.parametrize("algorithm", sorted(BUILDERS))
def test_greedy_evaluation_returns_a_state_trajectory(algorithm: str) -> None:
    system = BUILDERS[algorithm]("pendulum")
    system.run(20)
    algorithm_name = {"td3": "TD3", "sac": "SAC", "ppo": "PPO"}[algorithm]
    rollout = evaluate(system, "pendulum", algorithm_name, seed=0)
    assert len(rollout.states) == rollout.length + 1
    assert rollout.length <= BENCHMARKS["pendulum"]().max_episode_steps
    assert all(len(state) == 2 for state in rollout.states)
    assert np.all(np.isfinite(np.asarray(rollout.states)))
    assert np.isfinite(rollout.total_return)
    again = evaluate(system, "pendulum", algorithm_name, seed=0)
    assert again == rollout
