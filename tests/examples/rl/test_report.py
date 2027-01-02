"""Tests of the JSON log and the results table of the RL report."""

from __future__ import annotations

import json
from pathlib import Path

from examples.rl import report
from examples.rl.common.environment import EpisodeRecord
from examples.rl.common.training import TrainingResult, load_result

RUN = TrainingResult(
    algorithm="TD3",
    benchmark="pendulum",
    seed=1,
    total_steps=100,
    wall_time=2.0,
    episodes=[
        EpisodeRecord(index=0, tick=100, length=100, episode_return=-10.0, success=False),
    ],
    learning_starts=20,
)


def test_run_roundtrip_and_table(tmp_path: Path) -> None:
    path = tmp_path / "run.json"
    RUN.save(path)
    payload = json.loads(path.read_text())
    assert payload["learning_starts"] == 20
    assert "rollout" not in payload
    loaded = load_result(path)
    assert loaded == RUN
    table = report.table({("pendulum", "TD3"): RUN})
    assert (
        "| Pendulum | TD3 (tuned) | 100 | 1 | -10.0 | -10.0 | 0.0 | 2 | 50 | -10.0 | 0.00 | - |"
        in table
    )


def test_load_result_accepts_old_payload_without_learning_starts(tmp_path: Path) -> None:
    path = tmp_path / "old.json"
    path.write_text(
        json.dumps(
            {
                "algorithm": "SAC",
                "benchmark": "pendulum",
                "seed": 1,
                "total_steps": 10,
                "wall_time": 1.0,
                "episodes": [],
            }
        )
    )
    loaded = load_result(path)
    assert loaded.learning_starts is None
    assert loaded.rollout is None
