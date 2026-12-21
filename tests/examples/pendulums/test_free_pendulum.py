from __future__ import annotations

from pathlib import Path

import pytest

from examples.free_pendulum import figures
from examples.free_pendulum.free_pendulum import Logger, build_system, run


def test_free_pendulum_example_runs_and_logs_samples() -> None:
    system = build_system()

    system.run(steps=5)

    samples = system.snapshot()["Logger.samples"]
    assert len(samples) == 5
    assert samples[-1][0] == pytest.approx(0.05)
    assert list(system.read(Logger.State.samples)) == samples


def test_free_pendulum_swings_toward_the_downward_equilibrium() -> None:
    system = build_system()
    samples = run(steps=200, system=system)

    assert system.compile_report.ok
    assert system.compile_report.verified
    assert len(samples) == 200
    assert abs(samples[-1][1]) < abs(samples[0][1])


def test_free_pendulum_writes_figure_graph_and_gif(tmp_path: Path) -> None:
    system = build_system()
    samples = run(steps=12, system=system)

    figures.save_all(system, samples, tmp_path)

    for name in (
        "free_pendulum.svg",
        "free_pendulum-dark.svg",
        "free_pendulum_graph.svg",
        "free_pendulum_graph-dark.svg",
        "free_pendulum.gif",
        "free_pendulum-dark.gif",
    ):
        path = tmp_path / name
        assert path.is_file()
        assert path.stat().st_size > 0
