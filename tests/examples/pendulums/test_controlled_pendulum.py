from __future__ import annotations

from pathlib import Path

from examples.controlled_pendulum import figures
from examples.controlled_pendulum.controlled_pendulum import build_system, run


def test_controlled_pendulum_example_runs() -> None:
    system = build_system()
    samples = run(steps=5, system=system)

    assert system.compile_report.ok
    assert system.compile_report.verified
    assert len(samples) == 5
    assert abs(samples[-1][3]) <= 4.0


def test_controlled_pendulum_stabilizes_the_upright_position() -> None:
    samples = run(steps=700)

    assert abs(samples[-1][1]) < 0.05
    assert abs(samples[-1][2]) < 0.05
    assert max(abs(sample[3]) for sample in samples) <= 4.0


def test_controlled_pendulum_writes_figure_graph_and_gif(tmp_path: Path) -> None:
    system = build_system()
    samples = run(steps=12, system=system)

    figures.save_all(system, samples, tmp_path)

    for name in (
        "controlled_pendulum.svg",
        "controlled_pendulum-dark.svg",
        "controlled_pendulum_graph.svg",
        "controlled_pendulum_graph-dark.svg",
        "controlled_pendulum.gif",
        "controlled_pendulum-dark.gif",
    ):
        path = tmp_path / name
        assert path.is_file()
        assert path.stat().st_size > 0
