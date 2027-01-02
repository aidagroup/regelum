from pathlib import Path

from examples.instance_connect import figures
from examples.instance_connect.instance_connect import build_system, run


def test_instance_connect_example_runs() -> None:
    system = build_system()

    system.run(steps=3)

    snapshot = system.snapshot()
    assert snapshot["accumulator_a.total"] == 9
    assert snapshot["accumulator_b.total"] == 21


def test_run_keeps_one_snapshot_per_tick() -> None:
    snapshots = run(build_system(), steps=4)

    assert [snapshot["accumulator_a.total"] for snapshot in snapshots] == [0, 3, 6, 9, 12]
    assert [snapshot["accumulator_b.total"] for snapshot in snapshots] == [0, 7, 14, 21, 28]


def test_instance_connect_writes_figure_graph_and_gif(tmp_path: Path) -> None:
    system = build_system()
    snapshots = run(system, steps=3)

    figures.save_all(system, snapshots, tmp_path)

    for name in (
        "instance_connect.svg",
        "instance_connect-dark.svg",
        "instance_connect_graph.svg",
        "instance_connect_graph-dark.svg",
        "instance_connect.gif",
        "instance_connect-dark.gif",
    ):
        assert (tmp_path / name).stat().st_size > 0
