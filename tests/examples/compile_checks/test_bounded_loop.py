from pathlib import Path

import regelum as rg
from examples.compile_checks import figures
from examples.compile_checks.bounded_loop import build_system, run


def test_bounded_loop_last_phase_targets_rg_terminate() -> None:
    system = build_system(max_steps=2, threshold=10)

    last_phase = system.phases[-1]
    assert [transition.target for transition in last_phase.transitions] == [
        rg.terminate,
        rg.terminate,
    ]

    records = system.step()
    assert [record.phase for record in records] == ["step_0", "step_1"]
    assert system.snapshot()["Accumulator.counter"] == 2


def test_run_returns_the_executed_phases_and_the_counter() -> None:
    trace, counts = run(build_system(max_steps=8, threshold=3))

    assert trace == ["step_0", "step_1", "step_2"]
    assert counts == [0, 1, 2, 3]


def test_bounded_loop_writes_figure_graph_and_gif(tmp_path: Path) -> None:
    system = build_system(max_steps=4, threshold=2)
    trace, counts = run(system)

    figures.save_all(build_system(max_steps=4, threshold=2), [("case", counts)], trace, tmp_path)

    for name in (
        "compile_checks.svg",
        "compile_checks-dark.svg",
        "compile_checks_graph.svg",
        "compile_checks_graph-dark.svg",
        "compile_checks.gif",
        "compile_checks-dark.gif",
    ):
        assert (tmp_path / name).stat().st_size > 0
