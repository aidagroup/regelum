from pathlib import Path

import pytest

import regelum as rg
from examples.xcos_loop_resolving import figures
from examples.xcos_loop_resolving.xcos_loop_resolving import (
    build_literal_system,
    build_system,
    run,
)


def test_literal_loop_is_rejected_by_c1() -> None:
    with pytest.raises(rg.CompileError) as exc_info:
        build_literal_system()

    assert any(
        issue.location == "literal-loop" and issue.message.startswith("C1 violation")
        for issue in exc_info.value.report.issues
    )


def test_phase_schedule_resolves_the_loop() -> None:
    system = build_system()

    assert system.compile_report.ok
    assert system.compile_report.verified
    assert system.compile_report.phase_schedules == {
        "sum": ("Constant", "Sum"),
        "gain": ("Gain", "Trash"),
    }

    system.step()
    assert system.snapshot()["Sum.total"] == 1.0
    assert system.snapshot()["Gain.output"] == -1.0


def test_run_follows_the_delayed_recurrence() -> None:
    samples = run(build_system(), steps=4)

    assert [sample[0] for sample in samples] == [1, 2, 3, 4]
    assert [sample[1] for sample in samples] == [1.0, 0.0, 1.0, 0.0]
    assert [sample[2] for sample in samples] == [-1.0, 0.0, -1.0, 0.0]


def test_xcos_loop_writes_figure_graph_and_gif(tmp_path: Path) -> None:
    system = build_system()
    samples = run(system, steps=3)

    figures.save_all(system, samples, tmp_path)

    for name in (
        "xcos_loop_resolving.svg",
        "xcos_loop_resolving-dark.svg",
        "xcos_loop_resolving_graph.svg",
        "xcos_loop_resolving_graph-dark.svg",
        "xcos_loop_resolving.gif",
        "xcos_loop_resolving-dark.gif",
    ):
        assert (tmp_path / name).stat().st_size > 0
