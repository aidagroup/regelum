import pytest

import regelum as rg
from examples.xcos_loop_resolving.xcos_loop_resolving import (
    build_literal_system,
    build_system,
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
