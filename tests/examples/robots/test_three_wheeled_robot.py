from __future__ import annotations

import math

from examples.robots.three_wheeled_robot import (
    MODE_NAMES,
    OMEGA_MAX,
    V_MAX,
    _wrap,
    build_system,
    run,
)


def test_three_wheeled_robot_compiles_verified() -> None:
    system = build_system()
    report = system.compile_report

    assert report.ok
    assert report.verified, report.summary()
    assert report.phase_schedules["turn_to_goal"] == ("TurnToGoalController", "Actuator")


def test_mode_guards_name_the_tested_condition() -> None:
    system = build_system()
    sense = next(phase for phase in system.phases if phase.name == "sense")

    assert [transition.name for transition in sense.transitions] == [
        "goal-behind",
        "goal-ahead",
        "off-heading",
        "parked",
    ]


def test_each_tick_visits_exactly_one_mode_phase() -> None:
    system = build_system()

    for _ in range(5):
        records = system.step()
        tick_phases: list[str] = []
        for record in records:
            if not tick_phases or tick_phases[-1] != record.phase:
                tick_phases.append(record.phase)
        mode_phases = [phase for phase in tick_phases if phase in MODE_NAMES]
        assert tick_phases == ["sense", mode_phases[0], "plant", "log"]
        assert mode_phases == ["turn_to_goal"]


def test_three_wheeled_robot_parks_at_origin_within_the_command_bounds() -> None:
    samples = run(steps=700)
    final = samples[-1]

    assert len(samples) == 700
    assert math.hypot(final[2], final[3]) < 0.05
    assert abs(_wrap(final[4])) < 0.02
    assert max(abs(sample[5]) for sample in samples) <= V_MAX + 1e-12
    assert max(abs(sample[6]) for sample in samples) <= OMEGA_MAX + 1e-12

    visited = [MODE_NAMES[sample[7]] for sample in samples]
    order = [name for index, name in enumerate(visited) if index == 0 or visited[index - 1] != name]
    assert order == ["turn_to_goal", "drive", "final_turn", "hold"]
