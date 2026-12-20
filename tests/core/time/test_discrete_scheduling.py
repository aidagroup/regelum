from typing import cast

import pytest

import regelum as rg
from tests.core.time._support import (
    Any,
    ConstantIntegrator,
    Counter,
    Fraction,
    ScheduledCounter,
    _one_phase_system,
)


def test_discrete_node_dt_runs_on_period_and_holds_state_between_updates() -> None:
    counter = Counter(dt=2)
    system = _one_phase_system(counter, base_dt=1)

    first_records = system.step()
    second_records = system.step()
    third_records = system.step()

    assert [record.node for record in first_records] == ["Counter"]
    assert second_records == ()
    assert [record.node for record in third_records] == ["Counter"]
    assert system.read("Counter.value") == 2
    assert system.read(rg.Clock.tick) == 3
    assert system.read(rg.Clock.time) == 3.0


def test_discrete_auto_base_dt_uses_gcd_of_explicit_node_dts() -> None:
    first = ScheduledCounter(name="first", dt=2)
    second = ScheduledCounter(name="second", dt=4)

    system = _one_phase_system(first, second)

    assert system.base_dt == Fraction(2, 1)
    assert not any("idle ticks" in warning.message for warning in system.compile_report.warnings)
    assert system.compile_report.checks["C-time"] == "verified"


def test_discrete_auto_base_dt_uses_fractional_gcd() -> None:
    first = ScheduledCounter(name="first", dt="0.5")
    second = ScheduledCounter(name="second", dt="0.75")

    system = _one_phase_system(first, second)

    assert system.base_dt == Fraction(1, 4)
    assert system._period_ticks == {"first": 2, "second": 3}


def test_discrete_auto_base_dt_stays_one_without_explicit_dts() -> None:
    system = _one_phase_system(Counter())

    assert system.base_dt == Fraction(1, 1)


def test_explicit_base_dt_mismatch_is_compile_issue_in_strict_mode() -> None:
    with pytest.raises(rg.CompileError) as exc_info:
        _one_phase_system(ScheduledCounter(name="A", dt="0.5"), base_dt=1)

    report = exc_info.value.report
    assert not report.ok
    assert any(
        issue.location == "A"
        and issue.message
        == 'C-time: node dt=1/2 is not an integer multiple of base_dt=1; base_dt="auto" resolves to 1/2'
        for issue in report.issues
    )
    assert report.checks["C-time"] == "failed"


def test_explicit_base_dt_mismatch_in_non_strict_mode_refuses_step() -> None:
    system = _one_phase_system(ScheduledCounter(name="A", dt="0.5"), base_dt=1, strict=False)

    assert not system.compile_report.ok
    assert any(
        issue.location == "A"
        and issue.message
        == 'C-time: node dt=1/2 is not an integer multiple of base_dt=1; base_dt="auto" resolves to 1/2'
        for issue in system.compile_report.issues
    )
    assert system.compile_report.checks["C-time"] == "failed"
    with pytest.raises(RuntimeError, match="Cannot step\\(\\): compile report is not ok"):
        system.step()


def test_ode_system_dt_mismatch_with_explicit_base_dt_is_compile_issue() -> None:
    ode = rg.ODESystem(nodes=(ConstantIntegrator(),), dt="0.3")
    with pytest.raises(rg.CompileError) as exc_info:
        rg.PhasedReactiveSystem(
            phases=[
                rg.Phase(
                    "plant",
                    nodes=(ode,),
                    transitions=(rg.Goto(rg.terminate),),
                    is_initial=True,
                )
            ],
            base_dt="0.2",
        )

    assert any(
        issue.location == "ODESystem"
        and issue.message
        == 'C-time: node dt=3/10 is not an integer multiple of base_dt=1/5; base_dt="auto" resolves to 3/10'
        for issue in exc_info.value.report.issues
    )


def test_explicit_base_dt_warns_when_schedule_has_idle_ticks() -> None:
    first = ScheduledCounter(name="first", dt=2)
    second = ScheduledCounter(name="second", dt=4)

    system = _one_phase_system(first, second, base_dt=1)

    assert any(
        "explicit base_dt=1 creates idle ticks" in warning.message
        for warning in system.compile_report.warnings
    )


def test_discrete_node_accepts_class_dt() -> None:
    class SlowCounter(rg.Node):
        dt = "2"

        def __init__(self) -> None:
            self.count = 0

        class State(rg.NodeState):
            value: int = rg.var(init=0)

        def update(self) -> State:
            self.count += 1
            return self.State(value=self.count)

    counter = SlowCounter()
    system = _one_phase_system(counter, base_dt=1)

    system.run(steps=3)

    assert counter.count == 2


def test_float_dt_is_rejected_for_discrete_and_ode_nodes() -> None:
    with pytest.raises(TypeError, match="must not be a float"):
        ScheduledCounter(dt=cast(Any, 0.1))

    with pytest.raises(TypeError, match="must not be a float"):
        rg.ODESystem(nodes=(ConstantIntegrator(),), dt=cast(Any, 0.1))


def test_discrete_auto_base_dt_handles_thirds_and_quarters() -> None:
    third = ScheduledCounter(name="third", dt=Fraction(1, 3))
    quarter = ScheduledCounter(name="quarter", dt=Fraction(1, 4))

    system = _one_phase_system(third, quarter)
    system.run(steps=12)

    assert system.base_dt == Fraction(1, 12)
    assert system._period_ticks == {"third": 4, "quarter": 3}
    assert (third.count, quarter.count) == (3, 4)
    assert system.read(rg.Clock.time) == pytest.approx(1.0)
    assert system.compile_report.verified


def test_auto_base_dt_refines_to_a_node_period_finer_than_one() -> None:
    fast = ScheduledCounter(name="fast", dt="0.5")
    every_tick = ScheduledCounter(name="every_tick")

    system = _one_phase_system(fast, every_tick)
    system.run(steps=4)

    assert system.base_dt == Fraction(1, 2)
    assert (fast.count, every_tick.count) == (4, 4)
    assert system.read(rg.Clock.time) == 2.0


def test_auto_base_dt_includes_ode_and_discrete_periods() -> None:
    ode = rg.ODESystem(nodes=(ConstantIntegrator(),), dt="0.1")
    controller = ScheduledCounter(name="controller", dt="0.25")
    system = rg.PhasedReactiveSystem(
        phases=[
            rg.Phase(
                "control",
                nodes=(controller,),
                transitions=(rg.Goto("plant"),),
                is_initial=True,
            ),
            rg.Phase("plant", nodes=(ode,), transitions=(rg.Goto(rg.terminate),)),
        ],
    )

    assert system.base_dt == Fraction(1, 20)
    assert system._period_ticks["controller"] == 5
    assert system.compile_report.checks["C-time"] == "verified"
    assert [warning.message for warning in system.compile_report.warnings] == [
        "ODESystem.dt=1/10 differs from base_dt=1/20; ODESystem.dt only contributes to the "
        "time grid; the continuous phase integrates over base_dt=1/20 every tick"
    ]


def test_auto_base_dt_warns_when_nodes_without_dt_are_rescheduled() -> None:
    slow = ScheduledCounter(name="slow", dt=5)
    every_tick = ScheduledCounter(name="every_tick")

    system = _one_phase_system(slow, every_tick)
    system.run(steps=2)

    assert system.base_dt == Fraction(5, 1)
    assert [warning.message for warning in system.compile_report.warnings] == [
        "nodes without dt run every base_dt=5; set dt explicitly to keep the previous schedule"
    ]
    assert (slow.count, every_tick.count) == (2, 2)


def test_ode_system_dt_equal_to_base_dt_does_not_warn() -> None:
    ode = rg.ODESystem(nodes=(ConstantIntegrator(),), dt="0.1")
    system = rg.PhasedReactiveSystem(
        phases=[
            rg.Phase(
                "plant",
                nodes=(ode,),
                transitions=(rg.Goto(rg.terminate),),
                is_initial=True,
            )
        ]
    )

    assert system.base_dt == Fraction(1, 10)
    assert system.compile_report.warnings == ()


def test_explicit_base_dt_finer_than_all_node_periods_only_warns() -> None:
    system = _one_phase_system(ScheduledCounter(name="A", dt="0.5"), base_dt="0.25")

    assert system.compile_report.verified
    assert system.compile_report.checks["C-time"] == "verified"
    assert [warning.message for warning in system.compile_report.warnings] == [
        "explicit base_dt=1/4 creates idle ticks because all explicit node dt values are "
        'multiples of 1/2. Set base_dt=1/2 (or base_dt="auto") if this is not intentional.'
    ]


def test_explicit_base_dt_mismatch_reports_every_misaligned_node_in_summary() -> None:
    system = _one_phase_system(
        ScheduledCounter(name="A", dt="0.5"),
        ScheduledCounter(name="B", dt="1.5"),
        ScheduledCounter(name="C", dt=2),
        base_dt=1,
        strict=False,
    )
    report = system.compile_report

    assert [issue.location for issue in report.issues] == ["A", "B"]
    assert report.checks["C-time"] == "failed"
    assert report.checks["consistency"] == "verified"
    assert "  C-time       failed" in report.summary()
    with pytest.raises(RuntimeError) as exc_info:
        system.step()
    assert str(exc_info.value) == (
        "Cannot step(): compile report is not ok: "
        'A: C-time: node dt=1/2 is not an integer multiple of base_dt=1; base_dt="auto" '
        "resolves to 1/2; "
        'B: C-time: node dt=3/2 is not an integer multiple of base_dt=1; base_dt="auto" '
        "resolves to 1/2"
    )
