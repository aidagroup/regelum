import pytest
import z3

import regelum as rg
from regelum.core import _checks


class Flag(rg.Node):
    class State(rg.NodeState):
        flag: bool = rg.var(init=False)


class FloatState(rg.Node):
    class State(rg.NodeState):
        value: float = rg.var(init=0.0)


class StrState(rg.Node):
    class State(rg.NodeState):
        value: str = rg.var(init="ok")


class CustomValue:
    pass


class CustomState(rg.Node):
    class State(rg.NodeState):
        value: CustomValue = rg.var(init=CustomValue())


class ManyFlags(rg.Node):
    class State(rg.NodeState):
        f0: bool = rg.var(init=False)
        f1: bool = rg.var(init=False)
        f2: bool = rg.var(init=False)
        f3: bool = rg.var(init=False)
        f4: bool = rg.var(init=False)
        f5: bool = rg.var(init=False)
        f6: bool = rg.var(init=False)
        f7: bool = rg.var(init=False)
        f8: bool = rg.var(init=False)
        f9: bool = rg.var(init=False)
        f10: bool = rg.var(init=False)
        f11: bool = rg.var(init=False)
        f12: bool = rg.var(init=False)


class Number(rg.Node):
    class State(rg.NodeState):
        value: int = rg.var(init=0)


def _single_phase_system(node: rg.Node, transitions: tuple[rg.Transition, ...]) -> rg.PhasedReactiveSystem:
    return rg.PhasedReactiveSystem(
        phases=[
            rg.Phase(
                "select",
                nodes=(node,),
                transitions=transitions,
                is_initial=True,
            )
        ]
    )


def test_c3_callable_guard_with_unknown_key_is_not_verified() -> None:
    system = _single_phase_system(
        Flag(),
        (rg.If(lambda state: state["Missing.flag"], rg.terminate, name="missing"),),
    )

    assert system.compile_report.ok
    assert system.compile_report.issues == ()
    assert system.compile_report.checks["C3:select"] == "not_verified"
    assert any(
        issue.location == "select.missing"
        and "missing state variable 'Missing.flag'" in issue.message
        for issue in system.compile_report.not_verified
    )


@pytest.mark.parametrize(
    ("node", "key", "guard"),
    [
        (FloatState(), "FloatState.value", lambda state: state["FloatState.value"] > 0.0),
        (StrState(), "StrState.value", lambda state: state["StrState.value"] == "ok"),
        (CustomState(), "CustomState.value", lambda state: bool(state["CustomState.value"])),
    ],
)
def test_c3_callable_guard_with_unknown_type_hint_is_not_verified(
    node: rg.Node,
    key: str,
    guard,
) -> None:
    system = _single_phase_system(
        node,
        (rg.If(guard, rg.terminate, name="check"),),
    )

    assert system.compile_report.ok
    assert system.compile_report.checks["C3:select"] == "not_verified"
    assert any(
        "finite state sample is incomplete" in issue.message and key in issue.message
        for issue in system.compile_report.not_verified
    )


def test_c3_callable_guard_over_sample_limit_is_not_verified() -> None:
    system = _single_phase_system(
        ManyFlags(),
        (rg.If(lambda state: state["ManyFlags.f0"], rg.terminate, name="check"),),
    )

    assert system.compile_report.ok
    assert system.compile_report.checks["C3:select"] == "not_verified"
    assert any(
        "finite state sample exceeds 4096" in issue.message
        for issue in system.compile_report.not_verified
    )


def test_c3_symbolic_guard_with_z3_unknown_is_not_verified(monkeypatch) -> None:
    class UnknownSolver:
        def add(self, *args):
            pass

        def check(self):
            return z3.unknown

        def reason_unknown(self):
            return "test resource limit"

    monkeypatch.setattr(_checks.z3, "Solver", UnknownSolver)
    system = _single_phase_system(
        Flag(),
        (
            rg.If(rg.V(Flag.State.flag), rg.terminate, name="on"),
            rg.If(~rg.V(Flag.State.flag), rg.terminate, name="off"),
        ),
    )

    assert system.compile_report.ok
    assert system.compile_report.checks["C3:select"] == "not_verified"
    assert any(
        "UNKNOWN" in issue.message for issue in system.compile_report.not_verified
    )


def test_c2star_exhausted_depth_budget_is_not_verified() -> None:
    phases = [
        rg.Phase(
            "A",
            nodes=(Number(),),
            transitions=(
                rg.If(rg.V(Number.State.value) >= 0, "A", name="loop"),
                rg.Else(rg.terminate, name="stop"),
            ),
            is_initial=True,
        )
    ]
    system = rg.PhasedReactiveSystem(phases=phases, c2star_max_depth=2)

    assert system.compile_report.ok
    assert system.compile_report.checks["C2*:{A}"] == "not_verified"
    assert any(
        "budget exhausted" in issue.message for issue in system.compile_report.not_verified
    )
    with pytest.raises(rg.CompileError) as exc_info:
        rg.PhasedReactiveSystem(phases=phases, c2star_max_depth=2, require_verified=True)
    assert exc_info.value.report.checks["C2*:{A}"] == "not_verified"


def test_fully_verified_system_reports_all_checks_verified() -> None:
    flag = Flag()
    system = rg.PhasedReactiveSystem(
        phases=[
            rg.Phase(
                "select",
                nodes=(flag,),
                transitions=(
                    rg.If(rg.V(Flag.State.flag), "done", name="yes"),
                    rg.Else(rg.terminate, name="no"),
                ),
                is_initial=True,
            ),
            rg.Phase("done", nodes=(), transitions=(rg.Goto(rg.terminate),)),
        ]
    )

    checks = system.compile_report.checks
    assert checks
    assert all(status == "verified" for status in checks.values())
    assert checks["C1:select"] == "verified"
    assert checks["C1:done"] == "verified"
    assert checks["C3:select"] == "verified"
    assert checks["C3:done"] == "verified"
    assert checks["C-time"] == "verified"
    assert system.compile_report.not_verified == ()


def test_compile_report_format_prints_not_verified_and_check_statuses() -> None:
    system = _single_phase_system(
        Flag(),
        (rg.If(lambda state: state["Missing.flag"], rg.terminate, name="missing"),),
    )

    text = system.compile_report.format()
    assert "not_verified = (" in text
    assert "C3 not verified" in text
    assert "checks = {" in text
    assert "'C3:select': 'not_verified'" in text


def test_require_verified_turns_not_verified_into_compile_error() -> None:
    phases = [
        rg.Phase(
            "select",
            nodes=(Flag(),),
            transitions=(
                rg.If(lambda state: state["Missing.flag"], rg.terminate, name="missing"),
            ),
            is_initial=True,
        )
    ]
    rg.PhasedReactiveSystem(phases=phases)
    with pytest.raises(rg.CompileError) as exc_info:
        rg.PhasedReactiveSystem(phases=phases, require_verified=True)

    assert exc_info.value.report.ok
    assert any("C3 not verified" in issue.message for issue in exc_info.value.report.not_verified)
    assert "C3 not verified" in str(exc_info.value)
