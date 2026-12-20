"""Three-valued check outcomes: verified, not_verified, failed."""

from typing import Any

import pytest
import z3

import regelum as rg
from regelum.core import _checks
from tests.core.time._support import ConstantIntegrator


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


class Level(rg.Node):
    class State(rg.NodeState):
        value: int = rg.var(init=0, domain=(0, 1, 2))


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


def _phases(
    *nodes: rg.Node,
    transitions: tuple[rg.Transition, ...],
) -> list[rg.Phase]:
    return [rg.Phase("select", nodes=nodes, transitions=transitions, is_initial=True)]


def _inspect(*nodes: rg.Node, transitions: tuple[rg.Transition, ...]) -> rg.CompileReport:
    """Build without raising and return the compile report."""
    system = rg.PhasedReactiveSystem(phases=_phases(*nodes, transitions=transitions), strict=False)
    return system.compile_report


def _messages(report: rg.CompileReport) -> list[str]:
    return [f"{issue.location}: {issue.message}" for issue in report.not_verified]


NO_FINITE_DOMAIN = (
    "which has no finite domain; declare a finite domain for it or use a symbolic rg.V(...) guard"
)


# --- C3 with callable guards: one test per not_verified reason -------------------------------


def test_c3_callable_guard_reading_unknown_variable_is_not_verified() -> None:
    report = _inspect(
        Flag(),
        transitions=(rg.If(lambda state: state["Missing.flag"], rg.terminate, name="missing"),),
    )

    assert report.ok
    assert not report.verified
    assert report.checks["C3:select"] == "not_verified"
    assert _messages(report) == [
        "select.missing: C3 not verified: guard reads unknown state variable 'Missing.flag'"
    ]


@pytest.mark.parametrize(
    ("node", "key", "guard"),
    [
        (FloatState(), "FloatState.value", lambda state: state["FloatState.value"] > 0.0),
        (StrState(), "StrState.value", lambda state: state["StrState.value"] == "ok"),
        (CustomState(), "CustomState.value", lambda state: bool(state["CustomState.value"])),
        (FloatState(), "FloatState.value", lambda state: state.get("FloatState.value", 1.0) > 0),
        (FloatState(), "FloatState.value", lambda state: "FloatState.value" in state),
    ],
    ids=["float", "str", "custom", "get-with-default", "membership"],
)
def test_c3_callable_guard_reading_variable_without_finite_domain_is_not_verified(
    node: rg.Node,
    key: str,
    guard: Any,
) -> None:
    report = _inspect(node, transitions=(rg.If(guard, rg.terminate, name="check"),))

    assert report.ok
    assert report.checks["C3:select"] == "not_verified"
    assert _messages(report) == [
        f"select.check: C3 not verified: guard reads {key!r}, {NO_FINITE_DOMAIN}"
    ]


def _caught_guard(guard: Any) -> Any:
    def run(state: Any) -> bool:
        try:
            return bool(guard(state))
        except KeyError:
            return True

    return run


def _keys_guard(state: Any) -> bool:
    list(state.keys())
    return True


def _items_guard(state: Any) -> bool:
    list(state.items())
    return True


def _values_guard(state: Any) -> bool:
    list(state.values())
    return True


def _iter_guard(state: Any) -> bool:
    list(iter(state))
    return True


def _copy_guard(state: Any) -> bool:
    state.copy()
    return True


@pytest.mark.parametrize(
    "guard",
    [
        lambda state: dict(state).get("FloatState.value", 1.0) > 0,
        _caught_guard(lambda state: dict(state).get("FloatState.value", 1.0) > 0),
        lambda state: state.setdefault("FloatState.value", 1.0) > 0,
        _caught_guard(lambda state: state.setdefault("FloatState.value", 1.0) > 0),
        _items_guard,
        _caught_guard(_items_guard),
        _keys_guard,
        _values_guard,
        _caught_guard(_values_guard),
        _iter_guard,
        _copy_guard,
        _caught_guard(_copy_guard),
        lambda state: state["FloatState.value"] > 0,
        _caught_guard(lambda state: state["FloatState.value"] > 0),
        lambda state: "FloatState.value" in state,
        _caught_guard(lambda state: "FloatState.value" in state),
        lambda state: state.get("FloatState.value", 1.0) > 0,
        _caught_guard(lambda state: state.get("FloatState.value", 1.0) > 0),
    ],
    ids=[
        "dict-conversion",
        "dict-conversion-caught",
        "setdefault",
        "setdefault-caught",
        "items",
        "items-caught",
        "keys",
        "values",
        "values-caught",
        "iter",
        "copy",
        "copy-caught",
        "getitem",
        "getitem-caught",
        "membership",
        "membership-caught",
        "get",
        "get-caught",
    ],
)
def test_c3_callable_guard_reads_are_tracked_through_mapping_interface(guard: Any) -> None:
    report = _inspect(FloatState(), transitions=(rg.If(guard, rg.terminate, name="check"),))

    assert report.ok
    assert report.checks["C3:select"] == "not_verified"
    assert _messages(report) == [
        f"select.check: C3 not verified: guard reads 'FloatState.value', {NO_FINITE_DOMAIN}"
    ]


def test_c3_callable_guard_reading_only_finite_keys_through_mapping_is_verified() -> None:
    report = _inspect(
        Level(),
        transitions=(
            rg.If(lambda state: state["Level.value"] == 0, rg.terminate, name="zero"),
            rg.Else(rg.terminate, name="other"),
        ),
    )

    assert report.verified
    assert report.checks["C3:select"] == "verified"


def test_c3_callable_guard_reading_clock_is_not_verified() -> None:
    report = _inspect(
        Flag(),
        transitions=(rg.If(lambda state: state["Clock.tick"] >= 0, rg.terminate, name="clock"),),
    )

    assert report.checks["C3:select"] == "not_verified"
    assert _messages(report) == [
        "select.clock: C3 not verified: guard reads 'Clock.tick', which changes from tick "
        "to tick and is not part of the finite state sample"
    ]


def test_c3_callable_guard_that_raises_is_not_verified_once_per_transition() -> None:
    def broken(state: dict[str, Any]) -> bool:
        raise ZeroDivisionError("division by zero")

    report = _inspect(Flag(), transitions=(rg.If(broken, rg.terminate, name="broken"),))

    assert report.checks["C3:select"] == "not_verified"
    assert _messages(report) == [
        "select.broken: C3 not verified: guard raised ZeroDivisionError: division by zero"
    ]


def test_c3_callable_guard_over_sample_limit_is_not_verified() -> None:
    report = _inspect(
        ManyFlags(),
        transitions=(rg.If(lambda state: state["ManyFlags.f0"], rg.terminate, name="check"),),
    )

    assert report.checks["C3:select"] == "not_verified"
    assert _messages(report) == [
        "select: C3 not verified: callable guards need a finite state sample, but the product "
        "of finite state domains exceeds 4096 states"
    ]


def test_c3_callable_guard_over_finite_variables_is_verified_next_to_float_state() -> None:
    report = _inspect(
        Level(),
        FloatState(),
        transitions=(
            rg.If(lambda state: state["Level.value"] == 0, rg.terminate, name="zero"),
            rg.Else(rg.terminate, name="other"),
        ),
    )

    assert report.verified
    assert report.checks["C3:select"] == "verified"


def test_c3_callable_guard_with_violation_on_finite_sample_is_failed() -> None:
    report = _inspect(
        Level(),
        transitions=(rg.If(lambda state: state["Level.value"] > 0, rg.terminate, name="positive"),),
    )

    assert report.checks["C3:select"] == "failed"
    assert report.issues[0].message.startswith(
        "C3 violation: expected exactly one enabled transition, got ['none'] at state"
    )


def test_failed_takes_precedence_over_not_verified_within_one_check() -> None:
    # With flag=True both guards are enabled (overlap); with flag=False the first
    # guard reads a float and cannot be evaluated.
    report = _inspect(
        Flag(),
        FloatState(),
        transitions=(
            rg.If(
                lambda state: state["Flag.flag"] or state["FloatState.value"] > 0,
                rg.terminate,
                name="wide",
            ),
            rg.If(lambda state: state["Flag.flag"], rg.terminate, name="narrow"),
        ),
    )

    assert report.checks["C3:select"] == "failed"
    assert report.not_verified
    assert any(issue.message.startswith("C3 violation") for issue in report.issues)


def test_check_result_status_precedence() -> None:
    result = _checks.CheckResult()
    assert result.status == "verified"
    result.add_not_verified("p", "C3 not verified: reason")
    result.add_not_verified("p", "C3 not verified: reason")
    assert result.status == "not_verified"
    assert len(result.not_verified) == 1
    result.issues.append(rg.CompileIssue(location="p", message="C3 violation"))
    assert result.status == "failed"


def test_c3_mixed_symbolic_if_and_callable_elseif_names_callable_guard() -> None:
    def callable_decode(state: Any) -> bool:
        return state["FloatState.value"] > 0.0

    report = _inspect(
        FloatState(),
        transitions=(
            rg.If(
                rg.V(FloatState.State.value) > 0.0,
                rg.terminate,
                name="symbolic",
            ),
            rg.ElseIf(callable_decode, rg.terminate, name="fallback"),
        ),
    )

    assert report.checks["C3:select"] == "not_verified"
    messages = _messages(report)
    assert any(
        message.startswith("select.fallback: C3 not verified: callable guard 'callable_decode' ")
        for message in messages
    )
    assert all("use a symbolic rg.V(...) guard" not in message for message in messages)


def test_c3_mixed_callable_if_and_symbolic_elseif_does_not_advise_symbolic_guard() -> None:
    def callable_ready(state: Any) -> bool:
        return state["Flag.flag"]

    report = _inspect(
        Flag(),
        FloatState(),
        transitions=(
            rg.If(callable_ready, rg.terminate, name="ready"),
            rg.ElseIf(
                rg.V(FloatState.State.value) > 0.0,
                rg.terminate,
                name="symbolic",
            ),
        ),
    )

    assert report.checks["C3:select"] == "not_verified"
    assert _messages(report) == [
        "select.symbolic: C3 not verified: guard reads 'FloatState.value', which has no "
        "finite domain; declare a finite domain for it"
    ]


def test_c3_mixed_chain_else_does_not_add_a_duplicate_reason() -> None:
    report = _inspect(
        Flag(),
        FloatState(),
        transitions=(
            rg.If(
                lambda state: state["FloatState.value"] > 0.0,
                rg.terminate,
                name="callable",
            ),
            rg.ElseIf(rg.V(Flag.State.flag), rg.terminate, name="symbolic"),
            rg.Else(rg.terminate, name="otherwise"),
        ),
    )

    assert report.checks["C3:select"] == "not_verified"
    messages = _messages(report)
    assert all(not message.startswith("select.otherwise:") for message in messages)
    assert all("use a symbolic rg.V(...) guard" not in message for message in messages)


def test_c3_mixed_symbolic_and_callable_chain_over_finite_state_is_verified() -> None:
    report = _inspect(
        Flag(),
        transitions=(
            rg.If(rg.V(Flag.State.flag), rg.terminate, name="on"),
            rg.ElseIf(
                lambda state: not state["Flag.flag"],
                rg.terminate,
                name="off",
            ),
        ),
    )

    assert report.verified
    assert report.checks["C3:select"] == "verified"


def test_c3_else_branch_does_not_repeat_the_reason_of_the_guard_it_negates() -> None:
    report = _inspect(
        FloatState(),
        transitions=(
            rg.If(lambda state: state["FloatState.value"] > 0.0, rg.terminate, name="positive"),
            rg.Else(rg.terminate, name="otherwise"),
        ),
    )

    assert _messages(report) == [
        f"select.positive: C3 not verified: guard reads 'FloatState.value', {NO_FINITE_DOMAIN}"
    ]


# --- C3 with symbolic guards ----------------------------------------------------------------


def test_c3_symbolic_guard_with_solver_unknown_is_not_verified(monkeypatch) -> None:
    class UnknownSolver:
        def add(self, *args: Any) -> None:
            pass

        def check(self) -> Any:
            return z3.unknown

        def reason_unknown(self) -> str:
            return "test resource limit"

    monkeypatch.setattr(_checks.z3, "Solver", UnknownSolver)
    report = _inspect(
        Flag(),
        transitions=(
            rg.If(rg.V(Flag.State.flag), rg.terminate, name="on"),
            rg.If(~rg.V(Flag.State.flag), rg.terminate, name="off"),
        ),
    )

    assert report.checks["C3:select"] == "not_verified"
    assert _messages(report) == [
        "select: C3 not verified: solver UNKNOWN while checking overlap of 'on' and 'off' "
        "(test resource limit)",
        "select: C3 not verified: solver UNKNOWN while checking guard coverage "
        "(test resource limit)",
    ]


def test_c3_is_not_verified_when_transition_structure_has_warnings() -> None:
    report = _inspect(
        Flag(),
        transitions=(
            rg.If(rg.V(Flag.State.flag), rg.terminate, name="a"),
            rg.Else(rg.terminate, name="else-a"),
            rg.If(~rg.V(Flag.State.flag), rg.terminate, name="b"),
        ),
    )

    assert report.ok
    assert report.checks["C3:select"] == "not_verified"
    assert "C3 not verified: transition structure has warnings" in _messages(report)[0]


def test_unresolvable_state_type_hint_is_a_consistency_issue() -> None:
    class Unresolved(rg.Node):
        class State(rg.NodeState):
            count: int = rg.var(init=0)
            broken: "UndefinedType" = rg.var(init=0)  # noqa: F821  # ty: ignore[unresolved-reference]

    report = _inspect(
        Unresolved(),
        transitions=(
            rg.If(rg.V(Unresolved.State.count) > 0, rg.terminate, name="positive"),
            rg.Else(rg.terminate, name="otherwise"),
        ),
    )

    assert not report.ok
    assert not report.verified
    assert report.checks["consistency"] == "failed"
    assert [(issue.location, issue.message) for issue in report.issues] == [
        (
            "Unresolved.broken",
            "type annotation 'UndefinedType' could not be resolved "
            "(NameError: name 'UndefinedType' is not defined)",
        )
    ]
    assert report.checks["C3:select"] == "verified"
    with pytest.raises(rg.CompileError):
        rg.PhasedReactiveSystem(
            phases=[
                rg.Phase(
                    "select",
                    nodes=(Unresolved(),),
                    transitions=(rg.Goto(rg.terminate),),
                    is_initial=True,
                )
            ]
        )


def test_unresolvable_annotation_only_state_field_is_reported_per_field() -> None:
    class Mixed(rg.Node):
        class State(rg.NodeState):
            flag: bool
            other: "Undefined"  # noqa: F821  # ty: ignore[unresolved-reference]

        def update(self) -> State:
            return self.State(flag=True)

    report = _inspect(Mixed(), transitions=(rg.Goto(rg.terminate),))

    assert set(Mixed._outputs) == {"flag"}
    assert report.checks["consistency"] == "failed"
    assert [(issue.location, issue.message) for issue in report.issues] == [
        (
            "Mixed.other",
            "type annotation 'Undefined' could not be resolved "
            "(NameError: name 'Undefined' is not defined)",
        )
    ]


def test_unresolvable_inputs_annotation_is_reported() -> None:
    class BrokenInput(rg.Node):
        class Inputs(rg.NodeInputs):
            value: "UndefinedInput"  # noqa: F821  # ty: ignore[unresolved-reference]

        class State(rg.NodeState):
            seen: int = rg.var(init=0)

        def update(self, inputs: Inputs) -> State:
            return self.State(seen=0)

    report = _inspect(BrokenInput(), transitions=(rg.Goto(rg.terminate),))

    assert report.checks["consistency"] == "failed"
    assert [(issue.location, issue.message) for issue in report.issues] == [
        (
            "BrokenInput.value",
            "type annotation 'UndefinedInput' could not be resolved "
            "(NameError: name 'UndefinedInput' is not defined)",
        )
    ]


def test_unresolvable_update_parameter_annotation_is_reported() -> None:
    class BrokenUpdate(rg.Node):
        class State(rg.NodeState):
            seen: int = rg.var(init=0)

        def update(
            self,
            value: "UndefinedValue" = 1,  # noqa: F821  # ty: ignore[unresolved-reference]
        ) -> State:
            return self.State(seen=0)

    report = _inspect(BrokenUpdate(), transitions=(rg.Goto(rg.terminate),))

    assert report.checks["consistency"] == "failed"
    assert [(issue.location, issue.message) for issue in report.issues] == [
        (
            "BrokenUpdate.update.value",
            "type annotation 'UndefinedValue' could not be resolved "
            "(NameError: name 'UndefinedValue' is not defined)",
        )
    ]


def test_unresolvable_inherited_update_annotation_is_reported() -> None:
    class BrokenBase(rg.Node):
        class State(rg.NodeState):
            seen: int = rg.var(init=0)

        def update(
            self,
            value: "UndefinedValue" = 1,  # noqa: F821  # ty: ignore[unresolved-reference]
        ) -> State:
            return self.State(seen=0)

    class BrokenChild(BrokenBase):
        pass

    report = _inspect(BrokenChild(), transitions=(rg.Goto(rg.terminate),))

    assert report.checks["consistency"] == "failed"
    assert [(issue.location, issue.message) for issue in report.issues] == [
        (
            "BrokenChild.update.value",
            "type annotation 'UndefinedValue' could not be resolved "
            "(NameError: name 'UndefinedValue' is not defined)",
        )
    ]


def test_unresolvable_dstate_annotation_is_reported() -> None:
    class BrokenODE(rg.ODENode):
        class State(rg.NodeState):
            x: float = rg.var(init=0.0)

        def dstate(  # ty: ignore[invalid-method-override]
            self,
            inputs: "UndefinedInputs",  # noqa: F821  # ty: ignore[unresolved-reference]
            state: State,
        ) -> State:
            return self.State(x=0.0)

    ode = rg.ODESystem(nodes=(BrokenODE(),), dt="0.1")
    phases = [
        rg.Phase(
            "plant",
            nodes=(ode,),
            transitions=(rg.Goto(rg.terminate),),
            is_initial=True,
        )
    ]
    report = rg.PhasedReactiveSystem(phases=phases, strict=False).compile_report

    assert report.checks["consistency"] == "failed"
    assert [
        (issue.location, issue.message)
        for issue in report.issues
        if "type annotation" in issue.message
    ] == [
        (
            "BrokenODE.dstate.inputs",
            "type annotation 'UndefinedInputs' could not be resolved "
            "(NameError: name 'UndefinedInputs' is not defined)",
        )
    ]


# --- C2* and the continuous-phase contract --------------------------------------------------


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
    report = rg.PhasedReactiveSystem(phases=phases, c2star_max_depth=2, strict=False).compile_report

    assert report.ok
    assert report.checks["C2*:{A}"] == "not_verified"
    assert _messages(report) == [
        "SCC {A}: C2* not verified: SAT through depth 2; checking budget exhausted, "
        "termination unproved"
    ]


def test_c2star_sat_at_finite_bound_is_not_verified_and_runnable() -> None:
    class Done(rg.Node):
        class State(rg.NodeState):
            done: bool = rg.var(init=False)

        def update(self) -> State:
            return self.State(done=True)

    def build_phases() -> list[rg.Phase]:
        done = Done()
        return [
            rg.Phase(
                "a",
                nodes=(done,),
                transitions=(
                    rg.If(rg.V(Done.State.done), rg.terminate, name="stop"),
                    rg.Else("a", name="again"),
                ),
                is_initial=True,
            )
        ]

    with pytest.raises(rg.CompileError) as exc_info:
        rg.PhasedReactiveSystem(phases=build_phases())

    report = exc_info.value.report
    assert report.ok
    assert not report.verified
    assert report.issues == ()
    assert report.checks["C2*:{a}"] == "not_verified"
    assert _messages(report) == [
        "SCC {a}: C2*: path of length N_S=2 exists in the declared-interface "
        "abstraction; termination not certified"
    ]

    system = rg.PhasedReactiveSystem(phases=build_phases(), require_verified=False)
    records = system.step()

    assert [record.phase for record in records] == ["a"]
    assert system.snapshot()["Done.done"] is True
    assert system.read(rg.Clock.tick) == 1


def test_c2star_solver_unknown_is_not_verified(monkeypatch) -> None:
    class UnknownSolver:
        def add(self, *args: Any) -> None:
            pass

        def check(self) -> Any:
            return z3.unknown

        def reason_unknown(self) -> str:
            return "test resource limit"

    monkeypatch.setattr(_checks.z3, "Solver", UnknownSolver)
    phases = [
        rg.Phase(
            "A",
            nodes=(),
            transitions=(rg.Goto("A"),),
            is_initial=True,
        )
    ]

    results = _checks._check_c2star_checks(tuple(phases), (), depth=None, max_depth=64)

    assert [name for name, _ in results] == ["C2*:{A}"]
    result = results[0][1]
    assert result.issues == []
    assert result.status == "not_verified"
    assert [issue.message for issue in result.not_verified] == [
        "C2* not verified at depth 1: solver UNKNOWN (test resource limit)"
    ]


def test_c2star_with_callable_internal_guard_is_not_verified() -> None:
    phases = [
        rg.Phase(
            "A",
            nodes=(Flag(),),
            transitions=(
                rg.If(lambda state: state["Flag.flag"], "A", name="loop"),
                rg.Else(rg.terminate, name="stop"),
            ),
            is_initial=True,
        )
    ]
    report = rg.PhasedReactiveSystem(phases=phases, strict=False).compile_report

    assert report.checks["C2*:{A}"] == "not_verified"
    assert "SCC {A}: C2* not verified: cannot check non-symbolic internal guards" in _messages(
        report
    )


def test_continuous_contract_exhausted_path_budget_is_not_verified() -> None:
    ode = rg.ODESystem(nodes=(ConstantIntegrator(),), dt="0.1")
    phases = [
        rg.Phase(
            "route",
            nodes=(Flag(),),
            transitions=(rg.If(rg.V(Flag.State.flag), "wait"), rg.Else("plant")),
            is_initial=True,
        ),
        rg.Phase("wait", nodes=(), transitions=(rg.Goto("plant"),)),
        rg.Phase("plant", nodes=(ode,), transitions=(rg.Goto(rg.terminate),)),
    ]
    report = rg.PhasedReactiveSystem(phases=phases, max_phase_steps=2, strict=False).compile_report

    assert report.checks["continuous-phase-contract"] == "not_verified"
    assert (
        "phases: continuous phase contract not verified: path exploration budget "
        "max_phase_steps=2 exhausted"
    ) in _messages(report)


# --- check keys, consistency, verified systems ----------------------------------------------


def test_fully_verified_system_reports_all_checks_verified() -> None:
    phases = [
        rg.Phase(
            "select",
            nodes=(Flag(),),
            transitions=(
                rg.If(rg.V(Flag.State.flag), "done", name="yes"),
                rg.Else(rg.terminate, name="no"),
            ),
            is_initial=True,
        ),
        rg.Phase("done", nodes=(), transitions=(rg.Goto(rg.terminate),)),
    ]
    report = rg.PhasedReactiveSystem(phases=phases).compile_report

    assert report.checks == {
        "consistency": "verified",
        "C-time": "verified",
        "C3:select": "verified",
        "C1:select": "verified",
        "C3:done": "verified",
        "C1:done": "verified",
    }
    assert report.verified
    assert report.not_verified == ()
    assert report.check_counts == {"verified": 6, "not_verified": 0, "failed": 0}


def test_check_keys_cover_cycles_and_continuous_phase() -> None:
    ode = rg.ODESystem(nodes=(ConstantIntegrator(),), dt="0.1")
    phases = [
        rg.Phase(
            "control",
            nodes=(Flag(),),
            transitions=(rg.If(rg.V(Flag.State.flag), "control"), rg.Else("plant")),
            is_initial=True,
        ),
        rg.Phase("plant", nodes=(ode,), transitions=(rg.Goto(rg.terminate),)),
    ]
    report = rg.PhasedReactiveSystem(phases=phases, strict=False).compile_report

    assert set(report.checks) == {
        "consistency",
        "C-time",
        "continuous-phase-contract",
        "C2*:{control}",
        "C3:control",
        "C1:control",
        "C3:plant",
        "C1:plant",
    }


def test_consistency_check_fails_on_structural_issue_only() -> None:
    report = _inspect(Flag(), transitions=(rg.Goto("nowhere"),))

    assert report.checks["consistency"] == "failed"
    assert report.checks["C1:select"] == "verified"
    assert any(issue.message == "unknown phase target 'nowhere'" for issue in report.issues)


def test_c1_violation_is_attributed_to_c1_and_not_to_consistency() -> None:
    class A(rg.Node):
        class State(rg.NodeState):
            a: float = rg.var(init=0.0)

        def update(self, b: float = rg.src(lambda: B.State.b)) -> State:
            return self.State(a=b)

    class B(rg.Node):
        class State(rg.NodeState):
            b: float = rg.var(init=0.0)

        def update(self, a: float = rg.src(A.State.a)) -> State:
            return self.State(b=a)

    report = _inspect(A(), B(), transitions=(rg.Goto(rg.terminate),))

    assert report.checks["C1:select"] == "failed"
    assert report.checks["consistency"] == "verified"


# --- strictness policy ----------------------------------------------------------------------

UNVERIFIED = (rg.If(lambda state: state["Missing.flag"], rg.terminate, name="missing"),)
UNVERIFIED_MESSAGE = (
    "select.missing: C3 not verified: guard reads unknown state variable 'Missing.flag'"
)


def test_default_strict_mode_rejects_not_verified_checks() -> None:
    with pytest.raises(rg.CompileError) as exc_info:
        rg.PhasedReactiveSystem(phases=_phases(Flag(), transitions=UNVERIFIED))

    assert exc_info.value.report.ok
    assert str(exc_info.value) == (
        f"PRS compile failed: {UNVERIFIED_MESSAGE} (pass require_verified=False to accept "
        "checks that are not verified, or strict=False to inspect the report)"
    )


def test_require_verified_false_accepts_not_verified_but_keeps_them_in_report() -> None:
    system = rg.PhasedReactiveSystem(
        phases=_phases(Flag(), transitions=UNVERIFIED),
        require_verified=False,
    )

    assert system.strict
    assert not system.require_verified
    assert _messages(system.compile_report) == [UNVERIFIED_MESSAGE]


def test_require_verified_false_still_rejects_issues() -> None:
    with pytest.raises(rg.CompileError) as exc_info:
        rg.PhasedReactiveSystem(
            phases=_phases(Flag(), transitions=(rg.Goto("nowhere"),)),
            require_verified=False,
        )

    assert str(exc_info.value) == (
        "PRS compile failed: select.goto: unknown phase target 'nowhere'"
    )


def test_non_strict_mode_reports_issues_and_not_verified_without_raising() -> None:
    system = rg.PhasedReactiveSystem(phases=_phases(Flag(), transitions=UNVERIFIED), strict=False)

    assert not system.require_verified
    assert _messages(system.compile_report) == [UNVERIFIED_MESSAGE]


def test_non_strict_mode_cannot_require_verified_checks() -> None:
    with pytest.raises(ValueError) as exc_info:
        rg.PhasedReactiveSystem(
            phases=_phases(Flag(), transitions=UNVERIFIED),
            strict=False,
            require_verified=True,
        )

    assert str(exc_info.value) == (
        "require_verified=True cannot be combined with strict=False; use strict=True "
        "(the default) to require verified checks, or require_verified=False with "
        "strict=False to inspect the report"
    )


def test_c3_is_not_verified_when_transition_structure_has_issues() -> None:
    report = _inspect(Flag(), transitions=(rg.Else(rg.terminate, name="lone-else"),))

    assert not report.ok
    assert not report.verified
    assert report.checks["C3:select"] == "not_verified"
    assert report.checks["consistency"] == "failed"
    assert [issue.message for issue in report.issues] == ["Else must follow If or ElseIf"]
    assert _messages(report) == [
        "select: C3 not verified: transition structure is invalid "
        "(C3 is skipped when a transition chain is malformed)"
    ]


def test_duplicate_phase_names_keep_distinct_check_keys() -> None:
    phases = [
        rg.Phase(
            "same",
            nodes=(Flag(),),
            transitions=(rg.Goto(rg.terminate),),
            is_initial=True,
        ),
        rg.Phase(
            "same",
            nodes=(),
            transitions=(rg.Goto(rg.terminate),),
        ),
    ]
    report = rg.PhasedReactiveSystem(phases=phases, strict=False).compile_report

    assert not report.ok
    assert any(
        issue.location == "same" and issue.message == "phase is declared more than once"
        for issue in report.issues
    )
    assert report.checks["C3:same"] == "verified"
    assert report.checks["C3:same#2"] == "verified"
    assert report.checks["C1:same"] == "verified"
    assert report.checks["C1:same#2"] == "verified"
    assert sum(1 for key in report.checks if key.startswith("C3:")) == 2
    assert sum(1 for key in report.checks if key.startswith("C1:")) == 2


def test_phase_named_like_duplicate_suffix_keeps_collision_free_check_keys() -> None:
    phases = [
        rg.Phase(
            "a",
            nodes=(Flag(),),
            transitions=(rg.Goto(rg.terminate),),
            is_initial=True,
        ),
        rg.Phase(
            "a",
            nodes=(),
            transitions=(rg.Goto(rg.terminate),),
        ),
        rg.Phase(
            "a#2",
            nodes=(),
            transitions=(rg.Goto(rg.terminate),),
        ),
    ]
    report = rg.PhasedReactiveSystem(phases=phases, strict=False).compile_report

    assert not report.ok
    assert sorted(key for key in report.checks if key.startswith("C3:")) == [
        "C3:a",
        "C3:a#2",
        "C3:a#2#2",
    ]
    assert sorted(key for key in report.checks if key.startswith("C1:")) == [
        "C1:a",
        "C1:a#2",
        "C1:a#2#2",
    ]


def test_compile_error_lists_issues_before_not_verified_entries() -> None:
    phases = [
        rg.Phase(
            "select",
            nodes=(Flag(),),
            transitions=(rg.If(lambda state: state["Missing.flag"], "nowhere", name="missing"),),
            is_initial=True,
        )
    ]
    with pytest.raises(rg.CompileError) as exc_info:
        rg.PhasedReactiveSystem(phases=phases)

    message = str(exc_info.value)
    assert message.startswith("PRS compile failed: select.missing: unknown phase target 'nowhere'")
    assert message.index("unknown phase target") < message.index("C3 not verified")
    assert "require_verified=False" not in message


# --- report rendering -----------------------------------------------------------------------


def test_compile_report_format_prints_not_verified_and_check_statuses() -> None:
    text = _inspect(Flag(), transitions=UNVERIFIED).format()

    assert f"not_verified = ({UNVERIFIED_MESSAGE!r},)" in text
    assert "'C3:select': 'not_verified'" in text
    assert "check_counts = {'verified': 3, 'not_verified': 1, 'failed': 0}" in text
    assert text.splitlines()[0] == "ok = True"


def test_compile_report_summary_lists_check_outcomes() -> None:
    assert _inspect(Flag(), transitions=UNVERIFIED).summary() == "\n".join(
        [
            "compile report: ok; checks: 3 verified, 1 not verified, 0 failed",
            "  consistency  verified",
            "  C-time       verified",
            "  C3:select    not verified",
            "  C1:select    verified",
            "not verified:",
            f"  {UNVERIFIED_MESSAGE}",
        ]
    )


def test_compile_report_format_and_summary_with_issues_not_verified_and_warnings() -> None:
    class Slow(rg.Node):
        dt = 5

        class State(rg.NodeState):
            value: int = rg.var(init=0)

        def update(self) -> State:
            return self.State(value=0)

    phases = [
        rg.Phase(
            "select",
            nodes=(Slow(), FloatState(), Flag()),
            transitions=(
                rg.If(
                    lambda state: state["FloatState.value"] > 0.0,
                    "nowhere",
                    name="check",
                ),
            ),
            is_initial=True,
        )
    ]
    report = rg.PhasedReactiveSystem(phases=phases, strict=False).compile_report

    issue = "select.check: unknown phase target 'nowhere'"
    unverified = (
        "select.check: C3 not verified: guard reads 'FloatState.value', which has no "
        "finite domain; declare a finite domain for it or use a symbolic rg.V(...) guard"
    )
    warning = (
        "base_dt: nodes without dt run every base_dt=5; set dt explicitly to keep the "
        "previous schedule"
    )
    assert report.format().splitlines() == [
        "ok = False",
        "verified = False",
        f"issues = {(issue,)!r}",
        f"warnings = {(warning,)!r}",
        f"not_verified = {(unverified,)!r}",
        "checks = {'consistency': 'failed', 'C-time': 'verified', "
        "'C3:select': 'not_verified', 'C1:select': 'verified'}",
        "check_counts = {'verified': 2, 'not_verified': 1, 'failed': 1}",
        "minimal_initial_state_vars = ()",
        "state_vars_without_initial = ()",
        "required_initial_state_vars = {}",
        "phase_schedules = {'select': ('Slow', 'FloatState', 'Flag')}",
        "phase_dependency_edges = {'select': ()}",
    ]
    assert report.summary() == "\n".join(
        [
            "compile report: failed; checks: 2 verified, 1 not verified, 1 failed",
            "  consistency  failed",
            "  C-time       verified",
            "  C3:select    not verified",
            "  C1:select    verified",
            "issues:",
            f"  {issue}",
            "not verified:",
            f"  {unverified}",
            "warnings:",
            f"  {warning}",
        ]
    )


def test_non_strict_step_and_run_refuse_when_report_has_issues() -> None:
    system = rg.PhasedReactiveSystem(
        phases=[
            rg.Phase(
                "select",
                nodes=(Flag(),),
                transitions=(rg.Goto("nowhere", name="goto"),),
                is_initial=True,
            )
        ],
        strict=False,
    )
    expected = (
        "Cannot step(): compile report is not ok: select.goto: unknown phase target 'nowhere'"
    )

    with pytest.raises(RuntimeError) as step_exc:
        system.step()
    assert str(step_exc.value) == expected

    with pytest.raises(RuntimeError) as run_exc:
        system.run(1)
    assert str(run_exc.value) == expected


def test_compile_report_summary_of_failed_system_lists_issues_and_warnings() -> None:
    report = _inspect(
        Flag(),
        transitions=(
            rg.If(rg.V(Flag.State.flag), rg.terminate, name="a"),
            rg.Else(rg.terminate, name="else-a"),
            rg.If(rg.V(Flag.State.flag), "nowhere", name="b"),
        ),
    )
    summary = report.summary()

    assert summary.startswith("compile report: failed; checks: ")
    assert "\nissues:\n  select.b: unknown phase target 'nowhere'" in summary
    assert "\nwarnings:\n  select.b: transition follows Else 'else-a'" in summary
