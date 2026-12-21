import pytest

import regelum as rg
from tests.core.system._support import _tick_system


def test_compile_rejects_unknown_input_source() -> None:
    class Broken(rg.Node):
        class Inputs(rg.NodeInputs):
            value: float = rg.src("Missing.State.value")

        class State(rg.NodeState):
            result: float = rg.var(init=0.0)

    with pytest.raises(rg.CompileError) as exc_info:
        _tick_system([Broken()])

    assert not exc_info.value.report.ok
    assert exc_info.value.report.issues[0].location == "Broken.value"


def test_compile_rejects_unconnected_input() -> None:
    class Broken(rg.Node):
        class Inputs(rg.NodeInputs):
            value: float = rg.src()

        class State(rg.NodeState):
            result: float = rg.var(init=0.0)

    with pytest.raises(rg.CompileError) as exc_info:
        _tick_system([Broken()])

    assert not exc_info.value.report.ok
    assert exc_info.value.report.issues[0].location == "Broken.value"


def test_compile_rejects_duplicate_state_paths() -> None:
    class Source(rg.Node):
        class State(rg.NodeState):
            value: float = rg.var(init=0.0)

    with pytest.raises(rg.CompileError) as exc_info:
        _tick_system([Source(name="source"), Source(name="source")])

    assert not exc_info.value.report.ok
    assert exc_info.value.report.issues[0].location == "source.value"


def test_compile_rejects_missing_state_initial_value_before_first_read() -> None:
    class Source(rg.Node):
        class Inputs(rg.NodeInputs):
            previous: float = rg.src(lambda: Source.State.value)

        class State(rg.NodeState):
            value: float = rg.var()

        def update(self, inputs: Inputs) -> State:
            return self.State(value=inputs.previous + 1)

    with pytest.raises(rg.CompileError) as exc_info:
        _tick_system([Source()])

    assert not exc_info.value.report.ok
    assert exc_info.value.report.issues[0].location == "Source.value"
    assert exc_info.value.report.state_vars_without_initial == ("Source.value",)
    assert exc_info.value.report.required_initial_state_vars == {
        "Source.value": ("Source.previous",)
    }
    assert (
        exc_info.value.report.issues[0].message
        == "state variable 'Source.value' has no initial value and is read before it "
        "is written by ('Source.previous',); declare an initial value with "
        "rg.var(init=...) or pass initial_state"
    )


def test_state_var_without_initial_is_allowed_when_written_before_read() -> None:
    class Source(rg.Node):
        class State(rg.NodeState):
            value: int = rg.var()

        def update(self) -> State:
            return self.State(value=5)

    class Sink(rg.Node):
        class Inputs(rg.NodeInputs):
            value: int = rg.src(lambda: Source.State.value)

        class State(rg.NodeState):
            seen: int = rg.var(init=0)

        def update(self, inputs: Inputs) -> State:
            return self.State(seen=inputs.value)

    source = Source()
    sink = Sink()
    system = rg.PhasedReactiveSystem(
        phases=[
            rg.Phase(
                "copy",
                nodes=(sink, source),
                transitions=(rg.Goto(rg.terminate),),
                is_initial=True,
            ),
        ],
    )

    assert "Source.value" not in system.snapshot()
    assert system.compile_report.state_vars_without_initial == ("Source.value",)
    assert "Source.value" not in system.compile_report.minimal_initial_state_vars
    assert system.compile_report.required_initial_state_vars == {}
    assert system.compile_report.phase_schedules["copy"] == ("Source", "Sink")
    assert system.compile_report.phase_dependency_edges["copy"] == (("Source", "Sink"),)

    system.step()

    assert system.snapshot()["Source.value"] == 5
    assert system.snapshot()["Sink.seen"] == 5


def test_system_can_be_created_with_compile_issues_in_non_strict_mode() -> None:
    class Broken(rg.Node):
        class Inputs(rg.NodeInputs):
            value: int

        class State(rg.NodeState):
            seen: int

        def update(self, inputs: Inputs) -> State:
            return self.State(seen=inputs.value)

    system = _tick_system([Broken()], strict=False)

    assert not system.compile_report.ok
    assert system.compile_report.unlinked_inputs == ("Broken.value",)
    assert system.compile_report.minimal_initial_state_vars == ()
    assert system.compile_report.state_vars_without_initial == ("Broken.seen",)


def test_previous_state_parameter_requires_initial_value_for_each_state_var() -> None:
    class Pair(rg.Node):
        class State(rg.NodeState):
            left: int = rg.var(init=0)
            right: int

        def update(self, prev_state: State) -> State:
            return self.State(left=prev_state.left, right=prev_state.right)

    with pytest.raises(rg.CompileError) as exc_info:
        _tick_system([Pair()])

    report = exc_info.value.report
    assert [(issue.location, issue.message) for issue in report.issues] == [
        (
            "Pair.right",
            "state variable 'Pair.right' has no initial value and is read before it "
            "is written by ('Pair.update(prev_state)',); declare an initial value with "
            "rg.var(init=...) or pass initial_state",
        )
    ]
    assert report.required_initial_state_vars == {
        "Pair.left": ("Pair.update(prev_state)",),
        "Pair.right": ("Pair.update(prev_state)",),
    }
    assert report.state_vars_without_initial == ("Pair.right",)


def test_previous_state_parameter_accepts_initial_state_override() -> None:
    class Counter(rg.Node):
        class State(rg.NodeState):
            count: int

        def update(self, prev_state: State) -> State:
            return self.State(count=prev_state.count + 1)

    counter = Counter()
    system = rg.PhasedReactiveSystem(
        phases=[
            rg.Phase(
                "tick",
                nodes=(counter,),
                transitions=(rg.Goto(rg.terminate),),
                is_initial=True,
            )
        ],
        initial_state={counter.State.count: 10},
    )

    assert system.compile_report.ok
    assert system.compile_report.required_initial_state_vars == {
        "Counter.count": ("Counter.update(prev_state)",)
    }
    system.step()
    assert system.read(counter.State.count) == 11


def test_compile_rejects_state_read_from_later_phase_without_initial() -> None:
    class Writer(rg.Node):
        class State(rg.NodeState):
            value: int

        def update(self) -> State:
            return self.State(value=1)

    class Reader(rg.Node):
        class Inputs(rg.NodeInputs):
            value: int = rg.src(lambda: Writer.State.value)

        class State(rg.NodeState):
            seen: int = rg.var(init=0)

        def update(self, inputs: Inputs) -> State:
            return self.State(seen=inputs.value)

    with pytest.raises(rg.CompileError) as exc_info:
        rg.PhasedReactiveSystem(
            phases=[
                rg.Phase(
                    "read",
                    nodes=(Reader(),),
                    transitions=(rg.Goto("write"),),
                    is_initial=True,
                ),
                rg.Phase(
                    "write",
                    nodes=(Writer(),),
                    transitions=(rg.Goto(rg.terminate),),
                ),
            ],
        )

    report = exc_info.value.report
    assert [(issue.location, issue.message) for issue in report.issues] == [
        (
            "Writer.value",
            "state variable 'Writer.value' has no initial value and is read before it "
            "is written by ('Reader.value',); declare an initial value with "
            "rg.var(init=...) or pass initial_state",
        )
    ]
    assert report.required_initial_state_vars == {"Writer.value": ("Reader.value",)}


def test_state_read_from_earlier_phase_needs_no_initial_value() -> None:
    class Writer(rg.Node):
        class State(rg.NodeState):
            value: int

        def update(self) -> State:
            return self.State(value=1)

    class Reader(rg.Node):
        class Inputs(rg.NodeInputs):
            value: int = rg.src(lambda: Writer.State.value)

        class State(rg.NodeState):
            seen: int = rg.var(init=0)

        def update(self, inputs: Inputs) -> State:
            return self.State(seen=inputs.value)

    system = rg.PhasedReactiveSystem(
        phases=[
            rg.Phase(
                "write",
                nodes=(Writer(),),
                transitions=(rg.Goto("read"),),
                is_initial=True,
            ),
            rg.Phase(
                "read",
                nodes=(Reader(),),
                transitions=(rg.Goto(rg.terminate),),
            ),
        ],
    )

    assert system.compile_report.ok
    assert system.compile_report.required_initial_state_vars == {}
    system.step()
    assert system.snapshot() == {"Writer.value": 1, "Reader.seen": 1}
