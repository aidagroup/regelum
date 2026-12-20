"""Annotations resolve in the module that declares them, on every supported Python."""

import regelum as rg
from tests.core.node_resolution import _cross_module_base as base


class Sub(base.BaseNode):
    pass


class SubIntegrator(base.BaseIntegrator):
    pass


class SubInheritedUpdate(base.InheritedUpdateBase):
    pass


def _system(*nodes: object) -> rg.PhasedReactiveSystem:
    return rg.PhasedReactiveSystem(
        phases=[
            rg.Phase(
                "p",
                nodes=nodes,  # ty: ignore[invalid-argument-type]
                transitions=(rg.Goto(rg.terminate),),
                is_initial=True,
            )
        ]
    )


def test_subclass_from_other_module_resolves_inherited_state_annotations() -> None:
    node = Sub()
    system = _system(node)

    assert system.compile_report.ok
    assert system.compile_report.checks["consistency"] == "verified"
    system.step()
    assert system.read(node.State.kind) is base.Kind.B


def test_subclass_from_other_module_resolves_inherited_dstate_annotations() -> None:
    system = _system(rg.ODESystem(nodes=(SubIntegrator(),), dt="0.1"))

    assert system.compile_report.ok
    assert system.compile_report.checks["consistency"] == "verified"


def test_subclass_from_other_module_resolves_inherited_update_annotations() -> None:
    system = _system(SubInheritedUpdate())

    assert system.compile_report.ok
    assert system.compile_report.checks["consistency"] == "verified"


def test_deferred_annotations_without_future_import() -> None:
    # On Python >= 3.14 class annotations are evaluated lazily (PEP 649); a field typed
    # with bool must still reach the symbolic encoder as a bool.
    class Flag(rg.Node):
        class State(rg.NodeState):
            ready: bool = rg.var(init=False)

        def update(self) -> "Flag.State":
            return self.State(ready=True)

    flag = Flag()
    system = rg.PhasedReactiveSystem(
        phases=[
            rg.Phase(
                "p",
                nodes=(flag,),
                transitions=(
                    rg.If(rg.V(Flag.State.ready), rg.terminate, name="done"),
                    rg.Else(rg.terminate, name="other"),
                ),
                is_initial=True,
            )
        ]
    )

    assert system.compile_report.ok
    assert system.compile_report.checks["C3:p"] == "verified"
