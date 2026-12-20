from __future__ import annotations

import pytest

import regelum as rg


class Counter(rg.Node):
    class State(rg.NodeState):
        value: int = rg.var(init=0)

    def update(self, value: int = rg.src(lambda: Counter.State.value)) -> State:
        return self.State(value=value + 1)


def _system(**kwargs: object) -> rg.PhasedReactiveSystem:
    return rg.PhasedReactiveSystem(
        phases=[
            rg.Phase(
                "count",
                nodes=(Counter(),),
                transitions=(rg.Goto(rg.terminate),),
                is_initial=True,
            )
        ],
        **kwargs,  # type: ignore[arg-type]
    )


def test_history_is_unbounded_by_default() -> None:
    system = _system()
    system.run(25)
    assert len(system.history) == 25
    assert system.history_limit is None


def test_history_limit_keeps_most_recent_records() -> None:
    system = _system(history_limit=3)
    system.run(10)
    assert [record.state["value"] for record in system.history] == [8, 9, 10]
    assert system.read(Counter.State.value) == 10


def test_history_limit_zero_keeps_no_records_but_step_returns_them() -> None:
    system = _system(history_limit=0)
    records = system.step()
    assert [record.node for record in records] == ["Counter"]
    assert system.history == ()


def test_history_limit_survives_reset() -> None:
    system = _system(history_limit=2)
    system.run(5)
    system.reset()
    assert system.history == ()
    system.run(5)
    assert len(system.history) == 2


def test_negative_history_limit_is_rejected() -> None:
    with pytest.raises(ValueError, match="history_limit"):
        _system(history_limit=-1)
