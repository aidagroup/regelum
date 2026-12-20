import regelum as rg
from examples.compile_checks.bounded_loop import build_system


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
