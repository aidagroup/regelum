from examples.compile_checks.c2star_split_writes import build_system


def test_c2star_split_writes_example_compiles() -> None:
    system = build_system(p_x=0.0, p_y=1.0, seed=0)

    assert system.compile_report.ok


def test_c2star_split_writes_example_is_deterministic_and_uses_arguments() -> None:
    import random

    random.seed(12345)
    expected_global_value = random.random()
    random.seed(12345)

    first = build_system(p_x=0.0, p_y=1.0, seed=0)
    second = build_system(p_x=0.0, p_y=1.0, seed=0)
    first.step()
    second.step()

    assert first.snapshot() == {"X.x": False, "Y.y": True}
    assert second.snapshot() == first.snapshot()
    assert random.random() == expected_global_value

    third = build_system(p_x=1.0, p_y=0.0, seed=0)
    third.step()
    assert third.snapshot() == {"X.x": True, "Y.y": False}

    fourth = build_system(p_x=0.0, p_y=0.0, seed=0)
    fourth.step()
    assert fourth.snapshot() == {"X.x": False, "Y.y": False}
