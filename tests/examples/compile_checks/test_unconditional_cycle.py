import pytest

import regelum as rg
from examples.compile_checks.unconditional_cycle import build_system


def test_unconditional_cycle_example_fails_c2star() -> None:
    with pytest.raises(rg.CompileError) as exc_info:
        build_system()

    assert exc_info.value.report.issues == ()
    assert any(
        issue.location == "SCC {a, b}"
        and issue.message
        == "C2*: path of length N_S=2 exists in the declared-interface abstraction; "
        "termination not certified"
        for issue in exc_info.value.report.not_verified
    )
