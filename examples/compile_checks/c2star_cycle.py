"""C2*: a dead symbolic cycle passes, a live symbolic cycle is not verified.

Steps:

1. Nodes        - Mode
2. Dead cycle   - build_dead_cycle_system (Mode only in phase a)
3. Live cycle   - build_live_cycle_system (Mode in both phases a and b)
"""

from __future__ import annotations

import regelum as rg
from examples.utils import console

# ---------------------------------------------------------------------------
# 1. Nodes
# ---------------------------------------------------------------------------


class Mode(rg.Node):
    class State(rg.NodeState):
        flag: bool = rg.var(init=False)


# ---------------------------------------------------------------------------
# 2. Dead cycle
# ---------------------------------------------------------------------------


def build_dead_cycle_system() -> rg.PhasedReactiveSystem:
    mode = Mode()
    return rg.PhasedReactiveSystem(
        phases=[
            rg.Phase(
                "a",
                nodes=(mode,),
                transitions=(
                    rg.If(rg.V(Mode.State.flag), "b", name="to-b"),
                    rg.If(~rg.V(Mode.State.flag), rg.terminate, name="stop-a"),
                ),
                is_initial=True,
            ),
            rg.Phase(
                "b",
                nodes=(),
                transitions=(
                    rg.If(~rg.V(Mode.State.flag), "a", name="to-a"),
                    rg.If(rg.V(Mode.State.flag), rg.terminate, name="stop-b"),
                ),
            ),
        ],
    )


# ---------------------------------------------------------------------------
# 3. Live cycle
# ---------------------------------------------------------------------------


def build_live_cycle_system() -> rg.PhasedReactiveSystem:
    mode = Mode()
    return rg.PhasedReactiveSystem(
        phases=[
            rg.Phase(
                "a",
                nodes=(mode,),
                transitions=(
                    rg.If(rg.V(Mode.State.flag), "b", name="to-b"),
                    rg.If(~rg.V(Mode.State.flag), rg.terminate, name="stop-a"),
                ),
                is_initial=True,
            ),
            rg.Phase(
                "b",
                nodes=(mode,),
                transitions=(
                    rg.If(rg.V(Mode.State.flag), "a", name="to-a"),
                    rg.If(~rg.V(Mode.State.flag), rg.terminate, name="stop-b"),
                ),
            ),
        ],
    )


def main() -> None:
    try:
        dead = build_dead_cycle_system()
    except rg.CompileError as exc:
        report = exc.report
        print(f"dead cycle: compile={report.ok}, verified={report.verified}")
        for issue in (*report.issues, *report.not_verified):
            print(f"{issue.location}: {issue.message}")
    else:
        report = dead.compile_report
        print(f"dead cycle: compile={report.ok}, verified={report.verified}")
        console.print_compile_summary(dead)

    try:
        build_live_cycle_system()
    except rg.CompileError as exc:
        report = exc.report
        print(f"live cycle: compile={report.ok}, verified={report.verified}")
        for issue in (*report.issues, *report.not_verified):
            print(f"{issue.location}: {issue.message}")
        return
    raise RuntimeError("Expected C2* not_verified for the live cycle.")


if __name__ == "__main__":
    main()
