from __future__ import annotations

import regelum as rg


class Mode(rg.Node):
    class State(rg.NodeState):
        flag: bool = rg.var(init=False)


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

    try:
        build_live_cycle_system()
    except rg.CompileError as exc:
        report = exc.report
        print(f"live cycle: compile={report.ok}, verified={report.verified}")
        for issue in (*report.issues, *report.not_verified):
            print(f"{issue.location}: {issue.message}")
        return
    print("live cycle: compile=True, verified=True")


if __name__ == "__main__":
    main()
