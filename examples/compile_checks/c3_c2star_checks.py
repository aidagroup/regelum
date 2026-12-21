"""One file, two systems: a C3 violation and an accepted C2* cycle.

Steps:

1. Nodes        - X, Y
2. C3 violation - build_c3_violation
3. C2* accepted - build_c2star_system
"""

from __future__ import annotations

import random

import regelum as rg
from examples.utils import console

# ---------------------------------------------------------------------------
# 1. Nodes
# ---------------------------------------------------------------------------


class X(rg.Node):
    class State(rg.NodeState):
        x: bool = rg.var(init=False)

    def update(self, x: bool = rg.src(lambda: X.State.x)) -> State:
        return self.State(x=x & bool(random.getrandbits(1)))


class Y(rg.Node):
    class State(rg.NodeState):
        y: bool = rg.var(init=False)

    def update(self, y: bool = rg.src(lambda: Y.State.y)) -> State:
        return self.State(y=y & bool(random.getrandbits(1)))


# ---------------------------------------------------------------------------
# 2. C3 violation
# ---------------------------------------------------------------------------


def build_c3_violation() -> rg.PhasedReactiveSystem:
    return rg.PhasedReactiveSystem(
        phases=[
            rg.Phase(
                "phi",
                nodes=(X(),),
                transitions=(
                    rg.If(~rg.V(X.State.x), rg.terminate),
                    rg.If(~rg.V(X.State.x), rg.terminate),
                ),
                is_initial=True,
            )
        ]
    )


# ---------------------------------------------------------------------------
# 3. C2* accepted
# ---------------------------------------------------------------------------


def build_c2star_system() -> rg.PhasedReactiveSystem:
    return rg.PhasedReactiveSystem(
        phases=[
            rg.Phase(
                "0",
                nodes=(X(),),
                transitions=(
                    rg.If(~rg.V(X.State.x) & ~rg.V(Y.State.y), "1"),
                    rg.Else(rg.terminate),
                ),
                is_initial=True,
            ),
            rg.Phase(
                "1",
                nodes=(Y(),),
                transitions=(
                    rg.If(~rg.V(X.State.x) & rg.V(Y.State.y), "0"),
                    rg.Else(rg.terminate),
                ),
            ),
        ]
    )


def main() -> None:
    try:
        build_c3_violation()
    except rg.CompileError as exc:
        issue = exc.report.issues[0]
        print(f"{issue.location}: {issue.message}")
    else:
        raise RuntimeError("Expected C3 violation, but system compiled.")

    system = build_c2star_system()
    console.print_compile_summary(system)
    console.print_check_outcomes(system, "C2*")


if __name__ == "__main__":
    main()
