"""C3 violation: two identical guards overlap in one phase.

Steps:

1. Nodes  - X
2. Wiring - build_system declares two identical If guards in phase phi
"""

from __future__ import annotations

import regelum as rg

# ---------------------------------------------------------------------------
# 1. Nodes
# ---------------------------------------------------------------------------


class X(rg.Node):
    class State(rg.NodeState):
        x: bool = rg.var(init=False)


# ---------------------------------------------------------------------------
# 2. Wiring
# ---------------------------------------------------------------------------


def build_system() -> rg.PhasedReactiveSystem:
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
        ],
    )


def main() -> None:
    try:
        build_system()
    except rg.CompileError as exc:
        for issue in exc.report.issues:
            print(f"{issue.location}: {issue.message}")
        return
    raise RuntimeError("Expected C3 violation, but system compiled.")


if __name__ == "__main__":
    main()
