"""C2* not verified: two empty phases loop unconditionally.

Steps:

1. Wiring - build_system declares a <-> b with Goto transitions
"""

from __future__ import annotations

import regelum as rg

# ---------------------------------------------------------------------------
# 1. Wiring
# ---------------------------------------------------------------------------


def build_system() -> rg.PhasedReactiveSystem:
    return rg.PhasedReactiveSystem(
        phases=[
            rg.Phase(
                "a",
                nodes=(),
                transitions=(rg.Goto("b"),),
                is_initial=True,
            ),
            rg.Phase(
                "b",
                nodes=(),
                transitions=(rg.Goto("a"),),
            ),
        ],
    )


def main() -> None:
    try:
        build_system()
    except rg.CompileError as exc:
        for issue in (*exc.report.issues, *exc.report.not_verified):
            print(f"{issue.location}: {issue.message}")
        return
    raise RuntimeError("Expected C2* not_verified, but system compiled.")


if __name__ == "__main__":
    main()
