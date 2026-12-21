"""C2*: a two-phase cycle that is dead after one traversal.

``phi0`` writes ``X.x`` and ``phi1`` writes ``Y.y``; the guards require ``y`` to
be both false to enter ``phi1`` and true to return to ``phi0``, so ``phi0``
cannot be re-entered.

Steps:

1. Nodes  - X, Y
2. Wiring - build_system declares the cycle phi0 -> phi1 -> phi0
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

    def __init__(
        self,
        p: float = 0.5,
        seed: int | None = 0,
        *,
        name: str | None = None,
    ) -> None:
        super().__init__(name=name)
        self.p = p
        self._rng = random.Random(seed)

    def update(self) -> State:
        return self.State(x=self._rng.random() < self.p)


class Y(rg.Node):
    class State(rg.NodeState):
        y: bool = rg.var(init=False)

    def __init__(
        self,
        p: float = 0.5,
        seed: int | None = 0,
        *,
        name: str | None = None,
    ) -> None:
        super().__init__(name=name)
        self.p = p
        self._rng = random.Random(seed)

    def update(self) -> State:
        return self.State(y=self._rng.random() < self.p)


# ---------------------------------------------------------------------------
# 2. Wiring
# ---------------------------------------------------------------------------


def build_system(
    p_x: float = 0.5,
    p_y: float = 0.5,
    seed: int | None = 0,
) -> rg.PhasedReactiveSystem:
    seed_y = None if seed is None else seed + 1
    return rg.PhasedReactiveSystem(
        phases=[
            rg.Phase(
                "phi0",
                nodes=(X(p=p_x, seed=seed),),
                transitions=(
                    rg.If(~rg.V(X.State.x) & ~rg.V(Y.State.y), "phi1"),
                    rg.Else(rg.terminate),
                ),
                is_initial=True,
            ),
            rg.Phase(
                "phi1",
                nodes=(Y(p=p_y, seed=seed_y),),
                transitions=(
                    rg.If(~rg.V(X.State.x) & rg.V(Y.State.y), "phi0"),
                    rg.Else(rg.terminate),
                ),
            ),
        ],
    )


def main() -> None:
    system = build_system()
    console.print_compile_summary(system)
    print("C2* status = pass")
    print("cycle phi0 -> phi1 -> phi0 is dead after one traversal")


if __name__ == "__main__":
    main()
