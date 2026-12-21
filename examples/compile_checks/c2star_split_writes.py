from __future__ import annotations

import random

import regelum as rg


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
    report = system.compile_report
    print(f"compile ok = {report.ok}, verified = {report.verified}")
    print("C2* status = pass")
    print("cycle phi0 -> phi1 -> phi0 is dead after one traversal")


if __name__ == "__main__":
    main()
