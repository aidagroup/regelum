"""Base node classes used by ``test_cross_module_annotations``.

The annotations here refer to names (``Kind``, ``np``) that the subclassing test module
does not import, so they resolve only in this module.
"""

from __future__ import annotations

import enum

import numpy as np

import regelum as rg


class Kind(enum.Enum):
    A = 1
    B = 2


class BaseNode(rg.Node):
    class State(rg.NodeState):
        kind: Kind = rg.var(init=Kind.A)
        arr: np.ndarray = rg.var(init=None)

    def update(self) -> State:
        return self.State(kind=Kind.B, arr=np.zeros(2))


class BaseIntegrator(rg.ODENode):
    class State(rg.NodeState):
        x: float = rg.var(init=0.0)

    def dstate(self, state: State, *, time: np.ndarray | float) -> State:  # ty: ignore[invalid-method-override]
        return self.State(x=1.0)


class InheritedUpdateBase(rg.Node):
    class State(rg.NodeState):
        count: int = rg.var(init=0)

    def update(self, kind: Kind = Kind.A) -> State:
        return self.State(count=self.State.count + (1 if kind is Kind.A else 0))
