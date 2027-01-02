"""Post-instantiation connections for two instances of each node class.

Two ``NumberSource`` instances publish different constants and two
``Accumulator`` instances add a source value to their own previous total.  The
node classes declare their inputs unconnected (``rg.src()``); ``build_system``
wires them after construction with ``rg.port(...).connect(...)`` so each
accumulator reads its own source and its own previous total.

Steps (the sections of this file and of the documentation page):

1. Nodes   - NumberSource, Accumulator
2. Wiring  - build_system
3. Run     - run, print_result, Options, main
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path

import regelum as rg
from examples.instance_connect import figures
from examples.utils import cli, console

# ---------------------------------------------------------------------------
# 1. Nodes
# ---------------------------------------------------------------------------


class NumberSource(rg.Node):
    """Publishes a constant value from its own state."""

    class State(rg.NodeState):
        value: int = rg.var(init=0)

    def __init__(self, value: int, *, name: str | None = None) -> None:
        super().__init__(name=name)
        self.value = value

    def update(self) -> State:
        return self.State(value=self.value)


class Accumulator(rg.Node):
    """Adds its unconnected ``value`` input to its previous ``total``."""

    class Inputs(rg.NodeInputs):
        value: int = rg.src()
        total: int = rg.src()

    class State(rg.NodeState):
        total: int = rg.var(init=0)

    def update(self, inputs: Inputs) -> State:
        return self.State(total=inputs.total + inputs.value)


# ---------------------------------------------------------------------------
# 2. Wiring
# ---------------------------------------------------------------------------


def build_system() -> rg.PhasedReactiveSystem:
    """Instantiate both pairs and connect every input explicitly."""
    source_a = NumberSource(3, name="source_a")
    source_b = NumberSource(7, name="source_b")
    accumulator_a = Accumulator(name="accumulator_a")
    accumulator_b = Accumulator(name="accumulator_b")

    rg.port(accumulator_a.Inputs.value).connect(source_a.State.value)
    rg.port(accumulator_a.State.total).connect(accumulator_a.Inputs.total)
    rg.port(source_b.State.value).connect(accumulator_b.Inputs.value)
    rg.port(accumulator_b.Inputs.total).connect(accumulator_b.State.total)

    return rg.PhasedReactiveSystem(
        phases=[
            rg.Phase(
                "accumulate",
                nodes=(source_a, source_b, accumulator_a, accumulator_b),
                transitions=(rg.Goto(rg.terminate),),
                is_initial=True,
            )
        ],
    )


# ---------------------------------------------------------------------------
# 3. Run
# ---------------------------------------------------------------------------
DEFAULT_STEPS = 5  # ticks of the default run


def run(system: rg.PhasedReactiveSystem, steps: int = DEFAULT_STEPS) -> list[Mapping[str, int]]:
    """Step ``system`` once per tick and return the snapshot before and after every tick."""
    snapshots: list[Mapping[str, int]] = [system.snapshot()]
    for _ in range(steps):
        system.step()
        snapshots.append(system.snapshot())
    return snapshots


def print_result(
    system: rg.PhasedReactiveSystem, snapshots: list[Mapping[str, int]], output_dir: Path
) -> None:
    """Print the resolved inputs, the first and the last snapshot and the figure path."""
    print("inputs:", system.compile_report.inputs)
    print("initial:", snapshots[0])
    print(f"after {len(snapshots) - 1} ticks:", snapshots[-1])
    print(f"figure = {output_dir / 'instance_connect.svg'}")


@dataclass(frozen=True)
class Options:
    """Run the instance-connection example."""

    steps: int = DEFAULT_STEPS
    """Number of ticks."""
    output_dir: Path = Path("docs/assets/examples/instance_connect")
    """Where the result figure, the structure graph and the animation are written."""


def main() -> None:
    options = cli.parse(Options)
    system = build_system()
    console.print_compile_summary(system)
    snapshots = run(system, options.steps)
    figures.save_all(system, snapshots, options.output_dir)
    print_result(system, snapshots, options.output_dir)


if __name__ == "__main__":
    main()
