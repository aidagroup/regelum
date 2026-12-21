from __future__ import annotations

import argparse
import sys
from collections.abc import Mapping, Sequence
from pathlib import Path

from matplotlib.axes import Axes
from matplotlib.figure import Figure

import regelum as rg

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from examples.utils import figstyle

DEFAULT_STEPS = 5
DEFAULT_OUTPUT = Path("docs/assets/examples/instance_connect/instance_connect.svg")


def _trim_yticks(ax: Axes) -> None:
    low, high = ax.get_ylim()
    ax.set_yticks([tick for tick in ax.get_yticks() if low <= tick <= high])


class NumberSource(rg.Node):
    class State(rg.NodeState):
        value: int = rg.var(init=0)

    def __init__(self, value: int, *, name: str | None = None) -> None:
        super().__init__(name=name)
        self.value = value

    def update(self) -> State:
        return self.State(value=self.value)


class Accumulator(rg.Node):
    class Inputs(rg.NodeInputs):
        value: int = rg.src()
        total: int = rg.src()

    class State(rg.NodeState):
        total: int = rg.var(init=0)

    def update(self, inputs: Inputs) -> State:
        return self.State(total=inputs.total + inputs.value)


def build_system() -> rg.PhasedReactiveSystem:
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


def draw(system: rg.PhasedReactiveSystem, snapshots: Sequence[Mapping[str, int]]) -> Figure:
    """Phase graph and the accumulator totals of the run."""
    th = figstyle.theme()
    ticks = list(range(len(snapshots)))
    totals_a = [snapshot["accumulator_a.total"] for snapshot in snapshots]
    totals_b = [snapshot["accumulator_b.total"] for snapshot in snapshots]
    source_a = [snapshot["source_a.value"] for snapshot in snapshots][-1]
    source_b = [snapshot["source_b.value"] for snapshot in snapshots][-1]

    board = figstyle.storyboard(system, side="left", plot_height=3.2)
    ax = board.plots.subplots()
    ax.plot(ticks, totals_a, color=th.series[0], label="accumulator_a")
    ax.plot(ticks, totals_b, color=th.series[6], label="accumulator_b")
    figstyle.reference_line(ax, float(source_a), "source_a")
    figstyle.reference_line(ax, float(source_b), "source_b")
    figstyle.title(ax, "Accumulator totals", unit="count")
    figstyle.legend(ax)
    _trim_yticks(ax)
    ax.set_xlabel("tick")
    ax.set_xlim(ticks[0], ticks[-1])
    return board.fig


def main() -> None:
    parser = argparse.ArgumentParser(description="Run the instance connection example.")
    parser.add_argument("--steps", type=int, default=DEFAULT_STEPS)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()

    system = build_system()
    print("inputs:", system.compile_report.inputs)
    snapshots = [system.snapshot()]
    print("initial:", snapshots[0])
    for _ in range(max(args.steps, 3)):
        system.step()
        snapshots.append(system.snapshot())
    print("after 3 ticks:", snapshots[3])
    figstyle.save(lambda: draw(system, snapshots[: args.steps + 1]), args.output)


if __name__ == "__main__":
    main()
