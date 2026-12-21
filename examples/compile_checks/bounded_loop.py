"""Bounded conditional loop with structural depth N.

Pattern: unroll the loop into a linear chain of N phases. Every phase
runs the same body node; each phase has two transitions -- an
early-exit guard going to terminate, and a fall-through to the next
phase. The last phase falls through to terminate.

H is acyclic, so C2 holds vacuously (and therefore C2* and C2'). The
loop body's effect on the runtime state is unconstrained -- the
upper bound N comes purely from graph topology and is independent of
node semantics.

The hyperparameter `max_steps` (= N) is supplied at build time. The
body here is an integer accumulator with an early-exit predicate
"counter >= threshold", but the same scaffold accepts any body node
and any guard.
"""

from __future__ import annotations

import argparse
import sys
from collections.abc import Sequence
from pathlib import Path

from matplotlib.axes import Axes
from matplotlib.figure import Figure

import regelum as rg

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from examples.utils import figstyle

DEFAULT_OUTPUT = Path("docs/assets/examples/compile_checks/bounded_loop.svg")


def _trim_yticks(ax: Axes) -> None:
    low, high = ax.get_ylim()
    ax.set_yticks([tick for tick in ax.get_yticks() if low <= tick <= high])


class Accumulator(rg.Node):
    """Adds `step_size` to its own counter on every run.

    Concrete (deterministic) inhabitant of F_max; the structural
    termination guarantee does not rely on this -- under F_max the
    loop still runs at most max_steps times because H is acyclic.
    """

    def __init__(self, step_size: int = 1) -> None:
        self.step_size = step_size

    class Inputs(rg.NodeInputs):
        counter: int = rg.src("Accumulator.counter")

    class State(rg.NodeState):
        counter: int = rg.var(init=0)

    def update(self, inputs: Inputs) -> State:
        return self.State(counter=inputs.counter + self.step_size)


def build_system(
    max_steps: int,
    threshold: int,
    step_size: int = 1,
) -> rg.PhasedReactiveSystem:
    if max_steps < 1:
        raise ValueError("max_steps must be >= 1")

    early_exit = rg.V("Accumulator.counter") >= threshold
    accumulator = Accumulator(step_size=step_size)

    phases: list[rg.Phase] = []
    for index in range(max_steps):
        is_last = index == max_steps - 1
        next_target = rg.terminate if is_last else f"step_{index + 1}"
        phases.append(
            rg.Phase(
                name=f"step_{index}",
                nodes=(accumulator,),
                transitions=(
                    rg.If(early_exit, rg.terminate, name="early-exit"),
                    rg.If(~early_exit, next_target, name="continue"),
                ),
                is_initial=(index == 0),
            )
        )

    return rg.PhasedReactiveSystem(phases=phases)


def draw(system: rg.PhasedReactiveSystem, runs: Sequence[tuple[str, Sequence[int]]]) -> Figure:
    """Phase chain and the counter after each executed phase of each run."""
    th = figstyle.theme()
    board = figstyle.storyboard(system, side="left", plot_height=3.2)
    ax = board.plots.subplots()
    plotted: list[tuple[str, object]] = []
    for (label, counts), color in reversed(
        list(zip(runs, (th.series[0], th.series[6]), strict=True))
    ):
        x = list(range(len(counts)))
        (line,) = ax.plot(x, counts, color=color, label=label)
        plotted.append((label, line))
    lines = dict(reversed(plotted))
    figstyle.legend(
        ax,
        handles=[lines[label] for label, _ in runs],
        labels=[label for label, _ in runs],
        ncol=1,
    )
    figstyle.title(ax, "Counter per phase", unit="Accumulator.counter")
    longest = max(len(counts) for _, counts in runs)
    highest = max(max(counts) for _, counts in runs)
    ax.set_xticks(range(longest))
    ax.set_yticks(range(highest + 1))
    ax.set_ylim(0, highest + 0.35)
    _trim_yticks(ax)
    ax.set_xlabel("executed phase")
    ax.set_xlim(0, longest - 1)
    return board.fig


def main() -> None:
    parser = argparse.ArgumentParser(description="Run the bounded loop compile check.")
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()

    print("=== bounded loop, max_steps=8, threshold=3 ===")
    system = build_system(max_steps=8, threshold=3)
    report = system.compile_report
    print(f"compile ok = {report.ok}, verified = {report.verified}, issues = {len(report.issues)}")

    records = system.step()
    trace = " -> ".join(record.phase for record in records)
    snap = system.snapshot()
    print(f"trace      = {trace} -> stop")
    print(f"final c    = {snap['Accumulator.counter']}")
    print(f"steps run  = {len(records)}  (early exit at threshold=3)")
    counts_early = [0] + [int(record.state["counter"]) for record in records]

    print()
    print("=== bounded loop, max_steps=4, threshold=999 (cap dominates) ===")
    capped = build_system(max_steps=4, threshold=999)
    print(f"compile ok = {capped.compile_report.ok}, verified = {capped.compile_report.verified}")
    capped_records = capped.step()
    trace = " -> ".join(record.phase for record in capped_records)
    print(f"trace      = {trace} -> stop")
    print(f"final c    = {capped.snapshot()['Accumulator.counter']}")
    print(f"steps run  = {len(capped_records)}  (no early exit, cap = 4)")
    counts_capped = [0] + [int(record.state["counter"]) for record in capped_records]

    runs = [
        ("max_steps=8, threshold=3", counts_early),
        ("max_steps=4, threshold=999", counts_capped),
    ]
    figstyle.save(lambda: draw(system, runs), args.output)


if __name__ == "__main__":
    main()
