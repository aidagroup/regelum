"""Reproduce the Scilab/Xcos algebraic-loop example with Regelum phases.

Companion screenshots:
- scilab_algebraic_loop.png: literal feedback diagram rejected by Xcos.
- scilab_resolved.png: Xcos repair with an explicit fixed-delay block.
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

DEFAULT_TICKS = 10
DEFAULT_OUTPUT = Path("docs/assets/examples/xcos_loop_resolving/xcos_loop_resolving.svg")
LoopSample = tuple[int, float, float, float]


def _trim_yticks(ax: Axes) -> None:
    low, high = ax.get_ylim()
    ax.set_yticks([tick for tick in ax.get_yticks() if low <= tick <= high])


class Constant(rg.Node):
    constant: float = 1.0

    class State(rg.NodeState):
        value: float = rg.var(init=lambda self: self.constant)

    def update(self) -> State:
        return self.State(value=self.constant)


class Sum(rg.Node):
    class State(rg.NodeState):
        total: float = rg.var(init=0.0)

    def update(
        self,
        left: float = rg.src(Constant.State.value),
        feedback: float = rg.src(lambda: Gain.State.output),
    ) -> State:
        return self.State(total=left + feedback)


class Gain(rg.Node):
    gain: float = -1.0

    class State(rg.NodeState):
        output: float = rg.var(init=0.0)

    def update(self, signal: float = rg.src(Sum.State.total)) -> State:
        return self.State(output=self.gain * signal)


class Trash(rg.Node):
    class State(rg.NodeState):
        last: float = rg.var(init=0.0)
        samples: list[float] = rg.var(init=list)

    def update(
        self,
        value: float = rg.src(Gain.State.output),
        samples: list[float] = rg.src(lambda: Trash.State.samples),
    ) -> State:
        return self.State(last=value, samples=samples + [value])


def build_system() -> rg.PhasedReactiveSystem:
    return rg.PhasedReactiveSystem(
        phases=[
            rg.Phase(
                "sum",
                nodes=(Constant(), Sum()),
                transitions=(rg.Goto("gain"),),
                is_initial=True,
            ),
            rg.Phase(
                "gain",
                nodes=(Gain(), Trash()),
                transitions=(rg.Goto(rg.terminate),),
            ),
        ],
    )


def draw(system: rg.PhasedReactiveSystem, samples: Sequence[LoopSample]) -> Figure:
    """Phase graph and the tick signals of the phase-scheduled loop."""
    th = figstyle.theme()
    ticks = [sample[0] for sample in samples]
    sums = [sample[1] for sample in samples]
    gains = [sample[2] for sample in samples]
    trashes = [sample[3] for sample in samples]

    board = figstyle.storyboard(system, side="left", plot_height=3.4)
    sum_ax, trash_ax = board.plots.subplots(2, 1, sharex=True)
    sum_ax.plot(ticks, sums, color=th.series[0], label="Sum.total")
    sum_ax.plot(ticks, gains, color=th.series[6], label="Gain.output")
    figstyle.title(sum_ax, "Sum and gain", unit="signal value")
    figstyle.legend(sum_ax)
    sum_ax.set_ylim(-1.1, 1.1)
    _trim_yticks(sum_ax)

    trash_ax.plot(ticks, trashes, color=th.series[2])
    figstyle.title(trash_ax, "Recorded gain output", unit="signal value")
    trash_ax.set_ylim(-1.1, 1.1)
    _trim_yticks(trash_ax)
    trash_ax.set_xlabel("tick")
    trash_ax.set_xlim(ticks[0], ticks[-1])
    return board.fig


def main() -> None:
    parser = argparse.ArgumentParser(description="Run the Scilab algebraic-loop example.")
    parser.add_argument("--ticks", type=int, default=DEFAULT_TICKS)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()

    print("=== literal diagram ===")
    try:
        rg.PhasedReactiveSystem(
            phases=[
                rg.Phase(
                    "literal-loop",
                    nodes=(Constant(), Sum(), Gain(), Trash()),
                    transitions=(rg.Goto(rg.terminate),),
                    is_initial=True,
                )
            ],
        )
    except rg.CompileError as exc:
        for issue in exc.report.issues:
            print(f"{issue.location}: {issue.message}")

    print("\n=== phase-scheduled feedback ===")
    system = build_system()
    report = system.compile_report
    print(f"compile ok = {report.ok}, verified = {report.verified}")
    samples: list[LoopSample] = []
    for tick in range(1, max(args.ticks, 5) + 1):
        system.step()
        s = system.snapshot()
        samples.append((tick, s["Sum.total"], s["Gain.output"], s["Trash.last"]))
        if tick <= 5:
            print(
                f"tick {tick}: sum={s['Sum.total']}, gain={s['Gain.output']}, trash={s['Trash.last']}"
            )
    figstyle.save(lambda: draw(system, samples[: args.ticks]), args.output)


if __name__ == "__main__":
    main()
