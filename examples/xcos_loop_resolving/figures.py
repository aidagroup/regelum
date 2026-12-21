"""Figures of the Xcos algebraic-loop example."""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

from matplotlib.axes import Axes
from matplotlib.figure import Figure

import regelum as rg
from examples.utils import figstyle

LoopSample = tuple[int, float, float, float]


def _trim_yticks(ax: Axes) -> None:
    low, high = ax.get_ylim()
    ax.set_yticks([tick for tick in ax.get_yticks() if low <= tick <= high])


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


def save_all(
    system: rg.PhasedReactiveSystem,
    samples: Sequence[LoopSample],
    output_dir: Path,
) -> None:
    """Write the result figure and the structure graph."""
    output_dir = Path(output_dir)
    figstyle.save(lambda: draw(system, samples), output_dir / "xcos_loop_resolving.svg")
    figstyle.save_graph(system, output_dir / "xcos_loop_resolving_graph.svg")
