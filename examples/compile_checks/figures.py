"""Figures of the bounded-loop compile check."""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

from matplotlib.axes import Axes
from matplotlib.figure import Figure

import regelum as rg
from examples.utils import figstyle


def _trim_yticks(ax: Axes) -> None:
    low, high = ax.get_ylim()
    ax.set_yticks([tick for tick in ax.get_yticks() if low <= tick <= high])


def draw(
    system: rg.PhasedReactiveSystem,
    runs: Sequence[tuple[str, Sequence[int]]],
) -> Figure:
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


def save_all(
    system: rg.PhasedReactiveSystem,
    runs: Sequence[tuple[str, Sequence[int]]],
    output_dir: Path,
) -> None:
    """Write the result figure and the structure graph."""
    output_dir = Path(output_dir)
    figstyle.save(lambda: draw(system, runs), output_dir / "compile_checks.svg")
    figstyle.save_graph(system, output_dir / "compile_checks_graph.svg")
