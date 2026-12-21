"""Figures of the instance-connection example."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from pathlib import Path

from matplotlib.axes import Axes
from matplotlib.figure import Figure

import regelum as rg
from examples.utils import figstyle


def _trim_yticks(ax: Axes) -> None:
    low, high = ax.get_ylim()
    ax.set_yticks([tick for tick in ax.get_yticks() if low <= tick <= high])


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


def save_all(
    system: rg.PhasedReactiveSystem,
    snapshots: Sequence[Mapping[str, int]],
    output_dir: Path,
) -> None:
    """Write the result figure and the structure graph."""
    output_dir = Path(output_dir)
    figstyle.save(lambda: draw(system, snapshots), output_dir / "instance_connect.svg")
    figstyle.save_graph(system, output_dir / "instance_connect_graph.svg")
