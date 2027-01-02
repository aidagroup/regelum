"""Figures and animation of the instance-connection example."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from pathlib import Path

from matplotlib.figure import Figure
from matplotlib.lines import Line2D

import regelum as rg
from examples.utils import animation, figstyle


def _board(
    system: rg.PhasedReactiveSystem,
    snapshots: Sequence[Mapping[str, int]],
    legend: str = "above",
) -> tuple[figstyle.Board, tuple[Line2D, Line2D]]:
    """Phase graph beside the two accumulator totals; returns the board and the lines."""
    th = figstyle.theme()
    ticks = list(range(len(snapshots)))

    board = figstyle.storyboard(system, side="left", plot_height=3.2)
    ax = board.plots.subplots()
    (line_a,) = ax.plot(
        ticks,
        [snapshot["accumulator_a.total"] for snapshot in snapshots],
        color=th.series[0],
        label="accumulator_a",
        marker="o",
        markersize=3.2,
    )
    (line_b,) = ax.plot(
        ticks,
        [snapshot["accumulator_b.total"] for snapshot in snapshots],
        color=th.series[6],
        label="accumulator_b",
        marker="o",
        markersize=3.2,
    )
    figstyle.reference_line(ax, float(snapshots[-1]["source_a.value"]), "source_a")
    figstyle.reference_line(ax, float(snapshots[-1]["source_b.value"]), "source_b")
    figstyle.title(ax, "Accumulator totals", unit="count")
    figstyle.legend(ax, where=legend)
    figstyle.trim_yticks(ax)
    ax.set_xlabel("tick")
    ax.set_xlim(ticks[0], ticks[-1])
    return board, (line_a, line_b)


def draw(system: rg.PhasedReactiveSystem, snapshots: Sequence[Mapping[str, int]]) -> Figure:
    """Phase graph and the accumulator totals of the run."""
    return _board(system, snapshots)[0].fig


def accumulate_scene(
    system: rg.PhasedReactiveSystem, snapshots: Sequence[Mapping[str, int]]
) -> animation.Scene:
    """Scene: two frames per tick; the phase lights up while both totals grow by their source."""
    board, (line_a, line_b) = _board(system, snapshots, legend="upper left")
    ticks = list(range(len(snapshots)))
    totals_a = [snapshot["accumulator_a.total"] for snapshot in snapshots]
    totals_b = [snapshot["accumulator_b.total"] for snapshot in snapshots]
    stamp = board.graph.set_title("", loc="left")

    def show(k: int) -> None:
        tick = (k + 1) // 2
        figstyle.highlight(board.boxes, ["accumulate"] if k % 2 else [])
        line_a.set_data(ticks[: tick + 1], totals_a[: tick + 1])
        line_b.set_data(ticks[: tick + 1], totals_b[: tick + 1])
        stamp.set_text(f"tick {tick}   a = {totals_a[tick]}, b = {totals_b[tick]}")

    return animation.Scene(board.fig, show)


def save_all(
    system: rg.PhasedReactiveSystem,
    snapshots: Sequence[Mapping[str, int]],
    output_dir: str | Path,
) -> list[Path]:
    """Write the result figure, the structure graph and the animation."""
    output_dir = Path(output_dir)
    written: list[Path] = []
    written += figstyle.save(lambda: draw(system, snapshots), output_dir / "instance_connect.svg")
    written += figstyle.save_graph(system, output_dir / "instance_connect_graph.svg")
    written += animation.save_gif(
        lambda: accumulate_scene(system, snapshots),
        2 * len(snapshots) - 1,
        output_dir / "instance_connect.gif",
        fps=2.5,
    )
    return written
