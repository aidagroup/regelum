"""Figures and animation of the bounded-loop compile check."""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

from matplotlib.figure import Figure
from matplotlib.lines import Line2D

import regelum as rg
from examples.utils import animation, figstyle

Run = tuple[str, Sequence[int]]


def _board(
    system: rg.PhasedReactiveSystem, runs: Sequence[Run], legend: str = "above"
) -> tuple[figstyle.Board, list[Line2D]]:
    """Phase chain beside the counter of each run; returns the board and one line per run."""
    th = figstyle.theme()
    board = figstyle.storyboard(system, side="left", plot_height=3.2)
    ax = board.plots.subplots()
    # The first run is drawn last, so it stays on top where the lines coincide.
    drawn: dict[str, Line2D] = {}
    for (label, counts), color in reversed(
        list(zip(runs, (th.series[0], th.series[6]), strict=False))
    ):
        (drawn[label],) = ax.plot(
            range(len(counts)), counts, color=color, label=label, marker="o", markersize=3.2
        )
    lines = [drawn[label] for label, _ in runs]
    figstyle.legend(ax, where=legend, handles=lines, labels=[label for label, _ in runs], ncol=1)
    figstyle.title(ax, "Counter per phase", unit="Accumulator.counter")
    longest = max(len(counts) for _, counts in runs)
    highest = max(max(counts) for _, counts in runs)
    ax.set_xticks(range(longest))
    ax.set_yticks(range(highest + 1))
    ax.set_ylim(0, highest + 0.35)
    figstyle.trim_yticks(ax)
    ax.set_xlabel("executed phase")
    ax.set_xlim(0, longest - 1)
    return board, lines


def draw(system: rg.PhasedReactiveSystem, runs: Sequence[Run]) -> Figure:
    """Phase chain and the counter after each executed phase of each run."""
    return _board(system, runs)[0].fig


def loop_scene(system: rg.PhasedReactiveSystem, run: Run, trace: Sequence[str]) -> animation.Scene:
    """Scene: one tick of ``system``, one frame per executed phase of ``trace``.

    The running phase is highlighted in the chain and the counter grows by one;
    the last frame shows the tick after the exit guard has ended it.
    """
    board, (line,) = _board(system, [run], legend="upper left")
    _, counts = run
    stamp = board.graph.set_title("", loc="left")

    def show(k: int) -> None:
        running = 0 < k <= len(trace)
        figstyle.highlight(board.boxes, [trace[k - 1]] if running else [])
        shown = min(k, len(trace)) + 1
        line.set_data(range(shown), counts[:shown])
        state = f"phase: {trace[k - 1]}" if running else ("start" if k == 0 else "tick ended")
        stamp.set_text(f"counter = {counts[shown - 1]}   {state}")

    return animation.Scene(board.fig, show)


def save_all(
    system: rg.PhasedReactiveSystem,
    runs: Sequence[Run],
    trace: Sequence[str],
    output_dir: str | Path,
) -> list[Path]:
    """Write the result figure, the structure graph and the animation of the first run."""
    output_dir = Path(output_dir)
    written: list[Path] = []
    written += figstyle.save(lambda: draw(system, runs), output_dir / "compile_checks.svg")
    written += figstyle.save_graph(system, output_dir / "compile_checks_graph.svg")
    written += animation.save_gif(
        lambda: loop_scene(system, runs[0], trace),
        len(trace) + 2,
        output_dir / "compile_checks.gif",
        fps=1.5,
    )
    return written
