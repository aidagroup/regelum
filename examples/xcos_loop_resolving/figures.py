"""Figures and animation of the Xcos algebraic-loop example."""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

from matplotlib.figure import Figure
from matplotlib.lines import Line2D

import regelum as rg
from examples.utils import animation, figstyle

LoopSample = tuple[int, float, float, float]


def _board(
    system: rg.PhasedReactiveSystem, samples: Sequence[LoopSample]
) -> tuple[figstyle.Board, tuple[Line2D, Line2D, Line2D]]:
    """Phase graph beside the three tick signals; returns the board and the signal lines."""
    th = figstyle.theme()
    ticks = [sample[0] for sample in samples]

    board = figstyle.storyboard(system, side="left", plot_height=3.4)
    sum_ax, trash_ax = board.plots.subplots(2, 1, sharex=True)
    (sum_line,) = sum_ax.plot(
        ticks,
        [sample[1] for sample in samples],
        color=th.series[0],
        label="Sum.total",
        marker="o",
        markersize=3.2,
    )
    (gain_line,) = sum_ax.plot(
        ticks,
        [sample[2] for sample in samples],
        color=th.series[6],
        label="Gain.output",
        marker="o",
        markersize=3.2,
    )
    figstyle.title(sum_ax, "Sum and gain", unit="signal value")
    figstyle.legend(sum_ax)
    sum_ax.set_ylim(-1.1, 1.1)
    figstyle.trim_yticks(sum_ax)

    (trash_line,) = trash_ax.plot(
        ticks, [sample[3] for sample in samples], color=th.series[2], marker="o", markersize=3.2
    )
    figstyle.title(trash_ax, "Recorded gain output", unit="signal value")
    trash_ax.set_ylim(-1.1, 1.1)
    figstyle.trim_yticks(trash_ax)
    trash_ax.set_xlabel("tick")
    trash_ax.set_xlim(ticks[0], ticks[-1])
    return board, (sum_line, gain_line, trash_line)


def draw(system: rg.PhasedReactiveSystem, samples: Sequence[LoopSample]) -> Figure:
    """Phase graph and the tick signals of the phase-scheduled loop."""
    return _board(system, samples)[0].fig


def loop_scene(system: rg.PhasedReactiveSystem, samples: Sequence[LoopSample]) -> animation.Scene:
    """Scene: one frame per executed phase, with the running phase highlighted.

    ``Sum.total`` of a tick appears in its ``sum`` phase, ``Gain.output`` and the
    recorded value in its ``gain`` phase.
    """
    board, (sum_line, gain_line, trash_line) = _board(system, samples)
    ticks = [sample[0] for sample in samples]
    sums = [sample[1] for sample in samples]
    gains = [sample[2] for sample in samples]
    trashes = [sample[3] for sample in samples]
    steps = [(index, phase) for index in range(len(samples)) for phase in ("sum", "gain")]
    stamp = board.graph.set_title("", loc="left")

    def show(k: int) -> None:
        index, phase = steps[k]
        done = index + 1 if phase == "gain" else index
        figstyle.highlight(board.boxes, [phase])
        sum_line.set_data(ticks[: index + 1], sums[: index + 1])
        gain_line.set_data(ticks[:done], gains[:done])
        trash_line.set_data(ticks[:done], trashes[:done])
        stamp.set_text(f"tick {ticks[index]}   phase: {phase}")

    return animation.Scene(board.fig, show)


def save_all(
    system: rg.PhasedReactiveSystem,
    samples: Sequence[LoopSample],
    output_dir: str | Path,
) -> list[Path]:
    """Write the result figure, the structure graph and the animation."""
    output_dir = Path(output_dir)
    written: list[Path] = []
    written += figstyle.save(lambda: draw(system, samples), output_dir / "xcos_loop_resolving.svg")
    written += figstyle.save_graph(system, output_dir / "xcos_loop_resolving_graph.svg")
    written += animation.save_gif(
        lambda: loop_scene(system, samples),
        2 * len(samples),
        output_dir / "xcos_loop_resolving.gif",
        fps=2.5,
    )
    return written
