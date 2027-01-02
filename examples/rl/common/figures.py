"""The training storyboard figure, the report figure, and the saved assets."""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import TYPE_CHECKING, Any

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle

import regelum as rg
from examples.rl import nominal
from examples.rl.common.render import render_rollout_gif
from examples.rl.common.training import TrainingResult, rolling_mean
from examples.utils import figstyle

if TYPE_CHECKING:
    from matplotlib.axes import Axes
    from matplotlib.figure import Figure

BENCHMARKS = {
    "pendulum": "Pendulum",
    "cartpole": "Cart-pole",
    "two_tank": "Two tanks",
    "three_wheeled_robot": "Three-wheeled robot",
    "omnibot": "Omnibot",
    "lunar_lander": "Lunar lander",
    "auv": "Underwater vehicle",
}
SHORT = {
    "pendulum": "Pendulum",
    "cartpole": "Cart-pole",
    "two_tank": "Two tanks",
    "three_wheeled_robot": "Robot",
    "omnibot": "Omnibot",
    "lunar_lander": "Lander",
    "auv": "Vehicle",
}
ALGORITHMS = ("TD3", "SAC", "PPO", "CALF")
WINDOW = 10
RETURN_WINDOW = 50

Runs = dict[tuple[str, str], TrainingResult]


@lru_cache(maxsize=None)
def nominal_return(benchmark: str) -> float:
    """Return of the nominal policy alone (500 episodes of training length)."""
    return nominal.nominal_statistics(benchmark)[0]


@lru_cache(maxsize=None)
def nominal_rate(benchmark: str) -> float:
    """Goal-reaching rate of the nominal policy alone (500 episodes)."""
    return nominal.nominal_statistics(benchmark)[1]


def graph_style(system: rg.PhasedReactiveSystem, algorithm: str) -> dict[str, Any]:
    """Colours of the guarded branches (and collapsed chains) of the phase graph."""
    series = figstyle.theme().series
    if algorithm in ("TD3", "TD3-JAX"):
        return {
            "colors": {
                "learn": series[7],
                "improve": series[1],
                "reset": series[2],
                "rearm": series[2],
            }
        }
    if algorithm == "SAC":
        colors = {"learn": series[7], "targets": series[7], "reset": series[2], "rearm": series[2]}
        for phase in system.phases:
            if phase.name.startswith(("improve_", "temper_")):
                colors[phase.name] = series[1]
        return {"colors": colors}
    if algorithm == "PPO":
        epochs = [phase.name for phase in system.phases if phase.name.startswith("epoch_")]
        chain = f"{epochs[0]} \u2026 {epochs[-1]}"
        return {
            "colors": {
                "advantage": series[7],
                chain: series[7],
                "reset": series[2],
                "rearm": series[2],
            },
            "collapse": {chain: epochs},
            "edge_labels": {(chain, "act"): "kl-limit or last epoch"},
        }
    if algorithm == "CALF":
        return {
            "colors": {
                "certify": series[6],
                "gate": series[6],
                "learned": series[1],
                "nominal": series[2],
                "learn": series[7],
                "improve": series[1],
                "reset": series[2],
                "rearm": series[2],
            }
        }
    return {}


def draw_training(
    system: rg.PhasedReactiveSystem,
    result: TrainingResult,
    *,
    graph: dict[str, Any] | None = None,
    window: int = RETURN_WINDOW,
) -> Figure:
    """Phase graph of the training tick beside the learning record of a run.

    ``graph`` holds keyword arguments of :func:`examples.utils.figstyle.phase_graph`
    (colours of the guarded branches, collapsed chains).  A dashed line marks the
    tick from which the guard of the update branch holds.
    """
    th = figstyle.theme()
    blue = th.series[0]
    board = figstyle.storyboard(system, side="left", plot_height=3.4, **(graph or {}))
    returns_ax, success_ax, length_ax = board.plots.subplots(
        3, 1, sharex=True, height_ratios=[1.7, 0.8, 0.8]
    )
    ticks = np.array([episode.tick for episode in result.episodes]) / 1000.0
    returns = np.array([episode.episode_return for episode in result.episodes])
    success = np.array([float(episode.success) for episode in result.episodes])
    lengths = np.array([episode.length for episode in result.episodes])

    pale = figstyle.tint(blue, 0.38)
    returns_ax.plot(ticks, returns, color=pale, linewidth=0.9)
    smooth = rolling_mean(returns, window)
    returns_ax.plot(ticks, smooth, color=blue, linewidth=1.9)
    nominal_value = nominal_return(result.benchmark)
    returns_ax.axhline(nominal_value, color=th.ink2, linewidth=0.9, dashes=(4.0, 3.0), zorder=2.0)
    returns_ax.annotate(
        "nominal",
        xy=(0.995, nominal_value),
        xycoords=("axes fraction", "data"),
        xytext=(0.0, 3.0),
        textcoords="offset points",
        ha="right",
        fontsize=7.0,
        color=th.ink2,
    )
    figstyle.end_label(returns_ax, ticks[-1], smooth[-1], f"{smooth[-1]:.0f}", color=blue)
    figstyle.title(
        returns_ax,
        f"{result.algorithm} on {result.benchmark}",
        f"pale: every episode, bold: mean of the last {window}",
        unit="episode return",
    )
    if result.evaluations:
        eval_ticks = np.array([record.tick for record in result.evaluations], dtype=float) / 1000.0
        eval_rates = np.array([record.success_rate for record in result.evaluations], dtype=float)
        success_ax.plot(eval_ticks, eval_rates, color=blue, marker="o", markersize=2.5)
        success_title = "Goal-reaching rate"
        success_unit = "50 initial states, frozen learner"
    else:
        success_ax.plot(ticks, rolling_mean(success, window), color=blue)
        success_title = "Success"
        success_unit = f"share of the last {window} episodes"
    success_ax.set_ylim(-0.05, 1.05)
    success_ax.set_yticks([0.0, 0.5, 1.0])
    figstyle.title(success_ax, success_title, unit=success_unit)
    length_ax.plot(ticks, lengths, color=pale, linewidth=0.9)
    length_ax.plot(ticks, rolling_mean(lengths, window), color=blue)
    length_ax.set_ylim(0.0, 1.08 * float(lengths.max()))
    figstyle.title(length_ax, "Episode length", unit="ticks")
    length_ax.set_xlabel("thousand ticks (one tick is one environment step)")
    length_ax.set_xlim(0.0, result.total_steps / 1000.0)
    learning_starts = result.learning_starts
    if learning_starts:
        for ax in (returns_ax, success_ax, length_ax):
            ax.axvline(
                learning_starts / 1000.0, color=th.ink2, linewidth=0.9, dashes=(5, 3.5), zorder=2.2
            )
        returns_ax.annotate(
            "updates start",
            xy=(learning_starts / 1000.0, 0.0),
            xycoords=("data", "axes fraction"),
            xytext=(3.0, 3.0),
            textcoords="offset points",
            fontsize=7.5,
            color=th.ink2,
        )
    return board.fig


def curve(run: TrainingResult, window: int = RETURN_WINDOW) -> tuple[np.ndarray, np.ndarray]:
    """Thousand ticks at the end of every episode and the rolling mean of the return."""
    ticks = np.array([episode.tick for episode in run.episodes], dtype=float) / 1000.0
    returns = np.array([episode.episode_return for episode in run.episodes], dtype=float)
    return ticks, rolling_mean(returns, window)


def success_curve(run: TrainingResult, window: int = WINDOW) -> tuple[np.ndarray, np.ndarray]:
    """Thousand ticks at the end of every episode and the rolling mean of success."""
    ticks = np.array([episode.tick for episode in run.episodes], dtype=float) / 1000.0
    success = np.array([float(episode.success) for episode in run.episodes], dtype=float)
    return ticks, rolling_mean(success, window)


def _algorithm_colors(th: figstyle.Theme) -> dict[str, str]:
    return {
        "TD3": th.series[0],
        "SAC": th.series[1],
        "PPO": th.series[2],
        "CALF": th.series[6],
    }


def _success_matrix(ax: Axes, runs: Runs, *, fontsize: float = 7.0) -> None:
    th = figstyle.theme()
    names = list(BENCHMARKS)
    ax.set_xlim(-2.85, len(ALGORITHMS) - 0.15)
    ax.set_ylim(len(names) - 0.5, -1.25)
    ax.axis("off")
    for column, algorithm in enumerate(ALGORITHMS):
        ax.text(
            column, -0.85, algorithm, ha="center", va="center", fontsize=fontsize, color=th.ink2
        )
    for row, benchmark in enumerate(names):
        ax.text(
            -0.62,
            row,
            SHORT[benchmark],
            ha="right",
            va="center",
            fontsize=fontsize,
            color=th.ink2,
        )
        for column, algorithm in enumerate(ALGORITHMS):
            run = runs.get((benchmark, algorithm))
            if run is None:
                continue
            rate = (
                run.evaluations[-1].success_rate
                if run.evaluations
                else run.success_rate(RETURN_WINDOW)
            )
            ax.add_patch(
                Rectangle(
                    (column - 0.46, row - 0.42),
                    0.92,
                    0.84,
                    facecolor=figstyle.tint(th.series[0], 0.08 + 0.72 * rate),
                    edgecolor="none",
                )
            )
            ax.text(
                column,
                row,
                f"{rate:.2f}",
                ha="center",
                va="center",
                fontsize=fontsize * 0.9,
                color="#ffffff" if rate > 0.75 else th.ink,
            )
    ax.set_title("Goal-reaching rate", fontsize=fontsize + 1.5)


def _plot_learning_panel(
    return_ax: Axes,
    success_ax: Axes,
    benchmark: str,
    runs: Runs,
    colors: dict[str, str],
    *,
    linewidth: float,
    label_axes: bool,
) -> None:
    th = figstyle.theme()
    for algorithm in ALGORITHMS:
        run = runs.get((benchmark, algorithm))
        if run is None or not run.episodes:
            continue
        ticks, returns = curve(run, window=RETURN_WINDOW)
        return_ax.plot(
            ticks,
            returns,
            color=colors[algorithm],
            linewidth=linewidth,
            label=algorithm,
        )
        if run.evaluations:
            eval_ticks = np.array([record.tick for record in run.evaluations], dtype=float) / 1000.0
            eval_rates = np.array([record.success_rate for record in run.evaluations], dtype=float)
            success_ax.plot(
                eval_ticks,
                eval_rates,
                color=colors[algorithm],
                linewidth=linewidth * 0.85,
                marker="o",
                markersize=max(1.2, linewidth * 1.4),
                markeredgewidth=0.0,
            )
        else:
            ticks_success, success = success_curve(run, window=RETURN_WINDOW)
            success_ax.plot(
                ticks_success, success, color=colors[algorithm], linewidth=linewidth * 0.85
            )
    nominal_value = nominal_return(benchmark)
    return_ax.axhline(nominal_value, color=th.ink2, linewidth=0.8, dashes=(4.0, 3.0), zorder=2.0)
    return_ax.set_xlim(left=0.0)
    success_ax.set_xlim(left=0.0)
    return_ax.margins(y=0.08)
    success_ax.set_ylim(-0.05, 1.05)
    success_ax.set_yticks([0.0, 1.0])
    if label_axes:
        return_ax.locator_params(axis="y", nbins=4)
        return_ax.locator_params(axis="x", nbins=4)
        return_ax.ticklabel_format(axis="y", style="plain")


def draw_report(runs: Runs) -> Figure:
    """Small multiples of the return and success learning curves and the success matrix."""
    th = figstyle.theme()
    colors = _algorithm_colors(th)
    fig = plt.figure(figsize=(7.2, 5.6), layout="constrained")
    engine = fig.get_layout_engine()
    if engine is not None and hasattr(engine, "set"):
        engine.set(w_pad=0.06, h_pad=0.10, hspace=0.05, wspace=0.05)
    grid = fig.add_gridspec(2, 4)
    panels = list(BENCHMARKS)
    for index, benchmark in enumerate(panels):
        row, col = divmod(index, 4)
        cell = grid[row, col].subgridspec(2, 1, height_ratios=[2.1, 0.85], hspace=0.02)
        return_ax = fig.add_subplot(cell[0])
        success_ax = fig.add_subplot(cell[1], sharex=return_ax)
        _plot_learning_panel(
            return_ax, success_ax, benchmark, runs, colors, linewidth=1.25, label_axes=True
        )
        return_ax.tick_params(labelsize=7.0, labelbottom=False)
        success_ax.tick_params(labelsize=6.8)
        return_ax.set_title(BENCHMARKS[benchmark], fontsize=8.5)
        success_ax.set_yticks([0.0, 1.0])
        if row == 0:
            plt.setp(return_ax.get_xticklabels(), visible=False)
        if col != 0:
            plt.setp(return_ax.get_yticklabels(), visible=False)
            plt.setp(success_ax.get_yticklabels(), visible=False)
        if row == 1:
            success_ax.set_xlabel("thousand ticks", fontsize=7.0)
    matrix_ax = fig.add_subplot(grid[1, 3])
    _success_matrix(matrix_ax, runs, fontsize=7.0)
    handles, labels = [], []
    for ax in fig.axes:
        found = ax.get_legend_handles_labels()
        if found[0]:
            handles, labels = found
            break
    handles = [*handles, Line2D([], [], color=th.ink2, linewidth=0.8, dashes=(4.0, 3.0))]
    labels = [*labels, "Nominal policy"]
    fig.legend(
        handles,
        labels,
        loc="outside upper left",
        ncol=len(labels),
        title=f"Return (last {RETURN_WINDOW}) and eval goal rate",
        title_fontproperties={"weight": "semibold", "size": 9.5},
        alignment="left",
        columnspacing=1.4,
        borderaxespad=0.4,
    )
    return fig


def draw_paper(runs: Runs) -> Figure:
    """Single-column paper figure: seven learning-curve panels and the 7 x 4 matrix."""
    th = figstyle.theme()
    colors = _algorithm_colors(th)
    fig = plt.figure(figsize=(3.45, 5.5), layout="constrained")
    engine = fig.get_layout_engine()
    if engine is not None and hasattr(engine, "set"):
        engine.set(w_pad=0.02, h_pad=0.04, hspace=0.05, wspace=0.04)
    grid = fig.add_gridspec(4, 2)
    panels = list(BENCHMARKS)
    for index, benchmark in enumerate(panels):
        row, col = divmod(index, 2)
        cell = grid[row, col].subgridspec(2, 1, height_ratios=[2.1, 0.85], hspace=0.02)
        return_ax = fig.add_subplot(cell[0])
        success_ax = fig.add_subplot(cell[1], sharex=return_ax)
        _plot_learning_panel(
            return_ax, success_ax, benchmark, runs, colors, linewidth=0.85, label_axes=True
        )
        return_ax.set_title(BENCHMARKS[benchmark], fontsize=5.8)
        return_ax.tick_params(labelsize=4.5, labelbottom=False)
        success_ax.tick_params(labelsize=4.3)
        return_ax.locator_params(axis="y", nbins=3)
        return_ax.locator_params(axis="x", nbins=3)
        success_ax.locator_params(axis="x", nbins=3)
        success_ax.set_yticks([0.0, 1.0])
        if row < 3:
            plt.setp(success_ax.get_xticklabels(), visible=False)
        if col != 0:
            plt.setp(return_ax.get_yticklabels(), visible=False)
            plt.setp(success_ax.get_yticklabels(), visible=False)
        if row == 3 and col == 0:
            success_ax.set_xlabel("thousand ticks", fontsize=5.2)
    matrix_ax = fig.add_subplot(grid[3, 1])
    _success_matrix(matrix_ax, runs, fontsize=5.2)
    handles, labels = [], []
    for ax in fig.axes:
        found = ax.get_legend_handles_labels()
        if found[0]:
            handles, labels = found
            break
    handles = [*handles, Line2D([], [], color=th.ink2, linewidth=0.8, dashes=(4.0, 3.0))]
    labels = [*labels, "Nominal"]
    fig.legend(
        handles,
        labels,
        loc="outside upper left",
        ncol=len(labels),
        title=f"Return (last {RETURN_WINDOW}) and eval goal rate",
        title_fontproperties={"weight": "semibold", "size": 5.4},
        alignment="left",
        columnspacing=0.65,
        handletextpad=0.3,
        borderaxespad=0.2,
    )
    legend = fig.legends[-1] if fig.legends else None
    if legend is not None:
        for text in legend.get_texts():
            text.set_fontsize(5.4)
        if legend.get_title() is not None:
            legend.get_title().set_fontsize(5.8)
    return fig


def save_run(
    system: rg.PhasedReactiveSystem,
    result: TrainingResult,
    output_dir: str | Path,
    *,
    page: str,
    algorithm: str,
) -> list[Path]:
    """Write the storyboard, the structure graph and the rollout GIF of one run."""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    graph = graph_style(system, algorithm)
    written = figstyle.save(
        lambda: draw_training(system, result, graph=graph), output_dir / f"{page}.svg"
    )
    written += figstyle.save_graph(system, output_dir / f"{page}_graph.svg", **graph)
    if result.rollout is not None:
        from examples.rl.benchmarks import make_benchmark

        benchmark = make_benchmark(result.benchmark)
        written += render_rollout_gif(
            result.benchmark,
            result.rollout.states,
            benchmark.dt,
            str(output_dir / f"{page}.gif"),
            label=f"{BENCHMARKS.get(result.benchmark, result.benchmark)} - {algorithm}",
            total_return=result.rollout.total_return,
            success=result.rollout.success,
        )
    return written
