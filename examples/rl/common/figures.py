"""The training storyboard figure, the report figure, and the saved assets."""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np
from matplotlib.patches import Rectangle

import regelum as rg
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
ALGORITHMS = ("TD3", "SAC", "PPO")
WINDOW = 10

Runs = dict[tuple[str, str], TrainingResult]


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
    return {}


def draw_training(
    system: rg.PhasedReactiveSystem,
    result: TrainingResult,
    *,
    graph: dict[str, Any] | None = None,
    window: int = WINDOW,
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
    figstyle.end_label(returns_ax, ticks[-1], smooth[-1], f"{smooth[-1]:.0f}", color=blue)
    figstyle.title(
        returns_ax,
        f"{result.algorithm} on {result.benchmark}",
        f"pale: every episode, bold: mean of the last {window}",
        unit="episode return",
    )
    success_ax.plot(ticks, rolling_mean(success, window), color=blue)
    success_ax.set_ylim(-0.05, 1.05)
    success_ax.set_yticks([0.0, 0.5, 1.0])
    figstyle.title(success_ax, "Success", unit=f"share of the last {window} episodes")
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


def curve(run: TrainingResult, window: int = WINDOW) -> tuple[np.ndarray, np.ndarray]:
    """Thousand ticks at the end of every episode and the rolling mean of the return."""
    ticks = np.array([episode.tick for episode in run.episodes], dtype=float) / 1000.0
    returns = np.array([episode.episode_return for episode in run.episodes], dtype=float)
    return ticks, rolling_mean(returns, window)


def _success_matrix(ax: Axes, runs: Runs) -> None:
    th = figstyle.theme()
    names = list(BENCHMARKS)
    ax.set_xlim(-2.75, len(ALGORITHMS) - 0.5)
    ax.set_ylim(len(names) - 0.5, -1.25)
    ax.axis("off")
    for column, algorithm in enumerate(ALGORITHMS):
        ax.text(column, -0.85, algorithm, ha="center", va="center", fontsize=7.0, color=th.ink2)
    for row, benchmark in enumerate(names):
        ax.text(-0.62, row, SHORT[benchmark], ha="right", va="center", fontsize=7.0, color=th.ink2)
        for column, algorithm in enumerate(ALGORITHMS):
            run = runs.get((benchmark, algorithm))
            if run is None:
                continue
            rate = run.success_rate(WINDOW)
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
                f"{rate:.1f}",
                ha="center",
                va="center",
                fontsize=7.0,
                color="#ffffff" if rate > 0.75 else th.ink,
            )
    ax.set_title("Success rate", fontsize=8.5)


def draw_report(runs: Runs) -> Figure:
    """Small multiples of the learning curves and the success matrix."""
    th = figstyle.theme()
    colors = dict(zip(ALGORITHMS, th.series[:3], strict=True))
    fig, axes = figstyle.figure(7.2, 4.5, 2, 4)
    panels = list(axes.flat)
    for ax, (benchmark, name) in zip(panels, BENCHMARKS.items(), strict=False):
        for algorithm in ALGORITHMS:
            run = runs.get((benchmark, algorithm))
            if run is None or not run.episodes:
                continue
            ticks, returns = curve(run)
            ax.plot(ticks, returns, color=colors[algorithm], linewidth=1.3, label=algorithm)
            ax.plot(
                ticks[-1:],
                returns[-1:],
                marker="o",
                markersize=3.8,
                color=colors[algorithm],
                markeredgecolor=th.surface,
                markeredgewidth=0.9,
                zorder=5,
                clip_on=False,
            )
        ax.set_title(name, fontsize=8.5)
        ax.set_xlim(left=0.0)
        ax.margins(y=0.08)
        ax.locator_params(axis="y", nbins=4)
        ax.locator_params(axis="x", nbins=4)
        ax.ticklabel_format(axis="y", style="plain")
        ax.tick_params(labelsize=7.0)
    for ax in panels[4:7]:
        ax.set_xlabel("thousand ticks", fontsize=7.5)
    handles, labels = panels[0].get_legend_handles_labels()
    fig.legend(
        handles,
        labels,
        loc="outside upper left",
        ncol=len(labels),
        title=f"Mean return of the last {WINDOW} episodes",
        title_fontproperties={"weight": "semibold", "size": 9.5},
        alignment="left",
        columnspacing=1.6,
        borderaxespad=0.8,
    )
    _success_matrix(panels[7], runs)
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
