"""Learning curves and the results table of the saved training runs.

    uv run python -m examples.rl.report

reads every ``*.json`` run in ``docs/assets/examples/rl/runs`` and writes

* ``docs/assets/examples/rl/benchmarks.svg`` (and its dark twin): one panel per
  benchmark with the learning curve of every algorithm, and a matrix with the
  share of the last ten episodes that ended in the goal set;
* ``docs/assets/examples/rl/results.md``: the table of the runs.

The module reads the JSON files only, so it runs without ``torch`` and ``jax``.
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np
from matplotlib.patches import Rectangle

from examples.rl.training import TrainingResult, load_result, rolling_mean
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


def load_runs(runs_dir: Path) -> Runs:
    """Read every run file in ``runs_dir``, keyed by ``(benchmark, algorithm)``."""
    runs: Runs = {}
    for path in sorted(runs_dir.glob("*.json")):
        run = load_result(path)
        runs[(run.benchmark, run.algorithm)] = run
    return runs


def curve(run: TrainingResult, window: int = WINDOW) -> tuple[np.ndarray, np.ndarray]:
    """Thousand ticks at the end of every episode and the rolling mean of the return."""
    ticks = np.array([episode.tick for episode in run.episodes], dtype=float) / 1000.0
    returns = np.array([episode.episode_return for episode in run.episodes], dtype=float)
    return ticks, rolling_mean(returns, window)


def _success_matrix(ax: Axes, runs: Runs) -> None:
    """Benchmarks by algorithms: success rate of the last ``WINDOW`` episodes."""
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


def draw(runs: Runs) -> Figure:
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


def table(runs: Runs) -> str:
    """Markdown table with one row per run."""
    lines = [
        "| Benchmark | Algorithm | Ticks | Episodes | Return, first 10 | Return, last 10 "
        "| Success, last 10 | Wall time, s | Ticks per second |",
        "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for benchmark, name in BENCHMARKS.items():
        for algorithm in ALGORITHMS:
            run = runs.get((benchmark, algorithm))
            if run is None:
                continue
            lines.append(
                f"| {name} | {algorithm} | {run.total_steps:,} | {len(run.episodes)} "
                f"| {run.mean_return(first=WINDOW):.1f} | {run.mean_return(last=WINDOW):.1f} "
                f"| {run.success_rate(WINDOW):.1f} | {run.wall_time:.0f} "
                f"| {run.ticks_per_second:.0f} |"
            )
    return "\n".join(lines) + "\n"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--runs",
        type=Path,
        default=Path("docs/assets/examples/rl/runs"),
        help="directory with the JSON files written by --log",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("docs/assets/examples/rl/benchmarks.svg"),
        help="figure with the learning curves (a dark twin is written beside it)",
    )
    parser.add_argument(
        "--table",
        type=Path,
        default=Path("docs/assets/examples/rl/results.md"),
        help="Markdown table of the runs",
    )
    args = parser.parse_args()
    runs = load_runs(args.runs)
    written = figstyle.save(lambda: draw(runs), args.output)
    args.table.parent.mkdir(parents=True, exist_ok=True)
    args.table.write_text(table(runs))
    print("figure -> " + ", ".join(str(path) for path in written))
    print(f"table  -> {args.table}")


if __name__ == "__main__":
    main()
