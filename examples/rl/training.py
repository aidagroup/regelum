"""Running a training system and reporting its result (shared by all algorithms)."""

from __future__ import annotations

import argparse
import json
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np

import regelum as rg
from examples.rl.benchmarks import BENCHMARKS
from examples.rl.environment import EpisodeLog, EpisodeRecord

if TYPE_CHECKING:
    from matplotlib.figure import Figure


@dataclass(frozen=True)
class TrainingResult:
    """Outcome of one training run."""

    algorithm: str
    benchmark: str
    seed: int
    total_steps: int
    wall_time: float
    episodes: list[EpisodeRecord]
    learning_starts: int | None = None
    """Tick from which the update branch runs (off-policy algorithms)."""

    @property
    def ticks_per_second(self) -> float:
        return self.total_steps / self.wall_time

    def mean_return(self, first: int | None = None, last: int | None = None) -> float:
        returns = [episode.episode_return for episode in self.episodes]
        if first is not None:
            returns = returns[:first]
        if last is not None:
            returns = returns[-last:]
        return float(np.mean(returns)) if returns else float("nan")

    def success_rate(self, last: int) -> float:
        tail = self.episodes[-last:]
        return float(np.mean([episode.success for episode in tail])) if tail else float("nan")

    def summary(self, window: int = 10) -> str:
        return "\n".join(
            [
                f"algorithm        = {self.algorithm}",
                f"benchmark        = {self.benchmark}",
                f"seed             = {self.seed}",
                f"ticks            = {self.total_steps}",
                f"episodes         = {len(self.episodes)}",
                f"wall time        = {self.wall_time:.1f} s ({self.ticks_per_second:.0f} ticks/s)",
                f"return, first {window:<3}= {self.mean_return(first=window):.2f}",
                f"return, last {window:<4}= {self.mean_return(last=window):.2f}",
                f"success, last {window:<3}= {self.success_rate(window):.2f}",
            ]
        )

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "algorithm": self.algorithm,
            "benchmark": self.benchmark,
            "seed": self.seed,
            "total_steps": self.total_steps,
            "wall_time": self.wall_time,
            "learning_starts": self.learning_starts,
            "episodes": [asdict(episode) for episode in self.episodes],
        }
        path.write_text(json.dumps(payload, indent=1))


def train(
    system: rg.PhasedReactiveSystem,
    *,
    algorithm: str,
    benchmark: str,
    seed: int,
    total_steps: int,
    report_every: int = 10_000,
    learning_starts: int | None = None,
) -> TrainingResult:
    """Run ``total_steps`` ticks (one tick is one environment step) and collect the episodes."""
    start = time.perf_counter()
    done = 0
    while done < total_steps:
        chunk = min(report_every, total_steps - done)
        system.run(chunk)
        done += chunk
        episodes = system.read(EpisodeLog.State.episodes)
        recent = [episode.episode_return for episode in episodes[-10:]]
        mean_recent = float(np.mean(recent)) if recent else float("nan")
        elapsed = time.perf_counter() - start
        print(
            f"tick {done:>8} | episodes {len(episodes):>5} | "
            f"mean return (last 10) {mean_recent:>10.2f} | {elapsed:7.1f} s",
            flush=True,
        )
    return TrainingResult(
        algorithm=algorithm,
        benchmark=benchmark,
        seed=seed,
        total_steps=total_steps,
        wall_time=time.perf_counter() - start,
        episodes=list(system.read(EpisodeLog.State.episodes)),
        learning_starts=learning_starts,
    )


def describe(system: rg.PhasedReactiveSystem) -> str:
    """Compile status and the node schedule of every phase."""
    report = system.compile_report
    lines = [f"compile_ok = {report.ok}, verified = {report.verified}"]
    for phase, schedule in report.phase_schedules.items():
        lines.append(f"  {phase:<10} {', '.join(schedule)}")
    return "\n".join(lines)


def load_result(path: Path) -> TrainingResult:
    """Read a training run written by :meth:`TrainingResult.save`."""
    payload = json.loads(path.read_text())
    episodes = [EpisodeRecord(**record) for record in payload.pop("episodes")]
    return TrainingResult(episodes=episodes, **payload)


def rolling_mean(values: np.ndarray, window: int) -> np.ndarray:
    """Mean of the last ``window`` values (of all values so far at the start)."""
    sums = np.cumsum(np.insert(values.astype(float), 0, 0.0))
    index = np.arange(1, len(values) + 1)
    start = np.maximum(index - window, 0)
    return (sums[index] - sums[start]) / (index - start)


def draw_training(
    system: rg.PhasedReactiveSystem,
    result: TrainingResult,
    *,
    graph: dict[str, Any] | None = None,
    window: int = 10,
) -> Figure:
    """Phase graph of the training tick beside the learning record of a run.

    ``graph`` holds keyword arguments of :func:`examples.utils.figstyle.phase_graph`
    (colours of the guarded branches, collapsed chains).  A dashed line marks the
    tick from which the guard of the update branch holds.
    """
    from examples.utils import figstyle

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


def training_arguments(description: str, *, total_steps: int) -> argparse.ArgumentParser:
    """Command-line options common to all algorithms."""
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("--benchmark", default="pendulum", choices=sorted(BENCHMARKS))
    parser.add_argument("--total-steps", type=int, default=total_steps)
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--report-every", type=int, default=10_000)
    parser.add_argument(
        "--output",
        type=Path,
        help="write the figure (phase graph and learning record) to this file; "
        "a dark twin goes next to it for .svg and .png",
    )
    parser.add_argument("--log", type=Path, help="write the episode records to this JSON file")
    return parser


def finish(
    result: TrainingResult,
    args: argparse.Namespace,
    system: rg.PhasedReactiveSystem,
    *,
    graph: dict[str, Any] | None = None,
) -> None:
    """Print the summary and write the optional outputs."""
    print()
    print(result.summary())
    if args.log is not None:
        result.save(args.log)
        print(f"episode records  -> {args.log}")
    if args.output is not None:
        from examples.utils import figstyle

        written = figstyle.save(lambda: draw_training(system, result, graph=graph), args.output)
        print("figure           -> " + ", ".join(str(path) for path in written))
