"""Running a training system from the JSON log to the summary (shared by all algorithms)."""

from __future__ import annotations

import json
import time
from collections.abc import Callable
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np

import regelum as rg
from examples.rl.common.environment import EpisodeLog, EpisodeRecord
from examples.rl.common.evaluation import Rollout


@dataclass(frozen=True)
class EvaluationRecord:
    """Goal-reaching check of the frozen learner at one checkpoint."""

    tick: int
    mean_return: float
    success_rate: float


@dataclass(frozen=True)
class TrainingResult:
    """Outcome of one training run, including the greedy rollout at the end."""

    algorithm: str
    benchmark: str
    seed: int
    total_steps: int
    wall_time: float
    episodes: list[EpisodeRecord]
    learning_starts: int | None = None
    """Tick from which the update branch runs (off-policy algorithms)."""
    nominal_share: float | None = None
    """Share of training steps on which the nominal (fallback) policy acted (CALF)."""
    evaluations: list[EvaluationRecord] = field(default_factory=list)
    """Frozen-learner goal-reaching checks at the training checkpoints."""
    rollout: Rollout | None = None
    """Greedy rollout of the trained policy on a fresh episode."""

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
        lines = [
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
        if self.nominal_share is not None:
            lines.append(f"nominal share    = {self.nominal_share:.4f}")
        if self.rollout is not None:
            lines += [
                f"rollout length   = {self.rollout.length}",
                f"rollout return   = {self.rollout.total_return:.2f}",
                f"rollout success  = {self.rollout.success}",
            ]
        return "\n".join(lines)

    def save(self, path: Path) -> None:
        path = Path(path)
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
        if self.nominal_share is not None:
            payload["nominal_share"] = self.nominal_share
        if self.evaluations:
            payload["evaluations"] = [asdict(record) for record in self.evaluations]
        if self.rollout is not None:
            payload["rollout"] = asdict(self.rollout)
        path.write_text(json.dumps(payload, separators=(",", ":")))


def train(
    system: rg.PhasedReactiveSystem,
    *,
    algorithm: str,
    benchmark: str,
    seed: int,
    total_steps: int,
    report_every: int = 10_000,
    learning_starts: int | None = None,
    evaluator: Callable[[int], EvaluationRecord] | None = None,
    eval_every: int | None = None,
) -> TrainingResult:
    """Run ``total_steps`` ticks (one tick is one environment step) and collect the episodes."""
    start = time.perf_counter()
    done = 0
    evaluations: list[EvaluationRecord] = []
    while done < total_steps:
        chunk = min(report_every, total_steps - done)
        if eval_every and eval_every > 0 and evaluator is not None:
            until_eval = eval_every - (done % eval_every)
            if until_eval > 0:
                chunk = min(chunk, until_eval)
        system.run(chunk)
        done += chunk
        if eval_every and eval_every > 0 and done % eval_every == 0 and evaluator is not None:
            evaluations.append(evaluator(done))
            print(
                f"checkpoint {done:>8} | eval goal rate {evaluations[-1].success_rate:.2f} | "
                f"eval return {evaluations[-1].mean_return:.1f}",
                flush=True,
            )
        episodes = system.read(EpisodeLog.State.episodes)
        recent = [episode.episode_return for episode in episodes[-10:]]
        mean_recent = float(np.mean(recent)) if recent else float("nan")
        elapsed = time.perf_counter() - start
        print(
            f"tick {done:>8} | episodes {len(episodes):>5} | "
            f"mean return (last 10) {mean_recent:>10.2f} | {elapsed:7.1f} s",
            flush=True,
        )
    if eval_every and eval_every > 0 and evaluator is not None and total_steps % eval_every != 0:
        evaluations.append(evaluator(total_steps))
        print(
            f"checkpoint {total_steps:>8} | eval goal rate {evaluations[-1].success_rate:.2f} | "
            f"eval return {evaluations[-1].mean_return:.1f}",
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
        evaluations=evaluations,
    )


def load_result(path: Path) -> TrainingResult:
    """Read a training run written by :meth:`TrainingResult.save`."""
    payload = json.loads(Path(path).read_text())
    episodes = [EpisodeRecord(**record) for record in payload.pop("episodes")]
    eval_payload = payload.pop("evaluations", [])
    evaluations = [EvaluationRecord(**record) for record in eval_payload]
    rollout_payload = payload.pop("rollout", None)
    rollout = Rollout(**rollout_payload) if rollout_payload is not None else None
    return TrainingResult(episodes=episodes, evaluations=evaluations, rollout=rollout, **payload)


def rolling_mean(values: np.ndarray, window: int) -> np.ndarray:
    """Mean of the last ``window`` values (of all values so far at the start)."""
    sums = np.cumsum(np.insert(values.astype(float), 0, 0.0))
    index = np.arange(1, len(values) + 1)
    start = np.maximum(index - window, 0)
    return (sums[index] - sums[start]) / (index - start)


class RunningMeanStd:
    """Running mean and variance, as in Gymnasium's normalisation wrappers."""

    def __init__(self, shape: tuple[int, ...] = ()) -> None:
        self.mean = np.zeros(shape, dtype=np.float64)
        self.var = np.ones(shape, dtype=np.float64)
        self.count = 1e-4

    def update(self, value: np.ndarray | float) -> None:
        delta = value - self.mean
        total = self.count + 1.0
        self.mean = self.mean + delta / total
        self.var = (self.var * self.count + delta**2 * self.count / total) / total
        self.count = total
