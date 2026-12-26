"""Results table, learning curves, structure graphs, rollout GIFs and gallery.

    uv run --group torch --group jax python -m examples.rl.report

reads every ``*.json`` run in ``docs/assets/examples/rl_benchmarks/runs`` and writes

* ``rl_benchmarks/results.md`` and ``rl_benchmarks/rl_benchmarks.svg`` (light and dark):
  the table of the runs and the learning curves with the success matrix;
* ``rl_benchmarks/rl_benchmarks.gif`` (light and dark): a grid of the seven benchmarks,
  each showing the greedy rollout of the algorithm with the best last-10 success;
* ``rl_benchmarks/<benchmark>.gif`` for the benchmarks of ``SHOWCASE``: the same rollout alone;
* the per-page assets in ``rl_td3/``, ``rl_sac/`` and ``rl_ppo/``: the storyboard figure,
  the structure graph from the compiled system, and the rollout GIF of the run.

The figures that draw a phase graph build the compiled system of the algorithm, so the
full report needs the ``torch`` and ``jax`` dependency groups; ``--help`` and reading the
JSON files alone do not.
"""

from __future__ import annotations

import importlib
from dataclasses import dataclass
from pathlib import Path

from examples.rl.benchmarks import make_benchmark
from examples.rl.common import figures, render
from examples.rl.common.training import TrainingResult, load_result
from examples.utils import cli, figstyle

PAGE_RUNS = (
    ("rl_td3", "rl_td3", "TD3", "pendulum", "td3"),
    ("rl_td3", "rl_td3_jax", "TD3-JAX", "pendulum", "td3_jax"),
    ("rl_sac", "rl_sac", "SAC", "pendulum", "sac"),
    ("rl_ppo", "rl_ppo", "PPO", "omnibot", "ppo"),
)
SHOWCASE = ("auv", "lunar_lander", "three_wheeled_robot")
"""Benchmarks whose best rollout also gets a GIF of its own on the benchmark page."""


def load_runs(runs_dir: Path) -> figures.Runs:
    """Read every run file in ``runs_dir``, keyed by ``(benchmark, algorithm)``."""
    runs: figures.Runs = {}
    for path in sorted(Path(runs_dir).glob("*.json")):
        run = load_result(path)
        runs[(run.benchmark, run.algorithm)] = run
    return runs


def table(runs: figures.Runs) -> str:
    """Markdown table with one row per run."""
    lines = [
        "| Benchmark | Algorithm | Ticks | Episodes | Return, first 10 | Return, last 10 "
        "| Success, last 10 | Wall time, s | Ticks per second |",
        "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for benchmark, name in figures.BENCHMARKS.items():
        for algorithm in figures.ALGORITHMS:
            run = runs.get((benchmark, algorithm))
            if run is None:
                continue
            lines.append(
                f"| {name} | {algorithm} | {run.total_steps:,} | {len(run.episodes)} "
                f"| {run.mean_return(first=figures.WINDOW):.1f} "
                f"| {run.mean_return(last=figures.WINDOW):.1f} "
                f"| {run.success_rate(figures.WINDOW):.1f} | {run.wall_time:.0f} "
                f"| {run.ticks_per_second:.0f} |"
            )
    return "\n".join(lines) + "\n"


def _best_run(runs: figures.Runs, benchmark: str) -> TrainingResult | None:
    candidates = [
        runs[(benchmark, algorithm)]
        for algorithm in figures.ALGORITHMS
        if (benchmark, algorithm) in runs and runs[(benchmark, algorithm)].rollout is not None
    ]
    if not candidates:
        return None
    return max(
        candidates,
        key=lambda run: (run.success_rate(figures.WINDOW), run.mean_return(last=figures.WINDOW)),
    )


def _save_pages(assets_dir: Path, runs: figures.Runs) -> list[Path]:
    written: list[Path] = []
    for page_dir, page, algorithm, benchmark, module_name in PAGE_RUNS:
        run = runs.get((benchmark, algorithm))
        if run is None:
            print(f"missing run: {algorithm} on {benchmark}")
            continue
        module = importlib.import_module(f"examples.rl.{module_name}")
        system = module.build_system(benchmark, seed=run.seed)
        written += figures.save_run(
            system, run, assets_dir / page_dir, page=page, algorithm=algorithm
        )
    return written


def _save_gallery(assets_dir: Path, runs: figures.Runs) -> list[Path]:
    panels = []
    for benchmark in figures.BENCHMARKS:
        run = _best_run(runs, benchmark)
        if run is None:
            print(f"no rollout for benchmark: {benchmark}")
            continue
        label = f"{figures.BENCHMARKS[benchmark]} - {run.algorithm}"
        panels.append(render.panel_for(run, label))
    if not panels:
        return []
    target = assets_dir / "rl_benchmarks" / "rl_benchmarks.gif"
    return render.render_gallery_gif(panels, str(target))


def _save_showcase(assets_dir: Path, runs: figures.Runs) -> list[Path]:
    written: list[Path] = []
    for benchmark in SHOWCASE:
        run = _best_run(runs, benchmark)
        if run is None or run.rollout is None:
            continue
        written += render.render_rollout_gif(
            benchmark,
            run.rollout.states,
            make_benchmark(benchmark).dt,
            str(assets_dir / "rl_benchmarks" / f"{benchmark}.gif"),
            label=f"{figures.BENCHMARKS[benchmark]} - {run.algorithm}",
            total_return=run.rollout.total_return,
            success=run.rollout.success,
        )
    return written


@dataclass(frozen=True)
class Options:
    """Rebuild the results table, figures and GIFs from the saved runs."""

    runs: Path = Path("docs/assets/examples/rl_benchmarks/runs")
    """Directory with the JSON files written by --log."""
    assets_dir: Path = Path("docs/assets/examples")
    """Root directory of the per-page assets; rl_td3, rl_sac, rl_ppo and rl_benchmarks go below it."""


def main() -> None:
    options = cli.parse(Options)
    runs = load_runs(options.runs)
    benchmarks_dir = options.assets_dir / "rl_benchmarks"
    benchmarks_dir.mkdir(parents=True, exist_ok=True)
    written = figstyle.save(lambda: figures.draw_report(runs), benchmarks_dir / "rl_benchmarks.svg")
    (benchmarks_dir / "results.md").write_text(table(runs))
    written.append(benchmarks_dir / "results.md")
    written += _save_pages(options.assets_dir, runs)
    written += _save_gallery(options.assets_dir, runs)
    written += _save_showcase(options.assets_dir, runs)
    print("wrote:")
    for path in written:
        print(f"  {path}")


if __name__ == "__main__":
    main()
