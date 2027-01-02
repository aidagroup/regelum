"""Figures, animation and console report of the cluster autoscaling example."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import TYPE_CHECKING

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.figure import Figure
from matplotlib.patches import Patch, Rectangle

import regelum as rg
from examples.utils import animation, figstyle

if TYPE_CHECKING:
    from examples.cluster_autoscaling.cluster_autoscaling import Sample

FRAMES = 160


def branch_colors() -> dict[str, str]:
    """Colours of the guarded branches, shared by the phase graph and the ribbon."""
    series = figstyle.theme().series
    return {"shed_load": series[7], "scale_out": series[1], "scale_in": series[2]}


def draw(
    system: rg.PhasedReactiveSystem,
    scenarios: Mapping[str, Sequence[Sample]],
    *,
    queue_overload_threshold: float,
    queue_release_threshold: float,
    n_max: int,
) -> Figure:
    """Phase graph, request outcomes of the scenarios and the signals of the run.

    ``scenarios`` maps a label to the window records of a run; the first entry is
    the controlled run whose signals are drawn, the last one the static baseline.
    """
    th = figstyle.theme()
    colors = branch_colors()
    blue, violet, red = th.series[0], th.series[6], th.series[7]
    controlled = next(iter(scenarios.values()))
    static = list(scenarios.values())[-1]
    ticks = [sample.tick for sample in controlled]
    branches = [sample.branch for sample in controlled]

    board = figstyle.storyboard(system, side="top", aside=True, plot_height=4.6, colors=colors)
    assert board.aside is not None

    outcome_ax = board.aside.subplots()
    rows = [
        (
            label,
            (
                sum(sum(sample.served) for sample in samples),
                sum(sample.shed for sample in samples),
                sum(sum(sample.dropped) for sample in samples),
            ),
        )
        for label, samples in scenarios.items()
    ]
    handles = figstyle.share_bars(
        outcome_ax, rows, ("served", "shed at admission", "dropped at queues"), (blue, red, violet)
    )
    figstyle.title(outcome_ax, "Where the requests went", unit="share of arrivals")
    figstyle.legend(
        outcome_ax,
        where="below",
        handles=handles,
        ncol=1,
        borderaxespad=0.4,
    )

    ribbon, load, queue, workers, admitted, lost = board.plots.subplots(
        6, 1, sharex=True, height_ratios=[0.11, 1.0, 1.0, 0.72, 0.6, 0.85]
    )
    patches = figstyle.phase_ribbon(ribbon, ticks, branches, colors)
    figstyle.legend(ribbon, handles=patches)
    signal_axes = (load, queue, workers, admitted, lost)
    figstyle.phase_bands(signal_axes, ticks, branches, colors)

    load.plot(ticks, [sample.arrival_rate for sample in controlled], color=blue, label="arrivals")
    load.step(
        ticks,
        [sample.capacity for sample in controlled],
        where="post",
        color=th.ink,
        linewidth=1.1,
        label="capacity of the active workers",
    )
    figstyle.title(load, "Load and capacity", unit="requests per window")
    figstyle.legend(load)

    queue.plot(
        ticks,
        [sample.total_queue for sample in static],
        color=th.ink2,
        linewidth=1.0,
        label="static baseline",
    )
    queue.plot(ticks, [sample.total_queue for sample in controlled], color=blue, label="controlled")
    figstyle.reference_line(queue, queue_overload_threshold, "overload")
    figstyle.reference_line(queue, queue_release_threshold, "release", above=False)
    figstyle.title(queue, "Total queue", unit="requests waiting at the end of the window")
    figstyle.legend(queue)

    workers.step(
        ticks,
        [sample.target_workers for sample in controlled],
        where="post",
        color=th.ink,
        linewidth=1.1,
        label="target",
    )
    workers.step(
        ticks,
        [sum(1 for flag in sample.active if flag) for sample in controlled],
        where="post",
        color=blue,
        label="active",
    )
    workers.set_ylim(0, n_max + 1)
    workers.set_yticks(range(0, n_max + 1, 4))
    figstyle.title(workers, "Workers")
    figstyle.legend(workers)

    admitted.step(
        ticks, [sample.admitted_fraction for sample in controlled], where="post", color=blue
    )
    admitted.set_ylim(0.0, 1.1)
    admitted.set_yticks([0.0, 0.5, 1.0])
    figstyle.title(admitted, "Admitted fraction", unit="share of arrivals let in")

    lost.plot(ticks, [sample.shed for sample in controlled], color=red, label="shed at admission")
    lost.plot(
        ticks,
        [sum(sample.dropped) for sample in controlled],
        color=violet,
        label="dropped at queues",
    )
    figstyle.title(lost, "Lost requests", unit="requests per window")
    figstyle.legend(lost)
    lost.set_xlabel("observation window")
    lost.set_xlim(ticks[0], ticks[-1])
    return board.fig


def summarize(samples: Sequence[Sample]) -> dict[str, float]:
    """Compute the totals and peaks printed for one run."""
    branches = {name: 0 for name in ("shed_load", "scale_out", "scale_in", "relax")}
    for sample in samples:
        branches[sample.branch] += 1
    total_queue_values = [sample.total_queue for sample in samples]
    active_values = [sum(1 for flag in sample.active if flag) for sample in samples]
    return {
        "windows": float(len(samples)),
        "shed_load": float(branches["shed_load"]),
        "scale_out": float(branches["scale_out"]),
        "scale_in": float(branches["scale_in"]),
        "relax": float(branches["relax"]),
        "arrived": float(sum(sample.arrivals for sample in samples)),
        "served": float(sum(sum(sample.served) for sample in samples)),
        "dropped": float(sum(sum(sample.dropped) for sample in samples)),
        "shed": float(sum(sample.shed for sample in samples)),
        "peak_queue": float(max(total_queue_values, default=0)),
        "mean_queue": float(np.mean(total_queue_values)) if samples else 0.0,
        "peak_latency": float(max((sample.latency for sample in samples), default=0.0)),
        "max_active": float(max(active_values, default=0)),
    }


def print_results(name: str, totals: dict[str, float]) -> None:
    """Print one scenario's branch counts and traffic totals."""
    print(f"[{name}]")
    print(
        "  branches: "
        f"shed_load={int(totals['shed_load'])}, "
        f"scale_out={int(totals['scale_out'])}, "
        f"scale_in={int(totals['scale_in'])}, "
        f"relax={int(totals['relax'])}"
    )
    print(
        "  traffic : "
        f"arrived={int(totals['arrived'])}, "
        f"served={int(totals['served'])}, "
        f"dropped={int(totals['dropped'])}, "
        f"shed_admission={int(totals['shed'])}"
    )
    print(
        "  queues  : "
        f"peak={int(totals['peak_queue'])}, "
        f"mean={totals['mean_queue']:.2f}, "
        f"peak_latency={totals['peak_latency']:.2f}, "
        f"max_active_workers={int(totals['max_active'])}"
    )


def scene(samples: Sequence[Sample]) -> animation.Scene:
    """Animation of one run: load curve, worker queue boxes and branch colour."""
    from examples.cluster_autoscaling.cluster_autoscaling import DEFAULT_QUEUE_CAPACITY

    th = figstyle.theme()
    colors = branch_colors()
    blue = th.series[0]
    n = len(samples)
    ticks = np.array([sample.tick for sample in samples], dtype=float)
    traces = animation.frame_indices(n, FRAMES)
    arrival = np.array([sample.arrival_rate for sample in samples], dtype=float)
    capacity = np.array([sample.capacity for sample in samples], dtype=float)
    branches = [sample.branch for sample in samples]
    n_workers = len(samples[0].queue)

    fig = plt.figure(figsize=(5.8, 3.9), layout="constrained")
    grid = fig.add_gridspec(4, 1, height_ratios=[1.05, 1.5, 0.22, 0.3])
    engine = fig.get_layout_engine()
    if engine is not None and hasattr(engine, "set"):
        engine.set(w_pad=0.05, h_pad=0.06)
    header = fig.suptitle("", x=0.01, ha="left", fontsize=9.5, fontweight="semibold", color=th.ink)

    load_ax = fig.add_subplot(grid[0, 0])
    load_ax.set_xlim(ticks[0], ticks[-1])
    load_ax.set_ylim(0.0, max(float(arrival.max()), float(capacity.max())) * 1.12)
    figstyle.title(load_ax, "Load and capacity", unit="requests per window")
    load_ax.set_xlabel("observation window")
    (arrival_line,) = load_ax.plot([], [], color=blue, label="arrivals")
    (capacity_line,) = load_ax.step(
        [], [], where="post", color=th.ink, linewidth=1.1, label="capacity"
    )
    figstyle.legend(load_ax)

    worker_ax = fig.add_subplot(grid[1, 0])
    worker_ax.set_xlim(-0.6, n_workers - 0.4)
    worker_ax.set_ylim(0.0, 1.5)
    worker_ax.axis("off")
    figstyle.title(worker_ax, "Workers", unit="queue per worker")
    status = worker_ax.text(
        n_workers - 0.45,
        1.46,
        "",
        ha="right",
        va="top",
        fontsize=8.0,
        color=th.ink2,
    )
    boxes = []
    bars = []
    values = []
    for index in range(n_workers):
        box = Rectangle(
            (index - 0.38, 0.22),
            0.76,
            0.76,
            facecolor=th.panel,
            edgecolor=th.axis,
            linewidth=0.8,
            zorder=1,
        )
        worker_ax.add_patch(box)
        bar = Rectangle((index - 0.38, 0.22), 0.76, 0.0, facecolor=blue, linewidth=0.0, zorder=2)
        worker_ax.add_patch(bar)
        value = worker_ax.text(
            index, 1.02, "0", ha="center", va="bottom", fontsize=7.5, color=th.ink2
        )
        label = worker_ax.text(
            index, 0.06, f"w{index + 1}", ha="center", va="bottom", fontsize=7.5, color=th.ink2
        )
        boxes.append((box, label))
        bars.append(bar)
        values.append(value)

    legend_ax = fig.add_subplot(grid[2, 0])
    legend_ax.axis("off")
    strip_ax = fig.add_subplot(grid[3, 0])
    patches = figstyle.phase_ribbon(strip_ax, ticks, branches, colors)
    handles = list(patches)
    labels = [patch.get_label() for patch in handles]
    handles.append(Patch(facecolor=th.panel, edgecolor=th.axis, linewidth=0.6))
    labels.append("relax")
    legend_ax.legend(
        handles,
        labels,
        loc="center",
        ncol=4,
        frameon=False,
        fontsize=7.2,
        handlelength=1.1,
        handletextpad=0.35,
        columnspacing=1.0,
        borderpad=0.0,
        borderaxespad=0.0,
    )
    strip_ax.set_xlim(ticks[0] - 0.5, ticks[-1] + 0.5)
    future = Rectangle(
        (ticks[0], 0.0),
        float(ticks[-1] - ticks[0] + 1.0),
        1.0,
        facecolor=th.surface,
        linewidth=0.0,
        zorder=4,
    )
    strip_ax.add_patch(future)

    def show(k: int) -> None:
        index = traces[k]
        sample = samples[index]
        branch = sample.branch
        color = colors.get(branch, th.ink)
        header.set_text(
            f"Cluster autoscaling   window {int(ticks[index]) + 1} / {n}   branch: {branch}"
        )
        header.set_color(color)
        arrival_line.set_data(ticks[: index + 1], arrival[: index + 1])
        capacity_line.set_data(ticks[: index + 1], capacity[: index + 1])
        active_count = sum(1 for flag in sample.active if flag)
        status.set_text(
            f"active {active_count}  target {sample.target_workers}  "
            f"admitted {sample.admitted_fraction:.1f}"
        )
        for worker, (queue, active, starting) in enumerate(
            zip(sample.queue, sample.active, sample.starting, strict=True)
        ):
            box, label = boxes[worker]
            if active:
                box.set_facecolor(figstyle.tint(blue, 0.14))
                box.set_edgecolor(blue)
                label.set_color(th.ink)
            elif starting:
                box.set_facecolor(figstyle.tint(th.warning, 0.16))
                box.set_edgecolor(th.warning)
                label.set_color(th.ink)
            else:
                box.set_facecolor(th.panel)
                box.set_edgecolor(th.axis)
                label.set_color(th.ink2)
            fill = min(1.0, queue / max(DEFAULT_QUEUE_CAPACITY, 1))
            bars[worker].set_height(0.76 * fill)
            values[worker].set_text(str(queue))
        future.set_x(ticks[index] + 0.5)
        future.set_width(max(0.0, float(ticks[-1] + 0.5 - (ticks[index] + 0.5))))

    return animation.Scene(fig, show)


def save_all(
    system: rg.PhasedReactiveSystem,
    scenarios: Mapping[str, Sequence[Sample]],
    output_dir: Path,
) -> list[Path]:
    """Write the result figure, the structure graph and the animation."""
    from examples.cluster_autoscaling.cluster_autoscaling import (
        DEFAULT_N_MAX,
        DEFAULT_QUEUE_OVERLOAD_THRESHOLD,
        DEFAULT_QUEUE_RELEASE_THRESHOLD,
    )

    output_dir = Path(output_dir)
    written: list[Path] = []
    output_dir.mkdir(parents=True, exist_ok=True)
    written += figstyle.save(
        lambda: draw(
            system,
            scenarios,
            queue_overload_threshold=DEFAULT_QUEUE_OVERLOAD_THRESHOLD,
            queue_release_threshold=DEFAULT_QUEUE_RELEASE_THRESHOLD,
            n_max=DEFAULT_N_MAX,
        ),
        output_dir / "cluster_autoscaling.svg",
    )
    written += figstyle.save_graph(
        system, output_dir / "cluster_autoscaling_graph.svg", colors=branch_colors()
    )
    controlled = next(iter(scenarios.values()))
    written += animation.save_gif(
        lambda: scene(controlled), frames=FRAMES, path=output_dir / "cluster_autoscaling.gif"
    )
    return written
