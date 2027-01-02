"""Figures, phase graph and animation of the free pendulum example."""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

import numpy as np
from matplotlib.figure import Figure

import regelum as rg
from examples.utils import animation, figstyle, scenery

Sample = tuple[float, float, float, float, float]


def draw(system: rg.PhasedReactiveSystem, samples: Sequence[Sample]) -> Figure:
    """Phase graph, pendulum angle and angular velocity over time."""
    th = figstyle.theme()
    time = [sample[0] for sample in samples]
    theta = [sample[1] for sample in samples]
    omega = [sample[4] for sample in samples]

    board = figstyle.storyboard(system, side="left", plot_height=3.4)
    angle_ax, omega_ax = board.plots.subplots(2, 1, sharex=True)
    angle_ax.plot(time, theta, color=th.series[0])
    figstyle.title(angle_ax, "Pendulum angle", unit="radians")
    figstyle.trim_yticks(angle_ax)
    omega_ax.plot(time, omega, color=th.series[6])
    figstyle.title(omega_ax, "Angular velocity", unit="radians per second")
    figstyle.trim_yticks(omega_ax)
    omega_ax.set_xlabel("time (s)")
    omega_ax.set_xlim(time[0], time[-1])
    return board.fig


def pendulum_scene(samples: Sequence[Sample], line: animation.Timeline) -> animation.Scene:
    """Scene: the swinging rod beside the angle trace that grows with time."""
    th = figstyle.theme()
    times = np.array([sample[0] for sample in samples], dtype=float)
    theta = np.array([sample[1] for sample in samples], dtype=float)
    dt = float(times[1] - times[0])

    fig, (rod_ax, angle_ax) = figstyle.figure(
        7.4, 3.2, ncols=2, gridspec_kw={"width_ratios": [1.0, 1.35]}
    )
    swing = scenery.swing(rod_ax, np.pi - theta, dt)
    stamp = rod_ax.set_title("", loc="left")

    (trace,) = angle_ax.plot([], [], color=th.series[0])
    (current,) = angle_ax.plot(
        [],
        [],
        marker="o",
        markersize=4.0,
        color=th.series[0],
        markeredgecolor=th.surface,
        markeredgewidth=1.0,
        linestyle="none",
    )
    figstyle.title(angle_ax, "Pendulum angle", unit="radians")
    angle_ax.set_xlabel("time (s)")
    angle_ax.set_xlim(0.0, line.duration)
    low, high = float(theta.min()), float(theta.max())
    pad = 0.12 * max(high - low, 1e-3)
    angle_ax.set_ylim(low - pad, high + pad)

    def show(k: int) -> None:
        time = line.time(k)
        index = min(int(round(time / dt)), len(samples) - 1)
        swing(float(np.pi - theta[index]), index, 0.0)
        trace.set_data(times[: index + 1], theta[: index + 1])
        current.set_data([times[index]], [theta[index]])
        stamp.set_text(f"t = {time:.2f} s   {line.pace}")

    return animation.Scene(fig, show)


def save_all(
    system: rg.PhasedReactiveSystem, samples: Sequence[Sample], output_dir: str | Path
) -> list[Path]:
    """Write the result figure, the structure graph and the animation."""
    output_dir = Path(output_dir)
    written: list[Path] = []
    written += figstyle.save(lambda: draw(system, samples), output_dir / "free_pendulum.svg")
    written += figstyle.save_graph(system, output_dir / "free_pendulum_graph.svg")
    line = animation.timeline(samples[-1][0])
    written += animation.save_gif(
        lambda: pendulum_scene(samples, line),
        line.frames,
        output_dir / "free_pendulum.gif",
        fps=line.fps,
    )
    return written
