"""Figures, phase graph and animation of the free pendulum example."""

from __future__ import annotations

import math
from collections.abc import Sequence
from pathlib import Path

import numpy as np
from matplotlib.axes import Axes
from matplotlib.figure import Figure

import regelum as rg
from examples.utils import animation, figstyle

Sample = tuple[float, float, float, float, float]


def trim_yticks(ax: Axes) -> None:
    """Keep only the y ticks inside the visible y range."""
    low, high = ax.get_ylim()
    ax.set_yticks([tick for tick in ax.get_yticks() if low <= tick <= high])


def rod_bob(theta: float, *, upright: bool, length: float = 1.0) -> tuple[float, float]:
    """Coordinates of the rod end for an angle ``theta``.

    ``upright=True`` measures ``theta`` from the upward vertical, so ``theta=0``
    points up; ``upright=False`` measures it from the downward vertical.
    """
    if upright:
        return length * math.sin(theta), length * math.cos(theta)
    return length * math.sin(theta), -length * math.cos(theta)


def style_rod_ax(ax: Axes, *, upright: bool) -> None:
    """Square, axes-free frame with the pivot and a dashed vertical guide."""
    th = figstyle.theme()
    del upright
    ax.set_aspect("equal")
    ax.set_xlim(-1.35, 1.35)
    ax.set_ylim(-1.4, 1.4)
    ax.axis("off")
    ax.plot([0.0, 0.0], [-1.25, 1.25], color=th.grid, linewidth=0.8, dashes=(4.0, 3.0), zorder=0)
    ax.plot(
        [0.0],
        [0.0],
        marker="o",
        markersize=4.0,
        color=th.ink,
        markeredgecolor=th.surface,
        markeredgewidth=0.8,
        zorder=5,
    )


def add_rod_artists(ax: Axes, color: str) -> tuple[object, object]:
    """Add the rod segment and the bob marker and return the two artists."""
    th = figstyle.theme()
    (rod,) = ax.plot([], [], color=color, linewidth=2.6, solid_capstyle="round", zorder=3)
    (bob,) = ax.plot(
        [],
        [],
        marker="o",
        markersize=10.0,
        color=color,
        markeredgecolor=th.surface,
        markeredgewidth=1.2,
        linestyle="none",
        zorder=4,
    )
    return rod, bob


def update_rod(rod: object, bob: object, theta: float, *, upright: bool) -> None:
    bx, by = rod_bob(theta, upright=upright)
    rod.set_data([0.0, bx], [0.0, by])  # type: ignore[attr-defined]
    bob.set_data([bx], [by])  # type: ignore[attr-defined]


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
    trim_yticks(angle_ax)
    omega_ax.plot(time, omega, color=th.series[6])
    figstyle.title(omega_ax, "Angular velocity", unit="radians per second")
    trim_yticks(omega_ax)
    omega_ax.set_xlabel("time (s)")
    omega_ax.set_xlim(time[0], time[-1])
    return board.fig


def pendulum_scene(samples: Sequence[Sample], frames: int) -> animation.Scene:
    """Scene: the swinging rod beside the angle trace that grows with time."""
    th = figstyle.theme()
    times = np.array([sample[0] for sample in samples], dtype=float)
    theta = np.array([sample[1] for sample in samples], dtype=float)
    indices = animation.frame_indices(len(samples), frames)

    fig, (rod_ax, angle_ax) = figstyle.figure(
        5.8, 2.5, ncols=2, gridspec_kw={"width_ratios": [1.0, 1.75]}
    )
    style_rod_ax(rod_ax, upright=False)
    rod, bob = add_rod_artists(rod_ax, th.series[0])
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
    angle_ax.set_xlim(float(times[0]), float(times[-1]))
    low, high = float(theta.min()), float(theta.max())
    pad = 0.12 * max(high - low, 1e-3)
    angle_ax.set_ylim(low - pad, high + pad)

    def show(k: int) -> None:
        index = indices[k]
        update_rod(rod, bob, float(theta[index]), upright=False)
        trace.set_data(times[: index + 1], theta[: index + 1])
        current.set_data([times[index]], [theta[index]])
        stamp.set_text(f"Free pendulum   t = {times[index]:.2f} s")

    return animation.Scene(fig, show)


def save_all(
    system: rg.PhasedReactiveSystem, samples: Sequence[Sample], output_dir: str | Path
) -> list[Path]:
    """Write the result figure, the structure graph and the animation."""
    output_dir = Path(output_dir)
    written: list[Path] = []
    written += figstyle.save(lambda: draw(system, samples), output_dir / "free_pendulum.svg")
    written += figstyle.save_graph(system, output_dir / "free_pendulum_graph.svg")
    frames = max(1, min(160, len(samples)))
    written += animation.save_gif(
        lambda: pendulum_scene(samples, frames),
        frames,
        output_dir / "free_pendulum.gif",
        fps=20,
    )
    return written
