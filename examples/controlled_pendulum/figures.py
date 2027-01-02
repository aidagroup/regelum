"""Figures, phase graph and animation of the controlled pendulum example."""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.figure import Figure

import regelum as rg
from examples.utils import animation, figstyle, scenery

Sample = tuple[float, float, float, float]


def draw(
    system: rg.PhasedReactiveSystem,
    samples: Sequence[Sample],
    tau_max: float = 4.0,
) -> Figure:
    """Phase graph, pendulum angle, angular velocity and control torque over time."""
    th = figstyle.theme()
    time = [sample[0] for sample in samples]
    theta = [sample[1] for sample in samples]
    omega = [sample[2] for sample in samples]
    tau = [sample[3] for sample in samples]

    board = figstyle.storyboard(system, side="left", plot_height=4.4)
    angle_ax, omega_ax, torque_ax = board.plots.subplots(3, 1, sharex=True)
    angle_ax.plot(time, theta, color=th.series[0])
    figstyle.title(angle_ax, "Pendulum angle", unit="radians")
    figstyle.trim_yticks(angle_ax)
    omega_ax.plot(time, omega, color=th.series[6])
    figstyle.title(omega_ax, "Angular velocity", unit="radians per second")
    figstyle.trim_yticks(omega_ax)
    torque_ax.step(time, tau, where="post", color=th.series[1])
    figstyle.reference_line(torque_ax, tau_max, "torque limit")
    figstyle.reference_line(torque_ax, -tau_max, "torque limit")
    torque_ax.set_ylim(-tau_max - 0.5, tau_max + 0.5)
    torque_ax.set_yticks([-tau_max, 0.0, tau_max])
    figstyle.title(torque_ax, "Control torque", unit="newton metres")
    torque_ax.set_xlabel("time (s)")
    torque_ax.set_xlim(time[0], time[-1])
    return board.fig


def pendulum_scene(
    samples: Sequence[Sample], line: animation.Timeline, tau_max: float = 4.0
) -> animation.Scene:
    """Scene: the swinging rod upright beside the angle and torque traces."""
    th = figstyle.theme()
    times = np.array([sample[0] for sample in samples], dtype=float)
    theta = np.array([sample[1] for sample in samples], dtype=float)
    tau = np.array([sample[3] for sample in samples], dtype=float)
    dt = float(times[1] - times[0])

    fig = plt.figure(figsize=(7.4, 3.4), layout="constrained")
    mosaic = fig.subplot_mosaic([["rod", "angle"], ["rod", "torque"]])
    rod_ax = mosaic["rod"]
    angle_ax = mosaic["angle"]
    torque_ax = mosaic["torque"]
    angle_ax.sharex(torque_ax)

    swing = scenery.swing(rod_ax, theta, dt, goal=0.1)
    stamp = rod_ax.set_title("", loc="left")

    (angle_line,) = angle_ax.plot([], [], color=th.series[0])
    (angle_dot,) = angle_ax.plot(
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
    low, high = float(theta.min()), float(theta.max())
    pad = 0.12 * max(high - low, 1e-3)
    angle_ax.set_ylim(low - pad, high + pad)
    angle_ax.tick_params(axis="x", labelbottom=False)

    (torque_line,) = torque_ax.plot([], [], drawstyle="steps-post", color=th.series[1])
    figstyle.reference_line(torque_ax, tau_max, "torque limit")
    figstyle.reference_line(torque_ax, -tau_max, "torque limit")
    torque_ax.set_ylim(-tau_max - 0.5, tau_max + 0.5)
    torque_ax.set_yticks([-tau_max, 0.0, tau_max])
    figstyle.title(torque_ax, "Control torque", unit="newton metres")
    torque_ax.set_xlabel("time (s)")
    torque_ax.set_xlim(0.0, line.duration)

    def show(k: int) -> None:
        time = line.time(k)
        index = min(int(round(time / dt)), len(samples) - 1)
        swing(float(theta[index]), index, float(tau[index]) / tau_max)
        angle_line.set_data(times[: index + 1], theta[: index + 1])
        angle_dot.set_data([times[index]], [theta[index]])
        torque_line.set_data(times[: index + 1], tau[: index + 1])
        stamp.set_text(f"t = {time:.2f} s   {line.pace}")

    return animation.Scene(fig, show)


def save_all(
    system: rg.PhasedReactiveSystem,
    samples: Sequence[Sample],
    output_dir: str | Path,
    *,
    tau_max: float = 4.0,
) -> list[Path]:
    """Write the result figure, the structure graph and the animation."""
    output_dir = Path(output_dir)
    written: list[Path] = []
    written += figstyle.save(
        lambda: draw(system, samples, tau_max=tau_max),
        output_dir / "controlled_pendulum.svg",
    )
    written += figstyle.save_graph(system, output_dir / "controlled_pendulum_graph.svg")
    angles = [sample[1] for sample in samples]
    end = animation.settled([sample[0] for sample in samples], angles, 0.02, rest=0.5)
    line = animation.timeline(end)
    written += animation.save_gif(
        lambda: pendulum_scene(samples, line, tau_max=tau_max),
        line.frames,
        output_dir / "controlled_pendulum.gif",
        fps=line.fps,
    )
    return written
