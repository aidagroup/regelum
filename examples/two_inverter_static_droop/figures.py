"""Figures and animation of the two-inverter static droop example."""

from __future__ import annotations

import math
from collections.abc import Sequence
from pathlib import Path
from typing import TYPE_CHECKING

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.axes import Axes
from matplotlib.figure import Figure
from matplotlib.patches import Rectangle

import regelum as rg
from examples.utils import animation, figstyle

if TYPE_CHECKING:
    from examples.two_inverter_static_droop.two_inverter_static_droop import Sample

FRAMES = 150


def _trim_yticks(ax: Axes) -> None:
    low, high = ax.get_ylim()
    ax.set_yticks([tick for tick in ax.get_yticks() if low <= tick <= high])


def draw(system: rg.PhasedReactiveSystem, samples: Sequence[Sample]) -> Figure:
    """Phase graph, LCL1 capacitor voltages and switched load resistance."""
    th = figstyle.theme()
    time = [row[0] for row in samples]
    board = figstyle.storyboard(system, side="left", plot_height=4.2, show_nodes=False)
    voltage_ax, resistance_ax = board.plots.subplots(2, 1, sharex=True)
    voltage_ax.plot(time, [row[1] for row in samples], color=th.series[0], label="phase A")
    voltage_ax.plot(time, [row[2] for row in samples], color=th.series[1], label="phase B")
    voltage_ax.plot(time, [row[3] for row in samples], color=th.series[2], label="phase C")
    figstyle.title(voltage_ax, "LCL1 capacitor voltages", unit="volts")
    figstyle.legend(voltage_ax)
    _trim_yticks(voltage_ax)

    resistance_ax.step(time, [row[4] for row in samples], where="post", color=th.series[0])
    figstyle.title(resistance_ax, "Load resistance", unit="ohms")
    _trim_yticks(resistance_ax)
    resistance_ax.set_xlabel("time (s)")
    resistance_ax.set_xlim(time[0], time[-1])
    return board.fig


def scene(samples: Sequence[Sample]) -> animation.Scene:
    """Animation of one run: voltages, droop frequency, load resistance and one-line diagram."""
    th = figstyle.theme()
    blue, orange, green = th.series[0], th.series[1], th.series[2]
    time = np.array([row[0] for row in samples], dtype=float)
    va = np.array([row[1] for row in samples], dtype=float)
    vb = np.array([row[2] for row in samples], dtype=float)
    vc = np.array([row[3] for row in samples], dtype=float)
    resistance = np.array([row[4] for row in samples], dtype=float)
    frequency = np.array([row[5] for row in samples], dtype=float)
    nominal_resistance = float(resistance.min())
    n = len(samples)
    traces = animation.frame_indices(n, FRAMES)

    fig = plt.figure(figsize=(5.8, 4.4), layout="constrained")
    grid = fig.add_gridspec(3, 2, height_ratios=[1.1, 0.82, 0.92], width_ratios=[1.0, 1.0])
    engine = fig.get_layout_engine()
    if engine is not None and hasattr(engine, "set"):
        engine.set(w_pad=0.05, h_pad=0.06, wspace=0.04)
    header = fig.suptitle("", x=0.01, ha="left", fontsize=9.5, fontweight="semibold", color=th.ink)

    voltage_ax = fig.add_subplot(grid[0, :])
    voltage_ax.set_xlim(time[0], time[-1])
    low = min(float(va.min()), float(vb.min()), float(vc.min()))
    high = max(float(va.max()), float(vb.max()), float(vc.max()))
    voltage_ax.set_ylim(low * 1.12, high * 1.12)
    figstyle.title(voltage_ax, "LCL1 capacitor voltages", unit="volts")
    voltage_ax.set_xlabel("time (s)")
    (line_a,) = voltage_ax.plot([], [], color=blue, label="phase A")
    (line_b,) = voltage_ax.plot([], [], color=orange, label="phase B")
    (line_c,) = voltage_ax.plot([], [], color=green, label="phase C")
    figstyle.legend(voltage_ax)
    _trim_yticks(voltage_ax)

    frequency_ax = fig.add_subplot(grid[1, 0])
    frequency_ax.set_xlim(time[0], time[-1])
    freq_low, freq_high = float(frequency.min()), float(frequency.max())
    pad = max(0.02, (freq_high - freq_low) * 0.15)
    frequency_ax.set_ylim(freq_low - pad, freq_high + pad)
    figstyle.title(frequency_ax, "Droop frequency", unit="hertz")
    frequency_ax.set_xlabel("time (s)")
    figstyle.reference_line(frequency_ax, 50.0, "nominal")
    (freq_line,) = frequency_ax.plot([], [], color=orange)
    _trim_yticks(frequency_ax)

    resistance_ax = fig.add_subplot(grid[1, 1])
    resistance_ax.set_xlim(time[0], time[-1])
    resistance_ax.set_ylim(0.0, nominal_resistance * 2.4)
    figstyle.title(resistance_ax, "Load resistance", unit="ohms")
    resistance_ax.set_xlabel("time (s)")
    (res_line,) = resistance_ax.step([], [], where="post", color=blue)
    _trim_yticks(resistance_ax)

    diagram_ax = fig.add_subplot(grid[2, :])
    diagram_ax.set_xlim(0.0, 7.6)
    diagram_ax.set_ylim(0.0, 2.7)
    diagram_ax.axis("off")
    figstyle.title(diagram_ax, "Network", unit="master voltage-forming, slave drooping")
    bus_x = 4.1
    master_y, slave_y = 2.1, 0.9
    diagram_ax.plot([bus_x, bus_x], [0.72, 2.32], color=th.axis, linewidth=1.6, zorder=1)
    diagram_ax.plot([2.32, bus_x], [master_y, master_y], color=th.axis, linewidth=1.1)
    diagram_ax.plot([2.32, bus_x], [slave_y, slave_y], color=th.axis, linewidth=1.1)
    master_box = Rectangle(
        (0.12, master_y - 0.4),
        2.2,
        0.8,
        facecolor=figstyle.tint(blue, 0.14),
        edgecolor=blue,
        linewidth=0.9,
        zorder=2,
    )
    slave_box = Rectangle(
        (0.12, slave_y - 0.4),
        2.2,
        0.8,
        facecolor=figstyle.tint(green, 0.14),
        edgecolor=green,
        linewidth=0.9,
        zorder=2,
    )
    diagram_ax.add_patch(master_box)
    diagram_ax.add_patch(slave_box)
    master_text = diagram_ax.text(
        1.22,
        master_y,
        "",
        ha="center",
        va="center",
        fontsize=7.5,
        color=th.ink,
        zorder=3,
    )
    diagram_ax.text(
        1.22,
        slave_y,
        "Inverter 2\nslave · PLL + inverse droop",
        ha="center",
        va="center",
        fontsize=7.5,
        color=th.ink,
        zorder=3,
    )
    for label, y in (("LC1", master_y), ("LCL1", slave_y)):
        filter_box = Rectangle(
            (2.55, y - 0.16),
            0.8,
            0.32,
            facecolor=th.surface,
            edgecolor=th.axis,
            linewidth=0.7,
            zorder=2,
        )
        diagram_ax.add_patch(filter_box)
        diagram_ax.text(
            2.95, y, label, ha="center", va="center", fontsize=7.5, color=th.ink2, zorder=3
        )
    bus_dot = diagram_ax.scatter([bus_x], [1.5], s=16, color=th.ink, zorder=4)
    del bus_dot
    bus_text = diagram_ax.text(
        bus_x,
        2.42,
        "",
        ha="center",
        va="bottom",
        fontsize=7.5,
        color=th.ink2,
    )
    diagram_ax.plot([bus_x, 5.5], [1.5, 1.5], color=th.axis, linewidth=1.1)
    resistor_box = Rectangle(
        (5.5, 1.18),
        1.2,
        0.64,
        facecolor=th.panel,
        edgecolor=th.axis,
        linewidth=0.9,
        zorder=2,
    )
    diagram_ax.add_patch(resistor_box)
    resistor_text = diagram_ax.text(
        6.1,
        1.5,
        "",
        ha="center",
        va="center",
        fontsize=8.0,
        color=th.ink,
        zorder=3,
    )
    diagram_ax.plot([6.7, 7.25], [1.5, 1.5], color=th.axis, linewidth=1.1)
    diagram_ax.plot([7.25, 7.25], [1.5, 1.25], color=th.axis, linewidth=1.1)
    for half, y in ((0.18, 1.25), (0.11, 1.12), (0.05, 0.99)):
        diagram_ax.plot([7.25 - half, 7.25 + half], [y, y], color=th.axis, linewidth=1.1)
    load_text = diagram_ax.text(
        6.1,
        0.62,
        "",
        ha="center",
        va="top",
        fontsize=7.5,
        color=th.ink2,
    )

    def show(k: int) -> None:
        index = traces[k]
        end = index + 1
        t_now = float(time[index])
        r_now = float(resistance[index])
        f_now = float(frequency[index])
        step = r_now > nominal_resistance + 1e-9
        line_a.set_data(time[:end], va[:end])
        line_b.set_data(time[:end], vb[:end])
        line_c.set_data(time[:end], vc[:end])
        freq_line.set_data(time[:end], frequency[:end])
        res_line.set_data(time[:end], resistance[:end])
        header.set_text(f"Two-inverter static droop   t = {t_now:.4f} s   load: {r_now:.0f} Ω")
        header.set_color(th.warning if step else th.ink)
        master_text.set_text(f"Inverter 1\nmaster · f = {f_now:.2f} Hz")
        rms = float(np.linalg.norm([va[index], vb[index], vc[index]]) / math.sqrt(3.0))
        bus_text.set_text(f"AC bus · {rms:.0f} V")
        resistor_text.set_text(f"R\n{r_now:.0f} Ω")
        resistor_box.set_facecolor(figstyle.tint(th.warning, 0.18) if step else th.panel)
        resistor_box.set_edgecolor(th.warning if step else th.axis)
        load_text.set_text("load step: 2R" if step else "nominal load R")
        load_text.set_color(th.warning if step else th.ink2)

    return animation.Scene(fig, show)


def save_all(
    system: rg.PhasedReactiveSystem,
    samples: Sequence[Sample],
    output_dir: Path,
) -> list[Path]:
    """Write the result figure, the structure graph and the animation."""
    output_dir = Path(output_dir)
    written: list[Path] = []
    output_dir.mkdir(parents=True, exist_ok=True)
    written += figstyle.save(
        lambda: draw(system, samples), output_dir / "two_inverter_static_droop.svg"
    )
    written += figstyle.save_graph(
        system, output_dir / "two_inverter_static_droop_graph.svg", show_nodes=False
    )
    written += animation.save_gif(
        lambda: scene(samples),
        frames=FRAMES,
        path=output_dir / "two_inverter_static_droop.gif",
    )
    return written
