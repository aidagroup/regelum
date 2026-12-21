"""Figures and animation of the adaptive-bitrate video player example."""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path
from typing import TYPE_CHECKING

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.axes import Axes
from matplotlib.figure import Figure
from matplotlib.patches import Patch, Rectangle

import regelum as rg
from examples.utils import animation, figstyle

if TYPE_CHECKING:
    from examples.video_player.video_player import Logger

FRAMES = 120


def branch_colors() -> dict[str, str]:
    """Colours of the guarded branch, shared by the phase graph and the ribbon."""
    return {"drop_quality": figstyle.theme().series[7]}


def _trim_yticks(ax: Axes) -> None:
    low, high = ax.get_ylim()
    ax.set_yticks([tick for tick in ax.get_yticks() if low <= tick <= high])


def draw(system: rg.PhasedReactiveSystem, history: Sequence[Logger.Sample]) -> Figure:
    """Phase graph, branch ribbon and the logged run signals of the player."""
    from examples.video_player.video_player import STALL_HORIZON_SECONDS

    th = figstyle.theme()
    colors = branch_colors()
    ticks = [index + 1 for index in range(len(history))]
    buffers = [sample[3] for sample in history]
    bitrates = [sample[2] for sample in history]
    bandwidths = [sample[1] for sample in history]
    branches = ["drop_quality" if sample[4] else "play" for sample in history]

    board = figstyle.storyboard(system, side="left", plot_height=4.0, colors=colors)
    ribbon, buffer_ax, rate_ax = board.plots.subplots(
        3, 1, sharex=True, height_ratios=[0.11, 1.0, 1.0]
    )
    patches = figstyle.phase_ribbon(ribbon, ticks, branches, colors)
    figstyle.legend(ribbon, handles=patches)
    signal_axes = (buffer_ax, rate_ax)
    figstyle.phase_bands(signal_axes, ticks, branches, colors)

    buffer_ax.plot(ticks, buffers, color=th.series[0])
    buffer_ax.set_ylim(0.0, max(max(buffers), STALL_HORIZON_SECONDS) * 1.1)
    figstyle.reference_line(buffer_ax, STALL_HORIZON_SECONDS, "stall horizon")
    figstyle.title(buffer_ax, "Buffer level", unit="seconds of video")
    _trim_yticks(buffer_ax)

    rate_ax.plot(ticks, bandwidths, color=th.series[0], label="bandwidth")
    rate_ax.step(
        ticks,
        bitrates,
        where="post",
        color=th.ink,
        linewidth=1.1,
        label="target bitrate",
    )
    figstyle.title(rate_ax, "Bandwidth and target bitrate", unit="kbps")
    figstyle.legend(rate_ax)
    _trim_yticks(rate_ax)
    rate_ax.set_xticks(range(5, ticks[-1] + 1, 5))
    rate_ax.set_xlabel("tick")
    rate_ax.set_xlim(ticks[0] - 0.5, ticks[-1] + 0.5)
    return board.fig


def scene(history: Sequence[Logger.Sample]) -> animation.Scene:
    """Animation of one run: buffer bar, throughput trace, bitrate ladder and branch."""
    from examples.video_player.video_player import BITRATE_LADDER_KBPS, STALL_HORIZON_SECONDS

    th = figstyle.theme()
    colors = branch_colors()
    blue, red = th.series[0], th.series[7]
    ticks = np.array([sample[0] + 1 for sample in history], dtype=float)
    buffers = np.array([sample[3] for sample in history], dtype=float)
    bitrates = np.array([sample[2] for sample in history], dtype=int)
    bandwidths = np.array([sample[1] for sample in history], dtype=float)
    stalling = np.array([sample[4] for sample in history], dtype=bool)
    branches = ["drop_quality" if flag else "play" for flag in stalling]
    n = len(history)
    buffer_max = max(float(buffers.max()) * 1.08, STALL_HORIZON_SECONDS * 1.2, 12.0)

    fig = plt.figure(figsize=(5.6, 3.8), layout="constrained")
    grid = fig.add_gridspec(4, 2, height_ratios=[0.85, 1.5, 0.22, 0.42], width_ratios=[1.85, 1.0])
    engine = fig.get_layout_engine()
    if engine is not None and hasattr(engine, "set"):
        engine.set(w_pad=0.05, h_pad=0.06)
    header = fig.suptitle("", x=0.01, ha="left", fontsize=9.5, fontweight="semibold", color=th.ink)

    buffer_ax = fig.add_subplot(grid[0, :])
    buffer_ax.set_xlim(0.0, buffer_max)
    buffer_ax.set_ylim(0.0, 1.0)
    buffer_ax.axis("off")
    buffer_ax.add_patch(Rectangle((0.0, 0.26), buffer_max, 0.48, facecolor=th.panel, linewidth=0))
    bar = Rectangle((0.0, 0.26), 0.0, 0.48, facecolor=blue, linewidth=0, zorder=2)
    buffer_ax.add_patch(bar)
    buffer_ax.plot(
        [STALL_HORIZON_SECONDS, STALL_HORIZON_SECONDS],
        [0.18, 0.82],
        color=th.ink,
        linewidth=1.0,
        linestyle=(0, (4, 3)),
        zorder=3,
    )
    buffer_ax.text(
        STALL_HORIZON_SECONDS + 0.15,
        0.84,
        "stall horizon",
        fontsize=7.5,
        color=th.ink2,
        va="bottom",
    )
    buffer_ax.text(0.0, 0.03, "Playback buffer", fontsize=8.5, color=th.ink2, va="bottom")
    buffer_value = buffer_ax.text(
        buffer_max, 0.84, "", fontsize=9.0, color=th.ink, ha="right", va="bottom",
        fontweight="semibold",
    )  # fmt: skip

    trace_ax = fig.add_subplot(grid[1, 0])
    trace_ax.set_xlim(ticks[0], ticks[-1])
    trace_ax.set_ylim(0.0, max(float(bandwidths.max()), float(bitrates.max())) * 1.12)
    figstyle.title(trace_ax, "Throughput and target bitrate", unit="kbps")
    _trim_yticks(trace_ax)
    trace_ax.set_xlabel("tick")
    (bandwidth_line,) = trace_ax.plot([], [], color=blue, label="bandwidth")
    (bitrate_line,) = trace_ax.step([], [], where="post", color=th.ink, linewidth=1.1)
    figstyle.legend(trace_ax)
    cursor_line = trace_ax.axvline(ticks[0], color=th.ink2, linewidth=0.8, linestyle=":")

    ladder_ax = fig.add_subplot(grid[1, 1])
    ladder_ax.set_xlim(0.0, 1.0)
    ladder_ax.set_ylim(-0.25, len(BITRATE_LADDER_KBPS) - 0.35)
    ladder_ax.axis("off")
    figstyle.title(ladder_ax, "Target bitrate", unit="kbps")
    rungs: list[tuple[int, Rectangle, object]] = []
    for index, level in enumerate(BITRATE_LADDER_KBPS):
        patch = Rectangle(
            (0.08, index - 0.30),
            0.84,
            0.62,
            facecolor=th.panel,
            edgecolor=th.axis,
            linewidth=0.6,
            zorder=1,
        )
        ladder_ax.add_patch(patch)
        label = ladder_ax.text(
            0.5,
            index + 0.01,
            f"{level}",
            ha="center",
            va="center",
            fontsize=8.5,
            color=th.ink2,
            zorder=2,
        )
        rungs.append((level, patch, label))

    legend_ax = fig.add_subplot(grid[2, :])
    legend_ax.axis("off")
    legend_ax.legend(
        [
            Patch(facecolor=blue, label="play"),
            Patch(facecolor=red, label="drop_quality"),
        ],
        ["play", "drop_quality"],
        loc="center",
        ncol=2,
        frameon=False,
        fontsize=7.2,
        handlelength=1.1,
        handletextpad=0.35,
        columnspacing=1.0,
        borderpad=0.0,
        borderaxespad=0.0,
    )

    strip_ax = fig.add_subplot(grid[3, :])
    strip_ax.set_xlim(0.0, float(n))
    strip_ax.set_ylim(0.0, 1.0)
    strip_ax.axis("off")
    cells = [
        Rectangle((index, 0.2), 1.0, 0.6, facecolor=th.panel, linewidth=0.0) for index in range(n)
    ]
    for cell in cells:
        strip_ax.add_patch(cell)
    strip_cursor = strip_ax.axvline(0.5, color=th.ink, linewidth=1.0)

    def show(k: int) -> None:
        position = k * (n - 1) / max(FRAMES - 1, 1)
        index = min(n - 1, int(np.floor(position + 1e-9)))
        branch = branches[index]
        color = colors.get(branch, blue)
        buffer_now = float(np.interp(position, np.arange(n), buffers))
        bar.set_width(buffer_now)
        bar.set_facecolor(red if branch == "drop_quality" else blue)
        buffer_value.set_text(f"{buffer_now:.2f} s")
        tick = ticks[index]
        header.set_text(
            f"Adaptive-bitrate video player   tick {int(tick)} / {n}   branch: {branch}"
        )
        bandwidth_line.set_data(ticks[: index + 1], bandwidths[: index + 1])
        bitrate_line.set_data(ticks[: index + 1], bitrates[: index + 1])
        cursor_line.set_xdata([tick, tick])
        current = int(bitrates[index])
        for level, patch, label in rungs:
            active = level == current
            patch.set_facecolor(color if active else th.panel)
            patch.set_edgecolor(color if active else th.axis)
            label.set_color("#ffffff" if active else th.ink2)
        strip_cursor.set_xdata([position + 0.5, position + 0.5])
        for cell_index, cell in enumerate(cells):
            if cell_index <= index:
                cell.set_facecolor(colors.get(branches[cell_index], blue))
            else:
                cell.set_facecolor(th.panel)

    return animation.Scene(fig, show)


def save_all(
    system: rg.PhasedReactiveSystem,
    history: Sequence[Logger.Sample],
    output_dir: Path,
) -> list[Path]:
    """Write the result figure, the structure graph and the animation."""
    output_dir = Path(output_dir)
    written: list[Path] = []
    output_dir.mkdir(parents=True, exist_ok=True)
    written += figstyle.save(lambda: draw(system, history), output_dir / "video_player.svg")
    written += figstyle.save_graph(
        system, output_dir / "video_player_graph.svg", colors=branch_colors()
    )
    written += animation.save_gif(
        lambda: scene(history), frames=FRAMES, path=output_dir / "video_player.gif"
    )
    return written
