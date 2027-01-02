"""Figures and animation of the DDoS detection and mitigation example."""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.figure import Figure
from matplotlib.patches import Circle, Rectangle

import regelum as rg
from examples.ddos_detection import traffic
from examples.utils import animation, figstyle

FRAMES = 150


def branch_colors() -> dict[str, str]:
    """Colours of the guarded branches, shared by the phase graph and the ribbon."""
    series = figstyle.theme().series
    return {"mitigate": series[7]}


def draw(
    system: rg.PhasedReactiveSystem,
    closed: traffic.RunResult,
    open_loop: traffic.RunResult,
    *,
    n_ap: int = traffic.DEFAULT_N_AP,
) -> Figure:
    """Phase graph, attack-traffic shares, and the signals of the closed-loop run."""
    th = figstyle.theme()
    colors = branch_colors()
    blue, red = th.series[0], th.series[7]
    ticks = closed.ticks
    if not ticks:
        raise ValueError("no ticks to plot")
    windows = np.array([tick.tick for tick in ticks])
    n_windows = len(ticks)
    branches = ["mitigate" if "mitigate" in path else "clear" for path in closed.phase_paths]

    board = figstyle.storyboard(system, side="top", aside=True, plot_height=5.0, colors=colors)
    assert board.aside is not None

    attack_ax = board.aside.subplots()
    closed_attack = float(sum(float(np.sum(tick.attack_delivered)) for tick in closed.ticks))
    open_attack = float(sum(float(np.sum(tick.attack_delivered)) for tick in open_loop.ticks))
    demand = float(sum(float(np.sum(tick.attack_demand)) for tick in closed.ticks))
    rows = [
        ("Closed loop (with mitigation)", (demand - closed_attack, closed_attack)),
        ("Open loop (mitigation off)", (demand - open_attack, open_attack)),
    ]
    handles = figstyle.share_bars(
        attack_ax,
        rows,
        ("removed by rate limiting", "delivered"),
        (blue, red),
    )
    figstyle.title(attack_ax, "Attack traffic", unit="share of attack packets")
    figstyle.legend(
        attack_ax,
        where="below",
        handles=handles,
        ncol=1,
        borderaxespad=0.4,
    )

    ribbon, rate, score, corr, limited = board.plots.subplots(
        5, 1, sharex=True, height_ratios=[0.11, 1.0, 1.0, 0.8, 0.7]
    )
    patches = figstyle.phase_ribbon(ribbon, windows, branches, colors, label="mitigate")
    figstyle.legend(ribbon, handles=patches)
    figstyle.phase_bands((corr, limited), windows, branches, colors)

    extent = (-0.5, n_windows - 0.5, n_ap - 0.5, -0.5)

    packet_map = LinearSegmentedColormap.from_list("packets", [th.surface, blue])
    rates = (
        np.stack([np.asarray(tick.raw, dtype=float)[:, traffic.RAW_PACKETS] for tick in ticks]).T
        / traffic.WINDOW_SECONDS
    )
    rate.imshow(
        rates,
        aspect="auto",
        extent=extent,
        cmap=packet_map,
        interpolation="nearest",
    )
    rate.set_yticks(range(n_ap))
    rate.set_yticklabels([f"AP {ap}" for ap in range(n_ap)])
    rate.grid(False)
    figstyle.title(rate, "Packet rate by access point", unit="packets per window")

    score_map = LinearSegmentedColormap.from_list("score", [th.surface, red])
    scores = np.stack([np.asarray(tick.scores, dtype=float) for tick in ticks]).T
    score.imshow(
        scores,
        aspect="auto",
        extent=extent,
        cmap=score_map,
        vmin=0.0,
        vmax=1.0,
        interpolation="nearest",
    )
    labels = np.stack([tick.labels for tick in ticks])
    for ap in range(n_ap):
        for start, stop in traffic._interval_runs(labels[:, ap]):
            score.plot(
                [start - 0.5, stop - 0.5],
                [ap + 0.42, ap + 0.42],
                color=th.ink,
                linewidth=1.1,
                solid_capstyle="butt",
            )
    score.set_yticks(range(n_ap))
    score.set_yticklabels([f"AP {ap}" for ap in range(n_ap)])
    score.grid(False)
    figstyle.title(score, "Local detector score", unit="MLP output per access point")

    corr.plot(windows, [tick.max_correlation for tick in ticks], color=blue)
    figstyle.reference_line(corr, traffic.ALARM_THRESHOLD, "alarm threshold")
    corr.set_ylim(-0.03, 1.05)
    figstyle.title(corr, "Correlator output", unit="largest pairwise correlation")

    active = [int(np.sum(tick.actions > 0)) for tick in ticks]
    limited.step(windows, active, where="post", color=blue)
    limited.set_ylim(0.0, max(float(max(active, default=0)), 1.0) + 0.5)
    figstyle.title(limited, "Rate-limited access points", unit="count")

    for ax in (rate, score, corr, limited):
        ax.set_xlim(extent[0], extent[1])
    limited.set_xlabel("observation window")
    return board.fig


def scene(closed: traffic.RunResult) -> animation.Scene:
    """Animation of one closed-loop run: AP network, detector scores, alarm and branch."""
    th = figstyle.theme()
    colors = branch_colors()
    blue, red = th.series[0], th.series[7]
    ticks = closed.ticks
    n_windows = len(ticks)
    n_ap = int(ticks[0].raw.shape[0])
    traces = animation.frame_indices(n_windows, FRAMES)
    windows = np.array([tick.tick for tick in ticks], dtype=float)
    rates = (
        np.stack([np.asarray(tick.raw, dtype=float)[:, traffic.RAW_PACKETS] for tick in ticks])
        / traffic.WINDOW_SECONDS
    )
    max_rate = max(float(rates.max()), 1.0)
    branches = ["mitigate" if "mitigate" in path else "clear" for path in closed.phase_paths]
    max_correlation = np.array([tick.max_correlation for tick in ticks], dtype=float)

    fig = plt.figure(figsize=(6.0, 4.0), layout="constrained")
    grid = fig.add_gridspec(3, 2, height_ratios=[1.15, 1.0, 0.32], width_ratios=[1.2, 1.0])
    engine = fig.get_layout_engine()
    if engine is not None and hasattr(engine, "set"):
        engine.set(w_pad=0.05, h_pad=0.07, wspace=0.06)
    header = fig.suptitle("", x=0.01, ha="left", fontsize=9.5, fontweight="semibold", color=th.ink)

    network_ax = fig.add_subplot(grid[:, 0])
    network_ax.set_aspect("equal", adjustable="box")
    network_ax.set_xlim(-1.38, 1.38)
    network_ax.set_ylim(-1.32, 1.18)
    network_ax.axis("off")
    figstyle.title(network_ax, "Access points and links", unit="packets per window")
    angles = np.linspace(0.0, 2.0 * np.pi, n_ap, endpoint=False) + np.pi / 2.0
    radius = 0.78
    positions = np.column_stack([radius * np.cos(angles), radius * np.sin(angles)])
    links = []
    ap_circles = []
    ap_rings = []
    ap_scores = []
    ap_labels = []
    for ap in range(n_ap):
        x, y = positions[ap]
        (link,) = network_ax.plot(
            [x, 0.0], [y, 0.0], color=blue, linewidth=1.0, alpha=0.6, zorder=1
        )
        links.append(link)
        circle = Circle(
            (x, y), 0.15, facecolor=th.panel, edgecolor=th.axis, linewidth=0.9, zorder=3
        )
        network_ax.add_patch(circle)
        ap_circles.append(circle)
        ring = Circle(
            (x, y),
            0.205,
            facecolor="none",
            edgecolor=red,
            linewidth=1.5,
            linestyle=(0, (2.2, 1.6)),
            zorder=2.5,
        )
        ring.set_visible(False)
        network_ax.add_patch(ring)
        ap_rings.append(ring)
        ap_scores.append(
            network_ax.text(x, y, "", ha="center", va="center", fontsize=6.2, zorder=4)
        )
        ap_labels.append(
            network_ax.text(
                x * 1.34,
                y * 1.34,
                f"AP {ap}",
                ha="center",
                va="center",
                fontsize=7.5,
                color=th.ink2,
                zorder=4,
            )
        )
    del ap_labels
    controller = Circle(
        (0.0, 0.0), 0.24, facecolor=th.panel, edgecolor=th.axis, linewidth=1.0, zorder=3
    )
    network_ax.add_patch(controller)
    controller_text = network_ax.text(
        0.0, 0.0, "", ha="center", va="center", fontsize=6.8, color=th.ink, zorder=4
    )
    mitigated_text = network_ax.text(
        0.0, -1.18, "", ha="center", va="bottom", fontsize=7.5, color=th.ink2, zorder=4
    )

    score_ax = fig.add_subplot(grid[0, 1])
    score_ax.set_xlim(0.0, 1.24)
    score_ax.set_ylim(-0.6, n_ap - 0.4)
    score_ax.set_yticks(range(n_ap))
    score_ax.set_yticklabels([f"AP {ap}" for ap in range(n_ap)])
    score_ax.grid(True, axis="x", color=th.grid, linewidth=0.7)
    score_ax.set_axisbelow(True)
    figstyle.title(score_ax, "Detector score", unit="MLP probability")
    figstyle.reference_line(score_ax, traffic.DETECTION_THRESHOLD, "threshold", orientation="v")
    bars = []
    score_values = []
    for ap in range(n_ap):
        bar = Rectangle((0.0, ap - 0.28), 0.0, 0.56, facecolor=blue, linewidth=0.0, zorder=2)
        score_ax.add_patch(bar)
        bars.append(bar)
        score_values.append(
            score_ax.text(1.035, ap, "", ha="left", va="center", fontsize=7.0, color=th.ink2)
        )

    corr_ax = fig.add_subplot(grid[1, 1])
    corr_ax.set_xlim(windows[0], windows[-1])
    corr_ax.set_ylim(-0.03, 1.05)
    figstyle.title(corr_ax, "Correlator", unit="max pairwise score")
    figstyle.reference_line(corr_ax, traffic.ALARM_THRESHOLD, "alarm threshold")
    (corr_line,) = corr_ax.plot([], [], color=blue)

    strip_ax = fig.add_subplot(grid[2, 1])
    figstyle.phase_ribbon(strip_ax, windows, branches, colors)
    strip_ax.set_xlim(windows[0] - 0.5, windows[-1] + 0.5)
    future = Rectangle(
        (windows[0], 0.0),
        float(windows[-1] - windows[0] + 1.0),
        1.0,
        facecolor=th.surface,
        linewidth=0.0,
        zorder=4,
    )
    strip_ax.add_patch(future)

    def show(k: int) -> None:
        index = traces[k]
        tick = ticks[index]
        branch = branches[index]
        header.set_text(
            f"DDoS detection   window {int(windows[index])} / {n_windows}   "
            f"alarm: {tick.alarm}   branch: {branch}"
        )
        header.set_color(red if branch == "mitigate" else th.ink)
        rates_now = (
            np.asarray(tick.raw, dtype=float)[:, traffic.RAW_PACKETS] / traffic.WINDOW_SECONDS
        )
        for ap in range(n_ap):
            intensity = min(1.0, float(rates_now[ap]) / max_rate)
            mitigated = bool(tick.actions[ap] > 0)
            link = links[ap]
            link.set_linewidth(0.6 + 3.4 * intensity)
            link.set_color(red if mitigated else blue)
            link.set_alpha(0.35 + 0.55 * intensity)
            score = float(tick.scores[ap])
            circle = ap_circles[ap]
            circle.set_facecolor(figstyle.tint(blue, 0.12 + 0.68 * intensity))
            circle.set_edgecolor(figstyle.tint(red, min(1.0, 0.2 + 0.8 * score)))
            circle.set_linewidth(0.8 + 1.5 * score)
            ap_rings[ap].set_visible(mitigated)
            ap_scores[ap].set_text(f"{score:.2f}")
            ap_scores[ap].set_color("#ffffff" if intensity > 0.5 else th.ink)
            bars[ap].set_width(score)
            flagged = score > traffic.DETECTION_THRESHOLD
            bars[ap].set_facecolor(red if flagged else blue)
            score_values[ap].set_text(f"{score:.2f}")
            score_values[ap].set_color(red if flagged else th.ink2)
        controller.set_facecolor(figstyle.tint(red, 0.2) if tick.alarm else th.panel)
        controller.set_edgecolor(red if tick.alarm else th.axis)
        controller_text.set_text("correlator\nalarm" if tick.alarm else "correlator\nclear")
        controller_text.set_color(red if tick.alarm else th.ink)
        active = int(np.sum(tick.actions > 0))
        mitigated_text.set_text(f"rate-limited APs: {active}")
        mitigated_text.set_color(red if active else th.ink2)
        corr_line.set_data(windows[: index + 1], max_correlation[: index + 1])
        future.set_x(windows[index] + 0.5)
        future.set_width(max(0.0, float(windows[-1] + 0.5 - (windows[index] + 0.5))))

    return animation.Scene(fig, show)


def save_all(
    system: rg.PhasedReactiveSystem,
    closed: traffic.RunResult,
    open_loop: traffic.RunResult,
    output_dir: Path,
    *,
    n_ap: int = traffic.DEFAULT_N_AP,
) -> list[Path]:
    """Write the result figure, the structure graph and the animation."""
    output_dir = Path(output_dir)
    written: list[Path] = []
    output_dir.mkdir(parents=True, exist_ok=True)
    written += figstyle.save(
        lambda: draw(system, closed, open_loop, n_ap=n_ap),
        output_dir / "ddos_detection.svg",
    )
    written += figstyle.save_graph(
        system, output_dir / "ddos_detection_graph.svg", colors=branch_colors()
    )
    written += animation.save_gif(
        lambda: scene(closed), frames=FRAMES, path=output_dir / "ddos_detection.gif"
    )
    return written
