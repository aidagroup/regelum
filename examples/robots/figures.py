"""Figures, phase graphs and animations of the three mobile robot examples.

All three examples draw through this module: the result storyboard, the phase
graph alone and the animation GIF. The robot glyph is ``figstyle.robot``; the
small :class:`_RobotGlyph` wrapper keeps one glyph and moves it per frame.
"""

from __future__ import annotations

from collections.abc import Iterator, Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np
from matplotlib.axes import Axes
from matplotlib.figure import Figure
from matplotlib.patches import Circle

import regelum as rg
from examples.robots.geometry import wrap
from examples.utils import animation, figstyle


class _BranchColors(Mapping[str, str]):
    """Guarded-branch colours resolved from the theme in effect."""

    def __init__(self, order: tuple[tuple[str, int], ...]) -> None:
        self._order = order

    def _mapping(self) -> dict[str, str]:
        series = figstyle.theme().series
        return {name: series[index] for name, index in self._order}

    def __getitem__(self, key: str) -> str:
        return self._mapping()[key]

    def __iter__(self) -> Iterator[str]:
        return (name for name, _ in self._order)

    def __len__(self) -> int:
        return len(self._order)


def parking_colors() -> Mapping[str, str]:
    """Colours of the guarded branches of the three-wheeled robot."""
    return _BranchColors((("turn_to_goal", 7), ("drive", 1), ("final_turn", 2)))


def omnibot_colors() -> Mapping[str, str]:
    """Colour of the guarded branch of the omnibot."""
    return _BranchColors((("advance_waypoint", 7),))


def multi_robot_colors() -> Mapping[str, str]:
    """Colour of the guarded branch of the multi-robot swap."""
    return _BranchColors((("avoid", 7),))


class _RobotGlyph:
    """A ``figstyle.robot`` glyph whose pose can be updated frame by frame."""

    def __init__(self, ax: Any, color: str, size: float) -> None:
        self.ax = ax
        self.color = color
        self.size = size
        self.patch: Any = None

    def move(self, x: float, y: float, heading: float) -> None:
        if self.patch is not None:
            self.patch.remove()
        figstyle.robot(self.ax, x, y, heading, self.color, size=self.size)
        self.patch = self.ax.patches[-1]


def _headroom(ax: Axes, lines: int) -> None:
    """Reserve room above the paths for ``lines`` lines of stamp text.

    Call it after drawing the paths and before ``figstyle.plane``.
    """
    box = ax.dataLim
    ax.update_datalim([(box.x0, box.y1 + 0.075 * lines * box.height)])


def _along_path(xs: list[float], ys: list[float], fractions: tuple[float, ...]) -> list[int]:
    """Sample indices at the given fractions of the path length."""
    steps = np.hypot(np.diff(xs), np.diff(ys))
    length = np.concatenate([[0.0], np.cumsum(steps)])
    return [int(np.searchsorted(length, fraction * length[-1])) for fraction in fractions]


def _headings(xs: list[float], ys: list[float]) -> np.ndarray:
    """Direction of motion along the path."""
    return np.arctan2(np.gradient(np.asarray(ys)), np.gradient(np.asarray(xs)))


# ----------------------------------------------------------------- park parking


def draw_parking(
    system: rg.PhasedReactiveSystem,
    samples: Sequence[Any],
    initial_state: tuple[float, float, float] | None = None,
) -> Figure:
    """Phase graph, top view of the parking manoeuvre, and state and command histories."""
    from examples.robots import three_wheeled_robot as model

    if initial_state is None:
        initial_state = model.INITIAL_STATE
    th = figstyle.theme()
    colors = parking_colors()
    blue, violet = th.series[0], th.series[6]
    times = [sample[1] for sample in samples]
    branches = [model.MODE_NAMES[sample[7]] for sample in samples]
    xs = [initial_state[0]] + [sample[2] for sample in samples]
    ys = [initial_state[1]] + [sample[3] for sample in samples]
    headings = [initial_state[2]] + [sample[4] for sample in samples]

    board = figstyle.storyboard(system, side="top", plot_height=4.5, colors=colors)
    left, right = board.plots.subfigures(1, 2, width_ratios=[1.0, 1.55])

    map_ax = left.subplots()
    figstyle.trajectory(map_ax, xs, ys, blue)
    for index in _along_path(xs, ys, (0.0, 0.14, 0.38, 0.62, 0.86)):
        figstyle.robot(map_ax, xs[index], ys[index], headings[index], blue, size=0.21, ghost=True)
    figstyle.robot(map_ax, xs[-1], ys[-1], headings[-1], blue, size=0.21)
    figstyle.ring(map_ax, 0.0, 0.0, text="goal", offset=(8.0, -8.0))
    map_ax.annotate(
        "start",
        xy=(xs[0], ys[0]),
        xytext=(-9.0, 5.0),
        textcoords="offset points",
        ha="right",
        fontsize=7.5,
        color=th.ink2,
    )
    figstyle.plane(map_ax, "Top view")

    ribbon, distance_ax, angle_ax, v_ax, omega_ax = right.subplots(
        5, 1, sharex=True, height_ratios=[0.11, 1.0, 1.0, 0.9, 0.9]
    )
    patches = figstyle.phase_ribbon(ribbon, times, branches, colors)
    figstyle.legend(ribbon, handles=patches)
    figstyle.phase_bands((distance_ax, angle_ax, v_ax, omega_ax), times, branches, colors)

    distance_ax.plot(times, np.hypot(xs[1:], ys[1:]), color=blue)
    figstyle.title(distance_ax, "Distance to the goal", unit="metres")

    moving = [index for index, name in enumerate(branches) if name in ("turn_to_goal", "drive")]
    angle_ax.plot(
        [times[index] for index in moving],
        [
            model.bearing_error(xs[index + 1], ys[index + 1], headings[index + 1])
            for index in moving
        ],
        color=blue,
        label="bearing error",
    )
    angle_ax.plot(times, [wrap(theta) for theta in headings[1:]], color=violet, label="heading")
    figstyle.title(angle_ax, "Angles", unit="radians")
    figstyle.legend(angle_ax)

    v_ax.plot(times, [sample[5] for sample in samples], color=blue)
    figstyle.reference_line(v_ax, model.V_MAX, "speed limit", above=False)
    v_ax.set_ylim(-0.08, model.V_MAX * 1.12)
    figstyle.title(v_ax, "Commanded speed", unit="metres per second")

    omega_ax.plot(times, [sample[6] for sample in samples], color=violet)
    figstyle.reference_line(omega_ax, model.OMEGA_MAX, "rate limit", above=False)
    figstyle.reference_line(omega_ax, -model.OMEGA_MAX, "rate limit")
    omega_ax.set_ylim(-model.OMEGA_MAX * 1.15, model.OMEGA_MAX * 1.15)
    figstyle.title(omega_ax, "Commanded turn rate", unit="radians per second")
    omega_ax.set_xlabel("time (seconds)")
    omega_ax.set_xlim(times[0], times[-1])
    return board.fig


def parking_scene(
    samples: Sequence[Any],
    frames: int,
    initial_state: tuple[float, float, float] | None = None,
) -> animation.Scene:
    """Scene: the robot moves along its growing path to the goal ring."""
    from examples.robots import three_wheeled_robot as model

    if initial_state is None:
        initial_state = model.INITIAL_STATE
    th = figstyle.theme()
    colors = dict(parking_colors().items())
    times = np.array([sample[1] for sample in samples], dtype=float)
    branches = [model.MODE_NAMES[sample[7]] for sample in samples]
    xs = np.array([initial_state[0]] + [sample[2] for sample in samples], dtype=float)
    ys = np.array([initial_state[1]] + [sample[3] for sample in samples], dtype=float)
    headings = np.array([initial_state[2]] + [sample[4] for sample in samples], dtype=float)
    indices = animation.frame_indices(len(samples), frames)

    fig, ax = figstyle.figure(4.6, 3.9)
    ax.plot(xs, ys, color=figstyle.tint(th.series[0], 0.25), linewidth=1.2, zorder=2)
    (growing,) = ax.plot([], [], color=th.series[0], linewidth=2.0, zorder=3)
    figstyle.ring(ax, 0.0, 0.0, text="goal", offset=(8.0, -8.0))
    stamp = ax.text(
        0.02, 0.98, "", transform=ax.transAxes, ha="left", va="top", fontsize=8.5, color=th.ink
    )
    mode_text = ax.text(
        0.02,
        0.93,
        "",
        transform=ax.transAxes,
        ha="left",
        va="top",
        fontsize=8.5,
        weight="semibold",
    )
    figstyle.plane(ax, "Top view", margin=0.12)
    glyph = _RobotGlyph(ax, th.series[0], 0.19)

    def show(k: int) -> None:
        index = indices[k]
        position = index + 1
        growing.set_data(xs[: position + 1], ys[: position + 1])
        glyph.move(float(xs[position]), float(ys[position]), float(headings[position]))
        name = branches[index]
        stamp.set_text(f"Three-wheeled robot   t = {times[index]:.2f} s")
        mode_text.set_text(f"mode: {name}")
        mode_text.set_color(colors.get(name, th.ink2))

    return animation.Scene(fig, show)


def save_parking(
    system: rg.PhasedReactiveSystem,
    samples: Sequence[Any],
    output_dir: str | Path,
    *,
    initial_state: tuple[float, float, float] | None = None,
) -> list[Path]:
    """Write the result figure, the structure graph and the animation."""
    output_dir = Path(output_dir)
    written: list[Path] = []
    written += figstyle.save(
        lambda: draw_parking(system, samples, initial_state), output_dir / "three_wheeled_robot.svg"
    )
    written += figstyle.save_graph(
        system, output_dir / "three_wheeled_robot_graph.svg", colors=parking_colors()
    )
    frames = max(1, min(160, len(samples)))
    written += animation.save_gif(
        lambda: parking_scene(samples, frames, initial_state),
        frames,
        output_dir / "three_wheeled_robot.gif",
        fps=20,
    )
    return written


# ---------------------------------------------------------------- omnibot


def draw_omnibot(
    system: rg.PhasedReactiveSystem,
    compensated: Sequence[Any],
    uncompensated: Sequence[Any],
    *,
    waypoints: tuple[tuple[float, float], ...] | None = None,
    drift: tuple[float, float] | None = None,
    initial_position: tuple[float, float] | None = None,
) -> Figure:
    """Phase graph, top view of the mission, tracking distance, drift estimate, commands."""
    from examples.robots import omnibot as model

    if waypoints is None:
        waypoints = model.WAYPOINTS
    if drift is None:
        drift = model.DRIFT
    if initial_position is None:
        initial_position = model.INITIAL_POSITION
    th = figstyle.theme()
    colors = omnibot_colors()
    blue, violet = th.series[0], th.series[6]
    times = [sample[1] for sample in compensated]
    branches = ["advance_waypoint" if sample[7] else "en-route" for sample in compensated]
    xs = [initial_position[0]] + [sample[2] for sample in compensated]
    ys = [initial_position[1]] + [sample[3] for sample in compensated]
    headings = _headings(xs, ys)

    board = figstyle.storyboard(
        system, side="top", aside=True, band_height=2.9, plot_height=4.0, colors=colors
    )
    assert board.aside is not None

    map_ax = board.aside.subplots()
    stall_x = [initial_position[0]] + [sample[2] for sample in uncompensated]
    stall_y = [initial_position[1]] + [sample[3] for sample in uncompensated]
    map_ax.plot(stall_x, stall_y, color=th.ink2, linewidth=1.1, zorder=2.5)
    map_ax.plot(
        stall_x[-1:],
        stall_y[-1:],
        marker="x",
        markersize=5.0,
        markeredgewidth=1.3,
        color=th.ink2,
        zorder=2.6,
    )
    map_ax.annotate(
        "stalls without\ncompensation",
        xy=(stall_x[-1], stall_y[-1]),
        xytext=(9.0, -1.0),
        textcoords="offset points",
        ha="left",
        va="center",
        fontsize=7.5,
        linespacing=1.15,
        color=th.ink2,
    )
    figstyle.trajectory(map_ax, xs, ys, blue)
    arrival_ticks = [index + 1 for index, sample in enumerate(compensated) if sample[7]]
    for start, stop in zip([0, *arrival_ticks[:-1]], arrival_ticks, strict=False):
        middle = (start + stop) // 2
        figstyle.robot(
            map_ax, xs[middle], ys[middle], headings[middle], blue, size=0.17, ghost=True
        )
    final_heading = headings[arrival_ticks[-1]] if arrival_ticks else headings[-1]
    figstyle.robot(map_ax, xs[-1], ys[-1], final_heading, blue, size=0.17)
    figstyle.ring(
        map_ax, [waypoint[0] for waypoint in waypoints], [waypoint[1] for waypoint in waypoints]
    )
    centre = np.mean(np.asarray(waypoints, dtype=float), axis=0)
    for index, waypoint in enumerate(waypoints):
        outward = np.asarray(waypoint, dtype=float) - centre
        outward = 11.0 * outward / float(np.linalg.norm(outward))
        if np.hypot(stall_x[-1] - waypoint[0], stall_y[-1] - waypoint[1]) < 0.5:
            outward = -outward
        map_ax.annotate(
            str(index + 1),
            xy=waypoint,
            xytext=(float(outward[0]), float(outward[1])),
            textcoords="offset points",
            ha="center",
            va="center",
            fontsize=7.5,
            color=th.ink2,
            zorder=8,
        )
    map_ax.annotate(
        "start",
        xy=initial_position,
        xytext=(0.0, 8.0),
        textcoords="offset points",
        ha="center",
        fontsize=7.5,
        color=th.ink2,
    )
    figstyle.plane(map_ax, "Top view", margin=0.12)

    ribbon, distance_ax, drift_ax, command_ax = board.plots.subplots(
        4, 1, sharex=True, height_ratios=[0.11, 1.0, 1.0, 0.95]
    )
    patches = figstyle.phase_ribbon(ribbon, times, branches, colors, min_span=0.004)
    figstyle.legend(ribbon, handles=patches)
    figstyle.phase_bands(
        (distance_ax, drift_ax, command_ax), times, branches, colors, amount=0.45, min_span=0.002
    )

    distance_ax.plot(
        [sample[1] for sample in uncompensated],
        [sample[8] for sample in uncompensated],
        color=th.ink2,
        linewidth=1.1,
        label="without compensation",
    )
    distance_ax.plot(
        times, [sample[8] for sample in compensated], color=blue, label="with compensation"
    )
    figstyle.reference_line(distance_ax, model.WAYPOINT_RADIUS, "arrival radius")
    figstyle.title(distance_ax, "Distance to the waypoint", unit="metres")
    figstyle.legend(distance_ax)

    for component, color, name in ((0, blue, "x"), (1, violet, "y")):
        drift_ax.plot(
            times,
            [sample[9 + component] for sample in compensated],
            color=color,
            label=f"estimate, {name}",
        )
        drift_ax.axhline(drift[component], color=th.ink, linewidth=0.9, zorder=2.2)
    drift_ax.plot([], [], color=th.ink, linewidth=0.9, label="true drift")
    figstyle.title(drift_ax, "Drift estimate", unit="metres per second")
    figstyle.legend(drift_ax)

    command_ax.plot(times, [sample[4] for sample in compensated], color=blue, label="x")
    command_ax.plot(times, [sample[5] for sample in compensated], color=violet, label="y")
    figstyle.title(command_ax, "Commanded velocity", unit="metres per second")
    figstyle.legend(command_ax)
    command_ax.set_xlabel("time (seconds)")
    command_ax.set_xlim(times[0], times[-1])
    return board.fig


def omnibot_scene(
    samples: Sequence[Any],
    frames: int,
    *,
    waypoints: tuple[tuple[float, float], ...] | None = None,
    initial_position: tuple[float, float] | None = None,
) -> animation.Scene:
    """Scene: the robot follows the waypoints; visited rings fill in."""
    from examples.robots import omnibot as model

    if waypoints is None:
        waypoints = model.WAYPOINTS
    if initial_position is None:
        initial_position = model.INITIAL_POSITION
    th = figstyle.theme()
    blue, good = th.series[0], th.good
    times = np.array([sample[1] for sample in samples], dtype=float)
    xs = np.array([initial_position[0]] + [sample[2] for sample in samples], dtype=float)
    ys = np.array([initial_position[1]] + [sample[3] for sample in samples], dtype=float)
    headings = _headings(xs.tolist(), ys.tolist())
    indices = animation.frame_indices(len(samples), frames)

    fig, ax = figstyle.figure(4.6, 3.9)
    ax.plot(xs, ys, color=figstyle.tint(blue, 0.25), linewidth=1.2, zorder=2)
    (growing,) = ax.plot([], [], color=blue, linewidth=2.0, zorder=3)
    markers = []
    for index, waypoint in enumerate(waypoints):
        (marker,) = ax.plot(
            [waypoint[0]],
            [waypoint[1]],
            marker="o",
            markersize=7.5,
            markerfacecolor=th.surface,
            markeredgecolor=th.ink,
            markeredgewidth=1.2,
            linestyle="none",
            zorder=7,
        )
        markers.append(marker)
        ax.annotate(
            str(index + 1),
            xy=waypoint,
            xytext=(8.0, 6.0),
            textcoords="offset points",
            fontsize=7.5,
            color=th.ink2,
            zorder=8,
        )
    ax.annotate(
        "start",
        xy=initial_position,
        xytext=(0.0, 8.0),
        textcoords="offset points",
        ha="center",
        fontsize=7.5,
        color=th.ink2,
    )
    stamp = ax.text(
        0.02, 0.98, "", transform=ax.transAxes, ha="left", va="top", fontsize=8.5, color=th.ink
    )
    estimate_text = ax.text(
        0.02, 0.93, "", transform=ax.transAxes, ha="left", va="top", fontsize=8.0, color=th.ink2
    )
    route_text = ax.text(
        0.02, 0.885, "", transform=ax.transAxes, ha="left", va="top", fontsize=8.0, color=th.ink2
    )
    _headroom(ax, lines=3)
    figstyle.plane(ax, "Top view", margin=0.14)
    glyph = _RobotGlyph(ax, blue, 0.17)

    def show(k: int) -> None:
        index = indices[k]
        position = index + 1
        growing.set_data(xs[: position + 1], ys[: position + 1])
        glyph.move(float(xs[position]), float(ys[position]), float(headings[position]))
        radius = model.WAYPOINT_RADIUS
        visited = {
            waypoint_index
            for waypoint_index, waypoint in enumerate(waypoints)
            if any(
                (samples[j][2] - waypoint[0]) ** 2 + (samples[j][3] - waypoint[1]) ** 2 < radius**2
                for j in range(index + 1)
            )
        }
        active = samples[index][6]
        for waypoint_index, marker in enumerate(markers):
            if waypoint_index in visited:
                marker.set_markerfacecolor(good)
                marker.set_markeredgecolor(good)
                marker.set_markersize(7.5)
            elif waypoint_index == active:
                marker.set_markerfacecolor(figstyle.tint(blue, 0.25))
                marker.set_markeredgecolor(blue)
                marker.set_markersize(9.5)
            else:
                marker.set_markerfacecolor(th.surface)
                marker.set_markeredgecolor(th.ink)
                marker.set_markersize(7.5)
        stamp.set_text(f"Omnibot   t = {times[index]:.2f} s")
        estimate_text.set_text(
            f"drift estimate = ({samples[index][9]:+.3f}, {samples[index][10]:+.3f}) m/s"
        )
        route_text.set_text(f"waypoint {active + 1} / {len(waypoints)}   visited {len(visited)}")

    return animation.Scene(fig, show)


def save_omnibot(
    system: rg.PhasedReactiveSystem,
    compensated: Sequence[Any],
    uncompensated: Sequence[Any],
    output_dir: str | Path,
    *,
    waypoints: tuple[tuple[float, float], ...] | None = None,
    drift: tuple[float, float] | None = None,
    initial_position: tuple[float, float] | None = None,
) -> list[Path]:
    """Write the result figure, the structure graph and the animation."""
    output_dir = Path(output_dir)
    written: list[Path] = []
    written += figstyle.save(
        lambda: draw_omnibot(
            system,
            compensated,
            uncompensated,
            waypoints=waypoints,
            drift=drift,
            initial_position=initial_position,
        ),
        output_dir / "omnibot.svg",
    )
    written += figstyle.save_graph(
        system, output_dir / "omnibot_graph.svg", colors=omnibot_colors()
    )
    frames = max(1, min(160, len(compensated)))
    written += animation.save_gif(
        lambda: omnibot_scene(
            compensated, frames, waypoints=waypoints, initial_position=initial_position
        ),
        frames,
        output_dir / "omnibot.gif",
        fps=20,
    )
    return written


# -------------------------------------------------------------- multi robot


def draw_multi_robot(
    system: rg.PhasedReactiveSystem,
    samples: Sequence[Any],
    without_avoidance: Sequence[Any],
    *,
    n_robots: int = 3,
) -> Figure:
    """Phase graph, top view of the swap, separation, progress, and speed commands."""
    from examples.robots import multi_robot as model

    th = figstyle.theme()
    colors = multi_robot_colors()
    blue = th.series[0]
    robot_colors = [th.series[index % len(th.series)] for index in range(n_robots)]
    poses = model.initial_poses(n_robots)
    goals = model.goal_positions(poses)
    times = [sample[1] for sample in samples]
    branches = ["avoid" if sample[2] else "nominal" for sample in samples]
    closest = int(np.argmin([sample[3] for sample in samples]))

    board = figstyle.storyboard(
        system, side="top", aside=True, band_height=3.1, plot_height=4.1, colors=colors
    )
    assert board.aside is not None

    map_ax = board.aside.subplots()
    for index in range(n_robots):
        map_ax.plot(
            [poses[index][0]] + [sample[4][index][0] for sample in without_avoidance],
            [poses[index][1]] + [sample[4][index][1] for sample in without_avoidance],
            color=th.axis,
            linewidth=0.9,
            zorder=2.2,
        )
    for index, color in enumerate(robot_colors):
        xs = [poses[index][0]] + [sample[4][index][0] for sample in samples]
        ys = [poses[index][1]] + [sample[4][index][1] for sample in samples]
        figstyle.trajectory(map_ax, xs, ys, color)
        figstyle.robot(map_ax, *poses[index], color, size=0.24, ghost=True)
        near = samples[closest][4][index]
        map_ax.add_patch(
            Circle(
                (near[0], near[1]),
                model.SAFETY_DISTANCE / 2.0,
                facecolor=figstyle.tint(color, 0.18),
                edgecolor=color,
                linewidth=0.7,
                zorder=3.5,
            )
        )
        figstyle.robot(map_ax, *near, color, size=0.2, ghost=True)
        figstyle.robot(map_ax, *samples[-1][4][index], color, size=0.24)
        map_ax.annotate(
            f"robot {index}",
            xy=poses[index][:2],
            xytext=(0.0, 11.0 if poses[index][1] > -0.1 else -11.0),
            textcoords="offset points",
            ha="center",
            va="center",
            fontsize=7.5,
            color=th.ink2,
        )
    figstyle.ring(map_ax, goals[:, 0], goals[:, 1], label="goals")
    map_ax.plot([], [], color=th.axis, linewidth=0.9, label="straight paths")
    map_ax.plot(
        [],
        [],
        marker="o",
        markersize=7.0,
        markerfacecolor=figstyle.tint(blue, 0.18),
        markeredgecolor=blue,
        markeredgewidth=0.7,
        linestyle="none",
        label="closest approach",
    )
    figstyle.plane(map_ax, "Top view", margin=0.16)
    figstyle.legend(map_ax, where="below", ncol=2)

    ribbon, separation_ax, goal_ax, speed_ax = board.plots.subplots(
        4, 1, sharex=True, height_ratios=[0.11, 1.0, 1.0, 0.95]
    )
    patches = figstyle.phase_ribbon(ribbon, times, branches, colors)
    figstyle.legend(ribbon, handles=patches)
    figstyle.phase_bands((separation_ax, goal_ax, speed_ax), times, branches, colors)

    separation_ax.plot(
        [sample[1] for sample in without_avoidance],
        [sample[3] for sample in without_avoidance],
        color=th.ink2,
        linewidth=1.1,
        label="without avoidance",
    )
    separation_ax.plot(times, [sample[3] for sample in samples], color=blue, label="with avoidance")
    figstyle.reference_line(separation_ax, model.SAFETY_DISTANCE, "safety distance")
    separation_ax.set_ylim(bottom=0.0)
    figstyle.title(separation_ax, "Smallest distance between two robots", unit="metres")
    figstyle.legend(separation_ax)

    distances = np.array([model.goal_distances(sample, goals) for sample in samples])
    for index, color in enumerate(robot_colors):
        goal_ax.plot(times, distances[:, index], color=color, label=f"robot {index}")
        speed_ax.plot(times, [sample[5][index][0] for sample in samples], color=color)
    figstyle.title(goal_ax, "Distance to the goal", unit="metres")
    figstyle.legend(goal_ax)
    figstyle.reference_line(speed_ax, model.V_MAX, "speed limit", above=False)
    speed_ax.set_ylim(-0.06, model.V_MAX * 1.14)
    figstyle.title(speed_ax, "Speed commands", unit="metres per second")
    speed_ax.set_xlabel("time (seconds)")
    speed_ax.set_xlim(times[0], times[-1])
    return board.fig


def multi_robot_scene(samples: Sequence[Any], frames: int, *, n_robots: int = 3) -> animation.Scene:
    """Scene: every robot moves along its path with its safety circle."""
    from examples.robots import multi_robot as model

    th = figstyle.theme()
    avoid_color = multi_robot_colors()["avoid"]
    robot_colors = [th.series[index % len(th.series)] for index in range(n_robots)]
    poses = model.initial_poses(n_robots)
    goals = model.goal_positions(poses)
    times = np.array([sample[1] for sample in samples], dtype=float)
    branches = ["avoid" if sample[2] else "nominal" for sample in samples]
    xs = [
        np.array([poses[i][0]] + [sample[4][i][0] for sample in samples], dtype=float)
        for i in range(n_robots)
    ]
    ys = [
        np.array([poses[i][1]] + [sample[4][i][1] for sample in samples], dtype=float)
        for i in range(n_robots)
    ]
    headings = [
        np.array([poses[i][2]] + [sample[4][i][2] for sample in samples], dtype=float)
        for i in range(n_robots)
    ]
    indices = animation.frame_indices(len(samples), frames)

    fig, ax = figstyle.figure(4.8, 4.2)
    for index, color in enumerate(robot_colors):
        ax.plot(xs[index], ys[index], color=figstyle.tint(color, 0.35), linewidth=1.1, zorder=2)
    figstyle.ring(ax, goals[:, 0], goals[:, 1], label="goals")
    for index in range(n_robots):
        ax.annotate(
            f"robot {index}",
            xy=poses[index][:2],
            xytext=(0.0, 10.0 if poses[index][1] > -0.1 else -10.0),
            textcoords="offset points",
            ha="center",
            va="center",
            fontsize=7.5,
            color=th.ink2,
        )
    _headroom(ax, lines=2)
    figstyle.plane(ax, "Top view", margin=0.16)
    growing = [ax.plot([], [], color=color, linewidth=1.9, zorder=3)[0] for color in robot_colors]
    circles = []
    for index, color in enumerate(robot_colors):
        circle = Circle(
            (poses[index][0], poses[index][1]),
            model.SAFETY_DISTANCE / 2.0,
            facecolor=figstyle.tint(color, 0.18),
            edgecolor=color,
            linewidth=0.7,
            zorder=3.5,
        )
        ax.add_patch(circle)
        circles.append(circle)
    glyphs = [_RobotGlyph(ax, color, 0.22) for color in robot_colors]
    stamp = ax.text(
        0.02, 0.98, "", transform=ax.transAxes, ha="left", va="top", fontsize=8.5, color=th.ink
    )
    phase_text = ax.text(
        0.02,
        0.93,
        "",
        transform=ax.transAxes,
        ha="left",
        va="top",
        fontsize=8.5,
        weight="semibold",
    )

    def show(k: int) -> None:
        index = indices[k]
        position = index + 1
        for i in range(n_robots):
            growing[i].set_data(xs[i][: position + 1], ys[i][: position + 1])
            x, y = float(xs[i][position]), float(ys[i][position])
            circles[i].center = (x, y)
            glyphs[i].move(x, y, float(headings[i][position]))
        conflict = branches[index] == "avoid"
        ax.set_facecolor(figstyle.tint(avoid_color, 0.10) if conflict else th.surface)
        stamp.set_text(f"Multi-robot swap   t = {times[index]:.2f} s")
        phase_text.set_text("phase: avoid" if conflict else "phase: nominal")
        phase_text.set_color(avoid_color if conflict else th.ink2)

    return animation.Scene(fig, show)


def save_multi_robot(
    system: rg.PhasedReactiveSystem,
    samples: Sequence[Any],
    without_avoidance: Sequence[Any],
    output_dir: str | Path,
    *,
    n_robots: int = 3,
) -> list[Path]:
    """Write the result figure, the structure graph and the animation."""
    output_dir = Path(output_dir)
    written: list[Path] = []
    written += figstyle.save(
        lambda: draw_multi_robot(system, samples, without_avoidance, n_robots=n_robots),
        output_dir / "multi_robot.svg",
    )
    written += figstyle.save_graph(
        system, output_dir / "multi_robot_graph.svg", colors=multi_robot_colors()
    )
    frames = max(1, min(160, len(samples)))
    written += animation.save_gif(
        lambda: multi_robot_scene(samples, frames, n_robots=n_robots),
        frames,
        output_dir / "multi_robot.gif",
        fps=20,
    )
    return written
