"""Figures, phase graphs and animations of the three mobile robot examples.

All three examples draw through this module: the result storyboard, the phase
graph alone and the animation GIF. The robot glyph is ``figstyle.robot``; the
small :class:`_RobotGlyph` wrapper keeps one glyph and moves it per frame.
"""

from __future__ import annotations

from collections.abc import Callable, Iterator, Mapping, Sequence
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.axes import Axes
from matplotlib.figure import Figure
from matplotlib.patches import Circle

import regelum as rg
from examples.robots.geometry import wrap
from examples.utils import animation, figstyle, scenery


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


def _stage(name: str) -> tuple[Figure, Axes, Any, Any]:
    """Square picture with the clock and the active phase written under it."""
    th = figstyle.theme()
    width, side, strip, head = 4.35, 4.05, 0.32, 0.36
    height = side + strip + head
    fig = plt.figure(figsize=(width, height))
    margin = (width - side) / 2.0 / width
    ax = fig.add_axes((margin, strip / height, side / width, side / height))
    ax.set_title(name, loc="left", fontsize=11.0, color=th.ink, pad=5.0)
    low = 0.5 * strip / height
    style = {"va": "center", "fontsize": 8.8}
    clock = fig.text(margin, low, "", ha="left", color=th.ink2, **style)
    phase = fig.text(1.0 - margin, low, "", ha="right", weight="semibold", **style)
    return fig, ax, clock, phase


def _index(samples: Sequence[Any], time: float, dt: float) -> int:
    """Index of the sample at ``time`` seconds."""
    return min(int(round(time / dt)), len(samples) - 1)


def _square(ax: Axes, xs: np.ndarray, ys: np.ndarray, pad: float) -> None:
    """Square view around the points with ``pad`` metres of margin."""
    half = 0.5 * max(float(np.ptp(xs)), float(np.ptp(ys))) + pad
    cx, cy = (float(xs.min() + xs.max()) / 2.0, float(ys.min() + ys.max()) / 2.0)
    scenery.view(ax, (cx - half, cx + half), (cy - half, cy + half))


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
    line: animation.Timeline,
    initial_state: tuple[float, float, float] | None = None,
) -> animation.Scene:
    """Scene: the robot turns, drives to the goal, turns again and holds."""
    from examples.robots import three_wheeled_robot as model

    start = model.INITIAL_STATE if initial_state is None else initial_state
    colors = parking_colors()
    poses = np.array([start, *(sample[2:5] for sample in samples)], dtype=float)
    fig, ax, clock, mode_text = _stage("Three-wheeled robot parking")
    _square(ax, np.append(poses[:, 0], 0.0), np.append(poses[:, 1], 0.0), 0.9)
    scenery.floor(ax, step=1.0)
    scenery.beacon(ax, 0.0, 0.0, 0.42)
    scenery.caption(ax, 0.0, -0.66, "goal", 8.5)
    trail = scenery.Trail(ax, poses[:, :2], "#101a4a", width=2.4)
    body = scenery.rover(ax, size=0.48)

    def show(k: int) -> None:
        time = line.time(k)
        index = _index(samples, time, float(model.DT))
        x, y, theta = poses[index + 1]
        body.place(x, y, theta)
        trail.grow(index + 1, x, y)
        name = model.MODE_NAMES[samples[index][7]]
        clock.set_text(f"t = {time:.2f} s   {line.pace}")
        mode_text.set_text(f"phase: {name}")
        mode_text.set_color(colors.get(name, figstyle.theme().ink2))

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
    from examples.robots.three_wheeled_robot import MODE_HOLD

    turning = [float(sample[7] != MODE_HOLD) for sample in samples]
    end = animation.settled([sample[1] for sample in samples], turning, 0.5, rest=0.6)
    line = animation.timeline(end)
    written += animation.save_gif(
        lambda: parking_scene(samples, line, initial_state),
        line.frames,
        output_dir / "three_wheeled_robot.gif",
        fps=line.fps,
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
    line: animation.Timeline,
    *,
    waypoints: tuple[tuple[float, float], ...] | None = None,
    initial_position: tuple[float, float] | None = None,
) -> animation.Scene:
    """Scene: the robot visits the numbered waypoints; visited ones turn green."""
    from examples.robots import omnibot as model

    waypoints = model.WAYPOINTS if waypoints is None else waypoints
    start = model.INITIAL_POSITION if initial_position is None else initial_position
    path = np.array([start, *(sample[2:4] for sample in samples)], dtype=float)
    places = np.vstack([path, waypoints])
    fig, ax, clock, mode_text = _stage("Omnibot waypoint mission")
    _square(ax, places[:, 0], places[:, 1], 0.7)
    scenery.floor(ax, step=1.0)
    discs = []
    for number, (x, y) in enumerate(waypoints, start=1):
        disc = Circle((x, y), 0.24, edgecolor="#ffffff", linewidth=2.0, zorder=3)
        ax.add_patch(disc)
        discs.append(disc)
        scenery.caption(ax, x, y, str(number), 10.0, weight="bold", zorder=3.5)
    trail = scenery.Trail(ax, path, "#101a4a", width=2.4)
    body = scenery.omni_rover(ax, size=0.40)
    arrow = ax.quiver(
        [0.0], [0.0], [0.0], [0.0], color="#7b2d86", scale=1.0, scale_units="xy", angles="xy",
        width=0.011, zorder=8,
    )  # fmt: skip

    def show(k: int) -> None:
        time = line.time(k)
        index = _index(samples, time, float(model.DT))
        sample = samples[index]
        x, y = path[index + 1]
        body.place(x, y)
        body.look(sample[4], sample[5])
        trail.grow(index + 1, x, y)
        arrow.set_offsets([[x, y]])
        arrow.set_UVC([3.5 * sample[9]], [3.5 * sample[10]])
        visited = sum(bool(other[7]) for other in samples[: index + 1])
        for number, disc in enumerate(discs):
            done, active = number < visited, number == visited
            disc.set_facecolor("#12c987" if done else "#257de0" if active else "#5b606c")
        clock.set_text(f"t = {time:.2f} s   {line.pace}")
        mode_text.set_text(f"visited {visited} of {len(waypoints)}, arrow: drift estimate")
        mode_text.set_color("#7b2d86" if figstyle.theme().name == "light" else "#c98bd6")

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
    distance = [sample[8] for sample in compensated]
    end = animation.settled([sample[1] for sample in compensated], distance, 0.10, rest=0.6)
    line = animation.timeline(end)
    written += animation.save_gif(
        lambda: omnibot_scene(
            compensated, line, waypoints=waypoints, initial_position=initial_position
        ),
        line.frames,
        output_dir / "omnibot.gif",
        fps=line.fps,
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


def multi_robot_scene(
    samples: Sequence[Any], line: animation.Timeline, *, n_robots: int = 3
) -> animation.Scene:
    """Scene: the robots swap places; their safety circles turn red in ``avoid``."""
    from examples.robots import multi_robot as model

    colors = [figstyle.LIGHT.series[index % 8] for index in range(n_robots)]
    initial = model.initial_poses(n_robots)
    goals = model.goal_positions(initial)
    poses = np.array([initial, *(sample[4] for sample in samples)], dtype=float)
    fig, ax, clock, mode_text = _stage("Multi-robot position swap")
    _square(ax, poses[:, :, 0], poses[:, :, 1], 0.75)
    scenery.floor(ax, step=1.0)
    circles, trails, bodies = [], [], []
    for index, color in enumerate(colors):
        scenery.beacon(ax, goals[index][0], goals[index][1], 0.20, color)
        circle = Circle(
            (0.0, 0.0), model.SAFETY_DISTANCE / 2.0, facecolor="#ffffff", alpha=0.75, zorder=3
        )
        ax.add_patch(circle)
        circles.append(circle)
        trails.append(scenery.Trail(ax, poses[:, index, :2], color, width=2.6))
        bodies.append(scenery.rover(ax, color, size=0.33))

    def show(k: int) -> None:
        time = line.time(k)
        index = _index(samples, time, float(model.DT))
        conflict = bool(samples[index][2])
        for i in range(n_robots):
            x, y, theta = poses[index + 1, i]
            bodies[i].place(x, y, theta)
            trails[i].grow(index + 1, x, y)
            circles[i].center = (x, y)
            circles[i].set_edgecolor("#e5202f" if conflict else colors[i])
            circles[i].set_linewidth(3.0 if conflict else 1.6)
        clock.set_text(f"t = {time:.2f} s   {line.pace}")
        mode_text.set_text("phase: avoid" if conflict else "phase: nominal")
        mode_text.set_color(multi_robot_colors()["avoid"] if conflict else figstyle.theme().ink2)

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
    poses = np.array([sample[4] for sample in samples], dtype=float)[:, :, :2]
    offset = np.linalg.norm(poses - poses[-1], axis=2).max(axis=1)
    end = animation.settled([sample[1] for sample in samples], offset.tolist(), 0.05, rest=0.6)
    line = animation.timeline(end)
    written += animation.save_gif(
        lambda: multi_robot_scene(samples, line, n_robots=n_robots),
        line.frames,
        output_dir / "multi_robot.gif",
        fps=line.fps,
    )
    return written


# -------------------------------------------------------- underwater vehicle


def underwater_colors() -> Mapping[str, str]:
    """Colours of the three guidance branches of the underwater vehicle."""
    return _BranchColors((("detour", 1), ("ascend", 0), ("dock", 2)))


def _sea(ax: Axes, text_size: float) -> Callable[[float], None]:
    from examples.robots.underwater_vehicle import MODEL

    return scenery.ocean(
        ax,
        surface=MODEL.top_y,
        zone=(MODEL.semimajor, MODEL.semiminor, MODEL.top_y / 2.0),
        hole=MODEL.hole_half_width,
        text_size=text_size,
    )


def draw_underwater(
    system: rg.PhasedReactiveSystem, detour: Sequence[Any], direct: Sequence[Any]
) -> Figure:
    """Phase graph, both paths in the sea, and the histories of the detour run."""
    from examples.robots import underwater_vehicle as model

    th = figstyle.theme()
    colors = underwater_colors()
    times = [sample.time for sample in detour]
    branches = [model.MODE_NAMES[sample.mode] for sample in detour]
    states = np.array([sample.state for sample in detour])
    other = np.array([sample.state for sample in direct])
    thrusts = np.array([sample.thrust for sample in detour])

    board = figstyle.storyboard(system, side="top", plot_height=3.9, colors=colors)
    left, right = board.plots.subfigures(1, 2, width_ratios=[1.0, 1.2])
    sea = left.subplots()
    _sea(sea, 7.0)(0.0)
    sea.plot(other[:, 0], other[:, 1], color="#ff8c6b", linewidth=1.8, dashes=(4, 2), zorder=4)
    sea.plot(states[:, 0], states[:, 1], color="#ffffff", linewidth=2.0, zorder=4)
    for index in _along_path(states[:, 0].tolist(), states[:, 1].tolist(), (0.0, 0.33, 0.66, 0.97)):
        body, thrust = scenery.bathyscaphe(sea, size=1.1)
        body.place(*states[index, :3])
        thrust(*thrusts[index], 0.0)
    figstyle.title(sea, "Paths", unit="white: with the detour, dashed: straight ascent")

    ribbon, height_ax, thrust_ax = right.subplots(3, 1, sharex=True, height_ratios=[0.09, 1.0, 1.0])
    patches = figstyle.phase_ribbon(ribbon, times, branches, colors)
    figstyle.legend(ribbon, handles=patches)
    figstyle.phase_bands((height_ax, thrust_ax), times, branches, colors)
    height_ax.plot(times, states[:, 1], color=th.series[0], label="height y")
    height_ax.plot(times, states[:, 0], color=th.series[6], label="position x")
    figstyle.reference_line(height_ax, model.MODEL.top_y, "surface")
    figstyle.title(height_ax, "Position", unit="metres")
    figstyle.legend(height_ax)
    thrust_ax.plot(times, thrusts[:, 0], color=th.series[0], label="main")
    thrust_ax.plot(times, thrusts[:, 1], color=th.series[1], label="lateral")
    figstyle.reference_line(thrust_ax, model.MODEL.max_f_long, "bound")
    figstyle.title(thrust_ax, "Thrusts", unit="newtons")
    figstyle.legend(thrust_ax)
    thrust_ax.set_xlabel("time (seconds)")
    thrust_ax.set_xlim(times[0], times[-1])
    return board.fig


def underwater_scene(samples: Sequence[Any], line: animation.Timeline) -> animation.Scene:
    """Scene: the vehicle detours around the zone and surfaces under the boat."""
    from examples.robots import underwater_vehicle as model

    fig, ax, clock, mode_text = _stage("Underwater vehicle")
    animate = _sea(ax, 8.5)
    states = np.array([model.INITIAL_STATE, *(sample.state for sample in samples)])
    trail = scenery.Trail(ax, states[:, :2])
    body, thrust = scenery.bathyscaphe(ax, size=1.25)
    colors = underwater_colors()

    def show(k: int) -> None:
        time = line.time(k)
        index = _index(samples, time, float(model.DT))
        sample = samples[index]
        x, y, theta = sample.state[:3]
        animate(time)
        body.place(x, y, theta)
        trail.grow(index + 1, x, y)
        main, lateral = sample.thrust
        thrust(main / model.MODEL.max_f_long, lateral / model.MODEL.max_f_lat, time)
        clock.set_text(f"t = {time:.2f} s   {line.pace}")
        mode_text.set_text(f"phase: {model.MODE_NAMES[sample.mode]}")
        mode_text.set_color(colors[model.MODE_NAMES[sample.mode]])

    return animation.Scene(fig, show)


def save_underwater(
    system: rg.PhasedReactiveSystem,
    detour: Sequence[Any],
    direct: Sequence[Any],
    output_dir: str | Path,
) -> list[Path]:
    """Write the result figure, the structure graph and the animation."""
    from examples.robots import underwater_vehicle as model

    output_dir = Path(output_dir)
    written = figstyle.save(
        lambda: draw_underwater(system, detour, direct), output_dir / "underwater_vehicle.svg"
    )
    written += figstyle.save_graph(
        system, output_dir / "underwater_vehicle_graph.svg", colors=underwater_colors()
    )
    docked = [float(sample.mode != model.MODE_DOCK) for sample in detour]
    end = animation.settled([sample.time for sample in detour], docked, 0.5, rest=1.0)
    line = animation.timeline(end)
    written += animation.save_gif(
        lambda: underwater_scene(detour, line),
        line.frames,
        output_dir / "underwater_vehicle.gif",
        fps=line.fps,
    )
    return written
