"""Drawing of the seven benchmarks and the rollout GIF scenes.

Each benchmark has one panel artist: a function that builds the static parts of
an axes from the whole trajectory and returns an ``update(state, time, index)``
function that moves the plant to one state.  The GIF scenes use the panel
artists with :mod:`examples.utils.animation`.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass

import numpy as np
from matplotlib.axes import Axes
from matplotlib.patches import Circle, Polygon, Rectangle, Wedge

from examples.rl.benchmarks import make_benchmark
from examples.rl.benchmarks.cartpole import HALF_LENGTH
from examples.rl.common.training import TrainingResult
from examples.utils import animation, figstyle

Update = Callable[[np.ndarray, float, int], None]


@dataclass(frozen=True)
class Panel:
    """One benchmark panel of a rollout scene."""

    name: str
    label: str
    states: Sequence[Sequence[float]]
    dt: float


def _clock(ax: Axes, size: float = 7.5, position: tuple[float, float] = (0.98, 0.96)) -> object:
    th = figstyle.theme()
    return ax.text(
        position[0],
        position[1],
        "",
        transform=ax.transAxes,
        ha="right",
        va="top" if position[1] > 0.5 else "bottom",
        fontsize=size,
        color=th.ink2,
    )


def _set_time(clock: object, time: float) -> None:
    clock.set_text(f"t = {time:.2f} s")  # type: ignore[attr-defined]


def _pendulum_panel(ax: Axes, states: Sequence[Sequence[float]]) -> Update:
    th = figstyle.theme()
    ax.set_xlim(-1.35, 1.35)
    ax.set_ylim(-1.35, 1.35)
    ax.set_aspect("equal")
    ax.axis("off")
    ax.add_patch(
        Wedge(
            (0.0, 0.0),
            1.2,
            90.0 - np.degrees(0.1),
            90.0 + np.degrees(0.1),
            facecolor=figstyle.tint(th.series[2], 0.25),
            edgecolor="none",
            zorder=0,
        )
    )
    ax.axhline(0.0, color=th.ink2, linewidth=1.0)
    ax.add_patch(Circle((0.0, 0.0), 0.045, color=th.ink2, zorder=4))
    (rod,) = ax.plot([], [], color=th.series[0], linewidth=3.0, solid_capstyle="round", zorder=3)
    bob = Circle((0.0, 1.0), 0.12, color=th.series[0], zorder=4)
    ax.add_patch(bob)

    def update(state: np.ndarray, time: float, index: int) -> None:
        del time, index
        theta = float(state[0])
        tip_x, tip_y = np.sin(theta), np.cos(theta)
        rod.set_data([0.0, tip_x], [0.0, tip_y])
        bob.center = (tip_x, tip_y)

    return update


def _cartpole_panel(ax: Axes, states: Sequence[Sequence[float]]) -> Update:
    th = figstyle.theme()
    limit = max(1.5, float(np.max(np.abs(np.asarray(states)[:, 0]))) * 1.15)
    ax.set_xlim(-limit, limit)
    ax.set_ylim(-0.35, 1.6)
    ax.set_aspect("equal")
    ax.axis("off")
    ax.plot([-limit, limit], [0.0, 0.0], color=th.ink2, linewidth=1.0, zorder=0)
    ax.axvline(0.0, color=figstyle.tint(th.series[2], 0.55), linewidth=0.9, dashes=(4, 3), zorder=0)
    cart = Rectangle((-0.16, 0.0), 0.32, 0.16, facecolor=th.series[0], edgecolor="none", zorder=3)
    ax.add_patch(cart)
    (pole,) = ax.plot([], [], color=th.series[1], linewidth=3.0, solid_capstyle="round", zorder=4)
    tip = Circle((0.0, 1.16), 0.075, color=th.series[1], zorder=5)
    ax.add_patch(tip)
    length = 2.0 * HALF_LENGTH

    def update(state: np.ndarray, time: float, index: int) -> None:
        del time, index
        x, _, theta, _ = (float(value) for value in state)
        cart.set_xy((x - 0.16, 0.0))
        tip_x = x + length * np.sin(theta)
        tip_y = 0.16 + length * np.cos(theta)
        pole.set_data([x, tip_x], [0.16, tip_y])
        tip.center = (tip_x, tip_y)

    return update


def _two_tank_panel(ax: Axes, states: Sequence[Sequence[float]]) -> Update:
    th = figstyle.theme()
    ax.set_xlim(0.0, 2.0)
    ax.set_ylim(-0.12, 1.05)
    ax.set_aspect("equal")
    ax.axis("off")
    for x in (0.15, 1.15):
        ax.add_patch(
            Rectangle(
                (x, 0.0), 0.7, 1.0, facecolor="none", edgecolor=th.ink2, linewidth=1.1, zorder=3
            )
        )
    for level in (0.35, 0.45):
        ax.plot([0.05, 1.95], [level, level], color=th.ink2, linewidth=0.7, dashes=(3, 3), zorder=1)
    ax.plot([0.85, 1.15], [0.08, 0.08], color=th.ink2, linewidth=2.0, zorder=1)
    water1 = Rectangle((0.15, 0.0), 0.7, 0.0, facecolor=th.series[0], edgecolor="none", alpha=0.75)
    water2 = Rectangle((1.15, 0.0), 0.7, 0.0, facecolor=th.series[0], edgecolor="none", alpha=0.75)
    ax.add_patch(water1)
    ax.add_patch(water2)
    ax.text(0.5, -0.07, "tank 1", ha="center", va="center", fontsize=7.5, color=th.ink2)
    ax.text(1.5, -0.07, "tank 2", ha="center", va="center", fontsize=7.5, color=th.ink2)
    label1 = ax.text(0.5, 0.9, "", ha="center", va="center", fontsize=7.0, color=th.ink)
    label2 = ax.text(1.5, 0.9, "", ha="center", va="center", fontsize=7.0, color=th.ink)

    def update(state: np.ndarray, time: float, index: int) -> None:
        del time, index
        h1, h2 = float(state[0]), float(state[1])
        h1c = float(np.clip(h1, 0.0, 1.0))
        h2c = float(np.clip(h2, 0.0, 1.0))
        water1.set_height(h1c)
        water2.set_height(h2c)
        label1.set_text(f"{h1:.2f}")
        label2.set_text(f"{h2:.2f}")

    return update


def _robot_panel(ax: Axes, states: Sequence[Sequence[float]]) -> Update:
    th = figstyle.theme()
    ax.set_xlim(-0.06, 1.06)
    ax.set_ylim(-0.06, 1.06)
    ax.set_aspect("equal")
    ax.axis("off")
    ax.add_patch(
        Rectangle((0.0, 0.0), 1.0, 1.0, facecolor="none", edgecolor=th.ink2, linewidth=1.0)
    )
    ax.add_patch(
        Circle(
            (0.0, 0.5), 0.05, facecolor=figstyle.tint(th.series[2], 0.25), edgecolor=th.series[2]
        )
    )
    ax.text(0.03, 0.5, "exit", fontsize=7.0, color=th.ink2, va="center")
    target = Circle(
        (0.5, 0.5), 0.05, facecolor=figstyle.tint(th.series[1], 0.5), edgecolor=th.series[1]
    )
    ax.add_patch(target)
    (trail,) = ax.plot([], [], color=figstyle.tint(th.series[0], 0.55), linewidth=1.2, zorder=2)
    body = Polygon(
        np.zeros((3, 2)), closed=True, facecolor=th.series[0], edgecolor="none", zorder=4
    )
    ax.add_patch(body)
    local = np.array([[-0.028, -0.02], [0.04, 0.0], [-0.028, 0.02]])

    def update(state: np.ndarray, time: float, index: int) -> None:
        del time
        x, y, theta = float(state[0]), float(state[1]), float(state[2])
        target_x, target_y, radius = float(state[3]), float(state[4]), float(state[5])
        target.center = (target_x, target_y)
        target.set_radius(max(radius, 1e-4))
        target.set_visible(radius > 0.0)
        cos_t, sin_t = np.cos(theta), np.sin(theta)
        rotation = np.array([[cos_t, -sin_t], [sin_t, cos_t]])
        body.set_xy(local @ rotation.T + np.array([x, y]))
        prefix = np.asarray(states[: index + 1], dtype=np.float64)
        trail.set_data(prefix[:, 0], prefix[:, 1])

    return update


def _omnibot_panel(ax: Axes, states: Sequence[Sequence[float]]) -> Update:
    th = figstyle.theme()
    limit = max(2.0, float(np.max(np.abs(np.asarray(states)))) * 1.1)
    ax.set_xlim(-limit, limit)
    ax.set_ylim(-limit, limit)
    ax.set_aspect("equal")
    ax.axis("off")
    ax.add_patch(
        Circle((0.0, 0.0), 0.2, facecolor=figstyle.tint(th.series[2], 0.3), edgecolor=th.series[2])
    )
    ax.plot([-0.25, 0.25], [0.0, 0.0], color=th.series[2], linewidth=0.7)
    ax.plot([0.0, 0.0], [-0.25, 0.25], color=th.series[2], linewidth=0.7)
    (trail,) = ax.plot([], [], color=figstyle.tint(th.series[0], 0.55), linewidth=1.3, zorder=2)
    passenger = Circle((0.0, 0.0), 0.035 * limit, color=th.series[0], zorder=4)
    ax.add_patch(passenger)

    def update(state: np.ndarray, time: float, index: int) -> None:
        del time
        x, y = float(state[0]), float(state[1])
        passenger.center = (x, y)
        prefix = np.asarray(states[: index + 1], dtype=np.float64)
        trail.set_data(prefix[:, 0], prefix[:, 1])

    return update


def _lander_panel(ax: Axes, states: Sequence[Sequence[float]]) -> Update:
    th = figstyle.theme()
    array = np.asarray(states, dtype=np.float64)
    limit = max(5.0, float(np.max(np.abs(array[:, 0]))) * 1.1)
    top = max(3.0, float(np.max(array[:, 1])) + 2.0)
    ax.set_xlim(-limit, limit)
    ax.set_ylim(-0.6, top)
    ax.set_aspect("equal")
    ax.axis("off")
    ax.axhline(0.0, color=th.ink2, linewidth=1.2, zorder=0)
    ax.text(0.0, -0.45, "ground", ha="center", va="center", fontsize=7.0, color=th.ink2)
    (trail,) = ax.plot([], [], color=figstyle.tint(th.series[0], 0.5), linewidth=1.0, zorder=1)
    body = Polygon(
        np.zeros((4, 2)), closed=True, facecolor=th.series[0], edgecolor="none", zorder=4
    )
    ax.add_patch(body)
    (legs,) = ax.plot([], [], color=th.series[1], linewidth=2.0, solid_capstyle="round", zorder=3)
    left_foot = Circle((0.0, 0.0), 0.16, color=th.series[1], zorder=5)
    right_foot = Circle((0.0, 0.0), 0.16, color=th.series[1], zorder=5)
    ax.add_patch(left_foot)
    ax.add_patch(right_foot)
    corners = np.array([[-0.55, -0.35], [0.55, -0.35], [0.55, 0.35], [-0.55, 0.35]])

    def update(state: np.ndarray, time: float, index: int) -> None:
        del time
        x, y, theta = float(state[0]), float(state[1]), float(state[2])
        cos_t, sin_t = np.cos(theta), np.sin(theta)
        rotation = np.array([[cos_t, -sin_t], [sin_t, cos_t]])
        center = np.array([x, y])
        body.set_xy(corners @ rotation.T + center)
        left = center + rotation @ np.array([-1.0, -1.0])
        right = center + rotation @ np.array([1.0, -1.0])
        legs.set_data([left[0], x, right[0]], [left[1], y, right[1]])
        left_foot.center = tuple(left)
        right_foot.center = tuple(right)
        prefix = np.asarray(states[: index + 1], dtype=np.float64)
        trail.set_data(prefix[:, 0], prefix[:, 1])

    return update


def _auv_panel(ax: Axes, states: Sequence[Sequence[float]]) -> Update:
    th = figstyle.theme()
    ax.set_xlim(-2.7, 2.7)
    ax.set_ylim(-0.25, 4.3)
    ax.set_aspect("equal")
    ax.axis("off")
    ax.plot([-2.5, -0.4], [4.0, 4.0], color=th.ink2, linewidth=1.2)
    ax.plot([0.4, 2.5], [4.0, 4.0], color=th.ink2, linewidth=1.2)
    ax.plot([-2.5, -2.5], [0.0, 4.0], color=th.ink2, linewidth=1.2)
    ax.plot([2.5, 2.5], [0.0, 4.0], color=th.ink2, linewidth=1.2)
    ax.plot([-2.5, 2.5], [0.0, 0.0], color=th.ink2, linewidth=1.2)
    ax.plot([-0.4, 0.4], [4.0, 4.0], color=th.series[2], linewidth=3.0)
    ax.text(0.0, 4.17, "hole", ha="center", va="center", fontsize=7.0, color=th.series[2])
    y_grid = np.linspace(0.0, 4.0, 200)
    x_max = 0.81 * (1.0 - (y_grid - 2.0) ** 2 / 0.36)
    valid = x_max > -2.5
    if np.any(valid):
        ys = y_grid[valid]
        xs = np.minimum(x_max[valid], 2.5)
        polygon = np.concatenate(
            [
                np.column_stack([np.full_like(ys, -2.5), ys]),
                np.column_stack([xs, ys])[::-1],
            ]
        )
        ax.add_patch(
            Polygon(
                polygon, closed=True, facecolor=figstyle.tint(th.series[1], 0.2), edgecolor="none"
            )
        )
    (trail,) = ax.plot([], [], color=figstyle.tint(th.series[0], 0.55), linewidth=1.1, zorder=2)
    angles = np.linspace(0.0, 2.0 * np.pi, 20, endpoint=False)
    local = np.column_stack([0.2 * np.cos(angles), 0.1 * np.sin(angles)])
    vehicle = Polygon(
        np.zeros_like(local), closed=True, facecolor=th.series[0], edgecolor="none", zorder=4
    )
    ax.add_patch(vehicle)
    nose_local = np.array([0.22, 0.0])
    nose = Circle((0.0, 0.0), 0.035, color=th.series[0], zorder=5)
    ax.add_patch(nose)

    def update(state: np.ndarray, time: float, index: int) -> None:
        del time
        x, y, theta = float(state[0]), float(state[1]), float(state[2])
        cos_t, sin_t = np.cos(theta), np.sin(theta)
        rotation = np.array([[cos_t, -sin_t], [sin_t, cos_t]])
        center = np.array([x, y])
        vehicle.set_xy(local @ rotation.T + center)
        nose.center = tuple(center + rotation @ nose_local)
        prefix = np.asarray(states[: index + 1], dtype=np.float64)
        trail.set_data(prefix[:, 0], prefix[:, 1])

    return update


_DRAW = {
    "pendulum": _pendulum_panel,
    "cartpole": _cartpole_panel,
    "two_tank": _two_tank_panel,
    "three_wheeled_robot": _robot_panel,
    "omnibot": _omnibot_panel,
    "lunar_lander": _lander_panel,
    "auv": _auv_panel,
}

_SIZE = {
    "pendulum": (4.2, 3.8),
    "cartpole": (5.4, 2.8),
    "two_tank": (4.8, 3.0),
    "three_wheeled_robot": (4.4, 4.3),
    "omnibot": (4.4, 4.3),
    "lunar_lander": (5.2, 4.2),
    "auv": (4.4, 4.0),
}


def _index(k: int, frames: int, samples: int) -> int:
    if frames <= 1 or samples <= 1:
        return 0
    return int(round(k * (samples - 1) / (frames - 1)))


def render_rollout_gif(
    benchmark: str,
    states: Sequence[Sequence[float]],
    dt: float,
    path: str,
    *,
    label: str,
    frames: int = 80,
    fps: float = 16.0,
    dpi: float = 90.0,
    colors: int = 96,
) -> list:
    """Draw the rollout of one trained policy as a light and a dark GIF."""
    width, height = _SIZE[benchmark]
    samples = len(states)
    total = min(frames, max(2, samples))

    def scene() -> animation.Scene:
        fig, ax = figstyle.figure(width, height)
        th = figstyle.theme()
        ax.set_title(label, fontsize=8.5, color=th.ink, loc="left")
        update = _DRAW[benchmark](ax, states)
        clock = _clock(ax)
        update(np.asarray(states[0], dtype=np.float64), 0.0, 0)

        def show(k: int) -> None:
            index = _index(k, total, samples)
            update(np.asarray(states[index], dtype=np.float64), index * dt, index)
            _set_time(clock, index * dt)

        return animation.Scene(fig, show)

    return animation.save_gif(scene, total, path, fps=fps, dpi=dpi, colors=colors)


def render_gallery_gif(
    panels: Sequence[Panel],
    path: str,
    *,
    frames: int = 64,
    fps: float = 12.0,
    dpi: float = 80.0,
    colors: int = 64,
) -> list:
    """Draw the seven benchmark rollouts in a 2 x 4 grid as a GIF."""
    hidden = 8 - len(panels)

    def scene() -> animation.Scene:
        fig, axes = figstyle.figure(8.2, 6.9, 2, 4)
        th = figstyle.theme()
        artists: list[tuple[Update, object, Panel]] = []
        flat = list(axes.flat)
        for ax, panel in zip(flat, panels, strict=False):
            ax.set_title(panel.label, fontsize=7.0, color=th.ink, loc="left", pad=2.0)
            update = _DRAW[panel.name](ax, panel.states)
            clock = _clock(ax, size=6.0, position=(0.98, 0.06))
            update(np.asarray(panel.states[0], dtype=np.float64), 0.0, 0)
            artists.append((update, clock, panel))
        for ax in flat[len(panels) : len(panels) + hidden]:
            ax.axis("off")

        def show(k: int) -> None:
            for update, clock, panel in artists:
                samples = len(panel.states)
                index = _index(k, frames, samples)
                update(np.asarray(panel.states[index], dtype=np.float64), index * panel.dt, index)
                _set_time(clock, index * panel.dt)

        return animation.Scene(fig, show)

    return animation.save_gif(scene, frames, path, fps=fps, dpi=dpi, colors=colors)


def panel_for(result: TrainingResult, label: str) -> Panel:
    """Build the panel of a training result from its stored rollout."""
    if result.rollout is None:
        raise ValueError(f"run {result.algorithm} on {result.benchmark} has no rollout")
    benchmark = make_benchmark(result.benchmark)
    return Panel(
        name=result.benchmark,
        label=label,
        states=result.rollout.states,
        dt=benchmark.dt,
    )
