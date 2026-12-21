"""Drawing of the seven benchmarks and the rollout GIF scenes.

Each benchmark has one panel artist: a function that builds the static parts of
a square, framed axes from the whole trajectory and returns an
``update(state, time, position)`` function that moves the plant to one state.
The gallery and the single-run GIFs share the same panel artists; the time
stamp and the ``done`` mark live in a reserved strip under the axes, never over
the drawing.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Sequence
from dataclasses import dataclass

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.axes import Axes
from matplotlib.patches import Circle, Ellipse, Polygon, Rectangle, Wedge

from examples.rl.benchmarks import make_benchmark
from examples.rl.benchmarks.base import Benchmark
from examples.rl.benchmarks.cartpole import HALF_LENGTH, TOLERANCE
from examples.rl.common.training import TrainingResult
from examples.utils import animation, figstyle

Update = Callable[[np.ndarray, float, float], None]


@dataclass(frozen=True)
class Panel:
    """One benchmark panel of a rollout scene."""

    name: str
    label: str
    states: Sequence[Sequence[float]]
    dt: float


def _theme() -> figstyle.Theme:
    return figstyle.theme()


def _scale(value: float, text_size: float) -> float:
    """Scale widths and radii with the panel text size."""
    return value * text_size / 7.0


def _frame(ax: Axes, xlim: tuple[float, float], ylim: tuple[float, float]) -> None:
    """A framed axes with equal aspect and fixed, square limits."""
    th = _theme()
    x0, x1 = xlim
    y0, y1 = ylim
    span = max(x1 - x0, y1 - y0)
    cx, cy = (x0 + x1) / 2.0, (y0 + y1) / 2.0
    ax.set_xlim(cx - span / 2.0, cx + span / 2.0)
    ax.set_ylim(cy - span / 2.0, cy + span / 2.0)
    ax.set_aspect("equal", adjustable="box")
    ax.set_xticks([])
    ax.set_yticks([])
    ax.grid(False)
    ax.set_facecolor(th.surface)
    for spine in ax.spines.values():
        spine.set_visible(True)
        spine.set_color(th.axis)
        spine.set_linewidth(0.9)


def _start_ring(ax: Axes, x: float, y: float, radius: float, text_size: float) -> None:
    th = _theme()
    ax.add_patch(
        Circle(
            (x, y),
            radius,
            facecolor="none",
            edgecolor=th.ink2,
            linewidth=0.9,
            linestyle=(0.0, (2.4, 2.0)),
            zorder=3.5,
        )
    )


def _trail(line: object, base: np.ndarray, position: float, point: tuple[float, float]) -> None:
    count = min(int(math.floor(position)) + 1, len(base))
    xs = np.append(base[:count, 0], point[0])
    ys = np.append(base[:count, 1], point[1])
    line.set_data(xs, ys)  # type: ignore[attr-defined]


def _strip(ax: Axes, text_size: float) -> tuple[object, object]:
    th = _theme()
    clock = ax.text(
        0.0,
        -0.035,
        "",
        transform=ax.transAxes,
        ha="left",
        va="top",
        fontsize=text_size,
        color=th.ink2,
    )
    done = ax.text(
        1.0,
        -0.035,
        "",
        transform=ax.transAxes,
        ha="right",
        va="top",
        fontsize=text_size,
        color=th.good,
    )
    return clock, done


def _set_clock(clock: object, time: float) -> None:
    clock.set_text(f"t = {time:.2f} s")  # type: ignore[attr-defined]


def _set_done(done: object, finished: bool) -> None:
    done.set_text("done" if finished else "")  # type: ignore[attr-defined]


def _pendulum_panel(
    ax: Axes, params: Benchmark, states: Sequence[Sequence[float]], text_size: float
) -> Update:
    del params
    th = _theme()
    _frame(ax, (-1.25, 1.25), (-1.25, 1.25))
    tolerance = 0.1
    ax.add_patch(
        Wedge(
            (0.0, 0.0),
            1.2,
            90.0 - np.degrees(tolerance),
            90.0 + np.degrees(tolerance),
            facecolor=figstyle.tint(th.series[2], 0.32),
            edgecolor=th.series[2],
            linewidth=0.8,
            zorder=0,
        )
    )
    ax.text(
        0.22,
        1.12,
        "goal",
        ha="left",
        va="center",
        fontsize=text_size,
        color=th.ink2,
        zorder=5,
    )
    ax.axhline(0.0, color=th.ink2, linewidth=1.0, zorder=0.5)
    ax.add_patch(Circle((0.0, 0.0), 0.045, color=th.ink2, zorder=4))
    array = np.asarray(states, dtype=np.float64)
    theta0 = float(array[0, 0])
    _start_ring(ax, math.sin(theta0), math.cos(theta0), 0.16, text_size)
    tip_path = np.column_stack([np.sin(array[:, 0]), np.cos(array[:, 0])])
    (trail,) = ax.plot([], [], color=figstyle.tint(th.series[0], 0.45), linewidth=1.2, zorder=2)
    (rod,) = ax.plot([], [], color=th.series[0], linewidth=3.0, solid_capstyle="round", zorder=3)
    bob = Circle((0.0, 1.0), 0.12, color=th.series[0], zorder=4)
    ax.add_patch(bob)

    def update(state: np.ndarray, time: float, position: float) -> None:
        del time
        theta = float(state[0])
        tip_x, tip_y = math.sin(theta), math.cos(theta)
        rod.set_data([0.0, tip_x], [0.0, tip_y])
        bob.center = (tip_x, tip_y)
        _trail(trail, tip_path, position, (tip_x, tip_y))

    return update


def _cartpole_panel(
    ax: Axes, params: Benchmark, states: Sequence[Sequence[float]], text_size: float
) -> Update:
    del params
    th = _theme()
    array = np.asarray(states, dtype=np.float64)
    half = max(1.5, float(np.max(np.abs(array[:, 0]))) + 0.45)
    _frame(ax, (-half, half), (-0.95, 1.35))
    rail = ax.get_xlim()[1]
    theta_goal = math.asin(float(TOLERANCE[3]))
    pivot_y = 0.16
    ax.add_patch(
        Wedge(
            (0.0, pivot_y),
            1.22,
            90.0 - np.degrees(theta_goal),
            90.0 + np.degrees(theta_goal),
            facecolor=figstyle.tint(th.series[2], 0.32),
            edgecolor=th.series[2],
            linewidth=0.8,
            zorder=0,
        )
    )
    ax.add_patch(
        Rectangle(
            (-float(TOLERANCE[0]), -0.025),
            2.0 * float(TOLERANCE[0]),
            0.05,
            facecolor=figstyle.tint(th.series[2], 0.4),
            edgecolor="none",
            zorder=0.5,
        )
    )
    ax.text(
        0.42,
        1.25,
        "goal",
        ha="left",
        va="center",
        fontsize=text_size,
        color=th.ink2,
        zorder=5,
    )
    ax.plot([-rail, rail], [0.0, 0.0], color=th.ink2, linewidth=1.0, zorder=0.4)
    ax.axvline(
        0.0, color=figstyle.tint(th.series[2], 0.55), linewidth=0.9, dashes=(4, 3), zorder=0.4
    )
    length = 2.0 * HALF_LENGTH
    tip0_x = float(array[0, 0]) + length * math.sin(float(array[0, 2]))
    tip0_y = pivot_y + length * math.cos(float(array[0, 2]))
    _start_ring(ax, tip0_x, tip0_y, 0.11, text_size)
    tip_path = np.column_stack(
        [
            array[:, 0] + length * np.sin(array[:, 2]),
            pivot_y + length * np.cos(array[:, 2]),
        ]
    )
    (trail,) = ax.plot([], [], color=figstyle.tint(th.series[0], 0.45), linewidth=1.1, zorder=2)
    cart = Rectangle((-0.16, 0.0), 0.32, 0.16, facecolor=th.series[0], edgecolor="none", zorder=3)
    ax.add_patch(cart)
    (pole,) = ax.plot([], [], color=th.series[1], linewidth=3.0, solid_capstyle="round", zorder=4)
    tip = Circle((0.0, pivot_y + length), 0.075, color=th.series[1], zorder=5)
    ax.add_patch(tip)

    def update(state: np.ndarray, time: float, position: float) -> None:
        del time
        x, _, theta, _ = (float(value) for value in state)
        cart.set_xy((x - 0.16, 0.0))
        tip_x = x + length * math.sin(theta)
        tip_y = pivot_y + length * math.cos(theta)
        pole.set_data([x, tip_x], [pivot_y, tip_y])
        tip.center = (tip_x, tip_y)
        _trail(trail, tip_path, position, (tip_x, tip_y))

    return update


def _two_tank_panel(
    ax: Axes, params: Benchmark, states: Sequence[Sequence[float]], text_size: float
) -> Update:
    th = _theme()
    setpoint = float(getattr(params, "setpoint", 0.4))
    tolerance = float(getattr(params, "goal_tol", 0.05))
    _frame(ax, (0.0, 2.0), (-0.16, 1.12))
    low, high = setpoint - tolerance, setpoint + tolerance
    for x in (0.15, 1.15):
        ax.add_patch(
            Rectangle(
                (x, 0.0),
                0.7,
                1.0,
                facecolor="none",
                edgecolor=th.ink2,
                linewidth=1.1,
                zorder=3,
            )
        )
        ax.add_patch(
            Rectangle(
                (x, low),
                0.7,
                high - low,
                facecolor=figstyle.tint(th.series[2], 0.4),
                edgecolor="none",
                zorder=0.4,
            )
        )
        for level in (low, high):
            ax.plot(
                [x, x + 0.7],
                [level, level],
                color=figstyle.tint(th.series[2], 0.85),
                linewidth=0.7,
                dashes=(3, 3),
                zorder=1,
            )
    ax.plot([0.85, 1.15], [0.08, 0.08], color=th.ink2, linewidth=2.0, zorder=1)
    ax.text(
        1.0,
        1.07,
        f"goal {setpoint:.2f} ± {tolerance:.2f}",
        ha="center",
        va="center",
        fontsize=text_size,
        color=th.ink2,
        zorder=5,
    )
    water1 = Rectangle((0.15, 0.0), 0.7, 0.0, facecolor=th.series[0], edgecolor="none", alpha=0.75)
    water2 = Rectangle((1.15, 0.0), 0.7, 0.0, facecolor=th.series[0], edgecolor="none", alpha=0.75)
    ax.add_patch(water1)
    ax.add_patch(water2)
    ax.text(0.5, -0.07, "tank 1", ha="center", va="center", fontsize=text_size, color=th.ink2)
    ax.text(1.5, -0.07, "tank 2", ha="center", va="center", fontsize=text_size, color=th.ink2)
    label1 = ax.text(0.5, 0.9, "", ha="center", va="center", fontsize=text_size, color=th.ink)
    label2 = ax.text(1.5, 0.9, "", ha="center", va="center", fontsize=text_size, color=th.ink)
    array = np.asarray(states, dtype=np.float64)
    radius = _scale(0.035, text_size)
    _start_ring(ax, 0.80, float(array[0, 0]), radius, text_size)
    _start_ring(ax, 1.80, float(array[0, 1]), radius, text_size)

    def update(state: np.ndarray, time: float, position: float) -> None:
        del time, position
        h1, h2 = float(state[0]), float(state[1])
        h1c = float(np.clip(h1, 0.0, 1.0))
        h2c = float(np.clip(h2, 0.0, 1.0))
        water1.set_height(h1c)
        water2.set_height(h2c)
        label1.set_text(f"{h1:.2f}")
        label2.set_text(f"{h2:.2f}")

    return update


def _robot_panel(
    ax: Axes, params: Benchmark, states: Sequence[Sequence[float]], text_size: float
) -> Update:
    th = _theme()
    success_radius = float(getattr(params, "success_radius", 0.05))
    _frame(ax, (-0.06, 1.06), (-0.06, 1.06))
    ax.add_patch(
        Rectangle((0.0, 0.0), 1.0, 1.0, facecolor="none", edgecolor=th.ink2, linewidth=1.0)
    )
    ax.add_patch(
        Circle(
            (0.0, 0.5),
            success_radius,
            facecolor=figstyle.tint(th.series[2], 0.45),
            edgecolor=th.series[2],
            linewidth=1.1,
            zorder=0.6,
        )
    )
    ax.text(
        success_radius + 0.03,
        0.5,
        "exit",
        fontsize=text_size,
        color=th.ink2,
        va="center",
        ha="left",
        zorder=5,
    )
    target = Circle(
        (0.5, 0.5),
        0.05,
        facecolor=figstyle.tint(th.series[1], 0.55),
        edgecolor=th.series[1],
        zorder=2.5,
    )
    ax.add_patch(target)
    array = np.asarray(states, dtype=np.float64)
    _start_ring(ax, float(array[0, 0]), float(array[0, 1]), 0.035, text_size)
    path = array[:, :2]
    (trail,) = ax.plot([], [], color=figstyle.tint(th.series[0], 0.5), linewidth=1.2, zorder=2)
    body = Polygon(
        np.zeros((3, 2)), closed=True, facecolor=th.series[0], edgecolor="none", zorder=4
    )
    ax.add_patch(body)
    local = np.array([[-0.028, -0.02], [0.04, 0.0], [-0.028, 0.02]])

    def update(state: np.ndarray, time: float, position: float) -> None:
        del time
        x, y, theta = float(state[0]), float(state[1]), float(state[2])
        target_x, target_y, radius = float(state[3]), float(state[4]), float(state[5])
        target.center = (target_x, target_y)
        target.set_radius(max(radius, 1e-4))
        target.set_visible(radius > 0.0)
        cos_t, sin_t = math.cos(theta), math.sin(theta)
        rotation = np.array([[cos_t, -sin_t], [sin_t, cos_t]])
        body.set_xy(local @ rotation.T + np.array([x, y]))
        _trail(trail, path, position, (x, y))

    return update


def _omnibot_panel(
    ax: Axes, params: Benchmark, states: Sequence[Sequence[float]], text_size: float
) -> Update:
    th = _theme()
    goal_radius = float(getattr(params, "goal_radius", 0.2))
    array = np.asarray(states, dtype=np.float64)
    lows = np.minimum(array[:, :2].min(axis=0), 0.0)
    highs = np.maximum(array[:, :2].max(axis=0), 0.0)
    extent = highs - lows
    pad = 0.16 * float(np.max(extent)) + 0.15
    xlim = (float(lows[0] - pad), float(highs[0] + pad))
    ylim = (float(lows[1] - pad), float(highs[1] + pad))
    _frame(ax, xlim, ylim)
    span = ax.get_xlim()[1] - ax.get_xlim()[0]
    ax.add_patch(
        Circle(
            (0.0, 0.0),
            goal_radius,
            facecolor=figstyle.tint(th.series[2], 0.5),
            edgecolor=th.series[2],
            linewidth=1.1,
            zorder=4,
        )
    )
    ax.annotate(
        "goal",
        xy=(0.0, 0.0),
        xytext=(0.10 * span, -0.07 * span),
        ha="left",
        va="top",
        fontsize=text_size,
        color=th.ink2,
        zorder=6,
        arrowprops={"arrowstyle": "-", "color": th.ink2, "linewidth": 0.6, "shrinkA": 2.0},
    )
    body_radius = max(0.03 * span, 0.12)
    _start_ring(ax, float(array[0, 0]), float(array[0, 1]), body_radius * 1.8, text_size)
    path = array[:, :2]
    (trail,) = ax.plot([], [], color=figstyle.tint(th.series[0], 0.55), linewidth=1.3, zorder=2)
    passenger = Circle((0.0, 0.0), body_radius, color=th.series[0], zorder=5)
    ax.add_patch(passenger)

    def update(state: np.ndarray, time: float, position: float) -> None:
        del time
        x, y = float(state[0]), float(state[1])
        passenger.center = (x, y)
        _trail(trail, path, position, (x, y))

    return update


def _lander_panel(
    ax: Axes, params: Benchmark, states: Sequence[Sequence[float]], text_size: float
) -> Update:
    del params
    th = _theme()
    array = np.asarray(states, dtype=np.float64)
    half = max(2.5, float(np.max(np.abs(array[:, 0]))) + 0.9)
    bottom = -0.8
    top = max(3.2, float(np.max(array[:, 1])) + 0.8)
    _frame(ax, (-half, half), (bottom, top))
    xmin, xmax = ax.get_xlim()
    ax.axhspan(-0.05, 0.08, color=figstyle.tint(th.series[2], 0.35), zorder=0.3)
    ax.axhline(0.0, color=th.ink2, linewidth=1.2, zorder=0.6)
    span = float(xmax - xmin)
    ax.text(
        xmin + 0.06 * span,
        0.5,
        "goal: upright on ground",
        ha="left",
        va="center",
        fontsize=text_size,
        color=th.ink2,
        zorder=5,
    )
    _start_ring(ax, float(array[0, 0]), float(array[0, 1]), 0.75, text_size)
    path = array[:, :2]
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

    def update(state: np.ndarray, time: float, position: float) -> None:
        del time
        x, y, theta = float(state[0]), float(state[1]), float(state[2])
        cos_t, sin_t = math.cos(theta), math.sin(theta)
        rotation = np.array([[cos_t, -sin_t], [sin_t, cos_t]])
        center = np.array([x, y])
        body.set_xy(corners @ rotation.T + center)
        left = center + rotation @ np.array([-1.0, -1.0])
        right = center + rotation @ np.array([1.0, -1.0])
        legs.set_data([left[0], x, right[0]], [left[1], y, right[1]])
        left_foot.center = tuple(left)
        right_foot.center = tuple(right)
        _trail(trail, path, position, (x, y))

    return update


def _auv_panel(
    ax: Axes, params: Benchmark, states: Sequence[Sequence[float]], text_size: float
) -> Update:
    th = _theme()
    top_y = float(getattr(params, "top_y", 4.0))
    hole_half = float(getattr(params, "hole_half_width", 0.4))
    max_x = float(getattr(params, "max_x", 2.5))
    semimajor = float(getattr(params, "semimajor", 0.9))
    semiminor = float(getattr(params, "semiminor", 0.6))
    _frame(ax, (-max_x - 0.15, max_x + 0.15), (-0.15, top_y + 0.45))
    ax.add_patch(
        Ellipse(
            (0.0, top_y / 2.0),
            2.0 * semimajor,
            2.0 * semiminor,
            facecolor=figstyle.tint(th.series[1], 0.25),
            edgecolor="none",
            zorder=0.3,
        )
    )
    ax.text(
        0.0,
        top_y / 2.0,
        "contaminated",
        ha="center",
        va="center",
        fontsize=text_size,
        color=th.ink2,
        zorder=1,
    )
    ax.plot([-max_x, -hole_half], [top_y, top_y], color=th.ink2, linewidth=1.2, zorder=1)
    ax.plot([hole_half, max_x], [top_y, top_y], color=th.ink2, linewidth=1.2, zorder=1)
    ax.plot([-max_x, -max_x], [0.0, top_y], color=th.ink2, linewidth=1.2, zorder=1)
    ax.plot([max_x, max_x], [0.0, top_y], color=th.ink2, linewidth=1.2, zorder=1)
    ax.plot([-max_x, max_x], [0.0, 0.0], color=th.ink2, linewidth=1.2, zorder=1)
    ax.plot(
        [-hole_half, hole_half],
        [top_y, top_y],
        color=th.series[2],
        linewidth=3.4,
        solid_capstyle="butt",
        zorder=2,
    )
    ax.text(
        0.0,
        top_y + 0.17,
        "hole (goal)",
        ha="center",
        va="center",
        fontsize=text_size,
        color=th.series[2],
        zorder=5,
    )
    array = np.asarray(states, dtype=np.float64)
    _start_ring(ax, float(array[0, 0]), float(array[0, 1]), 0.32, text_size)
    path = array[:, :2]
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

    def update(state: np.ndarray, time: float, position: float) -> None:
        del time
        x, y, theta = float(state[0]), float(state[1]), float(state[2])
        cos_t, sin_t = math.cos(theta), math.sin(theta)
        rotation = np.array([[cos_t, -sin_t], [sin_t, cos_t]])
        center = np.array([x, y])
        vehicle.set_xy(local @ rotation.T + center)
        nose.center = tuple(center + rotation @ nose_local)
        _trail(trail, path, position, (x, y))

    return update


_DRAW: dict[str, Callable[[Axes, Benchmark, Sequence[Sequence[float]], float], Update]] = {
    "pendulum": _pendulum_panel,
    "cartpole": _cartpole_panel,
    "two_tank": _two_tank_panel,
    "three_wheeled_robot": _robot_panel,
    "omnibot": _omnibot_panel,
    "lunar_lander": _lander_panel,
    "auv": _auv_panel,
}


def _draw_panel(
    ax: Axes, panel: Panel, text_size: float, title_size: float
) -> tuple[Update, object, object]:
    params = make_benchmark(panel.name)
    update = _DRAW[panel.name](ax, params, panel.states, text_size)
    th = _theme()
    ax.set_title(
        panel.label,
        fontsize=title_size,
        color=th.ink,
        loc="left",
        pad=4.5,
    )
    clock, done = _strip(ax, text_size)
    first = np.asarray(panel.states[0], dtype=np.float64)
    update(first, 0.0, 0.0)
    _set_clock(clock, 0.0)
    return update, clock, done


def _sample(states: Sequence[Sequence[float]], position: float) -> np.ndarray:
    array = np.asarray(states, dtype=np.float64)
    count = len(array)
    position = float(np.clip(position, 0.0, count - 1.0))
    low = int(math.floor(position))
    high = min(low + 1, count - 1)
    fraction = position - low
    if high == low:
        return array[low]
    return array[low] * (1.0 - fraction) + array[high] * fraction


def _legend(ax: Axes, text_size: float, title_size: float) -> None:
    th = _theme()
    ax.set_xlim(0.0, 1.0)
    ax.set_ylim(0.0, 1.0)
    ax.axis("off")
    ax.text(
        0.0,
        0.97,
        "Greedy rollouts",
        ha="left",
        va="top",
        fontsize=title_size,
        color=th.ink,
        weight="semibold",
    )
    lines = [
        "Best of TD3, SAC and PPO",
        "by last-10 success rate",
    ]
    y = 0.84
    for line in lines:
        ax.text(0.0, y, line, ha="left", va="top", fontsize=text_size, color=th.ink2)
        y -= 0.12
    y -= 0.02
    ax.add_patch(
        Circle(
            (0.05, y - 0.025),
            0.025,
            transform=ax.transAxes,
            facecolor="none",
            edgecolor=th.ink2,
            linewidth=0.9,
            linestyle=(0.0, (2.0, 1.7)),
            clip_on=False,
        )
    )
    ax.text(0.15, y, "start", ha="left", va="top", fontsize=text_size, color=th.ink2)
    y -= 0.14
    ax.add_patch(
        Circle(
            (0.05, y - 0.02),
            0.028,
            transform=ax.transAxes,
            facecolor=figstyle.tint(th.series[2], 0.5),
            edgecolor=th.series[2],
            linewidth=0.9,
            clip_on=False,
        )
    )
    ax.text(0.15, y, "goal region", ha="left", va="top", fontsize=text_size, color=th.ink2)
    y -= 0.14
    ax.plot(
        [0.025, 0.075],
        [y - 0.03, y - 0.03],
        transform=ax.transAxes,
        color=figstyle.tint(th.series[0], 0.8),
        linewidth=1.3,
        clip_on=False,
    )
    ax.text(0.15, y, "travelled path", ha="left", va="top", fontsize=text_size, color=th.ink2)
    y -= 0.18
    ax.text(
        0.0,
        y,
        "A shorter episode holds its last frame and shows done under the panel.",
        ha="left",
        va="top",
        fontsize=text_size,
        color=th.ink2,
        wrap=True,
    )


def _gallery_layout(
    panels: Sequence[Panel],
) -> tuple[float, float, list[tuple[float, float, float, float]]]:
    panel_in = 1.85
    left = 0.14
    right = 0.14
    gap = 0.18
    top = 0.10
    bottom = 0.10
    title_space = 0.30
    strip = 0.23
    row_gap = 0.10
    width = left + 4.0 * panel_in + 3.0 * gap + right
    height = (
        top + title_space + panel_in + strip + row_gap + title_space + panel_in + strip + bottom
    )
    rects: list[tuple[float, float, float, float]] = []
    for index in range(8):
        row = index // 4
        col = index % 4
        x = left + col * (panel_in + gap)
        if row == 0:
            y = height - top - title_space - panel_in
        else:
            y = height - top - title_space - panel_in - strip - row_gap - title_space - panel_in
        rects.append((x / width, y / height, panel_in / width, panel_in / height))
    return width, height, rects


def render_rollout_gif(
    benchmark: str,
    states: Sequence[Sequence[float]],
    dt: float,
    path: str,
    *,
    label: str,
    total_return: float | None = None,
    success: bool | None = None,
    frames: int = 100,
    fps: float = 20.0,
    dpi: float = 90.0,
    colors: int = 96,
) -> list:
    """Draw the rollout of one trained policy as a light and a dark GIF."""
    panel = Panel(name=benchmark, label=label, states=states, dt=dt)
    samples = len(states)
    total = max(2, int(frames))
    panel_in = 3.85
    left = 0.25
    top = 0.10
    title_space = 0.34
    strip = 0.24
    caption_space = 0.34 if total_return is not None else 0.08
    bottom = 0.08
    width = left + panel_in + left
    height = top + title_space + panel_in + strip + caption_space + bottom
    rect = (
        left / width,
        (bottom + caption_space + strip) / height,
        panel_in / width,
        panel_in / height,
    )
    caption = ""
    if total_return is not None:
        verdict = (
            "" if success is None else (" - goal reached" if success else " - goal not reached")
        )
        caption = f"Episode return {total_return:.2f}{verdict}"

    def scene() -> animation.Scene:
        fig = plt.figure(figsize=(width, height))
        ax = fig.add_axes(rect)
        update, clock, done = _draw_panel(ax, panel, text_size=8.5, title_size=11.0)
        if caption:
            fig.text(
                0.5,
                (bottom + caption_space / 2.0) / height,
                caption,
                ha="center",
                va="center",
                fontsize=8.6,
                color=_theme().ink2,
            )

        def show(k: int) -> None:
            position = k * (samples - 1) / (total - 1) if total > 1 else 0.0
            state = _sample(states, position)
            time = position * dt
            update(state, time, position)
            _set_clock(clock, time)
            _set_done(done, k == total - 1)

        return animation.Scene(fig, show)

    return animation.save_gif(scene, total, path, fps=fps, dpi=dpi, colors=colors)


def render_gallery_gif(
    panels: Sequence[Panel],
    path: str,
    *,
    frames: int = 90,
    fps: float = 16.0,
    dpi: float = 95.0,
    colors: int = 80,
) -> list:
    """Draw the benchmark rollouts in a 4 x 2 grid of equal square panels."""
    width, height, rects = _gallery_layout(panels)
    total = max(2, int(frames))
    longest = max((len(panel.states) - 1) * panel.dt for panel in panels)
    longest = max(longest, 1e-9)

    def scene() -> animation.Scene:
        fig = plt.figure(figsize=(width, height))
        artists: list[tuple[Update, object, object, Panel, float]] = []
        for rect, panel in zip(rects, panels, strict=False):
            ax = fig.add_axes(rect)
            update, clock, done = _draw_panel(ax, panel, text_size=6.0, title_size=7.6)
            duration = (len(panel.states) - 1) * panel.dt
            artists.append((update, clock, done, panel, duration))
        legend_ax = fig.add_axes(rects[len(panels)])
        _legend(legend_ax, 6.0, 7.6)

        def show(k: int) -> None:
            global_time = longest * k / (total - 1) if total > 1 else 0.0
            for update, clock, done, panel, duration in artists:
                time = min(global_time, duration)
                position = time / panel.dt if panel.dt > 0 else 0.0
                state = _sample(panel.states, position)
                update(state, time, position)
                _set_clock(clock, time)
                _set_done(done, global_time >= duration - 1e-9)

        return animation.Scene(fig, show)

    return animation.save_gif(scene, total, path, fps=fps, dpi=dpi, colors=colors)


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
