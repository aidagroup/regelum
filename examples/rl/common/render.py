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
from examples.utils import animation, figstyle, scenery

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


def _set_clock(clock: object, time: float, pace: str = "") -> None:
    clock.set_text(f"t = {time:.2f} s   {pace}")  # type: ignore[attr-defined]


def _set_done(done: object, finished: bool) -> None:
    done.set_text("done" if finished else "")  # type: ignore[attr-defined]


def _body_force(array: np.ndarray, dt: float, params: Benchmark, drag: float) -> np.ndarray:
    """Actuator force in body axes, recovered from the recorded velocities."""
    mass, gravity = float(getattr(params, "mass", 1.0)), float(getattr(params, "gravity", 0.0))
    velocity = array[:, 3:5]
    acceleration = np.diff(velocity, axis=0, append=velocity[-1:]) / dt
    speed = np.linalg.norm(velocity, axis=1, keepdims=True)
    force = mass * acceleration + drag * speed * velocity
    force[:, 1] += gravity if params.name == "auv" else mass * gravity
    cos, sin = np.cos(array[:, 2]), np.sin(array[:, 2])
    along = cos * force[:, 0] + sin * force[:, 1]
    across = -sin * force[:, 0] + cos * force[:, 1]
    result = np.column_stack([along, across])
    result[-1] = 0.0
    return result


def _pendulum_panel(
    ax: Axes, params: Benchmark, states: Sequence[Sequence[float]], text_size: float
) -> Update:
    array = np.asarray(states, dtype=np.float64)
    inertia = float(getattr(params, "mass", 1.0)) * float(getattr(params, "length", 1.0)) ** 2
    weight = (
        inertia * float(getattr(params, "gravity", 9.81)) / float(getattr(params, "length", 1.0))
    )
    acceleration = np.diff(array[:, 1], append=array[-1, 1]) / params.dt
    torque = np.clip(
        (inertia * acceleration - weight * np.sin(array[:, 0]))
        / float(getattr(params, "torque_max", 0.1)),
        -1.0,
        1.0,
    )
    torque[-1] = 0.0
    goal = float(getattr(params, "angle_tol", 0.1))
    show = scenery.swing(ax, array[:, 0], params.dt, goal=goal)
    scenery.caption(ax, 0.36, 1.22, "goal", text_size, ha="left")

    def update(state: np.ndarray, time: float, position: float) -> None:
        del time
        show(float(state[0]), position, float(torque[min(int(position), len(torque) - 1)]))

    return update


def _cartpole_panel(
    ax: Axes, params: Benchmark, states: Sequence[Sequence[float]], text_size: float
) -> Update:
    array = np.asarray(states, dtype=np.float64)
    half = max(1.5, float(np.max(np.abs(array[:, 0]))) + 0.45)
    scenery.view(ax, (-half, half), (0.42 - half, 0.42 + half))
    scenery.backdrop(ax, ((0.0, "#0c5f7a"), (0.45, "#17a2a2"), (1.0, "#0d3b66")))
    u = scenery.unit(ax)
    size = half / 1.5
    pivot_y, length = 0.20, 2.0 * HALF_LENGTH
    tolerance = np.degrees(math.asin(float(TOLERANCE[3])))
    for grow, alpha in ((8.0, 0.14), (0.0, 0.6)):
        spread = tolerance + grow
        ax.add_patch(
            Wedge(
                (0.0, pivot_y),
                1.12 * length,
                90 - spread,
                90 + spread,
                facecolor="#c8ff5a",
                alpha=alpha,
                lw=0,
            )
        )
    scenery.caption(ax, 0.22 * size, pivot_y + 1.16 * length, "goal", text_size, ha="left")
    ground = ax.get_ylim()[0]
    ax.add_patch(
        Rectangle((-half, ground), 2 * half, -0.10 * size - ground, facecolor="#0a2f45", lw=0)
    )
    ax.plot([-half, half], [-0.10 * size] * 2, color="#d7f5ff", linewidth=2.4 * u, zorder=2)
    for x in np.linspace(-half, half, 17):
        ax.plot([x, x], [-0.10 * size, -0.17 * size], color="#d7f5ff", lw=0.9 * u, alpha=0.6)
    tips = np.column_stack(
        [array[:, 0] + length * np.sin(array[:, 2]), pivot_y + length * np.cos(array[:, 2])]
    )
    comet = scenery.Comet(ax, tips, "#ffe98a", length=round(0.6 / params.dt), width=7.0)
    cart = scenery.Sprite(ax, zorder=6.0)
    cart.shape(np.array([[-0.24, 0.0], [0.24, 0.0], [0.20, 0.20], [-0.20, 0.20]]), "#ff5d5d", 1)
    cart.shape(np.array([[-0.24, 0.0], [0.24, 0.0], [0.23, 0.06], [-0.23, 0.06]]), "#c53a4a", 2)
    for x in (-0.14, 0.14):
        cart.add(Circle((x, -0.02), 0.075, facecolor="#101c2e", lw=0), 3)
        cart.add(Circle((x, -0.02), 0.032, facecolor="#dbe7f5", lw=0), 4)
    pole = scenery.Sprite(ax, zorder=6.2)
    pole.shape([[-0.03, 0], [0.03, 0], [0.022, length], [-0.022, length]], "#ffd23f", 1)
    pole.add(Circle((0, length), 0.075, facecolor="#fff6cf", lw=0), 2)
    pole.add(Circle((0, 0), 0.045, facecolor="#101c2e", lw=0), 3)

    def update(state: np.ndarray, time: float, position: float) -> None:
        del time
        x, _, theta, _ = (float(value) for value in state)
        cart.place(x, 0.0)
        pole.place(x, pivot_y, -theta)
        comet.grow(position, x + length * math.sin(theta), pivot_y + length * math.cos(theta))

    return update


def _two_tank_panel(
    ax: Axes, params: Benchmark, states: Sequence[Sequence[float]], text_size: float
) -> Update:
    setpoint = float(getattr(params, "setpoint", 0.4))
    tolerance = float(getattr(params, "goal_tol", 0.05))
    scenery.view(ax, (0.0, 2.0), (-0.42, 1.58))
    scenery.backdrop(ax, ((0.0, "#b9d5f7"), (0.5, "#dcebff"), (1.0, "#f6fbff")))
    u = scenery.unit(ax)
    scale, wide = 1.75, 0.62  # drawn height of one unit of level, width of a tank
    glass = {"facecolor": "none", "edgecolor": "#1f3a5f", "linewidth": 2.2 * u, "zorder": 5}
    waters = []
    for left in (0.24, 1.14):
        ax.add_patch(Rectangle((left, 0), wide, 1.18, facecolor="#ffffff", alpha=0.55, lw=0))
        ax.add_patch(Rectangle((left, 0), wide, 1.18, **glass))
        ax.add_patch(
            Rectangle(
                (left, scale * (setpoint - tolerance)),
                wide,
                2 * scale * tolerance,
                facecolor="#21d07a",
                alpha=0.45,
                lw=0,
                zorder=4,
            )
        )
        layers = [
            Polygon(np.zeros((3, 2)), closed=True, facecolor=color, lw=0, zorder=3 + 0.1 * k)
            for k, color in enumerate(("#7fd3ff", "#1f8fff"))
        ]
        for layer in layers:
            ax.add_patch(layer)
        waters.append((left, layers))
    ax.plot([0.86, 1.14], [0.07, 0.07], color="#1f3a5f", linewidth=6.5 * u, zorder=2)
    ax.plot([0.86, 1.14], [0.07, 0.07], color="#1f8fff", linewidth=3.6 * u, zorder=2.1)
    ax.plot([0.0, 0.55, 0.55], [1.40, 1.40, 1.28], color="#1f3a5f", linewidth=6.5 * u, zorder=5)
    (stream,) = ax.plot([], [], color="#4db5ff", linewidth=3.4 * u, zorder=2.6)
    ink = {"color": "#1f3a5f", "ha": "center", "va": "center", "fontsize": text_size, "zorder": 6}
    ax.text(1.28, 1.36, f"goal level {setpoint:.2f} ± {tolerance:.2f}", **ink)
    names = [ax.text(left + wide / 2, -0.16, "", **ink) for left in (0.24, 1.14)]
    array = np.asarray(states, dtype=np.float64)
    tau, gain = float(getattr(params, "tau1", 18.4)), float(getattr(params, "k1", 1.3))
    inflow = (np.gradient(array[:, 0]) / params.dt * tau + array[:, 0]) / gain

    def update(state: np.ndarray, time: float, position: float) -> None:
        for k, (left, layers) in enumerate(waters):
            level = scale * float(np.clip(state[k], 0.0, 0.66))
            xs = np.linspace(left, left + wide, 30)
            for shift, layer in enumerate(layers):
                wave = 0.010 * np.sin(18.0 * (xs - left) + 0.5 * time + 2.2 * shift)
                top = np.maximum(level + wave - 0.02 * shift, 0.0)
                layer.set_xy([(left, 0.0), *zip(xs, top, strict=True), (left + wide, 0.0)])
            names[k].set_text(f"tank {k + 1}: {float(state[k]):.2f}")
        flowing = inflow[min(int(position), len(inflow) - 1)] > 0.05
        stream.set_data([0.55, 0.55], [1.26, scale * float(state[0])])
        stream.set_visible(bool(flowing))

    return update


def _robot_panel(
    ax: Axes, params: Benchmark, states: Sequence[Sequence[float]], text_size: float
) -> Update:
    success_radius = float(getattr(params, "success_radius", 0.05))
    scenery.view(ax, (-0.23, 1.23), (-0.23, 1.23))
    scenery.floor(ax, step=0.125)
    scenery.arena(
        ax, (-0.05, 1.05), (-0.05, 1.05), 0.11, (0.5 - success_radius, 0.5 + success_radius)
    )
    scenery.caption(ax, -0.10, 0.5, "exit", text_size, rotation=90)
    treasure = scenery.ball(ax)
    array = np.asarray(states, dtype=np.float64)
    trail = scenery.Trail(ax, array[:, :2], "#101a4a")
    body = scenery.rover(ax, size=0.068)

    def update(state: np.ndarray, time: float, position: float) -> None:
        del time
        x, y, theta, target_x, target_y, radius = (float(value) for value in state[:6])
        treasure.place(target_x, target_y, 0.0, max(radius, 1e-4))
        body.place(x, y, theta)
        trail.grow(position, x, y)

    return update


def _omnibot_panel(
    ax: Axes, params: Benchmark, states: Sequence[Sequence[float]], text_size: float
) -> Update:
    goal_radius = float(getattr(params, "goal_radius", 0.2))
    array = np.asarray(states, dtype=np.float64)
    lows = np.minimum(array[:, :2].min(axis=0), 0.0)
    highs = np.maximum(array[:, :2].max(axis=0), 0.0)
    half = 0.5 * float(np.max(highs - lows)) * 1.38 + 0.15
    centre = (lows + highs) / 2.0
    scenery.view(
        ax,
        (float(centre[0]) - half, float(centre[0]) + half),
        (float(centre[1]) - half, float(centre[1]) + half),
    )
    scenery.floor(ax, step=half / 5.0)
    scenery.beacon(ax, 0.0, 0.0, goal_radius)
    scenery.caption(ax, 0.0, -goal_radius - 0.13 * half, "goal", text_size)
    trail = scenery.Trail(ax, array[:, :2], "#101a4a")
    body = scenery.omni_rover(ax, size=0.13 * half)

    def update(state: np.ndarray, time: float, position: float) -> None:
        del time
        x, y = float(state[0]), float(state[1])
        body.place(x, y)
        body.look(-x, -y)
        trail.grow(position, x, y)

    return update


def _lander_panel(
    ax: Axes, params: Benchmark, states: Sequence[Sequence[float]], text_size: float
) -> Update:
    array = np.asarray(states, dtype=np.float64)
    low, high = float(np.min(array[:, 0])), float(np.max(array[:, 0]))
    half = max(3.4, 0.5 * (high - low) + 2.0, 0.5 * (float(np.max(array[:, 1])) + 3.0))
    centre, bottom = 0.5 * (low + high), -1.1
    scenery.view(ax, (centre - half, centre + half), (bottom, bottom + 2.0 * half))
    scenery.backdrop(ax, ((0.0, "#5a4a9c"), (0.35, "#2b2a72"), (1.0, "#070b26")))
    u = scenery.unit(ax)
    rng = np.random.default_rng(4)
    stars = rng.uniform((centre - half, 0.8), (centre + half, bottom + 2 * half), (90, 2))
    ax.scatter(*stars.T, s=rng.uniform(0.3, 5.0, 90) * u**2, color="#ffffff", lw=0, zorder=-5)
    earth = np.array([centre + 0.68 * half, bottom + 1.70 * half])
    scenery.glow(ax, *earth, 0.26 * half, "#6fc3ff", strength=0.45, zorder=-4)
    disc = Circle(tuple(earth), 0.15 * half, facecolor="#2f8fe8", lw=0, zorder=-3.9)
    ax.add_patch(disc)
    for dx, dy, w, h, color in (
        (-0.05, 0.05, 0.12, 0.08, "#4fd18b"),
        (0.05, -0.03, 0.10, 0.12, "#4fd18b"),
        (-0.02, -0.08, 0.20, 0.03, "#ffffff"),
        (0.02, 0.10, 0.16, 0.03, "#ffffff"),
    ):
        spot = Ellipse(
            (earth[0] + dx * half, earth[1] + dy * half),
            w * half,
            h * half,
            facecolor=color,
            lw=0,
            zorder=-3.8,
        )
        ax.add_patch(spot)
        spot.set_clip_path(disc)
    xs = np.linspace(centre - half, centre + half, 90)
    for level, height, color, zorder in (
        (0.55, 0.75, "#4a4687", -3.0),
        (0.2, 0.45, "#6f6ba8", -2.0),
    ):
        waves = sum(
            np.sin(xs * f + p) / f
            for f, p in zip((0.9, 2.1, 4.3), rng.uniform(0, 6, 3), strict=True)
        )
        ridge = level + height * np.clip(0.55 * waves + 0.35, 0.0, None)
        ax.fill_between(xs, bottom, ridge, color=color, lw=0, zorder=zorder)
    ax.fill_between(xs, bottom, 0.0, color="#d9dbe8", lw=0, zorder=0.5)
    ax.fill_between(xs, bottom, -0.55, color="#c3c6d9", lw=0, zorder=0.6)
    for x, y, w in zip(
        rng.uniform(-half, half, 9) + centre,
        rng.uniform(-0.95, -0.22, 9),
        rng.uniform(0.35, 1.0, 9),
        strict=True,
    ):
        ax.add_patch(Ellipse((x, y), w, 0.26 * w, facecolor="#a2a6c0", lw=0, zorder=0.7))
        ax.add_patch(
            Ellipse((x, y - 0.03 * w), 0.86 * w, 0.18 * w, facecolor="#8b90ad", lw=0, zorder=0.8)
        )
    ax.plot(xs, 0.0 * xs, color="#3dffb5", linewidth=2.2 * u, zorder=0.9)
    scenery.caption(
        ax,
        centre - 0.94 * half,
        bottom + 0.09 * half,
        "goal: both supports down, upright",
        text_size,
        ha="left",
    )
    trail = scenery.Trail(ax, array[:, :2], "#ffe9a8")
    body, main, top, from_left, from_right = scenery.moon_lander(ax)
    force = _body_force(array, params.dt, params, 0.0)
    thrust = force[:, 1] / float(getattr(params, "umax_t", 25.0))
    side = force[:, 0] / float(getattr(params, "umax_l", 30.0))
    sin, cos = np.sin(array[:, 2]), np.cos(array[:, 2])
    grounded = np.minimum(array[:, 1] - sin - cos, array[:, 1] + sin - cos) <= 0.02
    thrust[grounded], side[grounded] = 0.0, 0.0
    dust = [
        Ellipse((0, 0), 0.1, 0.1, facecolor="#eef0fa", alpha=0.35, lw=0, zorder=6.0)
        for _ in range(6)
    ]
    for puff in dust:
        ax.add_patch(puff)

    def update(state: np.ndarray, time: float, position: float) -> None:
        x, y, theta = (float(value) for value in state[:3])
        index = min(int(position), len(array) - 1)
        body.place(x, y, theta)
        trail.grow(position, x, y)
        main.fire(float(thrust[index]), time)
        top.fire(-float(thrust[index]), time)
        from_left.fire(float(side[index]), time)
        from_right.fire(-float(side[index]), time)
        near = max(0.0, 1.0 - max(y - 1.0, 0.0) / 1.2) * max(float(thrust[index]), 0.0)
        for k, puff in enumerate(dust):
            spread = (1.0 if k % 2 else -1.0) * (0.35 + 0.4 * (k // 2)) * (0.6 + near)
            puff.center = (x + spread, 0.10)
            puff.set_width(0.9 * near)
            puff.set_height(0.45 * near)
            puff.set_visible(near > 0.05)

    return update


def _auv_panel(
    ax: Axes, params: Benchmark, states: Sequence[Sequence[float]], text_size: float
) -> Update:
    top_y = float(getattr(params, "top_y", 4.0))
    hole = float(getattr(params, "hole_half_width", 0.4))
    semimajor = float(getattr(params, "semimajor", 0.9))
    semiminor = float(getattr(params, "semiminor", 0.6))
    animate = scenery.ocean(
        ax,
        surface=top_y,
        zone=(semimajor, semiminor, top_y / 2.0),
        hole=hole,
        text_size=text_size,
    )
    array = np.asarray(states, dtype=np.float64)
    trail = scenery.Trail(ax, array[:, :2])
    body, thrust = scenery.bathyscaphe(ax)
    force = _body_force(array, params.dt, params, float(getattr(params, "drag", 0.0)))
    along = force[:, 0] / float(getattr(params, "max_f_long", 1.0))
    across = force[:, 1] / float(getattr(params, "max_f_lat", 0.5))

    def update(state: np.ndarray, time: float, position: float) -> None:
        x, y, theta = (float(value) for value in state[:3])
        index = min(int(position), len(array) - 1)
        animate(time)
        body.place(x, y, theta)
        trail.grow(position, x, y)
        thrust(float(along[index]), float(across[index]), time)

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
        "Every panel runs at the speed printed under it and holds its last frame.",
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
) -> list:
    """Draw the rollout of one trained policy as a light and a dark GIF."""
    panel = Panel(name=benchmark, label=label, states=states, dt=dt)
    line = animation.timeline((len(states) - 1) * dt)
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
            time = line.time(k)
            position = time / dt
            update(_sample(states, position), time, position)
            _set_clock(clock, time, line.pace)
            _set_done(done, k == line.frames - 1)

        return animation.Scene(fig, show)

    return animation.save_gif(scene, line.frames, path, fps=line.fps)


def render_gallery_gif(
    panels: Sequence[Panel],
    path: str,
) -> list:
    """Draw the benchmark rollouts in a 4 x 2 grid of equal square panels.

    Every panel runs at its own pace, printed under it, so that all of them move
    for most of the loop.
    """
    width, height, rects = _gallery_layout(panels)
    lines = [animation.timeline((len(p.states) - 1) * p.dt, fps=20.0) for p in panels]
    frames = max(line.frames for line in lines)

    def scene() -> animation.Scene:
        fig = plt.figure(figsize=(width, height))
        artists: list[tuple[Update, object, object, Panel, animation.Timeline]] = []
        for rect, panel, line in zip(rects, panels, lines, strict=False):
            ax = fig.add_axes(rect)
            update, clock, done = _draw_panel(ax, panel, text_size=6.0, title_size=7.6)
            artists.append((update, clock, done, panel, line))
        legend_ax = fig.add_axes(rects[len(panels)])
        _legend(legend_ax, 6.0, 7.6)

        def show(k: int) -> None:
            for update, clock, done, panel, line in artists:
                time = line.time(k)
                position = time / panel.dt
                update(_sample(panel.states, position), time, position)
                _set_clock(clock, time, line.pace)
                _set_done(done, k >= line.frames - 1)

        return animation.Scene(fig, show)

    return animation.save_gif(scene, frames, path, fps=20.0, dpi=100.0)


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
