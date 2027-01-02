"""Scenery of the animations: backdrops, vehicles and trails.

The pieces are shared by the rollout GIFs of the learning examples and by the
animations of the robot examples:

* :func:`swing`, :func:`ocean`, :func:`arena` and :func:`floor` draw the places;
* :func:`backdrop` fills an axes with a vertical colour gradient;
* a :class:`Sprite` is a group of patches in body coordinates that moves as one
  rigid body, and :func:`bathyscaphe`, :func:`moon_lander`, :func:`rover` and
  :func:`omni_rover` build the vehicles;
* a :class:`Jet` is an exhaust plume whose length follows the thrust;
* :class:`Trail` is the dotted path behind a vehicle.

Sizes are data units; line widths are points for a panel of ``PANEL`` inches and
shrink with the panel (:func:`unit`).
"""

from __future__ import annotations

import math
from collections.abc import Callable, Sequence

import matplotlib.patheffects as patheffects
import numpy as np
from matplotlib.axes import Axes
from matplotlib.collections import LineCollection
from matplotlib.colors import LinearSegmentedColormap, to_rgb, to_rgba
from matplotlib.patches import Circle, Ellipse, Patch, Polygon, Rectangle, Wedge
from matplotlib.transforms import Affine2D

PANEL = 3.85  # in, width of a single-scene axes; line widths are given for it

Stops = Sequence[tuple[float, str]]


def unit(ax: Axes) -> float:
    """Scale of line widths for the width of ``ax``."""
    width = ax.get_position().width * ax.get_figure(root=True).get_size_inches()[0]
    return float(np.clip(width / PANEL, 0.3, 1.5))


def view(ax: Axes, xlim: tuple[float, float], ylim: tuple[float, float]) -> None:
    """Fix the limits with equal scales and hide ticks, grid and frame."""
    ax.set_xlim(*xlim)
    ax.set_ylim(*ylim)
    ax.set_aspect("equal", adjustable="box")
    ax.set_xticks([])
    ax.set_yticks([])
    ax.grid(False)
    for spine in ax.spines.values():
        spine.set_visible(False)


def backdrop(ax: Axes, stops: Stops, *, bands: int = 56) -> None:
    """Vertical gradient over the current limits; ``stops`` run from bottom (0) to top (1)."""
    xlim, ylim = ax.get_xlim(), ax.get_ylim()
    cmap = LinearSegmentedColormap.from_list("backdrop", list(stops))
    column = cmap(np.linspace(0.0, 1.0, bands))[:, None, :3]
    ax.imshow(
        column,
        extent=(*xlim, *ylim),
        origin="lower",
        interpolation="nearest",
        aspect="auto",
        zorder=-10,
    )
    view(ax, xlim, ylim)


def glow(
    ax: Axes, x: float, y: float, radius: float, color: str, *, strength: float = 0.5, zorder=1.0
) -> list[Circle]:
    """Soft halo made of concentric translucent discs."""
    discs = [
        Circle(
            (x, y), radius * (k + 1) / 7.0, color=color, alpha=strength / 7.0, lw=0, zorder=zorder
        )
        for k in range(7)
    ]
    for disc in discs:
        ax.add_patch(disc)
    return discs


def caption(ax: Axes, x: float, y: float, text: str, size: float, **style: object) -> None:
    """White text with a dark halo, readable on every backdrop."""
    style = {"ha": "center", "va": "center", "color": "#ffffff", "zorder": 9, **style}
    halo = [patheffects.withStroke(linewidth=1.8, foreground="#0b1430", alpha=0.55)]
    ax.text(x, y, text, fontsize=size, path_effects=halo, **style)


def outline(ax: Axes, size: float) -> float:
    """Outline width in points for a body of radius ``size``, the same share of every body."""
    low, high = ax.get_xlim()
    points = 72.0 * PANEL * unit(ax) / (high - low)
    return 0.105 * size * points


class Sprite:
    """Patches in body coordinates that move together as one rigid body."""

    def __init__(self, ax: Axes, zorder: float = 6.0) -> None:
        self.ax = ax
        self.zorder = zorder
        self.pose = Affine2D()
        self.unit = unit(ax)

    def add(self, patch: Patch, layer: float = 0.0) -> Patch:
        """Attach ``patch``; a larger ``layer`` is drawn above a smaller one."""
        patch.set_transform(self.pose + self.ax.transData)
        patch.set_zorder(self.zorder + 0.01 * layer)
        self.ax.add_patch(patch)
        return patch

    def shape(self, points: object, color: object, layer: float = 0.0, **style: object) -> Polygon:
        """Attach a filled polygon."""
        style.setdefault("linewidth", 0.0)
        polygon = Polygon(np.asarray(points, dtype=float), closed=True, facecolor=color, **style)
        self.add(polygon, layer)
        return polygon

    def place(self, x: float, y: float, angle: float = 0.0, scale: float = 1.0) -> None:
        """Move the body origin to ``(x, y)`` and turn it by ``angle``."""
        self.pose.clear().scale(scale).rotate(angle).translate(x, y)


class Jet:
    """Exhaust plume of a sprite: nested tongues along ``direction`` from ``nozzle``."""

    def __init__(
        self,
        sprite: Sprite,
        nozzle: tuple[float, float],
        direction: float,
        width: float,
        length: float,
        colors: Sequence[tuple[str, float]],
        *,
        layer: float = -5.0,
    ) -> None:
        self.nozzle = np.array(nozzle)
        self.axis = np.array([math.cos(direction), math.sin(direction)])
        self.normal = np.array([-self.axis[1], self.axis[0]])
        self.width = width
        self.length = length
        self.tongues = [
            sprite.shape(np.zeros((3, 2)), to_rgba(color, alpha), layer + 0.5 * k)
            for k, (color, alpha) in enumerate(colors)
        ]

    def fire(self, level: float, time: float) -> None:
        """Set the plume to ``level`` in [0, 1]; ``time`` drives the flicker."""
        level = float(np.clip(level, 0.0, 1.0))
        flicker = 1.0 + 0.10 * math.sin(41.0 * time) + 0.06 * math.sin(73.0 * time + 1.0)
        s = np.linspace(0.0, 1.0, 12)
        for k, tongue in enumerate(self.tongues):
            tongue.set_visible(level > 0.03)
            shrink = 1.0 - k / (len(self.tongues) + 0.6)
            reach = self.length * level * flicker * shrink
            half = 0.5 * self.width * (0.55 + 0.45 * level) * shrink
            profile = half * np.sqrt(1.0 - s) * (1.0 + 0.9 * s)
            centre = self.nozzle + np.outer(s * reach, self.axis)
            side = profile[:, None] * self.normal
            tongue.set_xy(np.vstack([centre + side, (centre - side)[::-1]]))


class Trail:
    """Dotted path that grows behind a vehicle."""

    def __init__(
        self, ax: Axes, path: np.ndarray, color: str = "#ffffff", *, width: float = 2.0
    ) -> None:
        self.path = np.asarray(path, dtype=float)
        scale = unit(ax)
        (self.line,) = ax.plot(
            [],
            [],
            color=color,
            alpha=0.9,
            linewidth=width * scale,
            linestyle=(0.0, (0.05, 1.9)),
            dash_capstyle="round",
            zorder=4,
        )

    def grow(self, position: float, x: float, y: float) -> None:
        """Show the path up to sample ``position`` and end it at ``(x, y)``."""
        count = min(int(math.floor(position)) + 1, len(self.path))
        self.line.set_data(np.append(self.path[:count, 0], x), np.append(self.path[:count, 1], y))


class Comet:
    """Fading solid tail of the last ``length`` samples."""

    def __init__(
        self, ax: Axes, path: np.ndarray, color: str, *, length: int, width: float
    ) -> None:
        self.path = np.asarray(path, dtype=float)
        self.length = max(2, length)
        self.rgb = to_rgb(color)
        self.width = width * unit(ax)
        self.lines = LineCollection([], capstyle="round", zorder=3.5)
        ax.add_collection(self.lines, autolim=False)

    def grow(self, position: float, x: float, y: float) -> None:
        """Draw the tail that ends at ``(x, y)`` after sample ``position``."""
        last = min(int(math.floor(position)) + 1, len(self.path))
        first = max(0, last - self.length)
        points = np.vstack([self.path[first:last], [x, y]])
        if len(points) > 41:
            points = points[np.linspace(0, len(points) - 1, 41).round().astype(int)]
        fade = np.linspace(0.0, 1.0, max(len(points) - 1, 1))
        self.lines.set_segments(list(np.stack([points[:-1], points[1:]], axis=1)))
        self.lines.set_color([(*self.rgb, 0.75 * f**1.5) for f in fade])
        self.lines.set_linewidth([self.width * (0.25 + 0.75 * f) for f in fade])


# ------------------------------------------------------------------- vehicles


INK = "#171a24"  # outline of the cartoon bodies


def bathyscaphe(
    ax: Axes, *, size: float = 1.0
) -> tuple[Sprite, Callable[[float, float, float], None]]:
    """Round underwater vehicle with its two thrust arrows, as drawn in the CALF papers.

    Returns the sprite and ``thrust(main, lateral, time)``, both levels in ``[-1, 1]``:
    the red arrow is the main thrust along the body axis, the blue one the lateral thrust.
    """
    sprite = Sprite(ax, zorder=7.0)
    s = size
    line = {"edgecolor": INK, "linewidth": outline(ax, 0.26 * s)}
    water = (("#ffffff", 0.30), ("#c9f4ff", 0.55), ("#ffffff", 0.85))
    aft = Jet(sprite, (-0.29 * s, 0.0), math.pi, 0.17 * s, 0.50 * s, water)
    left = Jet(sprite, (0.0, 0.29 * s), math.pi / 2, 0.10 * s, 0.32 * s, water)
    right = Jet(sprite, (0.0, -0.29 * s), -math.pi / 2, 0.10 * s, 0.32 * s, water)
    for angle in (math.pi, math.pi / 2, -math.pi / 2):
        turn = np.array([[math.cos(angle), math.sin(angle)], [-math.sin(angle), math.cos(angle)]])
        pod = np.array([[0.17, -0.06], [0.30, -0.09], [0.30, 0.09], [0.17, 0.06]]) * s
        sprite.shape(pod @ turn, "#ffc91f", 1, **line)
    sprite.add(Circle((0.0, 0.0), 0.22 * s, facecolor="#13b9b9", **line), 3)
    sweep = np.linspace(0.62 * math.pi, 1.38 * math.pi, 30)
    rim = np.column_stack([np.cos(sweep), np.sin(sweep)])
    sprite.shape(np.vstack([0.20 * rim, (0.17 * rim + [0.05, 0.0])[::-1]]) * s, "#0b8f96", 4)
    sprite.add(Circle((0.05 * s, 0.0), 0.115 * s, facecolor="#ffffff", **line), 5)
    sprite.add(Circle((0.05 * s, 0.0), 0.080 * s, facecolor="#1d4f8f", lw=0), 6)
    sprite.add(Circle((0.08 * s, 0.028 * s), 0.026 * s, facecolor="#ffffff", lw=0), 7)
    arrows = [
        sprite.shape(np.zeros((3, 2)), color, 9, edgecolor=INK, linewidth=0.9 * sprite.unit)
        for color in ("#ff3b3b", "#3d5bff")
    ]
    shape = np.array(
        [
            [0.0, 0.024],
            [0.68, 0.024],
            [0.68, 0.075],
            [1.0, 0.0],
            [0.68, -0.075],
            [0.68, -0.024],
            [0.0, -0.024],
        ]
    )

    def thrust(main: float, lateral: float, time: float) -> None:
        aft.fire(main, time)
        left.fire(-lateral, time)
        right.fire(lateral, time)
        for arrow, level, axis in zip(
            arrows, (main, lateral), ((1.0, 0.0), (0.0, 1.0)), strict=True
        ):
            reach = math.copysign(0.26 + 0.40 * abs(level), level) * s
            along, side = np.array(axis), np.array([-axis[1], axis[0]])
            arrow.set_visible(abs(level) > 0.08)
            arrow.set_xy(np.outer(shape[:, 0] * reach, along) + np.outer(shape[:, 1] * s, side))

    return sprite, thrust


def moon_lander(ax: Axes) -> tuple[Sprite, Jet, Jet, Jet, Jet]:
    """Lunar lander with supports at ``(-1, -1)`` and ``(1, -1)``.

    Returns the sprite, the main engine, the top jet and the two side jets that
    push the body to the left and to the right.
    """
    sprite = Sprite(ax, zorder=7.0)
    u = sprite.unit
    fire = (("#ff5a1f", 0.55), ("#ff9d2e", 0.85), ("#ffe37a", 0.95), ("#ffffff", 1.0))
    gas = (("#ffffff", 0.35), ("#dff1ff", 0.8))
    main = Jet(sprite, (0.0, -0.66), -math.pi / 2, 0.52, 2.3, fire)
    top = Jet(sprite, (0.0, 0.70), math.pi / 2, 0.24, 1.0, gas)
    from_right = Jet(sprite, (0.56, 0.30), 0.0, 0.22, 1.0, gas)
    from_left = Jet(sprite, (-0.56, 0.30), math.pi, 0.22, 1.0, gas)
    edge = {"edgecolor": "#3a3f4d", "linewidth": 0.7 * u}
    for side in (1.0, -1.0):
        for a, b, w in (
            ((0.60, 0.00), (1.00, -0.97), 0.045),
            ((0.52, -0.40), (0.84, -0.60), 0.032),
        ):
            p, q = np.array(a), np.array(b)
            n = np.array([-(q - p)[1], (q - p)[0]]) / np.linalg.norm(q - p) * w
            quad = np.array([p + n, q + n, q - n, p - n]) * [side, 1.0]
            sprite.shape(quad, "#c8cedb", 0, **edge)
        sprite.add(Ellipse((side, -0.985), 0.44, 0.13, facecolor="#e8ecf5", **edge), 1)
    sprite.shape(
        [[-0.17, -0.38], [0.17, -0.38], [0.31, -0.70], [-0.31, -0.70]], "#5a6172", 1, **edge
    )
    gold = ["#d98e12", "#f6bd32", "#ffdc6b", "#f3b327", "#c97f0d"]
    xs = np.linspace(-0.68, 0.68, 6)
    for k, color in enumerate(gold):
        a, b = xs[k], xs[k + 1]
        sprite.shape(
            [[a * 0.92, -0.42], [b * 0.92, -0.42], [b, -0.30], [b, 0.02], [a, 0.02], [a, -0.30]],
            color,
            2,
        )
    sprite.shape(
        [
            [-0.626, -0.42],
            [0.626, -0.42],
            [0.68, -0.30],
            [0.68, 0.02],
            [-0.68, 0.02],
            [-0.68, -0.30],
        ],
        "none",
        3,
        **edge,
    )
    sprite.shape(
        [[-0.52, 0.02], [0.52, 0.02], [0.52, 0.40], [0.27, 0.68], [-0.27, 0.68], [-0.52, 0.40]],
        "#e3e8f2",
        3,
        **edge,
    )
    sprite.shape(
        [[0.12, 0.02], [0.52, 0.02], [0.52, 0.40], [0.27, 0.68], [0.12, 0.68]], "#bcc5d8", 4
    )
    for side in (1.0, -1.0):
        sprite.shape(
            np.array([[0.09, 0.50], [0.30, 0.50], [0.13, 0.30]]) * [side, 1.0], "#2a86d8", 5, **edge
        )
    sprite.shape([[-0.11, 0.02], [0.11, 0.02], [0.11, 0.24], [-0.11, 0.24]], "#8d97ad", 5, **edge)
    sprite.add(Circle((0.0, 0.76), 0.075, facecolor="#ff4d5e", lw=0), 6)
    return sprite, main, top, from_left, from_right


def _wheel(sprite: Sprite, x: float, y: float, angle: float, r: float) -> None:
    """Chunky outlined tyre with light treads, centred at ``(x, y)``."""
    turn = np.array([[math.cos(angle), math.sin(angle)], [-math.sin(angle), math.cos(angle)]])
    along = np.linspace(-math.pi / 2, math.pi / 2, 12)
    cap = np.column_stack([0.36 + 0.24 * np.cos(along), 0.24 * np.sin(along)])
    line = {"edgecolor": INK, "linewidth": 0.8 * outline(sprite.ax, r)}
    sprite.shape((np.vstack([cap, -cap]) * r) @ turn + [x, y], "#3b4152", 1, **line)
    for k in (-0.36, -0.12, 0.12, 0.36):
        tread = np.array([[-0.04, -0.17], [0.04, -0.17], [0.04, 0.17], [-0.04, 0.17]]) + [k, 0.0]
        sprite.shape((tread * r) @ turn + [x, y], "#8a92a8", 2)


class CartoonRobot(Sprite):
    """Round robot with big eyes; :meth:`look` turns the pupils."""

    def __init__(self, ax: Axes, color: str, size: float, wheels: Sequence[float]) -> None:
        super().__init__(ax, zorder=7.0)
        r = self.size = size
        line = {"edgecolor": INK, "linewidth": outline(ax, r)}
        self.add(Circle((0.0, 0.0), 1.12 * r, facecolor=INK, alpha=0.16, lw=0), 0)
        for angle in wheels:
            x, y = 0.80 * r * math.cos(angle), 0.80 * r * math.sin(angle)
            _wheel(self, x, y, angle + math.pi / 2, r)
        self.add(Circle((0.0, 0.0), 0.80 * r, facecolor=color, **line), 3)
        sweep = np.linspace(0.60 * math.pi, 1.40 * math.pi, 30)
        rim = np.column_stack([np.cos(sweep), np.sin(sweep)])
        shade = np.vstack([0.76 * rim, (0.66 * rim + [0.16, 0.0])[::-1]]) * r
        self.shape(shade, INK, 4, alpha=0.20)
        self.shape(
            np.array([[-0.66, -0.03], [-0.30, -0.03], [-0.30, 0.03], [-0.66, 0.03]]) * r, INK, 5
        )
        self.add(Circle((-0.66 * r, 0.0), 0.11 * r, facecolor="#ffe14d", **line), 6)
        for side in (1.0, -1.0):
            blush = Ellipse(
                (0.02 * r, side * 0.56 * r),
                0.26 * r,
                0.14 * r,
                facecolor="#ffffff",
                alpha=0.45,
                lw=0,
            )
            self.add(blush, 6)
        self.eyes = [np.array([0.27 * r, side * 0.29 * r]) for side in (1.0, -1.0)]
        for x, y in self.eyes:
            self.add(Circle((x, y), 0.29 * r, facecolor="#ffffff", **line), 7)
        self.pupils = [
            self.add(Circle(tuple(eye), 0.145 * r, facecolor=INK, lw=0), 8) for eye in self.eyes
        ]
        self.sparks = [
            self.add(Circle(tuple(eye), 0.05 * r, facecolor="#ffffff", lw=0), 9)
            for eye in self.eyes
        ]
        self.look(1.0, 0.0)

    def look(self, dx: float, dy: float) -> None:
        """Point the pupils along ``(dx, dy)`` in body coordinates."""
        aim = np.array([dx, dy]) / max(math.hypot(dx, dy), 1e-9) * 0.10 * self.size
        for eye, pupil, spark in zip(self.eyes, self.pupils, self.sparks, strict=True):
            pupil.set_center(tuple(eye + aim))
            spark.set_center(tuple(eye + aim + 0.05 * self.size))


def rover(ax: Axes, color: str = "#ff8a2a", *, size: float) -> CartoonRobot:
    """Differential-drive robot seen from above; it faces along the x axis of the body."""
    return CartoonRobot(ax, color, size, (math.pi / 2, -math.pi / 2))


def omni_rover(ax: Axes, color: str = "#8b5cf6", *, size: float) -> CartoonRobot:
    """Holonomic robot with three wheels at 120 degrees, seen from above."""
    return CartoonRobot(ax, color, size, tuple(math.pi + 2.0 * math.pi * k / 3.0 for k in range(3)))


# -------------------------------------------------------------------- places


def floor(ax: Axes, *, step: float) -> None:
    """Bright chequered floor with tiles of side ``step`` over the current limits."""
    xlim, ylim = ax.get_xlim(), ax.get_ylim()
    ax.set_facecolor("#dff3ff")
    for i in range(math.floor(xlim[0] / step), math.ceil(xlim[1] / step)):
        for j in range(math.floor(ylim[0] / step), math.ceil(ylim[1] / step)):
            if (i + j) % 2:
                tile = Rectangle(
                    (i * step, j * step), step, step, facecolor="#c5e6fb", lw=0, zorder=-9
                )
                ax.add_patch(tile)
    view(ax, xlim, ylim)


def arena(
    ax: Axes,
    xs: tuple[float, float],
    ys: tuple[float, float],
    wall: float,
    door: tuple[float, float],
) -> None:
    """Bevelled walls around the rectangle ``xs`` by ``ys`` with a door in the left wall."""
    (x0, x1), (y0, y1) = xs, ys
    a0, a1, b0, b1 = x0 - wall, x1 + wall, y0 - wall, y1 + wall
    rim = 0.22 * wall
    ax.add_patch(
        Rectangle(
            (a0 - rim, b0 - rim),
            a1 - a0 + 2 * rim,
            b1 - b0 + 2 * rim,
            fill=False,
            edgecolor="#f6f8fb",
            linewidth=5.0 * unit(ax),
            zorder=0.8,
        )
    )
    for points, color in (
        ([(a0, b0), (x0, y0), (x0, y1), (a0, b1)], "#5673d6"),
        ([(a1, b0), (x1, y0), (x1, y1), (a1, b1)], "#3f59b8"),
        ([(a0, b1), (x0, y1), (x1, y1), (a1, b1)], "#7892ec"),
        ([(a0, b0), (x0, y0), (x1, y0), (a1, b0)], "#4a66c8"),
    ):
        ax.add_patch(Polygon(points, closed=True, facecolor=color, lw=0, zorder=1))
    ax.add_patch(
        Rectangle(
            (x0, y0),
            x1 - x0,
            y1 - y0,
            fill=False,
            edgecolor="#171a24",
            linewidth=1.6 * unit(ax),
            zorder=1.1,
        )
    )
    low, high = door
    lean = 0.14 * (high - low)
    ax.add_patch(
        Polygon(
            [(x0, low), (x0, high), (x0 - 0.5 * wall, high + lean), (x0 - 0.5 * wall, low - lean)],
            closed=True,
            facecolor="#000000",
            lw=0,
            zorder=1.2,
        )
    )


def ball(ax: Axes) -> Sprite:
    """Orange ball of unit radius with a highlight and a shadow."""
    sprite = Sprite(ax, zorder=5.0)
    sprite.add(Circle((0.13, -0.13), 1.0, facecolor="#5b606c", alpha=0.6, lw=0), 0)
    sprite.add(Circle((0.0, 0.0), 1.0, facecolor="#8a4b0c", lw=0), 1)
    sprite.add(Circle((0.0, 0.0), 0.93, facecolor="#ef8a28", lw=0), 2)
    sprite.add(Circle((-0.27, 0.27), 0.32, facecolor="#ffd9a0", lw=0), 3)
    return sprite


def beacon(ax: Axes, x: float, y: float, radius: float, color: str = "#12c987") -> None:
    """Glowing disc that marks a goal set."""
    glow(ax, x, y, 2.3 * radius, color, strength=0.6, zorder=1.3)
    ax.add_patch(
        Circle(
            (x, y),
            radius,
            facecolor=to_rgba(color, 0.4),
            edgecolor=color,
            linewidth=1.8 * unit(ax),
            zorder=1.5,
        )
    )


Pose = Callable[[float, float, float], None]


def swing(ax: Axes, angles: np.ndarray, dt: float, *, goal: float | None = None) -> Pose:
    """Pendulum on a stand; ``angles`` are measured clockwise from the upright position.

    Returns ``show(angle, position, torque)`` with the fractional sample ``position``
    of the tail and the ``torque`` as a share of its bound.  ``goal`` is the half
    angle of the goal sector around the upright position.
    """
    view(ax, (-1.4, 1.4), (-1.4, 1.4))
    backdrop(ax, ((0.0, "#ff9f68"), (0.28, "#f2607a"), (0.62, "#7b2d86"), (1.0, "#251250")))
    u = unit(ax)
    if goal is not None:
        for grow, alpha in ((14.0, 0.10), (7.0, 0.16), (0.0, 0.75)):
            half = math.degrees(goal) + grow
            sector = Wedge(
                (0, 0), 1.30, 90 - half, 90 + half, facecolor="#3dffb5", alpha=alpha, lw=0
            )
            ax.add_patch(sector)
    for radius, alpha in ((1.0, 0.35), (0.5, 0.15)):
        ax.add_patch(
            Circle((0, 0), radius, fill=False, edgecolor="#ffffff", alpha=alpha, lw=0.8 * u)
        )
    stand = [(-0.05, 0.0), (0.05, 0.0), (0.20, -1.4), (-0.20, -1.4)]
    ax.add_patch(Polygon(stand, closed=True, facecolor="#2a1245", alpha=0.85, lw=0, zorder=2))
    comet = Comet(
        ax,
        np.column_stack([np.sin(angles), np.cos(angles)]),
        "#fff3b0",
        length=round(0.45 / dt),
        width=9.0,
    )
    (arc,) = ax.plot([], [], color="#ffe14d", linewidth=4.0 * u, solid_capstyle="butt", zorder=6.2)
    head = Polygon(np.zeros((3, 2)), closed=True, facecolor="#ffe14d", lw=0, zorder=6.2)
    ax.add_patch(head)
    arm = Sprite(ax, zorder=6.0)
    arm.shape([[-0.035, 0], [0.035, 0], [0.026, 1], [-0.026, 1]], "#f4f6ff", 0)
    arm.shape([[0.0, 0], [0.035, 0], [0.026, 1], [0.0, 1]], "#b9c2e6", 1)
    arm.add(Circle((0, 1), 0.165, facecolor="#0d2b52", lw=0), 2)
    arm.add(Circle((0, 1), 0.145, facecolor="#1ec8ff", lw=0), 3)
    shine = Circle((0, 0), 0.05, facecolor="#ffffff", alpha=0.9, lw=0, zorder=6.1)
    ax.add_patch(shine)
    ax.add_patch(Circle((0, 0), 0.10, facecolor="#0d1a36", lw=0, zorder=6.4))
    ax.add_patch(Circle((0, 0), 0.05, facecolor="#cfd8f5", lw=0, zorder=6.5))

    def show(angle: float, position: float, torque: float) -> None:
        x, y = math.sin(angle), math.cos(angle)
        arm.place(0.0, 0.0, -angle)
        shine.center = (x - 0.05, y + 0.055)
        comet.grow(position, x, y)
        shown = abs(torque) > 0.06
        arc.set_visible(shown)
        head.set_visible(shown)
        if shown:
            sweep = np.linspace(0.0, 2.4 * torque, 40)
            arc.set_data(0.30 * np.sin(sweep), 0.30 * np.cos(sweep))
            end, sign = float(sweep[-1]), math.copysign(1.0, torque)
            radial = np.array([math.sin(end), math.cos(end)])
            along = np.array([math.cos(end), -math.sin(end)]) * sign
            head.set_xy([0.40 * radial, 0.20 * radial, 0.30 * radial + 0.17 * along])

    return show


def ocean(
    ax: Axes, *, surface: float, zone: tuple[float, float, float], hole: float, text_size: float
) -> Callable[[float], None]:
    """Sea with a boat over the opening ``|x| <= hole`` at height ``surface``.

    ``zone = (a, b, c)`` is the contaminated set ``x / a^2 + (y - c)^2 / b^2 <= 1``.
    Returns ``animate(time)`` that moves the waves, the boat and the bubbles.
    """
    semimajor, semiminor, middle = zone
    top_y = surface
    view(ax, (-2.55, 2.55), (-0.32, 4.78))
    backdrop(
        ax,
        (
            (0.0, "#0a2472"),
            (0.35, "#0f52ba"),
            (0.70, "#1c93dc"),
            (0.86, "#5fd3ee"),
            (1.0, "#5fd3ee"),
        ),
    )
    u = unit(ax)
    left, right = ax.get_xlim()
    for x, spread in ((-1.7, 0.55), (-0.2, 0.75), (1.5, 0.6)):
        for k in range(3):
            width = spread * (1.0 - 0.28 * k)
            ray = [
                (x - 0.12, top_y),
                (x + 0.12, top_y),
                (x + 0.75 + width, 0.0),
                (x + 0.75 - width, 0.0),
            ]
            ax.add_patch(
                Polygon(ray, closed=True, facecolor="#ffffff", alpha=0.035, lw=0, zorder=0)
            )
    # the contaminated zone of the model: x / a^2 + (y - middle)^2 / b^2 <= 1
    for k, share in enumerate(np.linspace(1.0, 0.05, 12)):
        ys = np.linspace(middle - 1.6, middle + 1.6, 80)
        tip = semimajor**2 * (1.0 - (ys - middle) ** 2 / semiminor**2) - 1.9 * (1.0 - share)
        inside = tip > left
        ax.fill_betweenx(
            ys[inside], left, tip[inside], color="#2ee65c", alpha=0.10 + 0.012 * k, lw=0, zorder=1
        )
    ys = np.linspace(0.0, top_y, 200)
    edge = semimajor**2 * (1.0 - (ys - middle) ** 2 / semiminor**2)
    ax.plot(
        edge[edge > left],
        ys[edge > left],
        color="#b6ff7a",
        linewidth=1.4 * u,
        dashes=(4, 2.5),
        zorder=1.5,
    )
    caption(ax, -1.42, middle, "contaminated\nzone", text_size)
    rng = np.random.default_rng(7)
    spores = np.column_stack(
        [rng.uniform(-2.5, 0.55, 46), rng.uniform(-1, 1, 46), rng.uniform(5, 30, 46)]
    )
    reach = semiminor * np.sqrt(np.clip(1.0 - spores[:, 0] / semimajor**2, 0.0, None))
    cloud = ax.scatter(
        *spores[:, :2].T, s=spores[:, 2] * u**2, color="#a4ff8a", alpha=0.75, lw=0, zorder=1.6
    )
    fizz = np.column_stack(
        [rng.uniform(left, right, 26), rng.uniform(0, top_y, 26), rng.uniform(1, 9, 26)]
    )
    bubbles = ax.scatter(
        *fizz[:, :2].T, s=fizz[:, 2] * u**2, color="#ffffff", alpha=0.45, lw=0, zorder=2
    )
    xs = np.linspace(left, right, 80)
    ax.fill_between(xs, -0.4, -0.10 + 0.05 * np.sin(2.2 * xs + 1), color="#f1cf8e", lw=0, zorder=2)
    ax.fill_between(xs, -0.4, -0.20 + 0.04 * np.sin(3.1 * xs), color="#d9ab61", lw=0, zorder=2.1)
    weeds = []
    for x, tall, color in (
        (-2.2, 0.55, "#19b37a"),
        (-2.02, 0.4, "#0f8f63"),
        (1.75, 0.5, "#19b37a"),
        (2.0, 0.7, "#0f8f63"),
        (2.2, 0.42, "#19b37a"),
    ):
        (weed,) = ax.plot(
            [], [], color=color, linewidth=4.0 * u, solid_capstyle="round", zorder=1.9
        )
        weeds.append((x, tall, weed))
    sky = Polygon(np.zeros((3, 2)), closed=True, facecolor="#fdf3dc", lw=0, zorder=2.5)
    ax.add_patch(sky)
    glow(ax, 1.9, 4.62, 0.5, "#ffb52e", strength=0.6, zorder=2.6)
    ax.add_patch(Circle((1.9, 4.62), 0.17, facecolor="#ffb52e", lw=0, zorder=2.7))
    (foam,) = ax.plot([], [], color="#ffffff", linewidth=2.6 * u, zorder=5.0)
    ax.plot(
        [-hole, hole],
        [top_y - 0.02] * 2,
        color="#3dffb5",
        lw=5.0 * u,
        solid_capstyle="butt",
        zorder=5.2,
    )
    boat = Sprite(ax, zorder=4.8)
    boat.shape([[-0.42, 0.14], [0.42, 0.14], [0.30, -0.07], [-0.30, -0.07]], "#b5482a", 1)
    boat.shape([[-0.42, 0.14], [0.42, 0.14], [0.39, 0.08], [-0.39, 0.08]], "#ffffff", 2)
    boat.shape([[-0.02, 0.14], [0.02, 0.14], [0.02, 0.62], [-0.02, 0.62]], "#5a3a22", 1)
    flag = boat.shape(np.zeros((3, 2)), "#ff7a1a", 3)

    def animate(time: float) -> None:
        wave = top_y + 0.05 * np.sin(2.6 * xs + 1.4 * time) + 0.025 * np.sin(5.2 * xs - 2.0 * time)
        sky.set_xy([(left, 4.9), *zip(xs, wave, strict=True), (right, 4.9)])
        foam.set_data(xs, wave)
        boat.place(0.0, float(np.interp(0.0, xs, wave)) + 0.05, 0.05 * math.sin(1.4 * time))
        fx = np.linspace(0.02, 0.32, 10)
        ripple = 0.025 * np.sin(18.0 * fx - 5.0 * time) * (fx / 0.32)
        flag.set_xy(
            np.vstack(
                [np.column_stack([fx, 0.61 + ripple]), np.column_stack([fx, 0.43 + ripple])[::-1]]
            )
        )
        drift = spores[:, 1] + 0.08 * np.sin(0.9 * time + 7.0 * spores[:, 0])
        cloud.set_offsets(
            np.column_stack([spores[:, 0], middle + 0.92 * reach * np.clip(drift, -1, 1)])
        )
        rise = (fizz[:, 1] + 0.22 * time) % (top_y - 0.15)
        bubbles.set_offsets(np.column_stack([fizz[:, 0] + 0.04 * np.sin(3 * rise), rise]))
        for root, tall, weed in weeds:
            h = np.linspace(0.0, 1.0, 12)
            weed.set_data(root + 0.09 * h * np.sin(5.0 * h + 1.2 * time + root), -0.12 + tall * h)

    return animate
