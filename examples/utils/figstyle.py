"""Shared figure style of the Regelum examples.

Every example draws through this module, so the figures of the documentation and
of the paper share one palette, one typeface and one visual grammar:

* series colours come from a fixed categorical order (:attr:`Theme.series`);
* a phase that a guard selects has a colour, and this colour is the same in the
  phase graph (:func:`phase_graph`), in the ribbon that shows which branch ran in
  every tick (:func:`phase_ribbon`) and in the bands behind the signals
  (:func:`phase_bands`);
* the phase graph is drawn from the compiled system, so the picture and the model
  are the same object.

A figure is a function that builds and returns a ``Figure``.  :func:`save` calls
it once per theme and writes a light and a dark file::

    def draw() -> Figure:
        fig, ax = figstyle.figure(7.2, 2.6)
        ax.plot(t, y, color=figstyle.theme().series[0])
        figstyle.title(ax, "Tank level", "metres over the run")
        return fig

    figstyle.save(draw, "docs/assets/examples/tank/level.svg")

``matplotlib`` is the only dependency.
"""

from __future__ import annotations

import logging
import re
import weakref
from collections.abc import Callable, Iterable, Iterator, Mapping, Sequence
from contextlib import contextmanager
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.collections import LineCollection
from matplotlib.colors import to_rgb
from matplotlib.font_manager import FontProperties
from matplotlib.patches import Circle, FancyArrowPatch, FancyBboxPatch, Patch, Polygon
from matplotlib.path import Path as MplPath
from matplotlib.textpath import TextPath

if TYPE_CHECKING:
    from matplotlib.axes import Axes
    from matplotlib.figure import Figure, SubFigure
    from matplotlib.legend import Legend

    import regelum as rg

__all__ = [
    "DARK",
    "LIGHT",
    "Board",
    "Theme",
    "end_label",
    "figure",
    "graph_figure",
    "highlight",
    "legend",
    "phase_bands",
    "phase_graph",
    "phase_graph_size",
    "phase_ribbon",
    "plane",
    "reference_line",
    "ring",
    "robot",
    "runs",
    "save_graph",
    "save",
    "share_bars",
    "storyboard",
    "theme",
    "tint",
    "title",
    "trajectory",
    "trim_yticks",
    "use",
]

FONT_FAMILY = ["IBM Plex Sans", "Inter", "Helvetica Neue", "Arial", "DejaVu Sans"]


@dataclass(frozen=True)
class Theme:
    """Colours of one rendering mode."""

    name: str
    surface: str
    """Background of the figure and of label plates."""
    panel: str
    """Fill of neutral boxes."""
    ink: str
    """Primary text."""
    ink2: str
    """Secondary text: ticks, axis titles, legends, edges of the phase graph."""
    grid: str
    axis: str
    series: tuple[str, ...]
    """Categorical colours in their fixed order."""
    good: str
    warning: str
    serious: str
    critical: str


LIGHT = Theme(
    name="light",
    surface="#ffffff",
    panel="#f5f6f8",
    ink="#191919",
    ink2="#666666",
    grid="#e7e7e7",
    axis="#c2c2c2",
    series=(
        "#257de0",
        "#f47230",
        "#00b894",
        "#f2a600",
        "#ee7fac",
        "#008a17",
        "#6a4ce2",
        "#ec4647",
    ),
    good="#0aac23",
    warning="#fbb315",
    serious="#f18a59",
    critical="#dc3c3d",
)

DARK = Theme(
    name="dark",
    surface="#1e2129",
    panel="#282c36",
    ink="#efefef",
    ink2="#a3a6ad",
    grid="#31353f",
    axis="#4b505c",
    series=(
        "#338ced",
        "#e76624",
        "#00a888",
        "#d28e05",
        "#e24d8b",
        "#0aac23",
        "#9887ef",
        "#eb6263",
    ),
    good="#0aac23",
    warning="#fbb315",
    serious="#f18a59",
    critical="#dc3c3d",
)

_THEMES = {"light": LIGHT, "dark": DARK}
_active: list[Theme] = [LIGHT]


def theme() -> Theme:
    """The theme in effect."""
    return _active[-1]


def _rc(th: Theme) -> dict[str, Any]:
    return {
        "svg.hashsalt": "regelum",  # stable element ids: a rerun writes the same file
        "font.family": "sans-serif",
        "font.sans-serif": FONT_FAMILY,
        "font.size": 8.5,
        "mathtext.default": "regular",
        "text.color": th.ink,
        "figure.facecolor": th.surface,
        "figure.dpi": 110,
        "savefig.facecolor": th.surface,
        "savefig.dpi": 220,
        "svg.fonttype": "path",
        "pdf.fonttype": 42,
        "axes.facecolor": th.surface,
        "axes.edgecolor": th.axis,
        "axes.linewidth": 0.8,
        "axes.labelcolor": th.ink2,
        "axes.labelsize": 8.5,
        "axes.titlesize": 9.5,
        "axes.titleweight": "semibold",
        "axes.titlelocation": "left",
        "axes.titlecolor": th.ink,
        "axes.titlepad": 8.0,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.spines.left": False,
        "axes.grid": True,
        "axes.grid.axis": "y",
        "axes.axisbelow": True,
        "axes.prop_cycle": mpl.cycler(color=list(th.series)),
        "axes.xmargin": 0.0,
        "grid.color": th.grid,
        "grid.linewidth": 0.7,
        "grid.linestyle": "-",
        "xtick.color": th.ink2,
        "ytick.color": th.ink2,
        "xtick.labelsize": 8.0,
        "ytick.labelsize": 8.0,
        "xtick.major.size": 3.0,
        "xtick.major.width": 0.8,
        "ytick.major.size": 0.0,
        "ytick.major.pad": 4.0,
        "lines.linewidth": 1.5,
        "lines.solid_capstyle": "round",
        "lines.solid_joinstyle": "round",
        "lines.markersize": 5.0,
        "patch.linewidth": 0.0,
        "legend.frameon": False,
        "legend.fontsize": 8.0,
        "legend.labelcolor": th.ink2,
        "legend.handlelength": 1.5,
        "legend.handletextpad": 0.5,
        "legend.columnspacing": 1.3,
        "legend.borderaxespad": 0.0,
        "legend.borderpad": 0.0,
        "image.cmap": "Blues",
    }


@contextmanager
def use(name: str | Theme = "light") -> Iterator[Theme]:
    """Draw with the given theme inside the ``with`` block."""
    th = name if isinstance(name, Theme) else _THEMES[name]
    fonts = logging.getLogger("matplotlib.font_manager")
    level = fonts.level
    fonts.setLevel(logging.ERROR)  # the fallback fonts of FONT_FAMILY are optional
    _active.append(th)
    try:
        with mpl.rc_context(_rc(th)):
            yield th
    finally:
        _active.pop()
        fonts.setLevel(level)


# No creation date in the files, so that a rerun of an example reproduces them byte for byte.
_STABLE_METADATA: dict[str, dict[str, Any]] = {
    ".svg": {"Date": None},
    ".pdf": {"CreationDate": None, "ModDate": None},
}


_CLIP_ID = re.compile(r'<clipPath id="([^"]+)"')


def _stable_clip_ids(svg: Path) -> None:
    """Rename the clip paths of ``svg`` to ``clip0``, ``clip1``, ... in order of appearance.

    Matplotlib derives the id of a non-rectangular clip path from a memory address,
    so two runs of one script would otherwise write different files.
    """
    text = svg.read_text(encoding="utf-8")
    for index, old in enumerate(dict.fromkeys(_CLIP_ID.findall(text))):
        text = text.replace(f'id="{old}"', f'id="clip{index}"')
        text = text.replace(f"url(#{old})", f"url(#clip{index})")
    svg.write_text(text, encoding="utf-8")


def save(
    draw: Callable[[], Figure],
    path: str | Path,
    *,
    dark: bool | None = None,
) -> list[Path]:
    """Render ``draw`` and write it to ``path``.

    The light figure goes to ``path``.  A dark twin goes to ``<stem>-dark<suffix>``
    for the screen formats (``.svg``, ``.png``); ``dark`` overrides this choice.
    The documentation shows the twin that matches the colour scheme of the reader.
    """
    path = Path(path)
    if dark is None:
        dark = path.suffix.lower() in {".svg", ".png"}
    targets = [("light", path)]
    if dark:
        targets.append(("dark", path.with_name(f"{path.stem}-dark{path.suffix}")))
    path.parent.mkdir(parents=True, exist_ok=True)
    written: list[Path] = []
    for name, target in targets:
        with use(name):
            fig = draw()
            _finalize(fig)
            fig.savefig(target, metadata=_STABLE_METADATA.get(target.suffix.lower()))
            plt.close(fig)
        if target.suffix.lower() == ".svg":
            _stable_clip_ids(target)
        written.append(target)
    return written


def figure(
    width: float = 7.2,
    height: float = 3.0,
    nrows: int = 1,
    ncols: int = 1,
    **kwargs: Any,
) -> tuple[Figure, Any]:
    """A figure with constrained layout and its axes (as ``plt.subplots`` returns them)."""
    kwargs.setdefault("layout", "constrained")
    fig, axes = plt.subplots(nrows, ncols, figsize=(width, height), **kwargs)
    engine = fig.get_layout_engine()
    if engine is not None and hasattr(engine, "set"):
        engine.set(w_pad=0.06, h_pad=0.07, hspace=0.04, wspace=0.04)
    return fig, axes


def tint(color: str, amount: float = 0.16) -> str:
    """``color`` mixed into the surface: ``0`` is the surface, ``1`` is the colour."""
    fg, bg = np.array(to_rgb(color)), np.array(to_rgb(theme().surface))
    return mpl.colors.to_hex(bg + (fg - bg) * amount)


# --------------------------------------------------------------------------- panels


def title(ax: Axes, text: str, subtitle: str | None = None, *, unit: str | None = None) -> None:
    """Left-aligned panel title.

    ``unit`` follows the title on the same line in the secondary ink and replaces
    the label of the value axis; ``subtitle`` is a secondary line under the title.
    """
    th = theme()
    if unit is not None:
        head = ax.set_title(text, pad=19.0 if subtitle else None)
        note = ax.annotate(
            unit,
            xy=(1.0, 0.0),
            xycoords=head,
            xytext=(5.0, 0.0),
            textcoords="offset points",
            ha="left",
            va="bottom",
            fontsize=8.0,
            color=th.ink2,
        )
        note.set_in_layout(False)
        if subtitle is None:
            return
    elif subtitle is None:
        ax.set_title(text)
        return
    if unit is None:
        ax.set_title(text, pad=19.0)
    line = ax.annotate(
        subtitle,
        xy=(0.0, 1.0),
        xycoords="axes fraction",
        xytext=(0.0, 7.0),
        textcoords="offset points",
        ha="left",
        va="bottom",
        fontsize=8.0,
        color=th.ink2,
    )
    line.set_in_layout(False)


def legend(
    ax: Axes,
    *,
    where: str = "above",
    handles: Sequence[Any] | None = None,
    labels: Sequence[str] | None = None,
    ncol: int | None = None,
    **kwargs: Any,
) -> Legend:
    """Frameless legend.

    ``"above"`` puts it in one row over the right end of the panel, ``"below"`` in
    one row under its left end; any other value is a Matplotlib ``loc``.
    """
    if handles is None:
        handles, found = ax.get_legend_handles_labels()
        labels = labels or found
    elif labels is None:
        labels = [handle.get_label() for handle in handles]
    if where == "above":
        kwargs.setdefault("loc", "lower right")
        kwargs.setdefault("bbox_to_anchor", (1.0, 1.0))
        kwargs.setdefault("borderaxespad", 0.55)
        ncol = ncol or len(handles)
    elif where == "below":
        kwargs.setdefault("loc", "upper left")
        kwargs.setdefault("bbox_to_anchor", (0.0, 0.0))
        kwargs.setdefault("borderaxespad", 2.3)
        ncol = ncol or len(handles)
    else:
        kwargs.setdefault("loc", where)
        kwargs.setdefault("borderaxespad", 0.6)
    return ax.legend(handles, labels, ncol=ncol or 1, **kwargs)


def reference_line(
    ax: Axes,
    value: float,
    label: str,
    *,
    orientation: str = "h",
    align: str = "right",
    above: bool = True,
) -> None:
    """Dashed threshold in the secondary ink that ends in its name."""
    th = theme()
    style = {"color": th.ink2, "linewidth": 0.9, "dashes": (5, 3.5), "zorder": 2.2}
    plate = {"facecolor": th.surface, "edgecolor": "none", "pad": 1.2, "alpha": 0.85}
    if orientation == "h":
        ax.axhline(value, **style)
        x = 1.0 if align == "right" else 0.0
        ax.annotate(
            label,
            xy=(x, value),
            xycoords=("axes fraction", "data"),
            xytext=(-3.0 if align == "right" else 3.0, 2.5 if above else -2.5),
            textcoords="offset points",
            ha=align,
            va="bottom" if above else "top",
            fontsize=7.5,
            color=th.ink2,
            bbox=plate,
            zorder=4,
        )
    else:
        ax.axvline(value, **style)
        ax.annotate(
            label,
            xy=(value, 1.0),
            xycoords=("data", "axes fraction"),
            xytext=(3.0 if align == "right" else -3.0, -3.0),
            textcoords="offset points",
            ha="left" if align == "right" else "right",
            va="top",
            fontsize=7.5,
            color=th.ink2,
            bbox=plate,
            zorder=4,
        )


def end_label(
    ax: Axes,
    x: float,
    y: float,
    text: str,
    *,
    color: str | None = None,
    dx: float = 5.0,
    dy: float = 0.0,
) -> None:
    """Direct label at the end of a line, with an end dot in the series colour."""
    th = theme()
    if color is not None:
        ax.plot(
            [x],
            [y],
            marker="o",
            markersize=4.6,
            color=color,
            markeredgecolor=th.surface,
            markeredgewidth=1.2,
            zorder=5,
            clip_on=False,
        )
    ax.annotate(
        text,
        xy=(x, y),
        xytext=(dx, dy),
        textcoords="offset points",
        ha="left" if dx >= 0 else "right",
        va="center",
        fontsize=7.5,
        color=th.ink,
        annotation_clip=False,
    )


# ----------------------------------------------------------------- phases over time


def runs(labels: Sequence[Any]) -> dict[Any, list[tuple[int, int]]]:
    """Half-open index intervals ``(start, stop)`` of every label in a sequence."""
    found: dict[Any, list[tuple[int, int]]] = {}
    start = 0
    for index in range(1, len(labels) + 1):
        if index == len(labels) or labels[index] != labels[start]:
            found.setdefault(labels[start], []).append((start, index))
            start = index
    return found


def _spans(
    edges: np.ndarray, intervals: Sequence[tuple[int, int]], min_span: float
) -> list[tuple[float, float]]:
    """Data intervals of the index runs, each at least ``min_span`` of the axis wide."""
    least = min_span * float(edges[-1] - edges[0])
    spans = []
    for start, stop in intervals:
        low, high = float(edges[start]), float(edges[stop])
        if high - low < least:
            middle = (low + high) / 2.0
            low, high = middle - least / 2.0, middle + least / 2.0
        spans.append((low, high))
    return spans


def _edges(x: Sequence[float]) -> np.ndarray:
    values = np.asarray(x, dtype=float)
    if len(values) == 1:
        return np.array([values[0] - 0.5, values[0] + 0.5])
    mid = (values[1:] + values[:-1]) / 2.0
    return np.concatenate([[values[0] - (mid[0] - values[0])], mid, [2 * values[-1] - mid[-1]]])


def phase_bands(
    axes: Axes | Iterable[Axes],
    x: Sequence[float],
    labels: Sequence[Any],
    colors: Mapping[Any, str],
    *,
    amount: float = 0.13,
    min_span: float = 0.0,
) -> None:
    """Shade, behind the data, the ticks in which each coloured branch ran.

    ``min_span`` is the least width of a band as a fraction of the axis, so a
    branch that runs for a single tick stays visible.
    """
    edges = _edges(x)
    targets = [axes] if hasattr(axes, "axvspan") else list(axes)  # type: ignore[arg-type]
    for label, intervals in runs(labels).items():
        if label not in colors:
            continue
        shade = tint(colors[label], amount)
        for ax in targets:
            for low, high in _spans(edges, intervals, min_span):
                ax.axvspan(low, high, color=shade, linewidth=0, zorder=0.5)


def phase_ribbon(
    ax: Axes,
    x: Sequence[float],
    labels: Sequence[Any],
    colors: Mapping[Any, str],
    *,
    label: str = "branch",
    min_span: float = 0.0,
) -> list[Patch]:
    """Fill a thin axes with one coloured cell per tick: the branch the guards chose.

    ``min_span`` is the least width of a cell as a fraction of the axis.  Returns
    one legend handle per colour, in the order of ``colors``.
    """
    th = theme()
    edges = _edges(x)
    ax.set_ylim(0.0, 1.0)
    ax.set_yticks([])
    ax.grid(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_visible(False)
    ax.tick_params(axis="x", length=0, labelbottom=False)
    ax.axhspan(0.0, 1.0, color=th.panel, linewidth=0, zorder=0.2)
    present = runs(labels)
    for name, color in colors.items():
        for low, high in _spans(edges, present.get(name, []), min_span):
            ax.axvspan(low, high, color=color, linewidth=0, zorder=1)
    ax.set_ylabel(
        label, rotation=0, ha="right", va="center", labelpad=6.0, fontsize=7.5, color=th.ink2
    )
    return [Patch(facecolor=color, label=str(name)) for name, color in colors.items()]


def share_bars(
    ax: Axes,
    rows: Sequence[tuple[str, Sequence[float]]],
    names: Sequence[str],
    colors: Sequence[str],
    *,
    dark_text: Sequence[bool] | None = None,
) -> list[Patch]:
    """Rows of segmented bars: every row is one whole split into the same parts.

    ``rows`` holds ``(label, values)``; a part prints its share when the text fits.
    Returns the legend handles of the parts.
    """
    th = theme()
    dark_text = dark_text or [False] * len(names)
    ax.set_xlim(0.0, 1.0)
    ax.set_ylim(len(rows) - 0.5, -0.62)
    ax.axis("off")
    printed: list[tuple[Any, Any]] = []
    for index, (label, values) in enumerate(rows):
        total = float(sum(values)) or 1.0
        ax.text(0.0, index - 0.27, label, ha="left", va="bottom", fontsize=8.0, color=th.ink2)
        cursor = 0.0
        for value, color, dark in zip(values, colors, dark_text, strict=True):
            share = value / total
            if share <= 0.0:
                continue
            bar = ax.barh(
                index, share, left=cursor, height=0.36,
                color=color, edgecolor=th.surface, linewidth=1.6, zorder=2,
            )[0]  # fmt: skip
            number = ax.annotate(
                f"{share:.0%}", xy=(cursor, index), xytext=(4.0, 0.0),
                textcoords="offset points", ha="left", va="center", fontsize=7.5,
                weight="semibold", color="#0b0b0b" if dark else "#ffffff", zorder=3,
            )  # fmt: skip
            printed.append((number, bar))
            cursor += share

    def fit() -> None:
        root = _root(ax.figure)
        root.draw_without_rendering()
        for number, bar in printed:
            room = bar.get_window_extent().x1 - 4.0 * root.dpi / 72.0
            number.set_visible(number.get_window_extent().x1 <= room)

    _finalizers(ax.figure).append(fit)
    return [Patch(facecolor=color, label=name) for name, color in zip(names, colors, strict=True)]


def trim_yticks(ax: Axes) -> None:
    """Keep only the y ticks inside the visible y range of ``ax``."""
    low, high = ax.get_ylim()
    ax.set_yticks([tick for tick in ax.get_yticks() if low <= tick <= high])


# ------------------------------------------------------------------------ robots


def plane(ax: Axes, text: str = "Plane", *, unit: str = "metres", margin: float = 0.1) -> None:
    """Turn ``ax`` into a top view: equal scales, a grid in both directions, a title.

    The axes keeps the room the layout gives it and widens its data limits, so a
    map fills its region whatever the shape of the paths.  Call it after drawing.
    """
    ax.set_aspect("equal", adjustable="datalim")
    ax.grid(True, axis="both")
    ax.margins(margin)
    ax.autoscale_view()
    title(ax, text, unit=unit)


def ring(
    ax: Axes,
    x: float | Sequence[float],
    y: float | Sequence[float],
    *,
    text: str | Sequence[str] | None = None,
    offset: tuple[float, float] = (6.0, 5.0),
    label: str | None = None,
) -> None:
    """Open rings that mark goals or waypoints; ``text`` is printed beside each ring."""
    th = theme()
    xs, ys = np.atleast_1d(np.asarray(x, dtype=float)), np.atleast_1d(np.asarray(y, dtype=float))
    ax.plot(
        xs,
        ys,
        marker="o",
        markersize=6.5,
        markerfacecolor=th.surface,
        markeredgecolor=th.ink,
        markeredgewidth=1.2,
        linestyle="none",
        label=label,
        zorder=7,
    )
    if text is None:
        return
    texts = [text] * len(xs) if isinstance(text, str) else list(text)
    for px, py, note in zip(xs, ys, texts, strict=True):
        ax.annotate(
            note,
            xy=(px, py),
            xytext=offset,
            textcoords="offset points",
            ha="left" if offset[0] >= 0 else "right",
            va="bottom" if offset[1] >= 0 else "top",
            fontsize=7.5,
            color=th.ink2,
            zorder=8,
        )


def trajectory(
    ax: Axes,
    x: Sequence[float],
    y: Sequence[float],
    color: str,
    *,
    linewidth: float = 1.9,
    fade: float = 0.22,
    label: str | None = None,
) -> None:
    """Path of a vehicle that grows from a pale start to the full colour at its end."""
    xs, ys = np.asarray(x, dtype=float), np.asarray(y, dtype=float)
    points = np.column_stack([xs, ys]).reshape(-1, 1, 2)
    segments = np.concatenate([points[:-1], points[1:]], axis=1)
    start, end = np.array(to_rgb(tint(color, fade))), np.array(to_rgb(color))
    ramp = np.linspace(0.0, 1.0, max(len(segments), 1))[:, None] ** 0.8
    collection = LineCollection(
        segments, colors=start + (end - start) * ramp, linewidths=linewidth, capstyle="round"
    )
    collection.set_zorder(3)
    ax.add_collection(collection)
    ax.update_datalim(np.column_stack([xs, ys]))
    ax.autoscale_view()
    if label is not None:
        ax.plot([], [], color=color, linewidth=linewidth, label=label)


def robot(
    ax: Axes,
    x: float,
    y: float,
    heading: float,
    color: str,
    *,
    size: float = 0.25,
    ghost: bool = False,
) -> None:
    """Top view of a mobile robot as a navigation arrow that points along the heading.

    ``size`` is the half-length of the arrow in data units.  A ghost is a pale
    earlier pose.
    """
    th = theme()
    shape = np.array([[1.25, 0.0], [-0.95, 0.9], [-0.45, 0.0], [-0.95, -0.9]]) * size
    cos, sin = np.cos(heading), np.sin(heading)
    points = shape @ np.array([[cos, sin], [-sin, cos]]) + np.array([x, y])
    ax.add_patch(
        Polygon(
            points,
            closed=True,
            facecolor=tint(color, 0.35) if ghost else color,
            edgecolor=th.surface,
            linewidth=0.9,
            joinstyle="round",
            zorder=4 if ghost else 6,
        )
    )


# ------------------------------------------------------------------- phase graph

_END = "⊥end"
_NAME_PT = 7.6
_NODE_PT = 6.6
_GUARD_PT = 6.6
_PAD = 0.085
_BOX_H = 0.215
_CARD_H = 0.36
_GAP = 0.125
_GAP_LABEL = 0.205
_GAP_FAN = 0.36
_GAP_FAN_LABEL = 0.47
_STACK = 0.032


def _text_width(text: str, size: float, weight: str = "normal") -> float:
    """Width of ``text`` in inches."""
    if not text:
        return 0.0
    prop = FontProperties(family=FONT_FAMILY, weight=weight)
    return float(TextPath((0, 0), text, size=size, prop=prop).get_extents().width) / 72.0


@dataclass
class _Box:
    key: str
    nodes: list[str] = field(default_factory=list)
    stacked: bool = False
    layer: int = 0
    x: float = 0.0
    y: float = 0.0
    w: float = 0.0
    h: float = _BOX_H
    card: bool = False


@dataclass
class _Edge:
    src: str
    dst: str
    label: str


@dataclass
class _Lane:
    edge: _Edge
    side: int
    x: float = 0.0


@dataclass
class _Layout:
    boxes: dict[str, _Box]
    edges: list[_Edge]
    lanes: list[_Lane]
    initial: str
    end: tuple[float, float] | None
    bounds: tuple[float, float, float, float]
    verdict_y: float | None = None

    @property
    def width(self) -> float:
        return self.bounds[1] - self.bounds[0]

    @property
    def height(self) -> float:
        return self.bounds[3] - self.bounds[2]


def _extract(
    system: rg.PhasedReactiveSystem,
    collapse: Mapping[str, Sequence[str]] | None,
    show_nodes: bool,
    edge_labels: Mapping[tuple[str, str], str] | None = None,
) -> tuple[dict[str, _Box], list[_Edge], str]:
    alias = {name: label for label, names in (collapse or {}).items() for name in names}
    schedules = system.compile_report.phase_schedules
    boxes: dict[str, _Box] = {}
    names = {phase.name for phase in system.phases}
    initial = ""
    for phase in system.phases:
        key = alias.get(phase.name, phase.name)
        box = boxes.setdefault(key, _Box(key=key, stacked=key != phase.name))
        if show_nodes:
            scheduled = schedules.get(phase.name) or [node.name for node in phase.nodes]
            box.nodes += [name for name in scheduled if name not in box.nodes]
        if phase.is_initial:
            initial = key
    for box in boxes.values():
        if len(box.nodes) > 5:  # a long schedule keeps its ends
            box.nodes = [*box.nodes[:2], "…", *box.nodes[-2:]]
    merged: dict[tuple[str, str], list[str]] = {}
    for phase in system.phases:
        src = alias.get(phase.name, phase.name)
        for transition in phase.transitions:
            target = transition.target
            name = target if isinstance(target, str) else getattr(target, "name", None)
            dst = alias.get(name, name) if name in names else _END
            if dst == src:
                continue
            label = "" if transition.kind == "goto" else str(transition.name)
            found = merged.setdefault((src, dst), [])
            if label and label not in found:
                found.append(label)
    renamed = {
        (src, _END if dst is None else dst): label
        for (src, dst), label in (edge_labels or {}).items()
    }
    edges = [
        _Edge(src, dst, renamed.get((src, dst), " / ".join(found)))
        for (src, dst), found in merged.items()
    ]
    return boxes, edges, initial or next(iter(boxes))


def _layers(boxes: dict[str, _Box], edges: list[_Edge], initial: str) -> set[tuple[str, str]]:
    """Assign longest-path layers; return the back edges."""
    out: dict[str, list[str]] = {key: [] for key in boxes}
    for edge in edges:
        if edge.dst != _END:
            out[edge.src].append(edge.dst)
    back: set[tuple[str, str]] = set()
    state: dict[str, int] = {}
    order: list[str] = []

    def visit(key: str) -> None:
        state[key] = 1
        for nxt in out[key]:
            if state.get(nxt) == 1:
                back.add((key, nxt))
            elif nxt not in state:
                visit(nxt)
        state[key] = 2
        order.append(key)

    visit(initial)
    for key in boxes:
        if key not in state:
            visit(key)
    for key in reversed(order):
        for nxt in out[key]:
            if (key, nxt) not in back:
                boxes[nxt].layer = max(boxes[nxt].layer, boxes[key].layer + 1)
    return back


def _layout(
    system: rg.PhasedReactiveSystem,
    collapse: Mapping[str, Sequence[str]] | None = None,
    show_nodes: bool = True,
    edge_labels: Mapping[tuple[str, str], str] | None = None,
    verdict: bool = True,
) -> _Layout:
    boxes, edges, initial = _extract(system, collapse, show_nodes, edge_labels)
    back = _layers(boxes, edges, initial)
    n_layers = max(box.layer for box in boxes.values()) + 1
    rows: list[list[_Box]] = [[] for _ in range(n_layers)]
    for box in boxes.values():
        rows[box.layer].append(box)

    def name_w(box: _Box) -> float:
        return _text_width(box.key, _NAME_PT, "semibold")

    def nodes_w(box: _Box) -> float:
        return _text_width(", ".join(box.nodes), _NODE_PT)

    singles = [row[0] for row in rows if len(row) == 1]
    column_w = max(
        (name_w(b) + (0.11 + nodes_w(b) if b.nodes else 0.0) + 2 * _PAD for b in singles),
        default=1.0,
    )
    for row in rows:
        if len(row) == 1:
            row[0].w, row[0].h = column_w, _BOX_H
            continue
        width = max(max(name_w(b), nodes_w(b)) for b in row) + 2 * _PAD
        total = len(row) * width + (len(row) - 1) * 0.11
        for index, box in enumerate(row):
            box.card, box.w = True, width
            box.h = _CARD_H if any(b.nodes for b in row) else _BOX_H
            box.x = -total / 2 + width / 2 + index * (width + 0.11)

    direct = [e for e in edges if e.dst != _END and boxes[e.dst].layer == boxes[e.src].layer + 1]
    y = 0.0
    for index, row in enumerate(rows):
        if index:
            previous = rows[index - 1]
            between = [e for e in direct if boxes[e.src].layer == index - 1]
            labelled = any(e.label for e in between)
            if len(row) > 1 or len(previous) > 1:
                gap = _GAP_FAN_LABEL if labelled else _GAP_FAN
            else:
                gap = _GAP_LABEL if labelled else _GAP
            if any(box.stacked for box in previous):
                gap += 2 * _STACK
            y -= previous[0].h / 2 + gap + row[0].h / 2
        for box in row:
            box.y = y

    end: tuple[float, float] | None = None
    if any(e.dst == _END for e in edges):
        last = rows[-1]
        fan = len(last) > 1
        end = (0.0, y - last[0].h / 2 - (0.30 if fan else 0.20))

    def layer_of(key: str) -> int:
        return n_layers if key == _END else boxes[key].layer

    def half_extent(layer: int) -> float:
        if layer >= n_layers:
            return 0.06
        row = rows[layer]
        return max(abs(b.x) + b.w / 2 for b in row)

    lanes: list[_Lane] = []
    skipping = [
        e for e in edges if (e.src, e.dst) in back or layer_of(e.dst) - boxes[e.src].layer != 1
    ]
    skipping.sort(key=lambda e: abs(layer_of(e.dst) - boxes[e.src].layer))
    receivers = {e.dst for e in skipping if (e.src, e.dst) not in back}
    for edge in skipping:
        side = -1 if (edge.src, edge.dst) in back or edge.src in receivers else 1
        low, high = sorted((boxes[edge.src].layer, layer_of(edge.dst)))
        reach = max(half_extent(layer) for layer in range(low, high + 1)) + 0.13
        src = boxes[edge.src]
        stub = side * src.x + src.w / 2 + max(0.17, _text_width(edge.label, _GUARD_PT) + 0.16)
        x = max(reach, stub)
        for lane in lanes:
            if lane.side != side:
                continue
            other = sorted((boxes[lane.edge.src].layer, layer_of(lane.edge.dst)))
            if low < other[1] and other[0] < high:
                x = max(x, lane.x + 0.12)
        lanes.append(_Lane(edge=edge, side=side, x=x))

    top = rows[0][0].y + rows[0][0].h / 2 + 0.2
    bottom = (end[1] - 0.07) if end else rows[-1][0].y - rows[-1][0].h / 2
    extents = [half_extent(index) for index in range(n_layers)]
    left = -max(extents + [lane.x for lane in lanes if lane.side < 0])
    right = max(extents + [lane.x for lane in lanes if lane.side > 0])
    if any(box.stacked for box in boxes.values()):
        right = max(right, max(extents) + 2 * _STACK)
    margin = 0.03
    verdict_y: float | None = None
    if verdict:
        verdict_y = bottom - 0.16
        bottom = verdict_y - 0.07
        reach = _text_width(_verdict_text(system), _GUARD_PT) / 2 + 0.1
        left, right = min(left, -reach), max(right, reach)
    bounds = (left - margin, right + margin, bottom - margin, top + margin)
    lane_edges = {id(lane.edge) for lane in lanes}
    return _Layout(
        boxes=boxes,
        edges=[e for e in edges if id(e) not in lane_edges],
        lanes=lanes,
        initial=initial,
        end=end,
        bounds=bounds,
        verdict_y=verdict_y,
    )


def _verdict_text(system: rg.PhasedReactiveSystem) -> str:
    report = system.compile_report
    counts = report.check_counts
    if report.verified:
        return f"{counts['verified']} compile checks verified"
    return f"{counts['verified']} compile checks verified, {counts['not_verified']} open"


def phase_graph_size(
    system: rg.PhasedReactiveSystem,
    *,
    collapse: Mapping[str, Sequence[str]] | None = None,
    show_nodes: bool = True,
    edge_labels: Mapping[tuple[str, str], str] | None = None,
    colors: Mapping[str, str] | None = None,
    verdict: bool = True,
) -> tuple[float, float]:
    """Natural width and height of the phase graph in inches."""
    del colors
    layout = _layout(system, collapse, show_nodes, edge_labels, verdict)
    return layout.width, layout.height


def _rounded(points: Sequence[tuple[float, float]], radius: float = 0.055) -> MplPath:
    """Polyline with rounded corners."""
    vertices: list[tuple[float, float]] = [points[0]]
    codes = [MplPath.MOVETO]
    for previous, corner, following in zip(points, points[1:], points[2:], strict=False):
        a, c, b = np.array(previous), np.array(corner), np.array(following)
        r_in = min(radius, np.linalg.norm(c - a) / 2)
        r_out = min(radius, np.linalg.norm(b - c) / 2)
        enter = c + (a - c) / max(np.linalg.norm(a - c), 1e-9) * r_in
        leave = c + (b - c) / max(np.linalg.norm(b - c), 1e-9) * r_out
        vertices += [tuple(enter), tuple(c), tuple(leave)]
        codes += [MplPath.LINETO, MplPath.CURVE3, MplPath.CURVE3]
    vertices.append(points[-1])
    codes.append(MplPath.LINETO)
    return MplPath(vertices, codes)


def phase_graph(
    ax: Axes,
    system: rg.PhasedReactiveSystem,
    *,
    colors: Mapping[str, str] | None = None,
    collapse: Mapping[str, Sequence[str]] | None = None,
    show_nodes: bool = True,
    edge_labels: Mapping[tuple[str, str], str] | None = None,
    verdict: bool = True,
) -> dict[str, Patch]:
    """Draw the phase graph of one tick of a compiled system, top to bottom.

    Every phase is a box with its name and the nodes it runs, in schedule order.
    Phases that share a layer are alternatives selected by guards and sit side by
    side; the guard names label the edges.  A transition that jumps over layers
    runs in a lane on the right, a transition back to an earlier phase in a lane
    on the left.  The filled dot is the start of the tick, the ringed dot its end.

    ``colors`` maps phase names to colours: use the colours of :func:`phase_ribbon`
    for the guarded branches.  ``collapse`` maps a label to a chain of phases that
    is drawn as one stacked box, e.g. ``{"epoch_k": ["epoch_0", ..., "epoch_9"]}``.
    ``edge_labels`` replaces the label of an edge, keyed by ``(source, target)``
    with ``None`` as the target of the edge that ends the tick.  ``verdict`` prints
    the outcome of the compile checks of the system under the graph.

    Returns the box of every phase by its name, for :func:`highlight`.
    """
    th = theme()
    colors = colors or {}
    drawn: dict[str, Patch] = {}
    layout = _layout(system, collapse, show_nodes, edge_labels, verdict)
    left, right, bottom, top = layout.bounds
    ax.set_xlim(left, right)
    ax.set_ylim(bottom, top)
    ax.set_aspect("equal")
    ax.axis("off")
    texts: list[tuple[Any, float]] = []
    strokes: list[tuple[Any, float]] = []
    arrows: list[FancyArrowPatch] = []

    def text(x: float, y: float, s: str, size: float, **kw: Any) -> None:
        texts.append((ax.text(x, y, s, fontsize=size, **kw), size))

    def arrow(path: MplPath) -> None:
        patch = FancyArrowPatch(
            path=path,
            arrowstyle="-|>,head_length=0.55,head_width=0.26",
            mutation_scale=7.5,
            linewidth=0.85,
            edgecolor=th.ink2,
            facecolor=th.ink2,
            joinstyle="round",
            capstyle="round",
            shrinkA=0,
            shrinkB=0,
            zorder=2,
        )
        ax.add_patch(patch)
        arrows.append(patch)
        strokes.append((patch, 0.85))

    def guard(x: float, y: float, s: str, **kw: Any) -> None:
        kw.setdefault("ha", "center")
        kw.setdefault("va", "center")
        text(
            x,
            y,
            s,
            _GUARD_PT,
            color=th.ink2,
            zorder=5,
            bbox={"facecolor": th.surface, "edgecolor": "none", "pad": 0.9},
            **kw,
        )

    for box in layout.boxes.values():
        color = colors.get(box.key)
        face = tint(color, 0.17) if color else th.panel
        edge = color or th.axis
        offsets = (2 * _STACK, _STACK, 0.0) if box.stacked else (0.0,)
        for offset in offsets:
            patch = FancyBboxPatch(
                (box.x - box.w / 2 + offset, box.y - box.h / 2 - offset),
                box.w,
                box.h,
                boxstyle="round,pad=0,rounding_size=0.05",
                facecolor=face,
                edgecolor=edge,
                linewidth=0.9 if color else 0.75,
                zorder=3,
            )
            ax.add_patch(patch)
            strokes.append((patch, 0.9 if color else 0.75))
            drawn[box.key] = patch
        nodes = ", ".join(box.nodes)
        if box.card:
            dy = 0.075 if nodes else 0.0
            text(
                box.x, box.y + dy, box.key, _NAME_PT,
                color=th.ink, weight="semibold", ha="center", va="center", zorder=4,
            )  # fmt: skip
            if nodes:
                text(
                    box.x, box.y - 0.085, nodes, _NODE_PT,
                    color=th.ink2, ha="center", va="center", zorder=4,
                )  # fmt: skip
        else:
            text(
                box.x - box.w / 2 + _PAD, box.y, box.key, _NAME_PT,
                color=th.ink, weight="semibold", ha="left", va="center", zorder=4,
            )  # fmt: skip
            if nodes:
                text(
                    box.x + box.w / 2 - _PAD, box.y, nodes, _NODE_PT,
                    color=th.ink2, ha="right", va="center", zorder=4,
                )  # fmt: skip

    first = layout.boxes[layout.initial]
    start_y = first.y + first.h / 2 + 0.16
    ax.add_patch(Circle((first.x, start_y), 0.036, facecolor=th.ink, zorder=3))
    arrow(MplPath([(first.x, start_y - 0.036), (first.x, first.y + first.h / 2)]))
    if layout.end is not None:
        ex, ey = layout.end
        ring = Circle((ex, ey), 0.058, facecolor=th.surface, edgecolor=th.ink, linewidth=0.9)
        ring.set_zorder(3)
        ax.add_patch(ring)
        strokes.append((ring, 0.9))
        ax.add_patch(Circle((ex, ey), 0.030, facecolor=th.ink, zorder=3.1))

    if layout.verdict_y is not None:
        label = _verdict_text(system)
        width = _text_width(label, _GUARD_PT)
        mark = th.good if system.compile_report.verified else th.warning
        ax.add_patch(Circle((-width / 2 - 0.035, layout.verdict_y), 0.026, facecolor=mark))
        text(
            -width / 2 + 0.035, layout.verdict_y, label, _GUARD_PT,
            color=th.ink2, ha="left", va="center",
        )  # fmt: skip

    for edge in layout.edges:
        src = layout.boxes[edge.src]
        x0, y0 = src.x, src.y - src.h / 2 - (2 * _STACK if src.stacked else 0.0)
        if edge.dst == _END:
            assert layout.end is not None
            x1, y1 = layout.end[0], layout.end[1] + 0.058
        else:
            dst = layout.boxes[edge.dst]
            x1, y1 = dst.x, dst.y + dst.h / 2
        if abs(x0 - x1) < 1e-6:
            arrow(MplPath([(x0, y0), (x1, y1)]))
            if edge.label:
                guard(x0 + 0.05, (y0 + y1) / 2 + 0.012, edge.label, ha="left")
            continue
        run = 0.075
        bend = (y0 - y1 - run) * 0.6
        codes = [MplPath.MOVETO, MplPath.CURVE4, MplPath.CURVE4, MplPath.CURVE4, MplPath.LINETO]
        arrow(
            MplPath(
                [(x0, y0), (x0, y0 - bend), (x1, y1 + run + bend), (x1, y1 + run), (x1, y1)],
                codes,
            )
        )
        if edge.label:
            if edge.dst != _END and layout.boxes[edge.dst].card:
                guard(x1, y1 + 0.19, edge.label)
            else:
                guard(x0, y0 - 0.19, edge.label)

    arrivals: dict[tuple[str, int], list[_Lane]] = {}
    for lane in layout.lanes:
        arrivals.setdefault((lane.edge.dst, lane.side), []).append(lane)
    for lane in layout.lanes:
        edge, side = lane.edge, lane.side
        src = layout.boxes[edge.src]
        x0, y0 = src.x + side * src.w / 2, src.y
        group = sorted(arrivals[(edge.dst, side)], key=lambda item: item.x)
        shift = ((len(group) - 1) / 2 - group.index(lane)) * 0.075
        if edge.dst == _END:
            assert layout.end is not None
            x1, y1 = layout.end[0] + side * 0.058, layout.end[1]
        else:
            dst = layout.boxes[edge.dst]
            x1, y1 = dst.x + side * dst.w / 2, dst.y + shift
        arrow(_rounded([(x0, y0), (side * lane.x, y0), (side * lane.x, y1), (x1, y1)]))
        if edge.label:
            guard(
                x0 + side * 0.06,
                y0 + 0.062,
                edge.label,
                ha="left" if side > 0 else "right",
            )

    def fit() -> None:
        root = _root(ax.figure)
        root.draw_without_rendering()
        extent = ax.get_window_extent()
        scale = min(
            extent.width / root.dpi / layout.width,
            extent.height / root.dpi / layout.height,
        )
        for artist, size in texts:
            artist.set_fontsize(size * scale)
        for artist, width in strokes:
            artist.set_linewidth(width * scale)
        for patch in arrows:
            patch.set_mutation_scale(7.5 * scale)

    _finalizers(ax.figure).append(fit)
    return drawn


_RESTING: weakref.WeakKeyDictionary[Patch, tuple[Any, Any]] = weakref.WeakKeyDictionary()


def highlight(boxes: Mapping[str, Patch], active: Iterable[str], color: str | None = None) -> None:
    """Mark the phases that run in the current frame of an animation.

    ``boxes`` is the mapping returned by :func:`phase_graph` (``Board.boxes`` of a
    :func:`storyboard`).  The boxes of the ``active`` phases take ``color``, the
    first series colour by default; every other box returns to its resting colours.
    """
    color = color or theme().series[0]
    chosen = set(active)
    for key, patch in boxes.items():
        if patch not in _RESTING:
            _RESTING[patch] = (patch.get_facecolor(), patch.get_edgecolor())
        face, edge = (tint(color, 0.3), color) if key in chosen else _RESTING[patch]
        patch.set_facecolor(face)
        patch.set_edgecolor(edge)


def _root(fig: Any) -> Any:
    while getattr(fig, "figure", fig) is not fig:
        fig = fig.figure
    return fig


def _finalizers(fig: Any) -> list[Callable[[], None]]:
    root = _root(fig)
    if not hasattr(root, "_regelum_finalizers"):
        root._regelum_finalizers = []
    return root._regelum_finalizers


def _finalize(fig: Figure) -> None:
    for fit in _finalizers(fig):
        fit()


@dataclass
class Board:
    """The regions of a :func:`storyboard`."""

    fig: Figure
    graph: Axes
    """Axes that hold the phase graph."""
    boxes: dict[str, Patch]
    """Box of every phase by its name, for :func:`highlight`."""
    plots: SubFigure
    """Region for the signals of the run."""
    aside: SubFigure | None
    """Region beside the graph (``side="top"`` with ``aside``), else ``None``."""


def storyboard(
    system: rg.PhasedReactiveSystem,
    *,
    width: float = 7.2,
    plot_height: float = 3.2,
    side: str = "left",
    aside: bool = False,
    band_height: float | None = None,
    gap: float = 0.25,
    **graph: Any,
) -> Board:
    """A figure that pairs the phase graph of ``system`` with the signals of a run.

    ``side="left"`` puts the graph in a column on the left (long chains of phases),
    ``side="top"`` in a band over the plots (short graphs with wide branch layers);
    with ``aside=True`` the band keeps the space beside the graph as a region of its
    own, e.g. for a summary chart or a map, and ``band_height`` is the least height
    of the band.  The graph keeps its natural size where the figure has room for it.  Pass the keyword arguments of :func:`phase_graph`
    through ``graph``.
    """
    graph_w, graph_h = phase_graph_size(system, **graph)
    extra: SubFigure | None = None
    if side == "left":
        graph_w = min(graph_w, 0.5 * width)
        height = max(graph_h + 0.1, plot_height)
        fig = plt.figure(figsize=(width, height), layout="constrained")
        graph_fig, plots = fig.subfigures(1, 2, width_ratios=[graph_w, width - graph_w - gap])
    else:
        limit = 0.62 * width if aside else width
        scale = min(1.0, limit / graph_w)
        band = max(graph_h * scale + gap, band_height or 0.0)
        fig = plt.figure(figsize=(width, band + plot_height), layout="constrained")
        upper, plots = fig.subfigures(2, 1, height_ratios=[band, plot_height])
        if aside:
            graph_fig, extra = upper.subfigures(
                1, 2, width_ratios=[graph_w * scale, width - graph_w * scale]
            )
        else:
            graph_fig = upper
    engine = fig.get_layout_engine()
    if engine is not None and hasattr(engine, "set"):
        engine.set(w_pad=0.05, h_pad=0.06, hspace=0.04, wspace=0.03)
    graph_ax = graph_fig.subplots()
    boxes = phase_graph(graph_ax, system, **graph)
    return Board(fig=fig, graph=graph_ax, boxes=boxes, plots=plots, aside=extra)


def graph_figure(system: rg.PhasedReactiveSystem, **graph: Any) -> Figure:
    """A figure that holds only the phase graph of ``system`` at its natural size.

    The examples save it as ``<name>_graph.svg`` for the *Structure* section of
    their page.  Pass the keyword arguments of :func:`phase_graph` through ``graph``.
    """
    width, height = phase_graph_size(system, **graph)
    fig = plt.figure(figsize=(width, height))
    ax = fig.add_axes((0.0, 0.0, 1.0, 1.0))
    phase_graph(ax, system, **graph)
    return fig


def save_graph(system: rg.PhasedReactiveSystem, path: str | Path, **graph: Any) -> list[Path]:
    """Save :func:`graph_figure` in a light and a dark variant (see :func:`save`)."""
    return save(lambda: graph_figure(system, **graph), path)
