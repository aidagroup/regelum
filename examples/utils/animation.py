"""GIF animations of the examples.

An animation is a *scene*: a figure drawn once and a function that moves it to
frame ``k``.  :func:`save_gif` builds the scene once per theme and writes a light
GIF and a dark twin, as :func:`examples.utils.figstyle.save` does for figures::

    def scene() -> animation.Scene:
        fig, ax = figstyle.figure(5.0, 3.0)
        (line,) = ax.plot([], [], color=figstyle.theme().series[0])

        def show(k: int) -> None:
            line.set_data(times[: k + 1], values[: k + 1])

        return animation.Scene(fig, show)

    animation.save_gif(scene, frames=120, path="docs/assets/examples/tank/tank.gif")

Frames are rendered with the Agg canvas and written by Pillow with one shared
palette, which keeps a GIF of flat plots small (well under 3 MB at the defaults).
"""

from __future__ import annotations

import math
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.figure import Figure
from PIL import Image

from examples.utils import figstyle


@dataclass
class Scene:
    """A figure and the function that draws frame ``k`` into it."""

    fig: Figure
    show: Callable[[int], None]


def frame_indices(samples: int, frames: int) -> list[int]:
    """``frames`` sample indices spread evenly over ``samples`` samples, ends included."""
    if samples <= frames:
        return list(range(samples))
    return [int(round(k)) for k in np.linspace(0, samples - 1, frames)]


SPEEDS = (0.02, 0.05, 0.1, 0.2, 0.25, 0.5, 1.0, 2.0, 4.0, 5.0, 10.0, 20.0)
PLAYBACK = 7.0  # s, preferred length of one loop


@dataclass(frozen=True)
class Timeline:
    """Playback of ``duration`` seconds of model time at ``speed`` times real time."""

    duration: float
    speed: float
    fps: float

    @property
    def frames(self) -> int:
        """Number of frames, both ends included."""
        return max(2, math.ceil(self.duration / self.speed * self.fps - 1e-9) + 1)

    @property
    def pace(self) -> str:
        """The speed in words, for the clock of the scene."""
        if self.speed == 1.0:
            return "real time"
        if self.speed > 1.0:
            return f"{self.speed:g}x speed"
        return f"{1.0 / self.speed:g}x slow motion"

    def time(self, k: int) -> float:
        """Model time of frame ``k``."""
        return min(k * self.speed / self.fps, self.duration)


def timeline(duration: float, *, playback: float = PLAYBACK, fps: float = 25.0) -> Timeline:
    """Choose from ``SPEEDS`` the pace whose loop is closest to ``playback`` seconds."""
    duration = max(duration, 1e-6)
    speed = min(SPEEDS, key=lambda s: abs(math.log(duration / s / playback)))
    return Timeline(duration=duration, speed=speed, fps=fps)


def settled(
    times: Sequence[float], error: Sequence[float], tolerance: float, *, rest: float
) -> float:
    """Time at which ``|error|`` stays below ``tolerance``, plus ``rest`` seconds to look at it."""
    moving = np.flatnonzero(np.abs(np.asarray(error)) > tolerance)
    last = int(moving[-1]) if len(moving) else 0
    return min(float(times[last]) + rest, float(times[-1]))


def _render(scene: Scene, frames: int, dpi: float) -> list[Image.Image]:
    scene.fig.set_dpi(dpi)
    figstyle._finalize(scene.fig)
    images = []
    for k in range(frames):
        scene.show(k)
        scene.fig.canvas.draw()
        rgba = np.asarray(scene.fig.canvas.buffer_rgba())  # ty: ignore[unresolved-attribute]
        images.append(Image.fromarray(rgba).convert("RGB"))
    return images


def _median_cut(colours: np.ndarray, entries: int) -> np.ndarray:
    image = Image.fromarray(colours[None].astype(np.uint8))
    palette = image.quantize(colors=entries, method=Image.Quantize.MEDIANCUT).getpalette() or []
    return np.array(palette[: 3 * entries], dtype=np.uint8).reshape(-1, 3)


def _nearest(colours: np.ndarray, palette: np.ndarray) -> np.ndarray:
    """Index of the closest palette entry of every colour."""
    offset = colours[:, None].astype(np.int32) - palette[None].astype(np.int32)
    return np.square(offset).sum(axis=2).argmin(axis=1)


def _palette(images: Sequence[Image.Image], colors: int) -> np.ndarray:
    """One palette for all frames, built from sample frames.

    The most frequent colours enter unchanged, a median cut covers the gradients,
    and every further entry is the colour farthest from the palette, so that small
    bright details keep their colour.
    """
    pixels = np.concatenate(
        [np.asarray(images[k]).reshape(-1, 3) for k in frame_indices(len(images), 8)]
    )
    unique, counts = np.unique(pixels, axis=0, return_counts=True)
    exact = unique[np.argsort(-counts, kind="stable")[: colors // 8]]
    spread = np.repeat(unique, np.minimum(counts, 400), axis=0)
    palette = np.vstack([exact, _median_cut(spread, colors // 2)])
    solid = unique[counts > 12]
    offset = np.full(len(solid), np.iinfo(np.int64).max)
    for entry in palette:
        offset = np.minimum(offset, np.square(solid.astype(np.int64) - entry).sum(axis=1))
    while len(palette) < colors and offset.max() > 0:
        entry = solid[offset.argmax()]
        palette = np.vstack([palette, entry])
        offset = np.minimum(offset, np.square(solid.astype(np.int64) - entry).sum(axis=1))
    return palette


def _indexed(image: Image.Image, palette: np.ndarray) -> Image.Image:
    """``image`` drawn with the closest entries of ``palette``."""
    pixels = np.asarray(image, dtype=np.uint32)
    packed = pixels[..., 0] << 16 | pixels[..., 1] << 8 | pixels[..., 2]
    codes, inverse = np.unique(packed, return_inverse=True)
    colours = np.column_stack([codes >> 16, codes >> 8 & 255, codes & 255])
    index = _nearest(colours, palette)
    result = Image.fromarray(index[inverse].reshape(packed.shape).astype(np.uint8), mode="P")
    result.putpalette(palette.ravel().tolist())
    return result


def save_gif(
    scene: Callable[[], Scene],
    frames: int,
    path: str | Path,
    *,
    fps: float = 20.0,
    start: float = 0.6,
    hold: float = 1.8,
    dpi: float = 100.0,
    colors: int = 256,
    dark: bool = True,
) -> list[Path]:
    """Render ``frames`` frames of ``scene`` and write them as a looping GIF.

    The light GIF goes to ``path`` and, with ``dark``, a dark twin to
    ``<stem>-dark.gif``.  The first frame stays for ``start`` more seconds and
    the last one for ``hold``, so the initial and the final state can be read.
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    targets = [("light", path)]
    if dark:
        targets.append(("dark", path.with_name(f"{path.stem}-dark{path.suffix}")))
    written: list[Path] = []
    for theme, target in targets:
        with figstyle.use(theme):
            built = scene()
            images = _render(built, frames, dpi)
            plt.close(built.fig)
        palette = _palette(images, colors)
        indexed = [_indexed(image, palette) for image in images]
        durations = [round(1000.0 / fps)] * len(indexed)
        durations[0] += round(1000.0 * start)
        durations[-1] += round(1000.0 * hold)
        indexed[0].save(
            target,
            save_all=True,
            append_images=indexed[1:],
            duration=durations,
            loop=0,
            optimize=True,
        )
        written.append(target)
    return written
