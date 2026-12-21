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


def _palette(images: Sequence[Image.Image], colors: int) -> Image.Image:
    """One adaptive palette for all frames, taken from a strip of sample frames."""
    picks = [images[k] for k in frame_indices(len(images), 8)]
    width, height = picks[0].size
    strip = Image.new("RGB", (width, height * len(picks)))
    for row, image in enumerate(picks):
        strip.paste(image, (0, row * height))
    return strip.quantize(colors=colors, method=Image.Quantize.MEDIANCUT)


def save_gif(
    scene: Callable[[], Scene],
    frames: int,
    path: str | Path,
    *,
    fps: float = 20.0,
    hold: float = 1.5,
    dpi: float = 90.0,
    colors: int = 128,
    dark: bool = True,
) -> list[Path]:
    """Render ``frames`` frames of ``scene`` and write them as a looping GIF.

    The light GIF goes to ``path`` and, with ``dark``, a dark twin to
    ``<stem>-dark.gif``.  ``hold`` seconds are added to the last frame so the
    final state stays on screen before the loop restarts.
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
        indexed = [image.quantize(palette=palette, dither=Image.Dither.NONE) for image in images]
        durations = [round(1000.0 / fps)] * len(indexed)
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
