"""GIF timing and publication. The format measures time in centiseconds."""

from __future__ import annotations

from collections.abc import Sequence
from numbers import Integral
from pathlib import Path

from PIL import Image

from rayoptix._output import staged_image


def validate(count: int, fps: int) -> None:
    """Check the request before spending time on the simulation."""
    if isinstance(fps, bool) or not isinstance(fps, Integral) or not 1 <= fps <= 100:
        raise ValueError("GIF frame rate must be an integer from 1 to 100 fps")
    if isinstance(count, bool) or not isinstance(count, Integral) or count < 1:
        raise ValueError("GIF needs at least one frame")


def delays(count: int, fps: int) -> list[int]:
    """Return Pillow delays in ms, rounding frame boundaries to the nearest tick."""
    validate(count, fps)
    rate = int(fps)
    result = []
    previous = 0
    for i in range(1, count + 1):
        end = (100 * i + rate // 2) // rate
        result.append(10 * (end - previous))
        previous = end
    return result


def save(
    path: str | Path, frames: Sequence[Image.Image], fps: int, *, optimize: bool = True
) -> Path:
    """Encode next to the destination so a failed save leaves previous data intact."""
    timing = delays(len(frames), fps)
    target = Path(path)
    with staged_image(target) as pending:
        frames[0].save(
            pending,
            format="GIF",
            save_all=True,
            append_images=frames[1:],
            duration=timing,
            loop=0,
            optimize=optimize,
        )
    return target
