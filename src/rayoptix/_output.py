"""Stage optical diagrams on the destination filesystem before replacing files."""

from __future__ import annotations

import stat
import tempfile
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path


def _state(path: Path) -> tuple[int, ...] | None:
    try:
        info = path.lstat()
    except FileNotFoundError:
        return None
    if not stat.S_ISREG(info.st_mode):
        raise ValueError(f"Expected a regular output file: {path}")
    return info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns, info.st_mode


@contextmanager
def staged_image(path: Path) -> Iterator[Path]:
    path.parent.mkdir(parents=True, exist_ok=True)
    target = path.parent.resolve(strict=True) / path.name
    initial = _state(target)
    with tempfile.TemporaryDirectory(dir=target.parent, prefix=".rayoptix-") as directory:
        # Preserve Pillow's extension-based format selection for stills.
        pending = Path(directory) / ("preview" + target.suffix)
        yield pending
        if not pending.stat().st_size:
            raise OSError("The image encoder returned an empty file")
        if initial is not None:
            pending.chmod(initial[-1] & 0o777)
        if _state(target) != initial:
            raise OSError(f"Output changed while encoding: {target}")
        pending.replace(target)
