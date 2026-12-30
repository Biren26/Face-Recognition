"""Read every image of a dataset once and record its basic properties.

The result is a table with one row per file. It answers the questions that
should be settled before training: can every file be opened, how large are the
images, which pixel format do they use, and are any images exact copies?
"""

import hashlib
from collections.abc import Iterable
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

IMAGE_COLUMNS = ["width", "height", "mode", "file_bytes", "mean_intensity", "pixel_hash", "error"]


def inspect_image(path: Path) -> dict[str, object]:
    """Decode one image fully. A file that cannot be decoded gets an ``error`` text."""
    record: dict[str, object] = dict.fromkeys(IMAGE_COLUMNS)
    try:
        record["file_bytes"] = path.stat().st_size
        with Image.open(path) as image:
            # load() decodes all pixel data, so truncated files are detected too.
            image.load()
            pixels = np.asarray(image)
            record.update(
                width=image.width,
                height=image.height,
                mode=image.mode,
                mean_intensity=float(pixels.mean()),
                # Hash of the decoded pixels (plus shape): identical for images
                # that look the same even if their files were encoded differently.
                pixel_hash=hashlib.sha1(
                    str(pixels.shape).encode() + pixels.tobytes(), usedforsecurity=False
                ).hexdigest(),
            )
    except (OSError, ValueError, SyntaxError) as error:
        record["error"] = f"{type(error).__name__}: {error}"
    return record


def scan_images(root: Path, relative_paths: Iterable[str]) -> pd.DataFrame:
    """Inspect ``root / path`` for every path; rows keep the order of the input."""
    records = [{"path": path, **inspect_image(root / path)} for path in relative_paths]
    return pd.DataFrame(records, columns=["path", *IMAGE_COLUMNS])


def duplicate_groups(frame: pd.DataFrame) -> pd.Series:
    """Number each group of pixel-identical images; unique images get ``-1``."""
    readable = frame["pixel_hash"].notna()
    repeated = readable & frame.duplicated("pixel_hash", keep=False)
    groups = pd.Series(-1, index=frame.index, name="duplicate_group")
    groups[repeated] = frame.loc[repeated].groupby("pixel_hash", sort=False).ngroup()
    return groups
