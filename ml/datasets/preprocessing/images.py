"""Turn images into the fixed-size grayscale arrays the models consume.

``to_model_array`` is the single definition of the image transform. Training
data is built with it and inference must use it too: a model only works on
inputs prepared exactly like its training images.
"""

from collections.abc import Sequence
from pathlib import Path

import numpy as np
from PIL import Image

RESAMPLING = {
    "nearest": Image.Resampling.NEAREST,
    "bilinear": Image.Resampling.BILINEAR,
    "bicubic": Image.Resampling.BICUBIC,
    "lanczos": Image.Resampling.LANCZOS,
}

# 8-bit modes that Pillow converts to grayscale correctly. 16-bit and float
# images would need explicit rescaling first, so they are rejected.
_SUPPORTED_MODES = frozenset({"L", "LA", "P", "RGB", "RGBA"})


def to_model_array(image: Image.Image, size: int, resample: str = "bilinear") -> np.ndarray:
    """Convert an image to ``size`` x ``size`` 8-bit grayscale (``uint8``, 0-255).

    Colour is reduced to luminance. The image is scaled to a square without
    cropping; inputs are expected to be square eye or face crops already.
    Pillow low-pass filters while shrinking, which avoids aliasing artefacts.
    """
    if image.mode not in _SUPPORTED_MODES:
        raise ValueError(f"Unsupported image mode {image.mode!r}; expected 8-bit gray or colour")
    if resample not in RESAMPLING:
        raise ValueError(f"Unknown resample filter {resample!r}; use one of {sorted(RESAMPLING)}")

    gray = image if image.mode == "L" else image.convert("L")
    if gray.size != (size, size):
        gray = gray.resize((size, size), RESAMPLING[resample])
    return np.asarray(gray, dtype=np.uint8)


def pack_images(
    root: Path, relative_paths: Sequence[str], output: Path, *, size: int, resample: str
) -> None:
    """Write all images into one ``.npy`` file of shape ``(N, size, size)``.

    Row ``i`` holds ``relative_paths[i]``. The file is written through a memory
    map, so the dataset never has to fit in RAM, and it can later be opened with
    ``np.load(..., mmap_mode="r")`` to read only the rows a batch needs.
    """
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = output.with_name(output.name + ".tmp")
    packed = np.lib.format.open_memmap(
        temporary, mode="w+", dtype=np.uint8, shape=(len(relative_paths), size, size)
    )
    for row, relative_path in enumerate(relative_paths):
        with Image.open(root / relative_path) as image:
            packed[row] = to_model_array(image, size, resample)
    packed.flush()
    del packed
    temporary.replace(output)


def pixel_statistics(
    images: np.ndarray, rows: np.ndarray, chunk_size: int = 4096
) -> tuple[float, float]:
    """Mean and standard deviation of the selected rows, on the 0-1 pixel scale.

    Used to standardise model inputs. Pass training rows only: statistics that
    include validation or test images would leak information about them.
    """
    count, total, total_of_squares = 0, 0.0, 0.0
    for start in range(0, len(rows), chunk_size):
        chunk = images[np.sort(rows[start : start + chunk_size])].astype(np.float64) / 255.0
        count += chunk.size
        total += float(chunk.sum())
        total_of_squares += float(np.square(chunk).sum())
    mean = total / count
    return mean, float(np.sqrt(total_of_squares / count - mean**2))
