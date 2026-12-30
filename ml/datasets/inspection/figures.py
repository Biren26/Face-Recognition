"""Figures for dataset inspection reports. All functions write a PNG file."""

from collections.abc import Mapping
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # render to files; no display is needed (servers, Colab)

import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402
from PIL import Image  # noqa: E402


def _save(figure: plt.Figure, path: Path, *, tight: bool = True) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if tight:
        figure.tight_layout()
    figure.savefig(path, dpi=120)
    plt.close(figure)


def save_sample_grid(
    root: Path,
    frame: pd.DataFrame,
    path: Path,
    *,
    by: str,
    names: Mapping[int, str],
    per_row: int = 12,
    seed: int = 0,
) -> None:
    """Random example images, one row per value of column ``by``."""
    values = [value for value in names if (frame[by] == value).any()]
    figure, axes = plt.subplots(
        len(values), per_row, figsize=(per_row * 1.1, len(values) * 1.35), squeeze=False
    )
    for row, value in enumerate(values):
        candidates = frame[frame[by] == value]
        sample = candidates.sample(n=min(per_row, len(candidates)), random_state=seed)
        for axis in axes[row]:
            axis.axis("off")
        for axis, relative_path in zip(axes[row], sample["path"], strict=False):
            with Image.open(root / relative_path) as image:
                axis.imshow(image.convert("L"), cmap="gray", vmin=0, vmax=255)
        label = axes[row, 0].text(
            0.0, 1.08, f"{by} = {value} ({names[value]})", fontsize=9,
            transform=axes[row, 0].transAxes,
        )
        # A long label must not shrink the image cells when the layout is computed.
        label.set_in_layout(False)
    figure.tight_layout(h_pad=2.0)
    _save(figure, path, tight=False)


def save_stacked_counts(
    frame: pd.DataFrame, path: Path, *, index: str, columns: str, names: Mapping[int, str], title: str
) -> None:
    """Stacked bar chart: number of images per ``index`` value, split by ``columns``."""
    counts = pd.crosstab(frame[index], frame[columns]).rename(columns=dict(names))
    figure, axis = plt.subplots(figsize=(max(6.0, 0.32 * len(counts)), 4.2))
    counts.plot.bar(stacked=True, ax=axis, width=0.85)
    axis.set(title=title, xlabel=index, ylabel="images")
    axis.legend(title=columns)
    _save(figure, path)


def save_size_histogram(sides: pd.Series, path: Path, *, target_size: int, title: str) -> None:
    """Histogram of image side lengths with the model input size marked."""
    figure, axis = plt.subplots(figsize=(6.5, 3.8))
    axis.hist(sides, bins=60)
    axis.axvline(target_size, color="tab:red", linestyle="--", label=f"model input: {target_size} px")
    axis.set(title=title, xlabel="longer side (pixels)", ylabel="images")
    axis.legend()
    _save(figure, path)
