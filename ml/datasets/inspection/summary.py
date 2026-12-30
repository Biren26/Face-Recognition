"""Summaries shared by dataset inspection reports."""

from collections.abc import Mapping
from typing import Any

import pandas as pd


def image_summary(frame: pd.DataFrame, *, target_size: int) -> dict[str, Any]:
    """Readability, pixel format and size statistics from ``scan_images`` columns."""
    unreadable = frame[frame["error"].notna()]
    readable = frame[frame["error"].isna()]
    side = readable[["width", "height"]].max(axis=1)
    return {
        "total": len(frame),
        "unreadable": len(unreadable),
        "unreadable_files": unreadable["path"].head(20).tolist(),
        "modes": {str(mode): int(count) for mode, count in readable["mode"].value_counts().items()},
        "non_square": int((readable["width"] != readable["height"]).sum()),
        "side_px": {
            "min": int(side.min()),
            "p05": int(side.quantile(0.05)),
            "median": int(side.median()),
            "p95": int(side.quantile(0.95)),
            "max": int(side.max()),
        },
        # Images smaller than the model input must be enlarged, which adds no detail.
        "share_smaller_than_target": round(float((side < target_size).mean()), 4),
        "mean_intensity": round(float(readable["mean_intensity"].mean()), 1),
    }


def duplicate_summary(frame: pd.DataFrame, *, group_column: str, label_column: str) -> dict[str, int]:
    """Count pixel-identical images, using the ``duplicate_group`` column."""
    groups = frame[frame["duplicate_group"] >= 0].groupby("duplicate_group")
    return {
        "groups": int(groups.ngroups),
        "images": int(groups.size().sum()),
        # Identical images of different people would leak across a split by person.
        "groups_across_" + group_column: int((groups[group_column].nunique() > 1).sum()),
        # Identical images with different labels are annotation errors.
        "groups_with_conflicting_labels": int((groups[label_column].nunique() > 1).sum()),
    }


def breakdown(
    frame: pd.DataFrame, column: str, *, names: Mapping[int, str], positive_column: str
) -> dict[str, dict[str, float]]:
    """For each value of ``column``: image count and share of positive labels."""
    grouped = frame.groupby(column)[positive_column].agg(["size", "mean"])
    return {
        names[value]: {"images": int(row["size"]), "positive_share": round(float(row["mean"]), 4)}
        for value, row in grouped.iterrows()
    }
