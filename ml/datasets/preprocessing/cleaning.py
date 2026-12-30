"""Decide which images to leave out of a processed dataset."""

import pandas as pd

DUPLICATE = "duplicate"
LABEL_CONFLICT = "label_conflict"


def duplicate_exclusions(
    frame: pd.DataFrame, *, label_column: str, hash_column: str = "pixel_hash"
) -> pd.Series:
    """Give a reason to exclude each row; rows to keep get a missing value.

    Rows sharing ``hash_column`` are pixel-identical images:

    - same label everywhere: keep the first, mark the rest ``"duplicate"``;
    - different labels: mark *all* of them ``"label_conflict"``. One picture
      cannot be both classes, and nothing tells us which label is right, so
      keeping either copy would teach the model a possibly wrong answer.
    """
    labels_per_image = frame.groupby(hash_column)[label_column].transform("nunique")
    conflicting = labels_per_image > 1
    redundant = frame.duplicated(hash_column, keep="first") & ~conflicting

    reasons = pd.Series(None, index=frame.index, dtype=object, name="exclusion_reason")
    reasons[redundant] = DUPLICATE
    reasons[conflicting] = LABEL_CONFLICT
    return reasons
