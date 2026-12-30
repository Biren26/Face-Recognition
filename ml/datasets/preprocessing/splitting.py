"""Split a dataset by group (for example by person or by video), not by row.

Why not split rows at random? Consecutive frames of one person are nearly
identical. If some land in the training set and others in the test set, the
model can score well by recognising the person instead of the eye state, and
the test accuracy overstates how well it works on a new driver. This is called
*subject leakage*. Keeping every image of a person in exactly one split means
the test set really measures performance on unseen people.
"""

import random
from collections.abc import Mapping, Sequence
from dataclasses import dataclass

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class GroupSplit:
    """Result of :func:`split_by_group`."""

    assignments: dict[str, str]
    """Maps each group value to its split name."""
    score: float
    """Imbalance of the chosen split; 0 would be a perfect match to the targets."""


def _imbalance(
    split_of_group: np.ndarray,
    sizes: np.ndarray,
    class_counts: Sequence[np.ndarray],
    targets: np.ndarray,
    min_groups: int,
) -> float | None:
    """Score one candidate assignment. Lower is better; ``None`` means invalid."""
    if np.bincount(split_of_group, minlength=len(targets)).min() < min_groups:
        return None

    # Part 1: how far each split's share of the rows is from its target share.
    split_sizes = np.bincount(split_of_group, weights=sizes, minlength=len(targets))
    score = float(np.abs(split_sizes / sizes.sum() - targets).sum())

    # Part 2: for every balance column, how different each split's class mix is
    # from the mix of the whole dataset (total variation distance, 0 = identical),
    # averaged over the splits.
    for counts in class_counts:
        overall = counts.sum(axis=0) / counts.sum()
        for split_index in range(len(targets)):
            in_split = counts[split_of_group == split_index].sum(axis=0)
            score += 0.5 * float(np.abs(in_split / in_split.sum() - overall).sum()) / len(targets)
    return round(score, 12)


def split_by_group(
    frame: pd.DataFrame,
    *,
    group_column: str,
    fractions: Mapping[str, float],
    balance_columns: Sequence[str] = (),
    min_groups: int = 1,
    seed: int = 42,
    trials: int = 2000,
) -> GroupSplit:
    """Assign every group to one split, approximating ``fractions`` of the rows.

    Groups differ in size and class mix, so no assignment hits the targets
    exactly. This tries ``trials`` random assignments and keeps the one with the
    lowest imbalance: closest to the requested row fractions and with a class
    mix (for each of ``balance_columns``) closest to the whole dataset's.
    Assignments that leave a split with fewer than ``min_groups`` groups are
    discarded, because a score measured on very few people is unreliable.

    The result depends only on the data and ``seed``, not on row order.
    """
    names = list(fractions)
    targets = np.array([fractions[name] for name in names], dtype=float)
    if (targets <= 0).any() or not np.isclose(targets.sum(), 1.0):
        raise ValueError("Split fractions must be positive and sum to 1")

    groups = sorted(frame[group_column].unique())
    if min_groups < 1:
        raise ValueError("min_groups must be at least 1")
    if len(groups) < len(names) * min_groups:
        raise ValueError(f"Need at least {len(names) * min_groups} groups, found {len(groups)}")

    sizes = frame.groupby(group_column).size().reindex(groups).to_numpy(dtype=float)
    class_counts = [
        pd.crosstab(frame[group_column], frame[column]).reindex(groups).to_numpy(dtype=float)
        for column in balance_columns
    ]
    boundaries = np.cumsum(targets)[:-1]

    # random.Random.random() is guaranteed to produce the same sequence for the
    # same seed on every Python version, so the split is reproducible anywhere.
    rng = random.Random(seed)
    best_score: float | None = None
    best_assignment: np.ndarray | None = None

    for _ in range(trials):
        order = np.argsort([rng.random() for _ in groups], kind="stable")
        # Walk through the shuffled groups; a group goes to the split in which
        # the midpoint of its rows falls along the cumulative row count.
        ordered_sizes = sizes[order]
        midpoints = (np.cumsum(ordered_sizes) - ordered_sizes / 2) / sizes.sum()
        split_of_group = np.empty(len(groups), dtype=int)
        split_of_group[order] = np.searchsorted(boundaries, midpoints, side="right")

        score = _imbalance(split_of_group, sizes, class_counts, targets, min_groups)
        if score is not None and (best_score is None or score < best_score):
            best_score, best_assignment = score, split_of_group

    if best_assignment is None or best_score is None:
        raise ValueError(
            f"No assignment gave every split at least {min_groups} group(s); "
            "lower min_groups or raise trials"
        )

    assignments = {
        str(group): names[index] for group, index in zip(groups, best_assignment, strict=True)
    }
    return GroupSplit(assignments=assignments, score=best_score)
