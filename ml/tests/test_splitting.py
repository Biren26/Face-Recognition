import pandas as pd
import pytest

from ml.datasets.preprocessing.splitting import split_by_group

FRACTIONS = {"train": 0.7, "val": 0.15, "test": 0.15}


def make_frame(subjects: int = 30, seed: int = 0) -> pd.DataFrame:
    """Subjects of very different sizes and class mixes, like a real dataset."""
    rows = []
    for index in range(subjects):
        size = 40 + 37 * ((index * 7 + seed) % 11)
        positives = size * (2 + index % 5) // 8
        rows += [{"subject": f"s{index:04d}", "label": int(row < positives)} for row in range(size)]
    return pd.DataFrame(rows)


def split_rows(frame: pd.DataFrame, **kwargs: object) -> pd.Series:
    result = split_by_group(frame, group_column="subject", fractions=FRACTIONS, **kwargs)
    return frame["subject"].map(result.assignments)


def test_every_subject_is_in_exactly_one_split() -> None:
    frame = make_frame()

    splits = split_rows(frame, balance_columns=["label"])

    assert splits.notna().all()
    assert set(splits) == set(FRACTIONS)
    assert (splits.groupby(frame["subject"]).nunique() == 1).all()


def test_row_fractions_and_class_balance_are_close_to_targets() -> None:
    frame = make_frame()

    splits = split_rows(frame, balance_columns=["label"])

    shares = splits.value_counts(normalize=True)
    for name, target in FRACTIONS.items():
        assert shares[name] == pytest.approx(target, abs=0.03)
    overall_rate = frame["label"].mean()
    for _, labels in frame["label"].groupby(splits):
        assert labels.mean() == pytest.approx(overall_rate, abs=0.03)


def test_balancing_improves_on_ignoring_the_label() -> None:
    frame = make_frame()
    overall_rate = frame["label"].mean()

    def worst_gap(splits: pd.Series) -> float:
        return float((frame["label"].groupby(splits).mean() - overall_rate).abs().max())

    assert worst_gap(split_rows(frame, balance_columns=["label"])) < worst_gap(split_rows(frame))


def test_split_is_reproducible_and_independent_of_row_order() -> None:
    frame = make_frame()
    shuffled = frame.sample(frac=1.0, random_state=1).reset_index(drop=True)
    arguments = {"group_column": "subject", "fractions": FRACTIONS, "balance_columns": ["label"]}

    first = split_by_group(frame, seed=7, **arguments)
    again = split_by_group(shuffled, seed=7, **arguments)
    other_seed = split_by_group(frame, seed=8, **arguments)

    assert first == again
    assert first.assignments != other_seed.assignments


def test_min_groups_guarantees_enough_subjects_in_every_split() -> None:
    frame = make_frame()
    arguments = {"group_column": "subject", "fractions": FRACTIONS, "balance_columns": ["label"]}

    def smallest_split(result) -> int:
        return pd.Series(result.assignments).value_counts().min()

    unconstrained = split_by_group(frame, **arguments)
    constrained = split_by_group(frame, min_groups=6, **arguments)

    assert smallest_split(unconstrained) < 6
    assert smallest_split(constrained) >= 6
    # The constraint can only cost balance, never improve it.
    assert constrained.score >= unconstrained.score
    with pytest.raises(ValueError, match="lower min_groups"):
        split_by_group(frame, min_groups=10, **arguments)
    with pytest.raises(ValueError, match="at least 33 groups"):
        split_by_group(frame, min_groups=11, **arguments)


@pytest.mark.parametrize(
    "fractions",
    [{"train": 0.7, "val": 0.2, "test": 0.2}, {"train": 1.0, "val": 0.0}],
    ids=["sum-not-one", "zero-fraction"],
)
def test_invalid_fractions_are_rejected(fractions: dict[str, float]) -> None:
    with pytest.raises(ValueError, match="fractions"):
        split_by_group(make_frame(), group_column="subject", fractions=fractions)


def test_too_few_groups_are_rejected() -> None:
    with pytest.raises(ValueError, match="at least 3 groups"):
        split_by_group(make_frame(subjects=2), group_column="subject", fractions=FRACTIONS)
