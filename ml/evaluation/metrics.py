"""Classification metrics computed from true and predicted class indices."""

from collections.abc import Sequence
from typing import Any

import numpy as np
import pandas as pd
from sklearn.metrics import confusion_matrix, precision_recall_fscore_support


def classification_metrics(
    labels: np.ndarray, predictions: np.ndarray, class_names: Sequence[str]
) -> dict[str, Any]:
    """Accuracy, per-class precision / recall / F1, macro-F1 and the confusion matrix.

    For one class treated as "positive":

    - precision = of the images predicted as this class, the share that truly are;
    - recall    = of the images that truly are this class, the share that was found;
    - F1        = harmonic mean of the two, high only when both are high.

    Macro-F1 is the plain average of the per-class F1 scores, so each class
    counts equally regardless of how many images it has.
    ``confusion_matrix[i][j]`` counts images of true class ``i`` predicted as ``j``.
    """
    indices = list(range(len(class_names)))
    precision, recall, f1, support = precision_recall_fscore_support(
        labels, predictions, labels=indices, average=None, zero_division=0
    )
    return {
        "images": int(len(labels)),
        "accuracy": float((labels == predictions).mean()),
        "macro_f1": float(f1.mean()),
        "per_class": {
            name: {
                "precision": float(precision[index]),
                "recall": float(recall[index]),
                "f1": float(f1[index]),
                "support": int(support[index]),
            }
            for index, name in enumerate(class_names)
        },
        "confusion_matrix": confusion_matrix(labels, predictions, labels=indices).tolist(),
    }


def accuracy_by_group(
    groups: pd.Series, labels: np.ndarray, predictions: np.ndarray
) -> dict[str, dict[str, float]]:
    """Image count and accuracy for every value of ``groups`` (same order as labels)."""
    correct = pd.Series(labels == predictions, index=groups.index)
    summary = correct.groupby(groups).agg(["size", "mean"])
    return {
        str(value): {"images": int(row["size"]), "accuracy": float(row["mean"])}
        for value, row in summary.iterrows()
    }
