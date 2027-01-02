"""Figures for training and evaluation reports. All functions write a PNG file."""

from collections.abc import Sequence
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # render to files; no display is needed (servers, Colab)

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.ticker import MaxNLocator  # noqa: E402


def save_training_curves(history: Sequence[dict[str, float]], path: Path, *, best_epoch: int) -> None:
    """Loss and accuracy per epoch for the training and validation splits."""
    epochs = [record["epoch"] for record in history]
    figure, (loss_axis, score_axis) = plt.subplots(1, 2, figsize=(11, 4))

    loss_axis.plot(epochs, [record["train_loss"] for record in history], label="train (augmented)")
    loss_axis.plot(epochs, [record["val_loss"] for record in history], label="validation")
    loss_axis.set(title="Cross-entropy loss", xlabel="epoch", ylabel="loss")

    score_axis.plot(epochs, [record["train_accuracy"] for record in history], label="train accuracy (augmented)")
    score_axis.plot(epochs, [record["val_accuracy"] for record in history], label="validation accuracy")
    score_axis.plot(epochs, [record["val_macro_f1"] for record in history], linestyle=":", label="validation macro-F1")
    score_axis.set(title="Accuracy", xlabel="epoch", ylabel="score")

    for axis in (loss_axis, score_axis):
        axis.xaxis.set_major_locator(MaxNLocator(integer=True))
        axis.axvline(best_epoch, color="gray", linestyle="--", linewidth=1, label=f"best epoch ({best_epoch})")
        axis.grid(alpha=0.3)
        axis.legend()

    path.parent.mkdir(parents=True, exist_ok=True)
    figure.tight_layout()
    figure.savefig(path, dpi=120)
    plt.close(figure)


def save_confusion_matrix(
    matrix: Sequence[Sequence[int]], class_names: Sequence[str], path: Path, *, title: str
) -> None:
    """Heat map of counts; rows are true classes, columns are predictions."""
    counts = np.asarray(matrix)
    shares = counts / counts.sum(axis=1, keepdims=True)
    figure, axis = plt.subplots(figsize=(4.6, 4.0))
    axis.imshow(shares, cmap="Blues", vmin=0, vmax=1)
    ticks = range(len(class_names))
    axis.set(
        title=title, xlabel="predicted", ylabel="true",
        xticks=ticks, yticks=ticks, xticklabels=class_names, yticklabels=class_names,
    )
    for row in ticks:
        for column in ticks:
            axis.text(
                column, row, f"{counts[row, column]:,}\n{shares[row, column]:.1%}",
                ha="center", va="center", color="white" if shares[row, column] > 0.5 else "black",
            )
    path.parent.mkdir(parents=True, exist_ok=True)
    figure.tight_layout()
    figure.savefig(path, dpi=120)
    plt.close(figure)
