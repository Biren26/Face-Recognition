"""Training loop with validation, checkpoints, resuming and early stopping."""

import json
import logging
import random
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from sklearn.metrics import f1_score
from torch.utils.data import DataLoader

from ml.datasets.processed import IMAGES_FILE, ProcessedDataset
from ml.environment import collect_environment
from ml.models.eye_state.cnn import EyeStateCNN
from ml.training.config import ExperimentConfig
from ml.training.data import ProcessedImageDataset, build_transform, make_loader

logger = logging.getLogger(__name__)

LAST_CHECKPOINT = "last.pt"
BEST_CHECKPOINT = "best.pt"
HISTORY_FILE = "history.json"
RUN_FILE = "run.json"


def seed_everything(seed: int) -> None:
    """Seed every random number generator involved in training."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    # Prefer repeatable cuDNN algorithms over the fastest ones.
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def resolve_device(requested: str = "auto") -> torch.device:
    """``auto`` picks the GPU when PyTorch can use one and falls back to the CPU."""
    if requested == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if requested == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but PyTorch cannot use a GPU on this machine")
    return torch.device(requested)


def run_epoch(
    model: torch.nn.Module,
    loader: DataLoader,
    device: torch.device,
    *,
    use_amp: bool,
    optimizer: torch.optim.Optimizer | None = None,
    scaler: torch.amp.GradScaler | None = None,
) -> tuple[float, np.ndarray, np.ndarray]:
    """One pass over ``loader``. Trains when an optimizer is given, else only evaluates.

    Returns the mean loss, the true labels and the logits of every image.
    """
    training = optimizer is not None
    # train(): dropout active, batch norm uses batch statistics.
    # eval():  dropout off, batch norm uses its running averages.
    model.train(training)
    total_loss = 0.0
    all_labels: list[torch.Tensor] = []
    all_logits: list[torch.Tensor] = []

    with torch.set_grad_enabled(training):
        for images, labels in loader:
            images = images.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True)
            # Mixed precision: run the forward pass in 16-bit floats where safe.
            with torch.autocast(device_type=device.type, enabled=use_amp):
                logits = model(images)
                # Cross-entropy: -log(probability the model gives the true class).
                loss = F.cross_entropy(logits, labels)

            if training:
                optimizer.zero_grad(set_to_none=True)
                # Backpropagation computes d(loss)/d(weight) for every weight;
                # the scaler prevents 16-bit gradients from underflowing to zero.
                scaler.scale(loss).backward()
                scaler.step(optimizer)
                scaler.update()

            total_loss += loss.item() * len(labels)
            all_labels.append(labels.cpu())
            all_logits.append(logits.detach().float().cpu())

    labels_array = torch.cat(all_labels).numpy()
    return total_loss / len(labels_array), labels_array, torch.cat(all_logits).numpy()


def _save_checkpoint(state: dict[str, Any], path: Path) -> None:
    # Write to a temporary file first: an interrupted save must not corrupt
    # the checkpoint that a later resume depends on.
    temporary = path.with_name(path.name + ".tmp")
    torch.save(state, temporary)
    temporary.replace(path)


def _subsample(rows: np.ndarray, limit: int | None, seed: int) -> np.ndarray:
    if limit is None or limit >= len(rows):
        return rows
    return np.sort(np.random.default_rng(seed).choice(rows, size=limit, replace=False))


def train(
    config: ExperimentConfig,
    dataset: ProcessedDataset,
    dataset_dir: Path,
    run_dir: Path,
    *,
    device: torch.device,
    resume: bool = False,
    limit: int | None = None,
) -> dict[str, Any]:
    """Train on the ``train`` split, select the best epoch on ``val``.

    Writes to ``run_dir``: ``last.pt`` after every epoch (for resuming),
    ``best.pt`` whenever validation macro-F1 improves, ``history.json`` and
    ``run.json``. ``limit`` caps the number of training and validation images
    for quick trial runs.
    """
    settings = config.training
    metadata = dataset.metadata
    class_names: list[str] = metadata["class_names"]
    normalization = metadata["normalization"]
    labels = dataset.manifest[metadata["label_column"]].to_numpy()
    images_path = dataset_dir / IMAGES_FILE

    seed_everything(settings.seed)
    train_rows = _subsample(dataset.rows("train"), limit, settings.seed)
    val_rows = _subsample(dataset.rows("val"), limit, settings.seed)
    mean, std = normalization["mean"], normalization["std"]
    train_loader = make_loader(
        ProcessedImageDataset(
            images_path, train_rows, labels[train_rows], build_transform(mean, std, config.augmentation)
        ),
        batch_size=settings.batch_size,
        shuffle=True,
        num_workers=settings.num_workers,
        device=device,
        seed=settings.seed,
    )
    val_loader = make_loader(
        ProcessedImageDataset(images_path, val_rows, labels[val_rows], build_transform(mean, std)),
        batch_size=settings.batch_size * 2,
        shuffle=False,
        num_workers=settings.num_workers,
        device=device,
    )

    model = EyeStateCNN(
        config.model.channels, num_classes=len(class_names), dropout=config.model.dropout
    ).to(device)
    # AdamW: adaptive step size per weight, with weight decay pulling weights
    # towards zero to discourage over-fitting.
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=settings.learning_rate, weight_decay=settings.weight_decay
    )
    # The learning rate follows a cosine curve from its peak down to zero:
    # large steps first to make progress, small steps at the end to settle.
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=settings.epochs)
    use_amp = settings.mixed_precision and device.type == "cuda"
    scaler = torch.amp.GradScaler(device.type, enabled=use_amp)

    history: list[dict[str, float]] = []
    best = {"epoch": 0, "val_macro_f1": -1.0}
    elapsed = 0.0
    first_epoch = 1
    last_path, best_path = run_dir / LAST_CHECKPOINT, run_dir / BEST_CHECKPOINT

    if resume:
        checkpoint = torch.load(last_path, map_location=device, weights_only=True)
        if checkpoint["config"] != config.to_dict():
            raise ValueError(
                "The settings differ from the ones this run was started with. "
                "Resume with the same settings or start a new run name."
            )
        model.load_state_dict(checkpoint["model"])
        optimizer.load_state_dict(checkpoint["optimizer"])
        scheduler.load_state_dict(checkpoint["scheduler"])
        scaler.load_state_dict(checkpoint["scaler"])
        history, best, elapsed = checkpoint["history"], checkpoint["best"], checkpoint["elapsed"]
        first_epoch = checkpoint["epoch"] + 1
        logger.info("Resuming after epoch %d", checkpoint["epoch"])

    run_dir.mkdir(parents=True, exist_ok=True)
    run_info: dict[str, Any] = {
        "config": config.to_dict(),
        "dataset": {"name": metadata["dataset"], "images_sha256": metadata["images"]["sha256"]},
        "train_images": len(train_rows),
        "val_images": len(val_rows),
        "device": str(device),
        "mixed_precision": use_amp,
        "environment": collect_environment(),
    }
    logger.info(
        "Training on %s (mixed precision: %s): %d train / %d val images, %d parameters",
        device, use_amp, len(train_rows), len(val_rows),
        sum(parameter.numel() for parameter in model.parameters()),
    )

    def epochs_without_improvement() -> int:
        return len(history) - best["epoch"]

    stopped_early = False
    for epoch in range(first_epoch, settings.epochs + 1):
        patience = settings.early_stopping_patience
        if patience > 0 and epochs_without_improvement() >= patience:
            stopped_early = True
            break
        started = time.perf_counter()
        learning_rate = scheduler.get_last_lr()[0]
        train_loss, train_labels, train_logits = run_epoch(
            model, train_loader, device, use_amp=use_amp, optimizer=optimizer, scaler=scaler
        )
        val_loss, val_labels, val_logits = run_epoch(model, val_loader, device, use_amp=use_amp)
        scheduler.step()
        val_predictions = val_logits.argmax(axis=1)
        seconds = time.perf_counter() - started
        elapsed += seconds

        record = {
            "epoch": epoch,
            "learning_rate": learning_rate,
            "train_loss": train_loss,
            "train_accuracy": float((train_logits.argmax(axis=1) == train_labels).mean()),
            "val_loss": val_loss,
            "val_accuracy": float((val_predictions == val_labels).mean()),
            "val_macro_f1": float(f1_score(val_labels, val_predictions, average="macro")),
            "seconds": seconds,
        }
        history.append(record)
        improved = record["val_macro_f1"] > best["val_macro_f1"]
        if improved:
            best = {"epoch": epoch, "val_macro_f1": record["val_macro_f1"]}

        state = {
            "epoch": epoch,
            "model": model.state_dict(),
            "optimizer": optimizer.state_dict(),
            "scheduler": scheduler.state_dict(),
            "scaler": scaler.state_dict(),
            "history": history,
            "best": best,
            "elapsed": elapsed,
            "config": config.to_dict(),
            "class_names": class_names,
            "image_size": metadata["images"]["shape"][-1],
            "normalization": {"mean": mean, "std": std},
        }
        _save_checkpoint(state, last_path)
        if improved:
            _save_checkpoint(state, best_path)
        (run_dir / HISTORY_FILE).write_text(json.dumps(history, indent=2) + "\n", encoding="utf-8")

        logger.info(
            "epoch %2d/%d | lr %.5f | train loss %.4f acc %.4f | val loss %.4f acc %.4f f1 %.4f%s | %.1fs",
            epoch, settings.epochs, learning_rate, train_loss, record["train_accuracy"],
            val_loss, record["val_accuracy"], record["val_macro_f1"], " *" if improved else "  ", seconds,
        )

    summary = {
        "epochs_run": len(history),
        "best_epoch": best["epoch"],
        "best_val_macro_f1": best["val_macro_f1"],
        "stopped_early": stopped_early,
        "training_seconds": round(elapsed, 1),
    }
    (run_dir / RUN_FILE).write_text(
        json.dumps({**run_info, "summary": summary}, indent=2) + "\n", encoding="utf-8"
    )
    return summary
