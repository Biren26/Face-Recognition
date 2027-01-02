"""Evaluate a trained eye-state run, export the model and verify inference on real files.

Run from the repository root (after ``python -m ml.scripts.train_eye_state``):

    python -m ml.scripts.evaluate_eye_state
    python -m ml.scripts.evaluate_eye_state --run-name eye_state_cnn-colab

Uses the run's best checkpoint. Writes ``metrics.json`` and figures to
``artifacts/reports/eye_state/<run-name>/`` and the exported model to
``artifacts/exported/eye_state/<run-name>/``.
"""

import argparse
import json
import logging
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
from PIL import Image

from ml import paths
from ml.config import load_dataset_config
from ml.datasets.inspection.figures import save_sample_grid
from ml.datasets.mrl_eye import ATTRIBUTE_VALUES
from ml.datasets.processed import IMAGES_FILE, ProcessedDataset, load_processed
from ml.evaluation.figures import save_confusion_matrix, save_training_curves
from ml.evaluation.metrics import accuracy_by_group, classification_metrics
from ml.inference.eye_state import EyeStatePredictor, export_eye_state_model
from ml.models.eye_state.cnn import EyeStateCNN
from ml.scripts.train_eye_state import default_run_name
from ml.training.config import experiment_from_dict
from ml.training.data import ProcessedImageDataset, build_transform, make_loader
from ml.training.trainer import BEST_CHECKPOINT, RUN_FILE, resolve_device, run_epoch

BREAKDOWN_COLUMNS = ("sensor", "glasses", "lighting", "reflections", "gender")


def evaluate_split(
    model: torch.nn.Module,
    dataset: ProcessedDataset,
    dataset_dir: Path,
    split: str,
    *,
    device: torch.device,
    batch_size: int,
    num_workers: int,
) -> tuple[pd.DataFrame, np.ndarray, np.ndarray, float]:
    """Predict every image of ``split`` without augmentation.

    Returns the split's manifest rows, their labels, their logits and the mean loss.
    """
    metadata = dataset.metadata
    rows = dataset.rows(split)
    labels = dataset.manifest[metadata["label_column"]].to_numpy()[rows]
    normalization = metadata["normalization"]
    loader = make_loader(
        ProcessedImageDataset(
            dataset_dir / IMAGES_FILE, rows, labels,
            build_transform(normalization["mean"], normalization["std"]),
        ),
        batch_size=batch_size, shuffle=False, num_workers=num_workers, device=device,
    )
    loss, loader_labels, logits = run_epoch(model, loader, device, use_amp=False)
    return dataset.manifest.loc[rows], loader_labels, logits, loss


def subject_summary(subjects: pd.Series, labels: np.ndarray, predictions: np.ndarray) -> dict[str, Any]:
    per_subject = accuracy_by_group(subjects, labels, predictions)
    accuracies = sorted(entry["accuracy"] for entry in per_subject.values())
    return {
        "subjects": len(per_subject),
        "min_accuracy": accuracies[0],
        "median_accuracy": float(np.median(accuracies)),
        "max_accuracy": accuracies[-1],
        "per_subject": per_subject,
    }


def check_inference_on_files(
    predictor: EyeStatePredictor,
    images_root: Path,
    manifest: pd.DataFrame,
    labels: np.ndarray,
    batch_probabilities: np.ndarray,
    *,
    samples: int,
    seed: int,
) -> dict[str, Any]:
    """Classify original image files through the exported model on the CPU.

    This exercises the real inference path (open file, resize, normalise,
    predict) and compares it with the batch evaluation of the same images.
    """
    chosen = np.sort(np.random.default_rng(seed).choice(len(manifest), size=min(samples, len(manifest)), replace=False))
    images = []
    for relative_path in manifest["path"].iloc[chosen]:
        with Image.open(images_root / relative_path) as image:
            images.append(image.copy())

    predictions = predictor.predict(images)
    file_probabilities = np.array([[p.probabilities[name] for name in predictor.class_names] for p in predictions])
    file_classes = file_probabilities.argmax(axis=1)

    started = time.perf_counter()
    for image in images[:200]:
        predictor.predict([image])
    latency_ms = 1000 * (time.perf_counter() - started) / min(200, len(images))

    return {
        "files": len(chosen),
        "accuracy": float((file_classes == labels[chosen]).mean()),
        "agreement_with_batch_evaluation": float(
            (file_classes == batch_probabilities[chosen].argmax(axis=1)).mean()
        ),
        "max_probability_difference": float(np.abs(file_probabilities - batch_probabilities[chosen]).max()),
        "cpu_milliseconds_per_image": round(latency_ms, 2),
    }


def evaluate_run(run_name: str, *, device: torch.device, inference_samples: int = 1000) -> dict[str, Any]:
    """Evaluate the best checkpoint of ``run_name``, export it and write the report."""
    run_dir = paths.artifacts_dir() / "checkpoints" / "eye_state" / run_name
    if not (run_dir / BEST_CHECKPOINT).exists():
        raise SystemExit(f"No trained model at {run_dir}. Run: python -m ml.scripts.train_eye_state")
    report_dir = paths.artifacts_dir() / "reports" / "eye_state" / run_name
    export_dir = paths.artifacts_dir() / "exported" / "eye_state" / run_name

    checkpoint = torch.load(run_dir / BEST_CHECKPOINT, map_location=device, weights_only=True)
    config = experiment_from_dict(checkpoint["config"])
    class_names: list[str] = checkpoint["class_names"]
    dataset_config = load_dataset_config(config.dataset)
    dataset = load_processed(dataset_config.processed_dir)
    run_info = json.loads((run_dir / RUN_FILE).read_text(encoding="utf-8"))
    if dataset.metadata["images"]["sha256"] != run_info["dataset"]["images_sha256"]:
        raise SystemExit("The processed dataset differs from the one this model was trained on.")

    model = EyeStateCNN(config.model.channels, num_classes=len(class_names), dropout=config.model.dropout)
    model.load_state_dict(checkpoint["model"])
    model.to(device)

    logging.info("Evaluating epoch %d of run '%s' on %s", checkpoint["epoch"], run_name, device)
    results: dict[str, Any] = {}
    outputs: dict[str, tuple[pd.DataFrame, np.ndarray, np.ndarray]] = {}
    for split in ("val", "test"):
        manifest, labels, logits, loss = evaluate_split(
            model, dataset, dataset_config.processed_dir, split, device=device,
            batch_size=config.training.batch_size * 2, num_workers=config.training.num_workers,
        )
        results[split] = {"loss": loss, **classification_metrics(labels, logits.argmax(axis=1), class_names)}
        save_confusion_matrix(
            results[split]["confusion_matrix"], class_names, report_dir / f"confusion_matrix_{split}.png",
            title=f"{split} ({len(labels):,} images)",
        )
        outputs[split] = (manifest, labels, logits)

    manifest, labels, logits = outputs["test"]
    predictions = logits.argmax(axis=1)
    results["test"]["by_attribute"] = {
        column: {
            ATTRIBUTE_VALUES[column][int(value)]: entry
            for value, entry in accuracy_by_group(manifest[column], labels, predictions).items()
        }
        for column in BREAKDOWN_COLUMNS
    }
    results["test"]["by_subject"] = subject_summary(manifest["subject_id"], labels, predictions)

    spec = {
        "architecture": "EyeStateCNN",
        "model": checkpoint["config"]["model"],
        "class_names": class_names,
        "preprocessing": {
            "image_size": checkpoint["image_size"],
            "color": "grayscale",
            "resample": dataset.metadata["config"]["preprocessing"]["resample"],
            **checkpoint["normalization"],
        },
        "training": {
            "run_name": run_name,
            "epoch": checkpoint["epoch"],
            "config": checkpoint["config"],
            "dataset": run_info["dataset"],
            "device": run_info["device"],
            "summary": run_info["summary"],
        },
        "metrics": {
            split: {key: results[split][key] for key in ("images", "accuracy", "macro_f1", "per_class")}
            for split in results
        },
    }
    export_eye_state_model(checkpoint["model"], spec, export_dir)

    if dataset_config.images_root.is_dir():
        logging.info("Checking inference on original image files")
        results["inference_check"] = check_inference_on_files(
            EyeStatePredictor.load(export_dir, device="cpu"), dataset_config.images_root,
            manifest, labels, torch.softmax(torch.from_numpy(logits), dim=1).numpy(),
            samples=inference_samples, seed=config.training.seed,
        )
        # Study mistakes on validation images, never on test images: changing
        # the model after looking at test errors would make the test score
        # an over-optimistic estimate.
        val_manifest, val_labels, val_logits = outputs["val"]
        mistakes = val_manifest[val_logits.argmax(axis=1) != val_labels]
        if not mistakes.empty:
            save_sample_grid(
                dataset_config.images_root, mistakes, report_dir / "validation_errors.png",
                by=dataset.metadata["label_column"], per_row=14,
                names={index: f"labelled {name}, predicted otherwise" for index, name in enumerate(class_names)},
            )
    else:
        logging.info("Raw images not found at %s; skipping the file inference check", dataset_config.images_root)

    save_training_curves(checkpoint["history"], report_dir / "training_curves.png", best_epoch=checkpoint["epoch"])
    report = {
        "run_name": run_name,
        "epoch": checkpoint["epoch"],
        "class_names": class_names,
        "training": run_info["summary"],
        **results,
        "report_dir": str(report_dir),
        "export_dir": str(export_dir),
    }
    (report_dir / "metrics.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    return report


def print_report(report: dict[str, Any]) -> None:
    class_names = report["class_names"]
    print(f"\nRun '{report['run_name']}', best epoch {report['epoch']}")
    print(f"{'split':<6}{'images':>8}{'accuracy':>10}{'macro-F1':>10}   " + "   ".join(f"{name} P / R / F1" for name in class_names))
    for split in ("val", "test"):
        entry = report[split]
        per_class = "   ".join(
            f"{entry['per_class'][name]['precision']:.3f} / {entry['per_class'][name]['recall']:.3f} / {entry['per_class'][name]['f1']:.3f}"
            for name in class_names
        )
        print(f"{split:<6}{entry['images']:>8}{entry['accuracy']:>10.4f}{entry['macro_f1']:>10.4f}   {per_class}")
    for column, groups in report["test"]["by_attribute"].items():
        print(f"test accuracy by {column:<12}: " + ", ".join(f"{name} {entry['accuracy']:.3f} (n={entry['images']})" for name, entry in groups.items()))
    subjects = report["test"]["by_subject"]
    print(f"test accuracy per subject   : min {subjects['min_accuracy']:.3f}, median {subjects['median_accuracy']:.3f}, max {subjects['max_accuracy']:.3f} over {subjects['subjects']} subjects")
    if "inference_check" in report:
        check = report["inference_check"]
        print(
            f"inference on {check['files']} raw files : accuracy {check['accuracy']:.4f}, "
            f"agreement with batch evaluation {check['agreement_with_batch_evaluation']:.4f}, "
            f"{check['cpu_milliseconds_per_image']} ms per image on CPU"
        )
    print(f"Report : {report['report_dir']}\nModel  : {report['export_dir']}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--run-name", help="run to evaluate (default: eye_state_cnn-local or -colab)")
    parser.add_argument("--device", default="auto", choices=["auto", "cuda", "cpu"])
    parser.add_argument("--inference-samples", type=int, default=1000, help="raw test files to classify one by one")
    arguments = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(message)s", datefmt="%H:%M:%S")

    report = evaluate_run(
        arguments.run_name or default_run_name("eye_state_cnn"),
        device=resolve_device(arguments.device),
        inference_samples=arguments.inference_samples,
    )
    print_report(report)


if __name__ == "__main__":
    main()
