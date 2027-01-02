import json
import pickle
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from PIL import Image

torch = pytest.importorskip("torch", reason="PyTorch is installed separately (requirements-torch.txt)")

from ml import paths  # noqa: E402
from ml.config import DatasetConfig  # noqa: E402
from ml.datasets.mrl_eye import CLASS_NAMES, read_annotations  # noqa: E402
from ml.datasets.preprocessing.pipeline import prepare_image_dataset  # noqa: E402
from ml.datasets.processed import IMAGES_FILE, ProcessedDataset, load_processed  # noqa: E402
from ml.evaluation.metrics import accuracy_by_group, classification_metrics  # noqa: E402
from ml.inference.eye_state import EyeStatePredictor  # noqa: E402
from ml.models.eye_state.cnn import EyeStateCNN  # noqa: E402
from ml.scripts.evaluate_eye_state import evaluate_run  # noqa: E402
from ml.training import trainer  # noqa: E402
from ml.training.config import (  # noqa: E402
    AugmentationConfig,
    ExperimentConfig,
    ModelConfig,
    TrainingSettings,
    load_experiment_config,
)
from ml.training.data import ProcessedImageDataset, build_transform  # noqa: E402

CPU = torch.device("cpu")


@pytest.fixture
def processed(tiny_dataset: DatasetConfig) -> ProcessedDataset:
    annotations, _ = read_annotations(tiny_dataset.images_root)
    prepare_image_dataset(
        annotations, config=tiny_dataset, label_column="eye_state", class_names=CLASS_NAMES
    )
    return load_processed(tiny_dataset.processed_dir)


@pytest.fixture
def experiment(tiny_dataset: DatasetConfig) -> ExperimentConfig:
    return ExperimentConfig(
        name="tiny",
        dataset=str(tiny_dataset.config_path),
        model=ModelConfig(channels=(8, 16), dropout=0.1),
        training=TrainingSettings(
            epochs=5, batch_size=16, learning_rate=0.01, num_workers=0, mixed_precision=False
        ),
        augmentation=AugmentationConfig(rotation_degrees=5.0, brightness=0.1, contrast=0.1),
    )


def run_training(
    experiment: ExperimentConfig, processed: ProcessedDataset, tiny_dataset: DatasetConfig,
    run_name: str = "run", **options: object,
) -> tuple[dict, Path]:
    run_dir = paths.artifacts_dir() / "checkpoints" / "eye_state" / run_name
    summary = trainer.train(
        experiment, processed, tiny_dataset.processed_dir, run_dir, device=CPU, **options
    )
    return summary, run_dir


def history_without_timing(run_dir: Path) -> list[dict]:
    history = json.loads((run_dir / trainer.HISTORY_FILE).read_text())
    return [{key: value for key, value in record.items() if key != "seconds"} for record in history]


def test_model_maps_any_image_size_to_one_logit_per_class() -> None:
    model = EyeStateCNN(channels=(4, 8), num_classes=2).eval()

    assert model(torch.zeros(3, 1, 64, 64)).shape == (3, 2)
    assert model(torch.zeros(5, 1, 16, 16)).shape == (5, 2)


def test_shipped_config_builds_the_documented_model() -> None:
    config = load_experiment_config("eye_state_cnn")

    model = EyeStateCNN(config.model.channels, num_classes=2, dropout=config.model.dropout)

    assert sum(parameter.numel() for parameter in model.parameters()) == 97_650
    assert config.to_dict() == json.loads(json.dumps(config.to_dict()))


def test_dataset_standardises_pixels_and_augments_only_when_asked(
    processed: ProcessedDataset, tiny_dataset: DatasetConfig
) -> None:
    images_path = tiny_dataset.processed_dir / IMAGES_FILE
    rows = processed.rows("train")
    labels = processed.manifest["eye_state"].to_numpy()[rows]
    plain = ProcessedImageDataset(images_path, rows, labels, build_transform(0.4, 0.2))
    augmented = ProcessedImageDataset(
        images_path, rows, labels, build_transform(0.4, 0.2, AugmentationConfig())
    )

    tensor, label = plain[3]

    expected = (torch.from_numpy(np.array(processed.images[rows[3]])).float() / 255 - 0.4) / 0.2
    assert tensor.shape == (1, 16, 16)
    assert torch.allclose(tensor[0], expected, atol=1e-6)
    assert label == labels[3]
    assert torch.equal(plain[3][0], tensor)
    assert not torch.equal(augmented[3][0], augmented[3][0])
    # Worker processes receive a pickled copy; it must reopen the file itself.
    clone = pickle.loads(pickle.dumps(plain))
    assert torch.equal(clone[3][0], tensor)


def test_training_learns_and_saves_loadable_checkpoints(
    experiment: ExperimentConfig, processed: ProcessedDataset, tiny_dataset: DatasetConfig
) -> None:
    summary, run_dir = run_training(experiment, processed, tiny_dataset)

    assert summary["epochs_run"] == 5
    assert summary["best_val_macro_f1"] > 0.9
    history = history_without_timing(run_dir)
    assert history[-1]["train_loss"] < history[0]["train_loss"]
    assert history[0]["learning_rate"] == pytest.approx(0.01)
    assert history[-1]["learning_rate"] < history[0]["learning_rate"]

    best = torch.load(run_dir / trainer.BEST_CHECKPOINT, weights_only=True)
    assert best["epoch"] == summary["best_epoch"]
    assert best["class_names"] == ["closed", "open"]
    assert best["config"] == experiment.to_dict()
    run = json.loads((run_dir / trainer.RUN_FILE).read_text())
    assert run["dataset"]["images_sha256"] == processed.metadata["images"]["sha256"]
    assert run["mixed_precision"] is False


def test_same_seed_gives_the_same_training_run(
    experiment: ExperimentConfig, processed: ProcessedDataset, tiny_dataset: DatasetConfig
) -> None:
    _, first = run_training(experiment, processed, tiny_dataset, "first")
    _, second = run_training(experiment, processed, tiny_dataset, "second")
    _, other = run_training(experiment.with_training(seed=7), processed, tiny_dataset, "other")

    assert history_without_timing(first) == history_without_timing(second)
    assert history_without_timing(first) != history_without_timing(other)


def test_interrupted_run_resumes_where_it_stopped(
    experiment: ExperimentConfig, processed: ProcessedDataset, tiny_dataset: DatasetConfig,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    save_checkpoint = trainer._save_checkpoint

    def interrupt_after_second_epoch(state: dict, path: Path) -> None:
        save_checkpoint(state, path)
        if path.name == trainer.LAST_CHECKPOINT and state["epoch"] == 2:
            raise KeyboardInterrupt

    monkeypatch.setattr(trainer, "_save_checkpoint", interrupt_after_second_epoch)
    with pytest.raises(KeyboardInterrupt):
        run_training(experiment, processed, tiny_dataset)
    monkeypatch.setattr(trainer, "_save_checkpoint", save_checkpoint)
    run_dir = paths.artifacts_dir() / "checkpoints" / "eye_state" / "run"
    before = torch.load(run_dir / trainer.LAST_CHECKPOINT, weights_only=True)
    assert before["epoch"] == 2

    with pytest.raises(ValueError, match="settings differ"):
        run_training(experiment.with_training(batch_size=8), processed, tiny_dataset, resume=True)
    summary, _ = run_training(experiment, processed, tiny_dataset, resume=True)

    history = history_without_timing(run_dir)
    assert [record["epoch"] for record in history] == [1, 2, 3, 4, 5]
    assert history[:2] == [
        {key: value for key, value in record.items() if key != "seconds"}
        for record in before["history"]
    ]
    # The learning-rate schedule continues instead of restarting.
    assert history[2]["learning_rate"] < history[1]["learning_rate"]
    assert summary["epochs_run"] == 5


def test_early_stopping_ends_a_run_that_stopped_improving(
    experiment: ExperimentConfig, processed: ProcessedDataset, tiny_dataset: DatasetConfig
) -> None:
    frozen = experiment.with_training(learning_rate=0.0, early_stopping_patience=1)

    summary, _ = run_training(frozen, processed, tiny_dataset)

    assert summary["stopped_early"] is True
    assert summary["epochs_run"] == 2
    assert summary["best_epoch"] == 1


def test_classification_metrics_on_a_known_confusion_matrix() -> None:
    labels = np.array([0] * 10 + [1] * 10)
    predictions = np.array([0] * 8 + [1] * 2 + [1] * 6 + [0] * 4)

    metrics = classification_metrics(labels, predictions, ["closed", "open"])

    assert metrics["confusion_matrix"] == [[8, 2], [4, 6]]
    assert metrics["accuracy"] == pytest.approx(0.7)
    closed, opened = metrics["per_class"]["closed"], metrics["per_class"]["open"]
    assert closed["precision"] == pytest.approx(8 / 12)
    assert closed["recall"] == pytest.approx(0.8)
    assert opened["precision"] == pytest.approx(6 / 8)
    assert opened["recall"] == pytest.approx(0.6)
    assert metrics["macro_f1"] == pytest.approx((closed["f1"] + opened["f1"]) / 2)

    groups = pd.Series(["a"] * 10 + ["b"] * 10)
    assert accuracy_by_group(groups, labels, predictions) == {
        "a": {"images": 10, "accuracy": pytest.approx(0.8)},
        "b": {"images": 10, "accuracy": pytest.approx(0.6)},
    }


def test_evaluation_exports_a_model_that_predicts_raw_files_identically(
    experiment: ExperimentConfig, processed: ProcessedDataset, tiny_dataset: DatasetConfig
) -> None:
    run_training(experiment, processed, tiny_dataset)

    report = evaluate_run("run", device=CPU, inference_samples=50)

    test_rows = processed.rows("test")
    assert report["test"]["images"] == len(test_rows)
    assert report["test"]["accuracy"] > 0.9
    assert np.sum(report["test"]["confusion_matrix"]) == len(test_rows)
    check = report["inference_check"]
    assert check["files"] == len(test_rows)
    assert check["agreement_with_batch_evaluation"] == 1.0
    assert check["max_probability_difference"] < 1e-5
    assert check["accuracy"] == pytest.approx(report["test"]["accuracy"])

    export_dir = Path(report["export_dir"])
    spec = json.loads((export_dir / "model.json").read_text())
    assert spec["class_names"] == ["closed", "open"]
    assert spec["preprocessing"] == {
        "image_size": 16,
        "color": "grayscale",
        "resample": "bilinear",
        "mean": processed.metadata["normalization"]["mean"],
        "std": processed.metadata["normalization"]["std"],
    }
    assert json.loads((Path(report["report_dir"]) / "metrics.json").read_text())["epoch"] == report["epoch"]

    # A colour copy of a raw file must be classified like the grayscale original.
    predictor = EyeStatePredictor.load(export_dir)
    record = processed.manifest.loc[test_rows[0]]
    with Image.open(tiny_dataset.images_root / record["path"]) as image:
        gray, colour = predictor.predict([image, image.convert("RGB")])
    assert gray.label == colour.label == CLASS_NAMES[record["eye_state"]]
    assert gray.probabilities == pytest.approx(colour.probabilities, abs=1e-6)
    assert sum(gray.probabilities.values()) == pytest.approx(1.0)
