import numpy as np
import pandas as pd
import pytest
from PIL import Image

from ml.config import DatasetConfig
from ml.datasets.download import sha256_of_file
from ml.datasets.mrl_eye import CLASS_NAMES, read_annotations
from ml.datasets.preprocessing.images import to_model_array
from ml.datasets.preprocessing.pipeline import prepare_image_dataset
from ml.datasets.processed import load_processed
from ml.tests.conftest import IMAGES_PER_SUBJECT, SUBJECTS, random_pixels, write_image

TOTAL = SUBJECTS * IMAGES_PER_SUBJECT


def prepare(config: DatasetConfig) -> dict:
    annotations, problems = read_annotations(config.images_root)
    assert problems == []
    return prepare_image_dataset(
        annotations, config=config, label_column="eye_state", class_names=CLASS_NAMES
    )


def test_processed_dataset_matches_the_raw_images(tiny_dataset: DatasetConfig) -> None:
    metadata = prepare(tiny_dataset)

    dataset = load_processed(tiny_dataset.processed_dir, verify_checksums=True)
    assert dataset.images.shape == (TOTAL, 16, 16)
    assert dataset.images.dtype == np.uint8
    assert len(dataset.manifest) == TOTAL
    assert metadata["class_names"] == ["closed", "open"]

    for row in (0, 37, TOTAL - 1):
        record = dataset.manifest.iloc[row]
        with Image.open(tiny_dataset.images_root / record["path"]) as image:
            assert (record["width"], record["height"]) == image.size
            assert (dataset.images[row] == to_model_array(image, 16)).all()
        assert record["eye_state"] == int(record["path"].split("_")[4])


def test_no_subject_is_shared_between_splits(tiny_dataset: DatasetConfig) -> None:
    metadata = prepare(tiny_dataset)

    manifest = load_processed(tiny_dataset.processed_dir).manifest
    assert (manifest.groupby("subject_id")["split"].nunique() == 1).all()
    assert set(manifest["split"]) == {"train", "val", "test"}

    summary = metadata["split"]["summary"]
    assert list(summary) == ["train", "val", "test"]
    groups = [set(summary[name]["groups"]) for name in summary]
    assert sum(len(group) for group in groups) == len(set.union(*groups)) == SUBJECTS
    assert all(len(group) >= 2 for group in groups)
    assert sum(split["images"] for split in summary.values()) == TOTAL
    for name, split in summary.items():
        assert sum(split["classes"].values()) == split["images"] == (manifest["split"] == name).sum()


def test_normalisation_statistics_come_from_training_images_only(
    tiny_dataset: DatasetConfig,
) -> None:
    metadata = prepare(tiny_dataset)

    dataset = load_processed(tiny_dataset.processed_dir)
    train = dataset.images[dataset.rows("train")] / 255.0
    everything = dataset.images[:] / 255.0
    assert metadata["normalization"]["mean"] == pytest.approx(train.mean(), abs=1e-6)
    assert metadata["normalization"]["std"] == pytest.approx(train.std(), abs=1e-6)
    assert metadata["normalization"]["mean"] != pytest.approx(everything.mean(), abs=1e-6)


def test_duplicates_are_excluded_and_recorded(tiny_dataset: DatasetConfig) -> None:
    root = tiny_dataset.images_root
    rng = np.random.default_rng(9)
    same, clash = random_pixels(rng, 20), random_pixels(rng, 20)
    write_image(root / "s0001" / "s0001_00101_0_0_1_0_1_01.png", same)
    write_image(root / "s0001" / "s0001_00102_0_0_1_0_1_01.png", same)
    write_image(root / "s0002" / "s0002_00101_0_0_0_0_1_01.png", clash)
    write_image(root / "s0002" / "s0002_00102_0_0_1_0_1_01.png", clash)

    metadata = prepare(tiny_dataset)

    assert metadata["excluded"]["counts"] == {"label_conflict": 2, "duplicate": 1}
    assert metadata["manifest"]["rows"] == TOTAL + 1
    excluded = pd.read_csv(tiny_dataset.processed_dir / "excluded.csv")
    assert dict(zip(excluded["path"], excluded["reason"], strict=True)) == {
        "s0001/s0001_00102_0_0_1_0_1_01.png": "duplicate",
        "s0002/s0002_00101_0_0_0_0_1_01.png": "label_conflict",
        "s0002/s0002_00102_0_0_1_0_1_01.png": "label_conflict",
    }
    kept = set(load_processed(tiny_dataset.processed_dir).manifest["path"])
    assert "s0001/s0001_00101_0_0_1_0_1_01.png" in kept
    assert kept.isdisjoint(excluded["path"])


def test_unreadable_image_stops_the_run_until_it_is_excluded(
    tiny_dataset: DatasetConfig, make_config
) -> None:
    broken = "s0003/s0003_00999_0_0_1_0_1_01.png"
    (tiny_dataset.images_root / broken).write_bytes(b"not a png")

    with pytest.raises(ValueError, match="s0003_00999"):
        prepare(tiny_dataset)
    assert not tiny_dataset.processed_dir.exists()

    metadata = prepare(make_config(exclude=(broken,)))

    assert metadata["excluded"]["counts"] == {"configured": 1}
    assert metadata["manifest"]["rows"] == TOTAL


def test_preparation_is_reproducible(tiny_dataset: DatasetConfig) -> None:
    first = prepare(tiny_dataset)
    first_manifest = (tiny_dataset.processed_dir / "manifest.csv").read_bytes()

    second = prepare(tiny_dataset)

    assert second["images"]["sha256"] == first["images"]["sha256"]
    assert (tiny_dataset.processed_dir / "manifest.csv").read_bytes() == first_manifest
    assert second["split"] == first["split"]


def test_load_processed_detects_a_modified_file(tiny_dataset: DatasetConfig) -> None:
    prepare(tiny_dataset)
    manifest_file = tiny_dataset.processed_dir / "manifest.csv"
    original_checksum = sha256_of_file(manifest_file)
    manifest_file.write_text(
        manifest_file.read_text(encoding="utf-8").replace(",train", ",test", 1), encoding="utf-8"
    )
    assert sha256_of_file(manifest_file) != original_checksum

    with pytest.raises(ValueError, match="manifest.csv"):
        load_processed(tiny_dataset.processed_dir, verify_checksums=True)
