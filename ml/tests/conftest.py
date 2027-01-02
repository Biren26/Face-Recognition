"""Shared fixtures: a tiny synthetic dataset in the MRL Eye layout."""

from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from ml import paths
from ml.config import DatasetConfig, load_dataset_config

CONFIG_TEMPLATE = """
name = "tiny_eye"

[source]
url = "https://example.invalid/tiny.zip"
archive = "raw/tiny/tiny.zip"
sha256 = "unused"
extract_to = "raw/tiny/extracted"
images_root = "raw/tiny/extracted/images"

[output]
processed_dir = "processed/tiny"
report_dir = "reports/tiny"

[preprocessing]
image_size = 16
resample = "bilinear"
remove_duplicates = true
exclude = [{exclude}]

[split]
group_column = "subject_id"
balance_columns = ["eye_state"]
min_groups = 2
seed = 3
trials = 300

[split.fractions]
train = 0.6
val = 0.2
test = 0.2
"""

SUBJECTS = 9
IMAGES_PER_SUBJECT = 10


def write_image(path: Path, pixels: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(pixels).save(path)


def random_pixels(rng: np.random.Generator, side: int) -> np.ndarray:
    return rng.integers(0, 256, size=(side, side), dtype=np.uint8)


@pytest.fixture
def datasets_dir(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    monkeypatch.setenv(paths.DATASETS_DIR_ENV, str(tmp_path / "datasets"))
    monkeypatch.setenv(paths.ARTIFACTS_DIR_ENV, str(tmp_path / "artifacts"))
    return tmp_path / "datasets"


@pytest.fixture
def make_config(tmp_path: Path, datasets_dir: Path):
    """Write a config file and load it the same way the scripts do."""

    def _make_config(exclude: tuple[str, ...] = ()) -> DatasetConfig:
        config_file = tmp_path / "tiny_eye.toml"
        quoted = ", ".join(f'"{path}"' for path in exclude)
        config_file.write_text(CONFIG_TEMPLATE.format(exclude=quoted), encoding="utf-8")
        return load_dataset_config(config_file)

    return _make_config


@pytest.fixture
def tiny_dataset(make_config) -> DatasetConfig:
    """9 subjects x 10 unique images of mixed sizes, named like MRL Eye files.

    "Open" images are brighter than "closed" ones, so a model can learn the labels.
    """
    config = make_config()
    rng = np.random.default_rng(0)
    for subject in range(1, SUBJECTS + 1):
        for image in range(1, IMAGES_PER_SUBJECT + 1):
            eye_state = (subject + image) % 2
            name = f"s{subject:04d}_{image:05d}_0_0_{eye_state}_0_1_01.png"
            noise = random_pixels(rng, side=12 + (subject * image) % 30)
            pixels = (noise // 3 + 120 * eye_state).astype(np.uint8)
            write_image(config.images_root / f"s{subject:04d}" / name, pixels)
    return config
