from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from PIL import Image

from ml.datasets.inspection.images import duplicate_groups, scan_images
from ml.datasets.preprocessing.cleaning import duplicate_exclusions
from ml.datasets.preprocessing.images import pixel_statistics, to_model_array
from ml.tests.conftest import random_pixels, write_image


def test_scan_records_properties_and_flags_corrupt_files(tmp_path: Path) -> None:
    rng = np.random.default_rng(1)
    write_image(tmp_path / "good.png", random_pixels(rng, 20))
    write_image(tmp_path / "truncated.png", random_pixels(rng, 40))
    data = (tmp_path / "truncated.png").read_bytes()
    (tmp_path / "truncated.png").write_bytes(data[: len(data) // 2])
    (tmp_path / "not_an_image.png").write_text("hello", encoding="utf-8")

    frame = scan_images(tmp_path, ["good.png", "truncated.png", "not_an_image.png", "missing.png"])

    good = frame.iloc[0]
    assert (good["width"], good["height"], good["mode"]) == (20, 20, "L")
    assert pd.isna(good["error"])
    assert frame["error"].notna().tolist() == [False, True, True, True]
    assert frame["pixel_hash"].notna().tolist() == [True, False, False, False]


def test_duplicates_are_found_by_pixels_not_by_file_bytes(tmp_path: Path) -> None:
    rng = np.random.default_rng(2)
    original = random_pixels(rng, 24)
    Image.fromarray(original).save(tmp_path / "a.png", compress_level=1)
    Image.fromarray(original).save(tmp_path / "b.png", compress_level=9)
    write_image(tmp_path / "c.png", random_pixels(rng, 24))
    assert (tmp_path / "a.png").read_bytes() != (tmp_path / "b.png").read_bytes()

    frame = scan_images(tmp_path, ["a.png", "b.png", "c.png"])

    assert duplicate_groups(frame).tolist() == [0, 0, -1]


def test_duplicate_exclusions_keep_one_copy_but_drop_label_conflicts() -> None:
    frame = pd.DataFrame(
        {
            "pixel_hash": ["same", "same", "same", "clash", "clash", "unique"],
            "label": [1, 1, 1, 0, 1, 0],
        }
    )

    reasons = duplicate_exclusions(frame, label_column="label")

    assert reasons.fillna("keep").tolist() == [
        "keep",
        "duplicate",
        "duplicate",
        "label_conflict",
        "label_conflict",
        "keep",
    ]


def test_to_model_array_converts_colour_and_resizes() -> None:
    red = Image.new("RGB", (30, 20), (255, 0, 0))

    array = to_model_array(red, size=16)

    assert array.shape == (16, 16)
    assert array.dtype == np.uint8
    # ITU-R 601 luma: 0.299 * 255 = 76
    assert (array == 76).all()


def test_to_model_array_leaves_correctly_sized_gray_images_untouched() -> None:
    pixels = random_pixels(np.random.default_rng(3), 16)

    assert (to_model_array(Image.fromarray(pixels), size=16) == pixels).all()


def test_to_model_array_rejects_16_bit_images_and_unknown_filters() -> None:
    with pytest.raises(ValueError, match="mode"):
        to_model_array(Image.new("I;16", (16, 16)), size=16)
    with pytest.raises(ValueError, match="resample"):
        to_model_array(Image.new("L", (20, 20)), size=16, resample="cubic")


def test_pixel_statistics_use_only_the_selected_rows() -> None:
    images = np.zeros((6, 4, 4), dtype=np.uint8)
    images[1], images[4] = 51, 255
    images[5] = 200

    mean, std = pixel_statistics(images, np.array([4, 1]), chunk_size=1)

    assert mean == pytest.approx(0.6)
    assert std == pytest.approx(0.4)
