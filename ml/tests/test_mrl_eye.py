from pathlib import Path

import numpy as np
import pytest

from ml.datasets.mrl_eye import MrlEyeAnnotation, parse_filename, read_annotations
from ml.tests.conftest import write_image


def test_parse_filename_decodes_all_eight_fields() -> None:
    annotation = parse_filename("s0012_04519_1_0_1_2_0_03.png")

    assert annotation == MrlEyeAnnotation(
        subject_id="s0012",
        image_id=4519,
        gender=1,
        glasses=0,
        eye_state=1,
        reflections=2,
        lighting=0,
        sensor=3,
    )


def test_parse_filename_accepts_example_from_the_dataset_documentation() -> None:
    # annotation.txt inside the archive shows a 3-digit subject ID.
    annotation = parse_filename("s001_00123_0_0_0_0_0_01.png")

    assert annotation.subject_id == "s001"
    assert annotation.image_id == 123
    assert annotation.eye_state == 0


@pytest.mark.parametrize(
    "name",
    [
        "s0001_00001_0_0_0_0_0.png",
        "s0001_00001_0_0_0_0_0_01_extra.png",
        "x0001_00001_0_0_0_0_0_01.png",
        "s0001_0000a_0_0_0_0_0_01.png",
        "s0001_00001_0_0_2_0_0_01.png",
        "s0001_00001_0_0_-1_0_0_01.png",
        "s0001_00001_0_0_0_3_0_01.png",
        "s0001_00001_0_0_0_0_0_04.png",
        "notes.png",
    ],
    ids=[
        "too-few-fields",
        "too-many-fields",
        "bad-subject",
        "non-numeric-image-id",
        "eye-state-out-of-range",
        "negative-eye-state",
        "reflections-out-of-range",
        "unknown-sensor",
        "unrelated-file",
    ],
)
def test_parse_filename_rejects_malformed_names(name: str) -> None:
    with pytest.raises(ValueError, match=name.removesuffix(".png")):
        parse_filename(name)


def test_read_annotations_reports_files_it_cannot_trust(tmp_path: Path) -> None:
    pixels = np.zeros((8, 8), dtype=np.uint8)
    write_image(tmp_path / "s0002" / "s0002_00001_0_0_1_0_0_01.png", pixels)
    write_image(tmp_path / "s0001" / "s0001_00002_1_0_0_0_0_02.png", pixels)
    write_image(tmp_path / "s0001" / "s0003_00001_0_0_1_0_0_01.png", pixels)
    write_image(tmp_path / "s0001" / "thumbnail.png", pixels)
    (tmp_path / "annotation.txt").write_text("not an image", encoding="utf-8")

    frame, problems = read_annotations(tmp_path)

    assert frame["path"].tolist() == [
        "s0001/s0001_00002_1_0_0_0_0_02.png",
        "s0002/s0002_00001_0_0_1_0_0_01.png",
    ]
    assert frame["eye_state"].tolist() == [0, 1]
    assert frame["sensor"].tolist() == [2, 1]
    assert len(problems) == 2
    assert any("s0003_00001" in problem and "folder" in problem for problem in problems)
    assert any("thumbnail" in problem for problem in problems)
