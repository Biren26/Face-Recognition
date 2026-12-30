"""MRL Eye Dataset: annotation format and filename parser.

Source: http://mrl.cs.vsb.cz/eyedataset (Fusek, 2018).

The dataset has no label file. Each image's annotations are encoded in its
file name as eight underscore-separated fields, documented on the dataset page
and in the ``annotation.txt`` shipped inside the archive::

    s0001_00001_0_0_0_0_0_01.png
    |     |     | | | | | +-- sensor       01 RealSense, 02 IDS, 03 Aptina
    |     |     | | | | +---- lighting     0 bad, 1 good
    |     |     | | | +------ reflections  0 none, 1 low, 2 high
    |     |     | | +-------- eye state    0 closed, 1 open
    |     |     | +---------- glasses      0 no, 1 yes
    |     |     +------------ gender       0 male, 1 female
    |     +------------------ image number (restarts at 1 for every subject)
    +------------------------ subject ID   (also the name of the folder)
"""

import re
from dataclasses import asdict, dataclass
from pathlib import Path, PurePosixPath

import pandas as pd

# Index = label value stored in the file name; this order is the model's class order.
CLASS_NAMES = ("closed", "open")

ATTRIBUTE_VALUES: dict[str, dict[int, str]] = {
    "gender": {0: "male", 1: "female"},
    "glasses": {0: "no", 1: "yes"},
    "eye_state": dict(enumerate(CLASS_NAMES)),
    "reflections": {0: "none", 1: "low", 2: "high"},
    "lighting": {0: "bad", 1: "good"},
    "sensor": {1: "RealSense SR300 640x480", 2: "IDS Imaging 1280x1024", 3: "Aptina 752x480"},
}

_SUBJECT_PATTERN = re.compile(r"s\d+")


@dataclass(frozen=True)
class MrlEyeAnnotation:
    subject_id: str
    image_id: int
    gender: int
    glasses: int
    eye_state: int
    reflections: int
    lighting: int
    sensor: int


def parse_filename(name: str) -> MrlEyeAnnotation:
    """Decode the annotations from an MRL file name.

    Raises ``ValueError`` for a name that does not follow the documented format
    or carries a value outside the documented range, so a malformed file can
    never be turned silently into a wrong label.
    """
    tokens = PurePosixPath(name).stem.split("_")
    if len(tokens) != 8:
        raise ValueError(f"{name!r}: expected 8 underscore-separated fields, found {len(tokens)}")

    subject_id, *numbers = tokens
    if not _SUBJECT_PATTERN.fullmatch(subject_id):
        raise ValueError(f"{name!r}: subject ID {subject_id!r} is not 's' followed by digits")
    if not all(number.isascii() and number.isdigit() for number in numbers):
        raise ValueError(f"{name!r}: every field after the subject ID must be a number")

    image_id, *attributes = (int(number) for number in numbers)
    for (field_name, allowed), value in zip(ATTRIBUTE_VALUES.items(), attributes, strict=True):
        if value not in allowed:
            raise ValueError(f"{name!r}: {field_name}={value} is not one of {sorted(allowed)}")

    return MrlEyeAnnotation(subject_id, image_id, *attributes)


def read_annotations(images_root: Path) -> tuple[pd.DataFrame, list[str]]:
    """Parse every PNG below ``images_root``.

    Returns one row per valid file (``path`` is relative to ``images_root``,
    with forward slashes) and a list of problems for files that were skipped.
    Rows are sorted by path, so the result does not depend on the file system.
    """
    rows: list[dict[str, object]] = []
    problems: list[str] = []

    for file in sorted(images_root.rglob("*.png")):
        relative = file.relative_to(images_root).as_posix()
        try:
            annotation = parse_filename(file.name)
        except ValueError as error:
            problems.append(str(error))
            continue
        if file.parent.name != annotation.subject_id:
            problems.append(f"{relative!r}: folder does not match subject {annotation.subject_id!r}")
            continue
        rows.append({"path": relative, **asdict(annotation)})

    frame = pd.DataFrame(rows, columns=["path", *MrlEyeAnnotation.__dataclass_fields__])
    return frame, problems
