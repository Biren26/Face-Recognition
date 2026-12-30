"""Inspect the raw MRL Eye Dataset and write a report with figures.

Run from the repository root (after ``python -m ml.scripts.download_mrl_eye``):

    python -m ml.scripts.inspect_mrl_eye

Nothing is modified. Output goes to ``artifacts/reports/mrl_eye/inspection/``:
``summary.json``, ``images.csv`` (one row per file) and PNG figures.
"""

import argparse
import json
import logging
from typing import Any

import pandas as pd

from ml.config import load_dataset_config
from ml.datasets.inspection.figures import save_sample_grid, save_size_histogram, save_stacked_counts
from ml.datasets.inspection.images import duplicate_groups, scan_images
from ml.datasets.inspection.summary import breakdown, duplicate_summary, image_summary
from ml.datasets.mrl_eye import ATTRIBUTE_VALUES, CLASS_NAMES, read_annotations


def summarise_subjects(frame: pd.DataFrame) -> dict[str, Any]:
    subjects = frame.groupby("subject_id").agg(
        images=("path", "size"),
        open_share=("eye_state", "mean"),
        gender=("gender", "first"),
        glasses_share=("glasses", "mean"),
        sensors=("sensor", lambda values: sorted(int(value) for value in values.unique())),
    )
    subjects["open_share"] = subjects["open_share"].round(4)
    subjects["glasses_share"] = subjects["glasses_share"].round(4)
    subjects["gender"] = subjects["gender"].map(ATTRIBUTE_VALUES["gender"])
    return {
        "count": len(subjects),
        "images_min": int(subjects["images"].min()),
        "images_median": int(subjects["images"].median()),
        "images_max": int(subjects["images"].max()),
        "by_gender": {str(k): int(v) for k, v in subjects["gender"].value_counts().items()},
        # Subjects showing (almost) one eye state only: for them, recognising
        # the person is enough to guess the label.
        "single_state_subjects": int(
            ((subjects["open_share"] < 0.05) | (subjects["open_share"] > 0.95)).sum()
        ),
        "per_subject": subjects.reset_index().to_dict(orient="records"),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--config", default="mrl_eye", help="config name or path to a .toml file")
    arguments = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(message)s", datefmt="%H:%M:%S")

    config = load_dataset_config(arguments.config)
    if not config.images_root.is_dir():
        raise SystemExit(
            f"Raw images not found at {config.images_root}. "
            "Run: python -m ml.scripts.download_mrl_eye"
        )
    target_size = config.preprocessing.image_size
    output = config.report_dir / "inspection"

    annotations, problems = read_annotations(config.images_root)
    logging.info("Parsed %d file names (%d problems); reading images", len(annotations), len(problems))
    frame = annotations.merge(scan_images(config.images_root, annotations["path"]), on="path")
    frame["duplicate_group"] = duplicate_groups(frame)
    readable = frame[frame["error"].isna()]

    summary = {
        "dataset": config.name,
        "source_url": config.source.url,
        "file_names": {
            "png_files": len(annotations) + len(problems),
            "parsed": len(annotations),
            "problems": problems[:20],
        },
        "images": image_summary(frame, target_size=target_size),
        "classes": {
            name: int((frame["eye_state"] == index).sum()) for index, name in enumerate(CLASS_NAMES)
        },
        "attributes": {
            name: breakdown(frame, name, names=values, positive_column="eye_state")
            for name, values in ATTRIBUTE_VALUES.items()
            if name != "eye_state"
        },
        "mean_intensity_by_lighting": {
            ATTRIBUTE_VALUES["lighting"][value]: round(float(mean), 1)
            for value, mean in readable.groupby("lighting")["mean_intensity"].mean().items()
        },
        "subjects": summarise_subjects(frame),
        "duplicates": duplicate_summary(frame, group_column="subject_id", label_column="eye_state"),
    }

    output.mkdir(parents=True, exist_ok=True)
    (output / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    frame.drop(columns="pixel_hash").to_csv(output / "images.csv", index=False, lineterminator="\n")

    logging.info("Drawing figures")
    names = ATTRIBUTE_VALUES
    save_sample_grid(config.images_root, readable, output / "samples_by_eye_state.png", by="eye_state", names=names["eye_state"])
    save_sample_grid(config.images_root, readable, output / "samples_by_sensor.png", by="sensor", names=names["sensor"])
    save_stacked_counts(
        frame, output / "eye_state_by_subject.png", index="subject_id", columns="eye_state",
        names=names["eye_state"], title="Images per subject by eye state",
    )
    save_size_histogram(
        readable[["width", "height"]].max(axis=1), output / "image_sizes.png",
        target_size=target_size, title="Original image size",
    )

    images, subjects, duplicates = summary["images"], summary["subjects"], summary["duplicates"]
    print(f"\nFiles        : {summary['file_names']['parsed']} parsed, {len(problems)} naming problems")
    print(f"Unreadable   : {images['unreadable']}")
    print(f"Pixel modes  : {images['modes']}   non-square: {images['non_square']}")
    print(f"Side length  : {images['side_px']}  (smaller than {target_size}px: {images['share_smaller_than_target']:.1%})")
    print(f"Classes      : {summary['classes']}")
    print(f"Subjects     : {subjects['count']} ({subjects['by_gender']}), {subjects['images_min']}-{subjects['images_max']} images each")
    print(f"               {subjects['single_state_subjects']} subjects show one eye state in over 95% of their images")
    print(f"Duplicates   : {duplicates}")
    print(f"Report       : {output}")


if __name__ == "__main__":
    main()
