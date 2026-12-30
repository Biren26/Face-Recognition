"""Build a processed dataset from annotated raw images.

Steps, in order: validate every image, drop duplicates, split by group, resize
into one array, compute normalisation statistics, write the files. Raw data is
only read, never modified.

Output folder::

    images.npy      uint8 array (N, size, size); row i belongs to manifest row i
    manifest.csv    one row per kept image: annotations, original size, split
    excluded.csv    every image that was left out, and why
    metadata.json   settings, checksums, split summary, normalisation statistics
"""

import json
import logging
import shutil
from collections.abc import Sequence
from datetime import UTC, datetime
from typing import Any

import numpy as np
import pandas as pd

from ml.config import DatasetConfig
from ml.datasets.download import sha256_of_file
from ml.datasets.inspection.images import scan_images
from ml.datasets.preprocessing.cleaning import duplicate_exclusions
from ml.datasets.preprocessing.images import pack_images, pixel_statistics
from ml.datasets.preprocessing.splitting import split_by_group
from ml.datasets.processed import EXCLUDED_FILE, IMAGES_FILE, MANIFEST_FILE, METADATA_FILE
from ml.environment import package_versions

logger = logging.getLogger(__name__)

CONFIGURED = "configured"


def summarise_splits(
    manifest: pd.DataFrame,
    *,
    split_names: Sequence[str],
    group_column: str,
    label_column: str,
    class_names: Sequence[str],
    balance_columns: Sequence[str],
) -> dict[str, Any]:
    """Size, group list, class counts and balance-column mix of every split."""
    summary: dict[str, Any] = {}
    for split in split_names:
        rows = manifest[manifest["split"] == split]
        class_counts = rows[label_column].value_counts()
        summary[split] = {
            "images": len(rows),
            "share": round(len(rows) / len(manifest), 4),
            "groups": sorted(rows[group_column].astype(str).unique()),
            "classes": {
                name: int(class_counts.get(index, 0)) for index, name in enumerate(class_names)
            },
            "balance": {
                column: {
                    str(value): round(share, 4)
                    for value, share in rows[column].value_counts(normalize=True).sort_index().items()
                }
                for column in balance_columns
                if column != label_column
            },
        }
    return summary


def prepare_image_dataset(
    annotations: pd.DataFrame,
    *,
    config: DatasetConfig,
    label_column: str,
    class_names: Sequence[str],
) -> dict[str, Any]:
    """Create the processed dataset described by ``config`` and return its metadata.

    ``annotations`` needs a ``path`` column (relative to ``config.images_root``),
    the label column, the split's group column and its balance columns.
    """
    settings = config.preprocessing
    frame = annotations.sort_values("path", ignore_index=True)
    reasons = pd.Series(None, index=frame.index, dtype=object)
    reasons[frame["path"].isin(settings.exclude)] = CONFIGURED

    logger.info("Checking %d images", int(reasons.isna().sum()))
    candidates = frame[reasons.isna()]
    scanned = scan_images(config.images_root, candidates["path"]).set_index(candidates.index)
    unreadable = scanned[scanned["error"].notna()]
    if not unreadable.empty:
        listing = "\n".join(f"  {row.path}: {row.error}" for row in unreadable.itertuples())
        raise ValueError(
            f"{len(unreadable)} image(s) cannot be read. Fix them or list them under "
            f"[preprocessing] exclude in {config.config_path.name}:\n{listing}"
        )
    frame = frame.join(scanned[["width", "height", "pixel_hash"]])

    if settings.remove_duplicates:
        kept = reasons.isna()
        reasons[kept] = duplicate_exclusions(frame[kept], label_column=label_column)

    excluded = frame.loc[reasons.notna(), ["path"]].assign(reason=reasons[reasons.notna()])
    manifest = (
        frame[reasons.isna()]
        .drop(columns="pixel_hash")
        .astype({"width": int, "height": int})
        .reset_index(drop=True)
    )
    logger.info("Keeping %d images, excluding %d", len(manifest), len(excluded))

    split = split_by_group(
        manifest,
        group_column=config.split.group_column,
        fractions=config.split.fractions,
        balance_columns=config.split.balance_columns,
        min_groups=config.split.min_groups,
        seed=config.split.seed,
        trials=config.split.trials,
    )
    manifest["split"] = manifest[config.split.group_column].astype(str).map(split.assignments)
    manifest.insert(0, "row", manifest.index)

    # Build in a temporary folder and swap it in at the end, so a failed or
    # interrupted run never leaves a half-written dataset behind.
    output = config.processed_dir
    building = output.with_name(output.name + ".building")
    shutil.rmtree(building, ignore_errors=True)
    building.mkdir(parents=True)

    logger.info("Resizing to %dx%d (%s)", settings.image_size, settings.image_size, settings.resample)
    pack_images(
        config.images_root,
        manifest["path"].tolist(),
        building / IMAGES_FILE,
        size=settings.image_size,
        resample=settings.resample,
    )
    images = np.load(building / IMAGES_FILE, mmap_mode="r")
    train_rows = manifest.index[manifest["split"] == "train"].to_numpy()
    mean, std = pixel_statistics(images, train_rows)
    del images

    manifest.to_csv(building / MANIFEST_FILE, index=False, lineterminator="\n")
    excluded.to_csv(building / EXCLUDED_FILE, index=False, lineterminator="\n")

    metadata: dict[str, Any] = {
        "dataset": config.name,
        "created_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "config": config.to_dict(),
        "label_column": label_column,
        "class_names": list(class_names),
        "images": {
            "file": IMAGES_FILE,
            "shape": [len(manifest), settings.image_size, settings.image_size],
            "dtype": "uint8",
            "sha256": sha256_of_file(building / IMAGES_FILE),
        },
        "manifest": {
            "file": MANIFEST_FILE,
            "rows": len(manifest),
            "sha256": sha256_of_file(building / MANIFEST_FILE),
        },
        "excluded": {
            "file": EXCLUDED_FILE,
            "counts": {str(k): int(v) for k, v in excluded["reason"].value_counts().items()},
        },
        "split": {
            "imbalance_score": split.score,
            "summary": summarise_splits(
                manifest,
                split_names=list(config.split.fractions),
                group_column=config.split.group_column,
                label_column=label_column,
                class_names=class_names,
                balance_columns=config.split.balance_columns,
            ),
        },
        # Standardise inputs as (pixel / 255 - mean) / std. Computed on the
        # training split only, so no information leaks from validation or test.
        "normalization": {"mean": round(mean, 6), "std": round(std, 6), "computed_on": "train"},
        "packages": package_versions(),
    }
    (building / METADATA_FILE).write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")

    shutil.rmtree(output, ignore_errors=True)
    building.rename(output)
    logger.info("Processed dataset written to %s", output)
    return metadata
