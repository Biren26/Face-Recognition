"""Read a dataset written by ``ml.datasets.preprocessing.pipeline``."""

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from ml.datasets.download import sha256_of_file

IMAGES_FILE = "images.npy"
MANIFEST_FILE = "manifest.csv"
EXCLUDED_FILE = "excluded.csv"
METADATA_FILE = "metadata.json"


@dataclass(frozen=True)
class ProcessedDataset:
    manifest: pd.DataFrame
    """One row per image; ``row`` is the image's index in ``images``."""
    images: np.ndarray
    """Memory-mapped ``uint8`` array of shape ``(N, size, size)``; rows load on access."""
    metadata: dict[str, Any]

    def rows(self, split: str) -> np.ndarray:
        """Indices into ``images`` of all images in ``split``."""
        return self.manifest.index[self.manifest["split"] == split].to_numpy()


def load_processed(directory: Path, *, verify_checksums: bool = False) -> ProcessedDataset:
    """Open a processed dataset without loading the images into memory.

    Set ``verify_checksums`` after copying the folder to another machine (for
    example to Google Drive) to confirm that the files arrived intact.
    """
    metadata = json.loads((directory / METADATA_FILE).read_text(encoding="utf-8"))
    if verify_checksums:
        for entry in (metadata["images"], metadata["manifest"]):
            if sha256_of_file(directory / entry["file"]) != entry["sha256"]:
                raise ValueError(f"{entry['file']} does not match the checksum in {METADATA_FILE}")

    manifest = pd.read_csv(directory / MANIFEST_FILE, dtype={"path": str, "split": str})
    images = np.load(directory / IMAGES_FILE, mmap_mode="r")
    if len(manifest) != len(images) or not (manifest["row"] == manifest.index).all():
        raise ValueError(f"{MANIFEST_FILE} and {IMAGES_FILE} in {directory} do not belong together")
    return ProcessedDataset(manifest=manifest, images=images, metadata=metadata)
