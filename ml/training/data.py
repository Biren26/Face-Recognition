"""PyTorch datasets and loaders over a processed image dataset."""

import os
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset
from torchvision.transforms import v2

from ml.training.config import AugmentationConfig


def build_transform(
    mean: float, std: float, augmentation: AugmentationConfig | None = None
) -> v2.Compose:
    """Image transform: optional random augmentation, then standardisation.

    Pass ``augmentation`` for training data only. Validation, test and
    inference inputs must stay unmodified so results are comparable.
    Standardising to ``(pixel / 255 - mean) / std`` gives the network inputs
    centred on 0 with unit spread, which makes optimisation better behaved.
    """
    steps: list[torch.nn.Module] = []
    if augmentation is not None:
        if augmentation.horizontal_flip:
            steps.append(v2.RandomHorizontalFlip())
        steps.append(
            v2.RandomAffine(
                degrees=augmentation.rotation_degrees,
                translate=(augmentation.translate, augmentation.translate),
                scale=augmentation.scale,
            )
        )
        steps.append(
            v2.ColorJitter(brightness=augmentation.brightness, contrast=augmentation.contrast)
        )
    steps += [v2.ToDtype(torch.float32, scale=True), v2.Normalize(mean=[mean], std=[std])]
    return v2.Compose(steps)


class ProcessedImageDataset(Dataset[tuple[torch.Tensor, int]]):
    """Selected rows of a processed ``images.npy`` with their labels.

    The array is memory-mapped: only the rows of the current batch are read
    from disk. It is opened on first use rather than in ``__init__`` so that
    every DataLoader worker process gets its own file handle.
    """

    def __init__(
        self, images_path: Path, rows: np.ndarray, labels: np.ndarray, transform: v2.Compose
    ) -> None:
        if len(rows) != len(labels):
            raise ValueError("rows and labels must have the same length")
        self.images_path = Path(images_path)
        self.rows = np.asarray(rows, dtype=np.int64)
        self.labels = np.asarray(labels, dtype=np.int64)
        self.transform = transform
        self._images: np.ndarray | None = None

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, int]:
        if self._images is None:
            self._images = np.load(self.images_path, mmap_mode="r")
        # Copy the row out of the read-only map and add the channel dimension.
        pixels = torch.from_numpy(np.array(self._images[self.rows[index]])).unsqueeze(0)
        return self.transform(pixels), int(self.labels[index])

    def __getstate__(self) -> dict[str, object]:
        # Never send an open memory map to a worker process.
        return {**self.__dict__, "_images": None}


def make_loader(
    dataset: Dataset,
    *,
    batch_size: int,
    shuffle: bool,
    num_workers: int,
    device: torch.device,
    seed: int = 0,
) -> DataLoader:
    workers = min(num_workers, os.cpu_count() or 1)
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=workers,
        # Page-locked memory makes the copy to the GPU faster.
        pin_memory=device.type == "cuda",
        # Starting worker processes is slow; keep them alive between epochs.
        persistent_workers=workers > 0,
        # A seeded generator makes the shuffling order reproducible.
        generator=torch.Generator().manual_seed(seed),
    )
