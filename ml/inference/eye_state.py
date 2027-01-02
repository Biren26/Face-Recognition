"""Eye-state inference: load an exported model and classify eye images.

This is the code path the backend will use. It applies exactly the training
preprocessing (``to_model_array`` plus the stored mean and standard deviation),
so an exported model folder is all that is needed to make predictions.

Exported folder::

    model.pt     network weights (a plain state dict)
    model.json   architecture settings, class names, preprocessing, metrics
"""

import json
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Self

import numpy as np
import torch
from PIL import Image

from ml.datasets.preprocessing.images import to_model_array
from ml.models.eye_state.cnn import EyeStateCNN

MODEL_FILE = "model.pt"
SPEC_FILE = "model.json"


def export_eye_state_model(
    state_dict: dict[str, torch.Tensor], spec: dict[str, Any], output_dir: Path
) -> None:
    """Write the weights and their description. ``spec`` needs ``model``,
    ``class_names`` and ``preprocessing`` (image_size, resample, mean, std)."""
    output_dir.mkdir(parents=True, exist_ok=True)
    torch.save({name: tensor.cpu() for name, tensor in state_dict.items()}, output_dir / MODEL_FILE)
    (output_dir / SPEC_FILE).write_text(json.dumps(spec, indent=2) + "\n", encoding="utf-8")


@dataclass(frozen=True)
class EyeStatePrediction:
    label: str
    confidence: float
    probabilities: dict[str, float]


class EyeStatePredictor:
    def __init__(self, model: EyeStateCNN, spec: dict[str, Any], device: torch.device) -> None:
        self.model = model.to(device).eval()
        self.device = device
        self.class_names: list[str] = spec["class_names"]
        preprocessing = spec["preprocessing"]
        self.image_size: int = preprocessing["image_size"]
        self.resample: str = preprocessing["resample"]
        self.mean: float = preprocessing["mean"]
        self.std: float = preprocessing["std"]

    @classmethod
    def load(cls, model_dir: Path, device: str = "cpu") -> Self:
        """Build the network described by ``model.json`` and load its weights."""
        spec = json.loads((model_dir / SPEC_FILE).read_text(encoding="utf-8"))
        model = EyeStateCNN(
            spec["model"]["channels"],
            num_classes=len(spec["class_names"]),
            dropout=spec["model"]["dropout"],
        )
        # weights_only=True refuses anything but tensors, so a tampered file
        # cannot execute code while loading.
        model.load_state_dict(torch.load(model_dir / MODEL_FILE, map_location="cpu", weights_only=True))
        return cls(model, spec, torch.device(device))

    @torch.inference_mode()
    def predict_arrays(self, arrays: np.ndarray) -> np.ndarray:
        """Class probabilities ``(N, classes)`` for ``uint8`` arrays ``(N, size, size)``
        that were already produced by ``to_model_array``."""
        batch = torch.from_numpy(np.ascontiguousarray(arrays)).to(self.device)
        batch = (batch.float().unsqueeze(1) / 255.0 - self.mean) / self.std
        # Softmax turns the logits into probabilities that sum to 1.
        return torch.softmax(self.model(batch), dim=1).cpu().numpy()

    def predict(self, images: Sequence[Image.Image]) -> list[EyeStatePrediction]:
        """Classify eye crops of any size or colour mode."""
        arrays = np.stack([to_model_array(image, self.image_size, self.resample) for image in images])
        predictions = []
        for probabilities in self.predict_arrays(arrays):
            best = int(probabilities.argmax())
            predictions.append(
                EyeStatePrediction(
                    label=self.class_names[best],
                    confidence=float(probabilities[best]),
                    probabilities={
                        name: float(value)
                        for name, value in zip(self.class_names, probabilities, strict=True)
                    },
                )
            )
        return predictions
