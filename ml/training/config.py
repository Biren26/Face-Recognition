"""Typed training settings loaded from a TOML file in ``ml/configs/``."""

import tomllib
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from typing import Any

from ml.config import CONFIG_DIR


@dataclass(frozen=True)
class ModelConfig:
    channels: tuple[int, ...] = (16, 32, 64, 128)
    dropout: float = 0.3


@dataclass(frozen=True)
class TrainingSettings:
    epochs: int = 20
    batch_size: int = 256
    learning_rate: float = 1e-3
    weight_decay: float = 1e-4
    seed: int = 42
    early_stopping_patience: int = 0
    num_workers: int = 4
    mixed_precision: bool = True


@dataclass(frozen=True)
class AugmentationConfig:
    horizontal_flip: bool = True
    rotation_degrees: float = 10.0
    translate: float = 0.08
    scale: tuple[float, float] = (0.9, 1.1)
    brightness: float = 0.3
    contrast: float = 0.3


@dataclass(frozen=True)
class ExperimentConfig:
    name: str
    dataset: str
    model: ModelConfig
    training: TrainingSettings
    augmentation: AugmentationConfig

    def to_dict(self) -> dict[str, Any]:
        """Plain data (lists, not tuples) that survives a JSON or checkpoint round trip."""
        settings = asdict(self)
        settings["model"]["channels"] = list(self.model.channels)
        settings["augmentation"]["scale"] = list(self.augmentation.scale)
        return settings

    def with_training(self, **overrides: Any) -> "ExperimentConfig":
        """Copy with some ``[training]`` values replaced; ``None`` keeps the current value."""
        changes = {key: value for key, value in overrides.items() if value is not None}
        return replace(self, training=replace(self.training, **changes))


def experiment_from_dict(raw: dict[str, Any]) -> ExperimentConfig:
    model = dict(raw.get("model", {}))
    if "channels" in model:
        model["channels"] = tuple(model["channels"])
    augmentation = dict(raw.get("augmentation", {}))
    if "scale" in augmentation:
        augmentation["scale"] = tuple(augmentation["scale"])
    return ExperimentConfig(
        name=raw["name"],
        dataset=raw["dataset"],
        model=ModelConfig(**model),
        training=TrainingSettings(**raw.get("training", {})),
        augmentation=AugmentationConfig(**augmentation),
    )


def load_experiment_config(path: str | Path) -> ExperimentConfig:
    """Load a config by path, or by name relative to ``ml/configs`` (``eye_state_cnn``)."""
    config_path = Path(path)
    if not config_path.exists():
        config_path = CONFIG_DIR / f"{path}.toml"
    with config_path.open("rb") as handle:
        return experiment_from_dict(tomllib.load(handle))
