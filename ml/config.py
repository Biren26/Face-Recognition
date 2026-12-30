"""Typed dataset-preparation settings loaded from a TOML file in ``ml/configs/``."""

import tomllib
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

from ml import paths

CONFIG_DIR = Path(__file__).resolve().parent / "configs"


@dataclass(frozen=True)
class SourceConfig:
    url: str
    archive: str
    sha256: str
    extract_to: str
    images_root: str


@dataclass(frozen=True)
class OutputConfig:
    processed_dir: str
    report_dir: str


@dataclass(frozen=True)
class PreprocessingConfig:
    image_size: int
    resample: str = "bilinear"
    remove_duplicates: bool = True
    exclude: tuple[str, ...] = ()


@dataclass(frozen=True)
class SplitConfig:
    group_column: str
    fractions: dict[str, float]
    balance_columns: tuple[str, ...] = ()
    min_groups: int = 1
    seed: int = 42
    trials: int = 2000


@dataclass(frozen=True)
class DatasetConfig:
    name: str
    source: SourceConfig
    output: OutputConfig
    preprocessing: PreprocessingConfig
    split: SplitConfig
    config_path: Path = field(compare=False)

    @property
    def archive_path(self) -> Path:
        return paths.datasets_dir() / self.source.archive

    @property
    def extract_dir(self) -> Path:
        return paths.datasets_dir() / self.source.extract_to

    @property
    def images_root(self) -> Path:
        return paths.datasets_dir() / self.source.images_root

    @property
    def processed_dir(self) -> Path:
        return paths.datasets_dir() / self.output.processed_dir

    @property
    def report_dir(self) -> Path:
        return paths.artifacts_dir() / self.output.report_dir

    def to_dict(self) -> dict[str, Any]:
        """Settings as plain data, for saving next to the outputs they produced."""
        settings = asdict(self)
        del settings["config_path"]
        return settings


def load_dataset_config(path: str | Path) -> DatasetConfig:
    """Load a config by path, or by name relative to ``ml/configs`` (``mrl_eye``)."""
    config_path = Path(path)
    if not config_path.exists():
        config_path = CONFIG_DIR / f"{path}.toml"
    with config_path.open("rb") as handle:
        raw = tomllib.load(handle)

    preprocessing = dict(raw["preprocessing"])
    preprocessing["exclude"] = tuple(preprocessing.get("exclude", ()))
    split = dict(raw["split"])
    split["balance_columns"] = tuple(split.get("balance_columns", ()))

    return DatasetConfig(
        name=raw["name"],
        source=SourceConfig(**raw["source"]),
        output=OutputConfig(**raw["output"]),
        preprocessing=PreprocessingConfig(**preprocessing),
        split=SplitConfig(**split),
        config_path=config_path.resolve(),
    )
