"""Describe the machine the code runs on: Python, libraries, GPU and data folders."""

import importlib.metadata
import os
import platform
import sys
from typing import Any

from ml import paths

# Distribution names as published on PyPI.
TRACKED_PACKAGES = ("numpy", "pandas", "pillow", "scikit-learn", "matplotlib", "torch", "torchvision")


def package_versions() -> dict[str, str | None]:
    """Installed version of each tracked package, or ``None`` if it is missing."""
    versions: dict[str, str | None] = {}
    for name in TRACKED_PACKAGES:
        try:
            versions[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            versions[name] = None
    return versions


def is_colab() -> bool:
    return "google.colab" in sys.modules or "COLAB_RELEASE_TAG" in os.environ


def torch_report() -> dict[str, Any]:
    """PyTorch and GPU details. Works (and says so) when PyTorch is not installed."""
    try:
        import torch
    except ImportError:
        return {"installed": False}

    report: dict[str, Any] = {
        "installed": True,
        "version": torch.__version__,
        "built_with_cuda": torch.version.cuda,
        "cuda_available": torch.cuda.is_available(),
        "device": "cuda" if torch.cuda.is_available() else "cpu",
    }
    if report["cuda_available"]:
        properties = torch.cuda.get_device_properties(0)
        report.update(
            gpu_name=properties.name,
            gpu_memory_gb=round(properties.total_memory / 1024**3, 2),
            cudnn_version=torch.backends.cudnn.version(),
        )
    return report


def collect_environment() -> dict[str, Any]:
    return {
        "python": platform.python_version(),
        "platform": platform.platform(),
        "cpu_count": os.cpu_count(),
        "colab": is_colab(),
        "packages": package_versions(),
        "torch": torch_report(),
        "datasets_dir": str(paths.datasets_dir()),
        "artifacts_dir": str(paths.artifacts_dir()),
    }
