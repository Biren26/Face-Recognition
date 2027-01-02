"""Classify eye images with an exported eye-state model.

Run from the repository root (after ``python -m ml.scripts.evaluate_eye_state``):

    python -m ml.scripts.predict_eye_state path/to/eye.png another.jpg
    python -m ml.scripts.predict_eye_state datasets/raw/mrl_eye/extracted/mrlEyes_2018_01/s0001

Each input must be a crop of a single eye. Any size and 8-bit colour mode
works; folders are searched for PNG and JPEG files.
"""

import argparse
from pathlib import Path

from PIL import Image

from ml import paths
from ml.inference.eye_state import EyeStatePredictor
from ml.scripts.train_eye_state import default_run_name

IMAGE_SUFFIXES = {".png", ".jpg", ".jpeg"}


def collect_images(inputs: list[Path]) -> list[Path]:
    files: list[Path] = []
    for path in inputs:
        if path.is_dir():
            files += sorted(file for file in path.rglob("*") if file.suffix.lower() in IMAGE_SUFFIXES)
        elif path.is_file():
            files.append(path)
        else:
            raise SystemExit(f"Not found: {path}")
    return files


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("inputs", nargs="+", type=Path, help="image files or folders")
    parser.add_argument("--run-name", help="exported run to use (default: eye_state_cnn-local or -colab)")
    parser.add_argument("--model-dir", type=Path, help="exported model folder (overrides --run-name)")
    parser.add_argument("--device", default="cpu", choices=["cpu", "cuda"])
    parser.add_argument("--batch-size", type=int, default=256)
    arguments = parser.parse_args()

    model_dir = arguments.model_dir or (
        paths.artifacts_dir() / "exported" / "eye_state" / (arguments.run_name or default_run_name("eye_state_cnn"))
    )
    if not model_dir.is_dir():
        raise SystemExit(f"No exported model at {model_dir}. Run: python -m ml.scripts.evaluate_eye_state")
    files = collect_images(arguments.inputs)
    if not files:
        raise SystemExit("No image files found")

    predictor = EyeStatePredictor.load(model_dir, device=arguments.device)
    counts = dict.fromkeys(predictor.class_names, 0)
    for start in range(0, len(files), arguments.batch_size):
        batch = files[start : start + arguments.batch_size]
        images = []
        for file in batch:
            with Image.open(file) as image:
                images.append(image.copy())
        for file, prediction in zip(batch, predictor.predict(images), strict=True):
            counts[prediction.label] += 1
            print(f"{prediction.label:<7}{prediction.confidence:6.1%}  {file}")

    if len(files) > 1:
        print("\n" + ", ".join(f"{name}: {count}" for name, count in counts.items()) + f"  ({len(files)} images)")


if __name__ == "__main__":
    main()
