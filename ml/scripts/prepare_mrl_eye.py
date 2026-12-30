"""Build the processed MRL Eye dataset: validate, de-duplicate, split by subject, resize.

Run from the repository root (after ``python -m ml.scripts.download_mrl_eye``):

    python -m ml.scripts.prepare_mrl_eye

Settings come from ``ml/configs/mrl_eye.toml``. Running again with the same
settings and raw data reproduces the same output.
"""

import argparse
import logging

from ml.config import load_dataset_config
from ml.datasets.mrl_eye import CLASS_NAMES, read_annotations
from ml.datasets.preprocessing.pipeline import prepare_image_dataset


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

    annotations, problems = read_annotations(config.images_root)
    if problems:
        listing = "\n".join(f"  {problem}" for problem in problems[:20])
        raise SystemExit(f"{len(problems)} file(s) do not follow the MRL naming format:\n{listing}")

    metadata = prepare_image_dataset(
        annotations, config=config, label_column="eye_state", class_names=CLASS_NAMES
    )

    print(f"\nImages kept: {metadata['manifest']['rows']}   excluded: {metadata['excluded']['counts']}")
    print(f"{'split':<6}{'images':>8}{'share':>8}{'subjects':>10}{'closed':>8}{'open':>8}{'open %':>8}")
    for name, split in metadata["split"]["summary"].items():
        closed, opened = split["classes"]["closed"], split["classes"]["open"]
        print(
            f"{name:<6}{split['images']:>8}{split['share']:>8.1%}{len(split['groups']):>10}"
            f"{closed:>8}{opened:>8}{opened / split['images']:>8.1%}"
        )
    normalization = metadata["normalization"]
    print(f"Train pixel mean {normalization['mean']:.4f}, std {normalization['std']:.4f} (0-1 scale)")
    print(f"Output: {config.processed_dir}")


if __name__ == "__main__":
    main()
