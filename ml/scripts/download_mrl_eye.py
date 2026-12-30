"""Download the MRL Eye Dataset archive, verify it and extract it.

Run from the repository root:

    python -m ml.scripts.download_mrl_eye

Safe to run again: an existing archive is only re-verified and an existing
extraction is left untouched. The original archive is kept as the raw data.
"""

import argparse
import logging

from ml.config import load_dataset_config
from ml.datasets.download import download_file, extract_zip


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--config", default="mrl_eye", help="config name or path to a .toml file")
    arguments = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(message)s", datefmt="%H:%M:%S")

    config = load_dataset_config(arguments.config)
    checksum = download_file(
        config.source.url, config.archive_path, expected_sha256=config.source.sha256
    )
    logging.info("Archive verified: sha256 %s", checksum)

    file_count = extract_zip(config.archive_path, config.extract_dir)
    if not config.images_root.is_dir():
        raise SystemExit(f"Expected image folder is missing after extraction: {config.images_root}")
    logging.info("Raw dataset ready: %d files under %s", file_count, config.images_root)


if __name__ == "__main__":
    main()
