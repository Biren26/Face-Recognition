import zipfile
from pathlib import Path

import pytest

from ml.datasets.download import download_file, extract_zip, sha256_of_file


@pytest.fixture
def archive(tmp_path: Path) -> Path:
    path = tmp_path / "server" / "data.zip"
    path.parent.mkdir()
    with zipfile.ZipFile(path, "w") as bundle:
        bundle.writestr("data/a.txt", "alpha")
        bundle.writestr("data/sub/b.txt", "beta")
    return path


def test_download_verifies_the_checksum(tmp_path: Path, archive: Path) -> None:
    destination = tmp_path / "raw" / "data.zip"
    checksum = sha256_of_file(archive)

    assert download_file(archive.as_uri(), destination, expected_sha256=checksum) == checksum
    assert destination.read_bytes() == archive.read_bytes()
    assert not destination.with_name("data.zip.part").exists()

    with pytest.raises(ValueError, match="Checksum mismatch"):
        download_file(archive.as_uri(), destination, expected_sha256="0" * 64)


def test_extract_is_complete_and_not_repeated(tmp_path: Path, archive: Path) -> None:
    destination = tmp_path / "extracted"

    assert extract_zip(archive, destination) == 2
    assert (destination / "data" / "sub" / "b.txt").read_text() == "beta"
    assert not destination.with_name("extracted.extracting").exists()

    (destination / "data" / "a.txt").write_text("edited")
    assert extract_zip(archive, destination) == 2
    assert (destination / "data" / "a.txt").read_text() == "edited"
