"""Download and unpack dataset archives reproducibly."""

import hashlib
import logging
import shutil
import urllib.request
import zipfile
from pathlib import Path

logger = logging.getLogger(__name__)

_CHUNK_BYTES = 1024 * 1024


def sha256_of_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(_CHUNK_BYTES):
            digest.update(chunk)
    return digest.hexdigest()


def download_file(url: str, destination: Path, *, expected_sha256: str | None = None) -> str:
    """Download ``url`` to ``destination`` and return the file's SHA-256.

    An interrupted download is resumed from the ``.part`` file. When
    ``expected_sha256`` is given, a mismatch raises ``ValueError`` so a
    corrupted or silently changed archive is never used.
    """
    if not destination.exists():
        destination.parent.mkdir(parents=True, exist_ok=True)
        partial = destination.with_name(destination.name + ".part")
        offset = partial.stat().st_size if partial.exists() else 0
        request = urllib.request.Request(url, headers={"Range": f"bytes={offset}-"} if offset else {})
        with urllib.request.urlopen(request, timeout=60) as response:
            # 206 = the server honoured the Range header; 200 = it restarted from byte 0.
            resumed = response.status == 206
            total = int(response.headers.get("Content-Length", 0)) + (offset if resumed else 0)
            done = offset if resumed else 0
            logger.info("Downloading %s (%.0f MB)%s", url, total / 1e6, " [resuming]" if resumed else "")
            last_decile = 10 * done // total if total else 0
            with partial.open("ab" if resumed else "wb") as handle:
                while chunk := response.read(_CHUNK_BYTES):
                    handle.write(chunk)
                    done += len(chunk)
                    if total and 10 * done // total > last_decile:
                        last_decile = 10 * done // total
                        logger.info("  %3d%%", 10 * last_decile)
        if total and done != total:
            raise OSError(f"Download incomplete: got {done} of {total} bytes. Run again to resume.")
        partial.rename(destination)
    else:
        logger.info("Archive already present: %s", destination)

    actual_sha256 = sha256_of_file(destination)
    if expected_sha256 and actual_sha256 != expected_sha256:
        raise ValueError(
            f"Checksum mismatch for {destination.name}: expected {expected_sha256}, "
            f"got {actual_sha256}. Delete the file and download it again."
        )
    return actual_sha256


def extract_zip(archive: Path, destination: Path) -> int:
    """Extract ``archive`` into ``destination`` and return the number of files.

    Extraction happens in a temporary sibling folder that is renamed at the end,
    so an interrupted run never leaves a half-extracted dataset behind.
    """
    if destination.exists():
        count = sum(1 for path in destination.rglob("*") if path.is_file())
        logger.info("Already extracted: %s (%d files)", destination, count)
        return count

    temporary = destination.with_name(destination.name + ".extracting")
    shutil.rmtree(temporary, ignore_errors=True)
    with zipfile.ZipFile(archive) as bundle:
        members = [member for member in bundle.infolist() if not member.is_dir()]
        logger.info("Extracting %d files to %s", len(members), destination)
        bundle.extractall(temporary)
    temporary.rename(destination)
    return len(members)
