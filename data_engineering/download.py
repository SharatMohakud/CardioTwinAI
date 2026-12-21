"""Download dataset files into data/raw, with size limits and checksum checks."""
from __future__ import annotations

import hashlib
import logging
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import requests

from data_engineering.sources import DatasetSource, RemoteFile

logger = logging.getLogger("cardiotwin.download")

CHUNK_SIZE = 1024 * 64
TIMEOUT_SECONDS = 60


class DownloadError(RuntimeError):
    """A file could not be downloaded or did not match its published checksum."""


def sha256_of(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(CHUNK_SIZE):
            digest.update(chunk)
    return digest.hexdigest()


def read_checksums(path: Path) -> dict[str, str]:
    """Parse a PhysioNet SHA256SUMS.txt file into {filename: hash}."""
    checksums: dict[str, str] = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        parts = line.split(maxsplit=1)
        if len(parts) == 2:
            checksums[parts[1].strip()] = parts[0].lower()
    return checksums


def download_file(remote: RemoteFile, folder: Path) -> Path:
    """Download one file. A partial download never replaces a complete file."""
    target = folder / remote.filename
    partial = folder / f"{remote.filename}.part"
    target.parent.mkdir(parents=True, exist_ok=True)  # some file names include subfolders
    received = 0
    try:
        with requests.get(remote.url, stream=True, timeout=TIMEOUT_SECONDS) as response:
            response.raise_for_status()
            with partial.open("wb") as handle:
                for chunk in response.iter_content(CHUNK_SIZE):
                    received += len(chunk)
                    if received > remote.max_bytes:
                        raise DownloadError(
                            f"{remote.filename} is larger than the {remote.max_bytes} byte limit"
                        )
                    handle.write(chunk)
        if received == 0:
            raise DownloadError(f"{remote.filename} is empty")
        partial.replace(target)
    except requests.RequestException as exc:
        raise DownloadError(f"could not download {remote.url}: {exc}") from exc
    finally:
        partial.unlink(missing_ok=True)
    logger.info("downloaded %s (%d bytes)", target.name, received)
    return target


def verify_checksums(source: DatasetSource, folder: Path) -> None:
    """Check every downloaded file against the publisher's checksum list, if any."""
    if source.checksum_file is None:
        return
    expected = read_checksums(folder / source.checksum_file)
    for remote in source.files:
        if remote.filename == source.checksum_file:
            continue
        if remote.filename not in expected:
            raise DownloadError(f"no published checksum for {remote.filename}")
        if sha256_of(folder / remote.filename) != expected[remote.filename]:
            raise DownloadError(
                f"checksum mismatch for {remote.filename}; run again with --force"
            )
        logger.info("checksum OK: %s", remote.filename)


def download_dataset(source: DatasetSource, raw_dir: Path, force: bool = False) -> Path:
    """Download a dataset's missing files (all of them with `force`) and verify them."""
    folder = raw_dir / source.key
    folder.mkdir(parents=True, exist_ok=True)
    for remote in source.files:
        if (folder / remote.filename).exists() and not force:
            logger.info("already present: %s", remote.filename)
        else:
            download_file(remote, folder)
    verify_checksums(source, folder)
    return folder


def _fetch_verified(
    session: requests.Session, url: str, target: Path, checksum: str, attempts: int
) -> int:
    """Download one small file into memory, check it, then save it. Returns its size."""
    for attempt in range(1, attempts + 1):
        try:
            response = session.get(url, timeout=TIMEOUT_SECONDS)
            response.raise_for_status()
            body = response.content
            if hashlib.sha256(body).hexdigest() != checksum:
                raise DownloadError(f"checksum mismatch for {target.name}")
            target.parent.mkdir(parents=True, exist_ok=True)
            partial = target.with_name(target.name + ".part")
            partial.write_bytes(body)
            partial.replace(target)
            return len(body)
        except (requests.RequestException, DownloadError) as exc:
            if attempt == attempts:
                raise DownloadError(f"could not download {url}: {exc}") from exc
            time.sleep(2**attempt)
    raise AssertionError("unreachable")


def download_many(
    base_url: str,
    checksums: dict[str, str],
    folder: Path,
    workers: int = 16,
    attempts: int = 4,
) -> dict[str, int]:
    """Download many small files in parallel. Every file is checked, also those already there.

    Can be stopped and started again: files that are present and correct are skipped.
    """
    counts = {"already_present": 0, "downloaded": 0, "bytes": 0}
    missing = []
    for name, checksum in checksums.items():
        target = folder / name
        if target.exists() and sha256_of(target) == checksum:
            counts["already_present"] += 1
            counts["bytes"] += target.stat().st_size
        else:
            missing.append(name)
    logger.info("%d files present, %d to download", counts["already_present"], len(missing))

    local = threading.local()

    def fetch(name: str) -> int:
        if not hasattr(local, "session"):  # one connection per thread, reused for speed
            local.session = requests.Session()
        return _fetch_verified(
            local.session, f"{base_url}/{name}", folder / name, checksums[name], attempts
        )

    failures: list[str] = []
    with ThreadPoolExecutor(workers) as pool:
        futures = [pool.submit(fetch, name) for name in missing]
        for done, future in enumerate(as_completed(futures), start=1):
            try:
                counts["bytes"] += future.result()
                counts["downloaded"] += 1
            except DownloadError as exc:
                failures.append(str(exc))
                logger.warning("%s", exc)
                if len(failures) >= 50:  # the connection is probably down
                    pool.shutdown(wait=False, cancel_futures=True)
                    break
            if done % 2000 == 0:
                logger.info("%d of %d downloaded", done, len(missing))
    if failures:
        raise DownloadError(f"{len(failures)} files failed; run again to continue. {failures[0]}")
    return counts
