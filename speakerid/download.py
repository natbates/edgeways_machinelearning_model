"""Utilities to download and extract the LibriSpeech train-clean-100 subset.

This keeps all downloading logic in Python (no notebook `!wget` calls).
"""

from __future__ import annotations

import os
import tarfile
import urllib.request

from .config import (
    DATA_ROOT,
    LIBRISPEECH_ARCHIVE,
    LIBRISPEECH_SUBSETS,
    LIBRISPEECH_URLS,
    SPEAKERS_META,
)


def _archive_path(subset: str) -> str:
    """Return the path where the tar.gz archive should live for subset."""
    root = os.path.dirname(os.path.dirname(os.path.abspath(DATA_ROOT)))
    return os.path.join(root, f"{subset}.tar.gz")


def dataset_present() -> bool:
    """Check if LibriSpeech subsets and metadata exist under DATA_ROOT."""
    speakers_txt = os.path.join(DATA_ROOT, SPEAKERS_META)
    if not os.path.isfile(speakers_txt):
        return False
    for subset in LIBRISPEECH_SUBSETS:
        subset_path = os.path.join(DATA_ROOT, subset)
        if not os.path.isdir(subset_path):
            return False
    return True


def _ensure_archive_downloaded(subset: str):
    """Ensure the subset archive exists and is valid, re-download if corrupt."""
    archive_path = _archive_path(subset)
    if os.path.exists(archive_path):
        if not tarfile.is_tarfile(archive_path):
            print(f"Existing archive is not valid tar.gz, removing: {archive_path}")
            os.remove(archive_path)
        else:
            return archive_path
    return download_archive(subset)


def download_archive(subset: str) -> str:
    """Download a LibriSpeech subset archive if not already present.

    Returns path to the downloaded archive.
    """
    url = LIBRISPEECH_URLS.get(subset)
    if not url:
        raise ValueError(f"Unknown subset: {subset}")

    archive_path = _archive_path(subset)
    if os.path.exists(archive_path):
        print(f"LibriSpeech archive already exists at {archive_path}")
        return archive_path

    os.makedirs(os.path.dirname(archive_path), exist_ok=True)
    print(f"Downloading LibriSpeech ({subset}) from {url}...")
    print("This file is several GB; it may take a while.")

    def _progress(block_num: int, block_size: int, total_size: int) -> None:
        if total_size <= 0:
            return
        downloaded = block_num * block_size
        percent = min(100.0, downloaded * 100.0 / total_size)
        print(f"\rDownloaded {percent:5.1f}%", end="")

    urllib.request.urlretrieve(url, archive_path, _progress)
    print("\nDownload complete.")
    return archive_path


def extract_archive(archive_path: str) -> None:
    """Extract a LibriSpeech archive into extracted_data/LibriSpeech."""
    target_root = os.path.dirname(os.path.abspath(DATA_ROOT))
    os.makedirs(target_root, exist_ok=True)

    print(f"Extracting {archive_path} to {target_root}...")
    try:
        with tarfile.open(archive_path, "r:gz") as tar:
            tar.extractall(target_root)
    except (tarfile.ReadError, EOFError) as exc:
        print(f"Archive is corrupted: {archive_path} ({exc})")
        # Remove corrupt archive so re-download can happen
        if os.path.exists(archive_path):
            os.remove(archive_path)
        raise
    print("Extraction complete.")


def ensure_librispeech_available() -> None:
    """Ensure all configured LibriSpeech subsets are downloaded and extracted."""
    if dataset_present():
        print(f"LibriSpeech data already present under {DATA_ROOT}.")
        return

    for subset in LIBRISPEECH_SUBSETS:
        archive_path = _ensure_archive_downloaded(subset)
        try:
            extract_archive(archive_path)
        except (tarfile.ReadError, EOFError):
            print(f"Retrying download/extract for subset: {subset}")
            archive_path = download_archive(subset)
            extract_archive(archive_path)

    if not dataset_present():
        raise RuntimeError(
            "LibriSpeech data still not found after extraction. Check paths and permissions."
        )

    print(f"LibriSpeech dataset is ready under {DATA_ROOT}.")
