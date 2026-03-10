"""Utilities to download and extract the LibriSpeech train-clean-100 subset.

This keeps all downloading logic in Python (no notebook `!wget` calls).
"""

from __future__ import annotations

import os
import tarfile
import urllib.request

from .config import DATA_ROOT, LIBRISPEECH_URL, LIBRISPEECH_ARCHIVE, TRAIN_SUBDIR, SPEAKERS_META


def _archive_path() -> str:
    """Return the path where the tar.gz archive should live."""
    # Store archive in project root (one level above DATA_ROOT/LibriSpeech)
    root = os.path.dirname(os.path.dirname(os.path.abspath(DATA_ROOT)))
    return os.path.join(root, LIBRISPEECH_ARCHIVE)


def dataset_present() -> bool:
    """Check if LibriSpeech train-clean-100 and metadata exist under DATA_ROOT."""
    speakers_txt = os.path.join(DATA_ROOT, SPEAKERS_META)
    train_root = os.path.join(DATA_ROOT, TRAIN_SUBDIR)
    return os.path.isfile(speakers_txt) and os.path.isdir(train_root)


def download_archive() -> str:
    """Download the LibriSpeech archive if not already present.

    Returns path to the downloaded archive.
    """
    archive_path = _archive_path()
    if os.path.exists(archive_path):
        print(f"LibriSpeech archive already exists at {archive_path}")
        return archive_path

    os.makedirs(os.path.dirname(archive_path), exist_ok=True)
    print(f"Downloading LibriSpeech (train-clean-100) from {LIBRISPEECH_URL}...")
    print("This file is several GB; it may take a while.")

    def _progress(block_num: int, block_size: int, total_size: int) -> None:
        if total_size <= 0:
            return
        downloaded = block_num * block_size
        percent = min(100.0, downloaded * 100.0 / total_size)
        print(f"\rDownloaded {percent:5.1f}%", end="")

    urllib.request.urlretrieve(LIBRISPEECH_URL, archive_path, _progress)
    print("\nDownload complete.")
    return archive_path


def extract_archive(archive_path: str) -> None:
    """Extract the train-clean-100 archive into extracted_data/LibriSpeech."""
    target_root = os.path.dirname(os.path.abspath(DATA_ROOT))
    os.makedirs(target_root, exist_ok=True)

    print(f"Extracting {archive_path} to {target_root}...")
    with tarfile.open(archive_path, "r:gz") as tar:
        tar.extractall(target_root)
    print("Extraction complete.")


def ensure_librispeech_available() -> None:
    """Ensure LibriSpeech train-clean-100 is downloaded and extracted.

    Safe to call multiple times; it will be a no-op if data is already
    present under DATA_ROOT.
    """
    if dataset_present():
        print(f"LibriSpeech data already present under {DATA_ROOT}.")
        return

    archive_path = download_archive()
    extract_archive(archive_path)

    if not dataset_present():
        raise RuntimeError(
            "LibriSpeech data still not found after extraction. Check paths and permissions."
        )

    print(f"LibriSpeech dataset is ready under {DATA_ROOT}.")
