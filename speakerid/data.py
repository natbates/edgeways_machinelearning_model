"""Load LibriSpeech metadata and prepare training/validation splits.

This module reads speaker metadata, filters target speakers,
and produces stratified train/test splits for speaker identification.
"""

import json
import os
from typing import Optional, Tuple
import pandas as pd
import numpy as np
import soundfile as sf
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from .config import (
    DATA_ROOT,
    SPEAKERS_META,
    LIBRISPEECH_SUBSETS,
    MIN_SAMPLES_PER_SPEAKER,
    TEST_SIZE,
    RANDOM_STATE,
    UNKNOWN_LABEL,
    TARGET_SPEAKERS_CLEAN_100,
    TARGET_SPEAKERS_CLEAN_360,
    TARGET_SPEAKERS_OTHER_500,
    UNKNOWN_TRAIN_SAMPLES,
)


def load_speaker_metadata() -> pd.DataFrame:
    """Load LibriSpeech speaker metadata from SPEAKERS.TXT."""
    speakers_txt_path = os.path.join(DATA_ROOT, SPEAKERS_META)
    if not os.path.exists(speakers_txt_path):
        raise FileNotFoundError(f"Speaker metadata not found at {speakers_txt_path}")

    df = pd.read_csv(
        speakers_txt_path,
        sep="|",
        comment=";",
        header=None,
        engine="python",
        on_bad_lines="skip",
    )
    df = df.iloc[:, :2]
    df.columns = ["ID", "SEX"]
    df["ID"] = df["ID"].astype(str).str.strip()
    df["SEX"] = df["SEX"].astype(str).str.strip()
    return df


from typing import Optional


def scan_audio_files(max_bytes_per_subset: Optional[int] = None) -> pd.DataFrame:
    """Scan LibriSpeech directories for .flac files and speaker IDs.

    If max_bytes_per_subset is None, use all files in each subset.
    Otherwise stop after the requested byte budget is reached.
    """
    root_dir = os.path.join(DATA_ROOT)
    if not os.path.exists(root_dir):
        raise FileNotFoundError(
            f"Audio root directory not found at {root_dir}. "
            "Extract the LibriSpeech subsets before running this code."
        )

    subset_bytes = {subset: 0 for subset in LIBRISPEECH_SUBSETS}
    flac_data = []

    for root, _, files in os.walk(root_dir):
        rel = os.path.relpath(root, root_dir)
        subset = rel.split(os.sep)[0] if rel and rel != "." else ""
        if subset not in LIBRISPEECH_SUBSETS:
            continue

        for file in files:
            if not file.endswith(".flac"):
                continue
            file_path = os.path.join(root, file)
            try:
                file_size = os.path.getsize(file_path)
            except OSError:
                continue

            if max_bytes_per_subset is not None and subset_bytes.get(subset, 0) + file_size > max_bytes_per_subset:
                continue

            try:
                with sf.SoundFile(file_path) as sf_desc:
                    if sf_desc.frames <= 0:
                        continue
            except Exception:
                continue

            if max_bytes_per_subset is not None:
                subset_bytes[subset] += file_size
            speaker_id = file.split("-")[0]
            flac_data.append({"file_path": file_path, "ID": speaker_id})

    if not flac_data:
        raise RuntimeError(f"No .flac files found under {root_dir}")

    return pd.DataFrame(flac_data)


def build_master_dataframe() -> pd.DataFrame:
    """Return a dataframe that combines audio file paths with speaker metadata."""
    speaker_df = load_speaker_metadata()
    files_df = scan_audio_files()

    master_df = pd.merge(files_df, speaker_df, on="ID", how="inner")
    if master_df.empty:
        raise RuntimeError("Master dataframe is empty after merging metadata and files.")

    return master_df


def train_test_split_speakers(
    master_df: pd.DataFrame,
) -> Tuple[pd.DataFrame, pd.DataFrame, LabelEncoder]:
    """Filter low-sample speakers and split speakers into train/test sets.

    This also adds some unknown (silence/noise) examples to the training set
    so the model can learn a separate unknown-class representation.

    Returns train_df, test_df, and a fitted LabelEncoder.
    """
    speaker_counts = master_df["ID"].value_counts()
    valid_speakers = speaker_counts[speaker_counts >= MIN_SAMPLES_PER_SPEAKER].index

    # Map each speaker to the subset they belong to.
    master_df = master_df.copy()
    master_df["subset"] = master_df["file_path"].apply(
        lambda p: os.path.normpath(os.path.relpath(p, DATA_ROOT)).split(os.sep)[0]
    )
    speaker_subset = master_df.drop_duplicates(subset=["ID"]).set_index("ID")["subset"]

    subset_targets = {
        "train-clean-100": TARGET_SPEAKERS_CLEAN_100,
        "train-clean-360": TARGET_SPEAKERS_CLEAN_360,
        "train-other-500": TARGET_SPEAKERS_OTHER_500,
    }

    selected_speakers = []
    for subset_name, target_count in subset_targets.items():
        speakers_in_subset = [s for s in valid_speakers if speaker_subset.get(s) == subset_name]
        if len(speakers_in_subset) > target_count:
            speakers_in_subset = sorted(speakers_in_subset)[:target_count]
        selected_speakers.extend(speakers_in_subset)

    # Each subset target is enforced individually; no global cap is used.
    filtered_df = master_df[master_df["ID"].isin(selected_speakers)].copy()

    if filtered_df.empty:
        raise RuntimeError("No speakers with enough samples for stratified split.")


    # Per-speaker split (speaker is entirely either train or test)
    speaker_ids = filtered_df[filtered_df["ID"] != UNKNOWN_LABEL]["ID"].unique()
    n_total = len(speaker_ids)
    n_test = max(int(round(TEST_SIZE * n_total)), 8)
    if n_total - n_test < 1:
        n_test = n_total - 1  # always leave at least 1 for train
    # Shuffle for reproducibility
    rng = np.random.RandomState(RANDOM_STATE)
    shuffled = rng.permutation(speaker_ids)
    test_speakers = shuffled[:n_test]
    train_speakers = shuffled[n_test:]

    train_df = filtered_df[filtered_df["ID"].isin(train_speakers)].copy()
    test_df = filtered_df[filtered_df["ID"].isin(test_speakers)].copy()

    # Add unknown examples to training set only (keep test set speaker-only)
    unknown_count = UNKNOWN_TRAIN_SAMPLES
    unknown_df = pd.DataFrame(
        {
            "file_path": [""] * unknown_count,
            "ID": [UNKNOWN_LABEL] * unknown_count,
        }
    )
    train_df = pd.concat([train_df, unknown_df], ignore_index=True)

    # Keep the validation set focused on real speakers; unknown is train-only.
    train_df = train_df.reset_index(drop=True)
    test_df = test_df.reset_index(drop=True)

    # Label encoding based on full active set (train + test + unknown) to keep labels consistent.
    label_encoder = LabelEncoder()
    label_encoder.fit(pd.concat([train_df["ID"], test_df["ID"]], ignore_index=True))

    train_df["label"] = label_encoder.transform(train_df["ID"])
    test_df["label"] = label_encoder.transform(test_df["ID"])

    return train_df, test_df, label_encoder


def summarize_corpus(master_df, output_dir=None, n_preview=20):
    """Save corpus statistics for LibriSpeech dataset.

    Console logging is skipped to keep trusted output as screen-free summary image.
    """
    total_samples = len(master_df)
    unique_speakers = master_df["ID"].nunique()

    speaker_counts = master_df["ID"].value_counts().sort_values(ascending=False)
    speaker_stats = speaker_counts.describe()

    summary = {
        "total_samples": int(total_samples),
        "unique_speakers": int(unique_speakers),
        "samples_per_speaker": {
            "min": int(speaker_stats.get("min", 0)),
            "25%": float(speaker_stats.get("25%", 0.0)),
            "50%": float(speaker_stats.get("50%", 0.0)),
            "75%": float(speaker_stats.get("75%", 0.0)),
            "max": int(speaker_stats.get("max", 0)),
            "mean": float(speaker_stats.get("mean", 0.0)),
            "std": float(speaker_stats.get("std", 0.0)),
        },
    }

    if output_dir:
        os.makedirs(output_dir, exist_ok=True)

        # Only save the first preview rows here, since the full table can be large.
        sample_path = os.path.join(output_dir, "corpus_preview.csv")
        master_df.head(n_preview).to_csv(sample_path, index=False)

        summary_path = os.path.join(output_dir, "corpus_summary.json")
        with open(summary_path, "w") as fp:
            json.dump(summary, fp, indent=2)

    return summary

