import os
from typing import Tuple

import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder

from .config import (
    DATA_ROOT,
    TRAIN_SUBDIR,
    SPEAKERS_META,
    MIN_SAMPLES_PER_SPEAKER,
    TEST_SIZE,
    RANDOM_STATE,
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


def scan_audio_files() -> pd.DataFrame:
    """Scan train-clean-100 for .flac files and extract speaker IDs."""
    root_dir = os.path.join(DATA_ROOT, TRAIN_SUBDIR)
    if not os.path.exists(root_dir):
        raise FileNotFoundError(
            f"Audio root directory not found at {root_dir}. "
            "Make sure train-clean-100 is extracted correctly."
        )

    flac_data = []
    for root, _, files in os.walk(root_dir):
        for file in files:
            if file.endswith(".flac"):
                speaker_id = file.split("-")[0]
                flac_data.append({
                    "file_path": os.path.join(root, file),
                    "ID": speaker_id,
                })

    if not flac_data:
        raise RuntimeError(f"No .flac files found under {root_dir}")

    return pd.DataFrame(flac_data)


def build_master_dataframe() -> pd.DataFrame:
    """Build the master dataframe linking audio paths to speaker metadata."""
    speaker_df = load_speaker_metadata()
    files_df = scan_audio_files()

    master_df = pd.merge(files_df, speaker_df, on="ID", how="inner")
    if master_df.empty:
        raise RuntimeError("Master dataframe is empty after merging metadata and files.")

    return master_df


def train_test_split_speakers(
    master_df: pd.DataFrame,
) -> Tuple[pd.DataFrame, pd.DataFrame, LabelEncoder]:
    """Filter low-sample speakers and perform stratified train/test split.

    Returns train_df, test_df, and fitted LabelEncoder.
    """
    speaker_counts = master_df["ID"].value_counts()
    valid_speakers = speaker_counts[speaker_counts >= MIN_SAMPLES_PER_SPEAKER].index
    filtered_df = master_df[master_df["ID"].isin(valid_speakers)].copy()

    if filtered_df.empty:
        raise RuntimeError("No speakers with enough samples for stratified split.")

    label_encoder = LabelEncoder()
    filtered_df["label"] = label_encoder.fit_transform(filtered_df["ID"])

    train_df, test_df = train_test_split(
        filtered_df,
        test_size=TEST_SIZE,
        random_state=RANDOM_STATE,
        stratify=filtered_df["ID"],
        shuffle=True,
    )

    return train_df.reset_index(drop=True), test_df.reset_index(drop=True), label_encoder
