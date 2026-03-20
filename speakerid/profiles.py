from typing import Dict

import numpy as np
import librosa

from .config import (
    WINDOW_LENGTH,
    SAMPLE_RATE,
    NUM_PROFILE_SPEAKERS,
    SEGMENTS_PER_PROFILE,
    UNKNOWN_LABEL,
)


def generate_voice_profiles(
    embedding_model,
    train_df,
    num_speakers: int = NUM_PROFILE_SPEAKERS,
    segments_per_speaker: int = SEGMENTS_PER_PROFILE,
    segment_length: int = WINDOW_LENGTH,
    sample_rate: int = SAMPLE_RATE,
) -> Dict[str, np.ndarray]:
    """Generate mean 128-d embeddings (Voice Profiles) for selected speakers."""
    unique_speakers = train_df["ID"].unique()[:num_speakers]
    profiles: Dict[str, np.ndarray] = {}

    for speaker_id in unique_speakers:
        if speaker_id == UNKNOWN_LABEL:
            continue

        speaker_files = train_df[train_df["ID"] == speaker_id]["file_path"].tolist()
        if not speaker_files:
            continue

        embeddings = []
        for _ in range(segments_per_speaker):
            path = np.random.choice(speaker_files)
            try:
                y, _ = librosa.load(path, sr=sample_rate)
                if len(y) > segment_length:
                    max_offset = len(y) - segment_length
                    offset = np.random.randint(0, max_offset + 1)
                    segment = y[offset : offset + segment_length]
                else:
                    segment = np.pad(y, (0, segment_length - len(y)))

                segment_input = segment.reshape(1, segment_length).astype("float32")
                emb = embedding_model.predict(segment_input, verbose=0)[0]
                embeddings.append(emb)
            except Exception as exc:
                # Print the first few errors to aid debugging but
                # continue attempting other segments.
                print(f"Warning: failed to create embedding for {path}: {exc}")
                continue

        if embeddings:
            profiles[speaker_id] = np.mean(embeddings, axis=0)

    return profiles
