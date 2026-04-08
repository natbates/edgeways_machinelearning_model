from typing import Dict

import numpy as np
import librosa

from .mfcc_extraction import extract_mfcc_from_waveform
from .model import extract_model_embedding
from .training import generate_unknown_audio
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
        speaker_files = train_df[train_df["ID"] == speaker_id]["file_path"].tolist()

        if speaker_id == UNKNOWN_LABEL:
            # create an explicit 'unknown' profile from generated unknown audio
            embeddings = []
            for _ in range(segments_per_speaker):
                try:
                    segment = generate_unknown_audio(segment_length)
                    mfcc_input = extract_mfcc_from_waveform(segment.astype("float32"))
                    mfcc_input = np.expand_dims(mfcc_input, axis=0)
                    mfcc_input = np.expand_dims(mfcc_input, axis=-1)
                    emb = embedding_model.predict(mfcc_input, verbose=0)[0]
                    embeddings.append(emb)
                except Exception as exc:
                    print(f"Warning: failed to create unknown embedding: {exc}")
                    continue

            if embeddings:
                emb_stack = np.vstack(embeddings)
                norm = np.linalg.norm(emb_stack, axis=1, keepdims=True)
                norm[norm == 0] = 1.0
                emb_normed = emb_stack / norm
                profile_vec = np.mean(emb_normed, axis=0)
                profile_norm = np.linalg.norm(profile_vec)
                if profile_norm > 0:
                    profile_vec = profile_vec / profile_norm
                profiles[UNKNOWN_LABEL] = profile_vec
            continue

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

                # Convert waveform to MFCC and feed into the model.
                mfcc_input = extract_mfcc_from_waveform(segment.astype("float32"))
                mfcc_input = np.expand_dims(mfcc_input, axis=0)
                mfcc_input = np.expand_dims(mfcc_input, axis=-1)
                emb_pred = embedding_model.predict(mfcc_input, verbose=0)
                emb = extract_model_embedding(emb_pred)
                if emb.ndim > 1:
                    emb = emb[0]
                embeddings.append(emb)
            except Exception as exc:
                # Print the first few errors to aid debugging but
                # continue attempting other segments.
                print(f"Warning: failed to create embedding for {path}: {exc}")
                continue

        if embeddings:
            emb_stack = np.vstack(embeddings)
            # normalize per-embedding vector to unit length, then average
            norm = np.linalg.norm(emb_stack, axis=1, keepdims=True)
            norm[norm == 0] = 1.0
            emb_normed = emb_stack / norm
            profile_vec = np.mean(emb_normed, axis=0)

            # normalize profile vector too, so cosine uses angular similarity correctly
            profile_norm = np.linalg.norm(profile_vec)
            if profile_norm > 0:
                profile_vec = profile_vec / profile_norm

            profiles[speaker_id] = profile_vec

    return profiles
