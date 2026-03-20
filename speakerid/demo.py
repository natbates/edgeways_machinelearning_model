from typing import Dict, List, Tuple

import numpy as np
import librosa

from .config import (
    WINDOW_LENGTH,
    SAMPLE_RATE,
    NUM_DEMO_SEGMENTS,
    COSINE_MIN_CONFIDENCE,
    COSINE_UNKNOWN_LABEL,
)


def generate_stitched_audio(
    train_df,
    speaker_ids: List[str],
    num_segments: int = NUM_DEMO_SEGMENTS,
    segment_length: int = WINDOW_LENGTH,
    sample_rate: int = SAMPLE_RATE,
) -> Tuple[np.ndarray, List[str]]:
    """Concatenate random segments from speakers into a single stream."""
    stitched_audio = []
    labels: List[str] = []

    for _ in range(num_segments):
        speaker_id = np.random.choice(speaker_ids)
        speaker_files = train_df[train_df["ID"] == speaker_id]["file_path"].tolist()
        if not speaker_files:
            continue

        path = np.random.choice(speaker_files)
        try:
            y, _ = librosa.load(path, sr=sample_rate)
            if len(y) > segment_length:
                max_offset = len(y) - segment_length
                offset = np.random.randint(0, max_offset + 1)
                segment = y[offset : offset + segment_length]
            else:
                segment = np.pad(y, (0, segment_length - len(y)))

            stitched_audio.append(segment)
            labels.append(speaker_id)
        except Exception:
            continue

    if not stitched_audio:
        raise RuntimeError("Failed to generate stitched audio stream.")

    return np.concatenate(stitched_audio), labels


def cosine_similarity(vec1: np.ndarray, vec2: np.ndarray) -> float:
    dot = float(np.dot(vec1, vec2))
    norm_a = float(np.linalg.norm(vec1))
    norm_b = float(np.linalg.norm(vec2))
    if norm_a == 0.0 or norm_b == 0.0:
        return 0.0
    return dot / (norm_a * norm_b)


def run_demo(
    embedding_model,
    voice_profiles: Dict[str, np.ndarray],
    train_df,
    num_segments: int = NUM_DEMO_SEGMENTS,
    segment_length: int = WINDOW_LENGTH,
    sample_rate: int = SAMPLE_RATE,
) -> float:
    """Run a stitched-stream demo and print per-segment predictions."""
    speaker_ids = list(voice_profiles.keys())
    stream, ground_truth = generate_stitched_audio(
        train_df,
        speaker_ids,
        num_segments=num_segments,
        segment_length=segment_length,
        sample_rate=sample_rate,
    )

    num_full_segments = len(stream) // segment_length
    matches = 0

    print(f"Processing {num_full_segments} segments of stitched audio ({WINDOW_LENGTH / SAMPLE_RATE:.1f}s each)...")
    print(f"{'Segment':<8} | {'Predicted ID':<15} | {'Actual ID':<15} | {'Cosine':<10} | Match")
    print("-" * 70)

    for i in range(num_full_segments):
        start = i * segment_length
        end = start + segment_length
        chunk = stream[start:end].reshape(1, segment_length).astype("float32")

        emb = embedding_model.predict(chunk, verbose=0)[0]

        best_score = -1.0
        best_speaker = None
        for speaker_id, profile_vec in voice_profiles.items():
            score = cosine_similarity(emb, profile_vec)
            if score > best_score:
                best_score = score
                best_speaker = speaker_id

        # Apply a confidence threshold: if similarity is too low,
        # treat the segment as unknown instead of forcing a match.
        predicted = best_speaker
        if best_score < COSINE_MIN_CONFIDENCE:
            predicted = COSINE_UNKNOWN_LABEL

        actual = ground_truth[i] if i < len(ground_truth) else "?"
        match = predicted == actual
        if match:
            matches += 1
        print(f"{i+1:<8} | {predicted:<15} | {actual:<15} | {best_score:<10.4f} | {'✓' if match else '✗'}")

    accuracy = (matches / max(1, num_full_segments)) * 100.0
    print(f"\nDemo completed. Accuracy: {accuracy:.2f}%")
    return accuracy
