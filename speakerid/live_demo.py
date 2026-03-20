from typing import Dict, List

import numpy as np
import sounddevice as sd

from .config import WINDOW_LENGTH, SAMPLE_RATE, NUM_DEMO_SEGMENTS, COSINE_MIN_CONFIDENCE, COSINE_UNKNOWN_LABEL
from .demo import generate_stitched_audio, cosine_similarity


def run_live_demo(
    embedding_model,
    voice_profiles: Dict[str, np.ndarray],
    train_df,
    num_segments: int = NUM_DEMO_SEGMENTS,
    segment_length: int = WINDOW_LENGTH,
    sample_rate: int = SAMPLE_RATE,
) -> None:
    """Play a stitched conversation and print predictions in (near) real time.

    For each segment, this will:
    - Play the audio through the default output device
    - Compute the embedding and cosine scores
    - Print predicted vs. actual speaker IDs and the similarity score
    """
    speaker_ids: List[str] = list(voice_profiles.keys())
    stream, ground_truth = generate_stitched_audio(
        train_df,
        speaker_ids,
        num_segments=num_segments,
        segment_length=segment_length,
        sample_rate=sample_rate,
    )

    num_full_segments = len(stream) // segment_length
    print(f"Starting live demo for {num_full_segments} segments ({segment_length / sample_rate:.1f}s each)...")
    print("You should hear the audio while seeing predictions printed.")

    correct_count = 0

    for i in range(num_full_segments):
        start = i * segment_length
        end = start + segment_length
        segment = stream[start:end].astype("float32")

        # Play audio for this segment
        sd.play(segment, samplerate=sample_rate, blocking=False)

        # Run inference while/just after playback starts
        segment_input = segment.reshape(1, segment_length)
        emb = embedding_model.predict(segment_input, verbose=0)[0]

        best_score = -1.0
        best_speaker = None
        for speaker_id, profile_vec in voice_profiles.items():
            score = cosine_similarity(emb, profile_vec)
            if score > best_score:
                best_score = score
                best_speaker = speaker_id

        predicted = best_speaker
        if best_score < COSINE_MIN_CONFIDENCE:
            predicted = COSINE_UNKNOWN_LABEL

        actual = ground_truth[i] if i < len(ground_truth) else "?"
        is_correct = predicted == actual
        correct_count += int(is_correct)

        print(
            f"Segment {i+1}/{num_full_segments}: Predicted={predicted}, "
            f"Actual={actual}, Cosine={best_score:.4f}, "
            f"Correct={is_correct}"
        )

        sd.wait()

    accuracy_pct = (correct_count / num_full_segments) * 100 if num_full_segments > 0 else 0.0
    print(f"Live demo accuracy: {accuracy_pct:.2f}% ({correct_count}/{num_full_segments})")
