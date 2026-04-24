from typing import Dict, List

import numpy as np
import sounddevice as sd

from .mfcc_extraction import extract_mfcc_from_waveform
from .model import extract_model_embedding
from .config import WINDOW_LENGTH, SAMPLE_RATE, NUM_DEMO_SEGMENTS, COSINE_MIN_CONFIDENCE, COSINE_MARGIN, UNKNOWN_LABEL
from .demo import generate_stitched_audio, cosine_similarity, normalize_embedding, is_voice, smooth_prediction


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
    last_predictions: List[str] = []
    last_scores: List[float] = []

    for i in range(num_full_segments):
        start = i * segment_length
        end = start + segment_length
        segment = stream[start:end].astype("float32")

        # Play audio for this segment
        sd.play(segment, samplerate=sample_rate, blocking=False)

        # Convert waveform to MFCC and run inference
        segment_mfcc = extract_mfcc_from_waveform(segment)
        segment_input = np.expand_dims(segment_mfcc, axis=0)
        segment_input = np.expand_dims(segment_input, axis=-1)

        if not is_voice(segment):
            predicted = UNKNOWN_LABEL
            best_score = 0.0
        else:
            emb_pred = embedding_model.predict(segment_input, verbose=0)
            emb = extract_model_embedding(emb_pred)
            if emb.ndim > 1:
                emb = emb[0]
            emb = normalize_embedding(emb)

            score_list = []
            speaker_list = list(voice_profiles.keys())
            for profile_vec in voice_profiles.values():
                score_list.append(cosine_similarity(emb, profile_vec))

            sorted_idx = np.argsort(score_list)[::-1]
            best_idx = int(sorted_idx[0])
            best_score = float(score_list[best_idx])
            best_speaker = speaker_list[best_idx]
            second_best_score = float(score_list[sorted_idx[1]]) if len(score_list) > 1 else -1.0
            score_gap = best_score - second_best_score

            predicted = best_speaker
            if best_score < COSINE_MIN_CONFIDENCE or score_gap < COSINE_MARGIN:
                predicted = UNKNOWN_LABEL

        last_predictions.append(predicted)
        last_scores.append(best_score)
        if len(last_predictions) > 3:
            last_predictions.pop(0)
            last_scores.pop(0)

        smoothed_predicted = smooth_prediction(last_predictions, last_scores, max(COSINE_MIN_CONFIDENCE, best_score - COSINE_MARGIN))

        actual = ground_truth[i] if i < len(ground_truth) else "?"
        is_correct = smoothed_predicted == actual
        correct_count += int(is_correct)

        print(
            f"Segment {i+1}/{num_full_segments}: Predicted={predicted}, "
            f"Smoothed={smoothed_predicted}, "
            f"Actual={actual}, Cosine={best_score:.4f}, "
            f"Correct={is_correct}"
        )

        sd.wait()

    accuracy_pct = (correct_count / num_full_segments) * 100 if num_full_segments > 0 else 0.0
    print(f"Live demo accuracy: {accuracy_pct:.2f}% ({correct_count}/{num_full_segments})")
