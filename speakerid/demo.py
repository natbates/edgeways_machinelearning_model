from typing import Dict, List, Tuple
from collections import deque

import matplotlib.pyplot as plt
import numpy as np
import os
import pandas as pd
import librosa
from sklearn.metrics import confusion_matrix, roc_curve, auc

from .mfcc_extraction import extract_mfcc_from_waveform
from .model import extract_model_embedding
from .config import (
    WINDOW_LENGTH,
    SAMPLE_RATE,
    NUM_DEMO_SEGMENTS,
    COSINE_MIN_CONFIDENCE,
    UNKNOWN_LABEL,
    SILENCE_LABEL,
    CONFUSION_MATRIX_MAX_SPEAKERS,
)


def generate_unknown_audio(target_length: int):
    r = np.random.rand()
    if r < 0.5:
        return np.zeros(target_length, dtype="float32")
    if r < 0.80:
        return np.random.normal(scale=0.03, size=target_length).astype("float32")
    if r < 0.95:
        base = np.random.normal(scale=0.02, size=target_length + 200)
        filtered = np.convolve(base, np.ones(11) / 11, mode="valid")[:target_length]
        return np.clip(filtered.astype("float32"), -1.0, 1.0)
    y = np.random.normal(scale=0.004, size=target_length).astype("float32")
    for _ in range(np.random.randint(4, 12)):
        pos = np.random.randint(0, target_length - 25)
        y[pos : pos + 25] += np.random.uniform(-0.7, 0.7, size=25)
    return np.clip(y, -1.0, 1.0)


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


def normalize_embedding(vec: np.ndarray) -> np.ndarray:
    norm = float(np.linalg.norm(vec))
    if norm <= 0.0:
        return vec
    return vec / norm


def is_voice(segment: np.ndarray, energy_threshold: float = 1e-5) -> bool:
    energy = np.mean(np.square(segment.astype(np.float32)))
    return energy > energy_threshold


def cohort_normalize_scores(scores: List[float]) -> List[float]:
    mean_score = np.mean(scores)
    std_score = np.std(scores) if np.std(scores) > 1e-8 else 1.0
    return [(s - mean_score) / std_score for s in scores]


def cosine_similarity(vec1: np.ndarray, vec2: np.ndarray) -> float:
    dot = float(np.dot(vec1, vec2))
    norm_a = float(np.linalg.norm(vec1))
    norm_b = float(np.linalg.norm(vec2))
    if norm_a == 0.0 or norm_b == 0.0:
        return 0.0
    return dot / (norm_a * norm_b)


def smooth_prediction(
    history_predictions: List[str],
    history_scores: List[float],
    threshold: float,
    fallback: str = UNKNOWN_LABEL,
) -> str:
    """Return a smoothed label from recent predictions and scores."""
    if not history_predictions:
        return fallback

    good_candidates = [p for p, s in zip(history_predictions, history_scores) if s >= threshold]
    if len(good_candidates) >= 2:
        candidate = max(set(good_candidates), key=good_candidates.count)
        if good_candidates.count(candidate) >= 2:
            return candidate

    last_pred = history_predictions[-1]
    last_score = history_scores[-1]
    return last_pred if last_score >= threshold else fallback


def run_demo(
    embedding_model,
    voice_profiles: Dict[str, np.ndarray],
    train_df,
    num_segments: int = NUM_DEMO_SEGMENTS,
    segment_length: int = WINDOW_LENGTH,
    sample_rate: int = SAMPLE_RATE,
    cosine_threshold: float = COSINE_MIN_CONFIDENCE,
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
    predicted_labels = []
    actual_labels = []
    last_predictions: List[str] = []
    last_scores: List[float] = []

    print(f"Processing {num_full_segments} segments of stitched audio ({WINDOW_LENGTH / SAMPLE_RATE:.1f}s each)...")
    print(f"{'Segment':<8} | {'Predicted ID':<15} | {'Actual ID':<15} | {'Cosine':<10} | Match")
    print("-" * 70)

    for i in range(num_full_segments):
        start = i * segment_length
        end = start + segment_length
        chunk = stream[start:end].astype("float32")
        chunk_mfcc = extract_mfcc_from_waveform(chunk)
        chunk_input = np.expand_dims(chunk_mfcc, axis=0)
        chunk_input = np.expand_dims(chunk_input, axis=-1)

        if not is_voice(chunk):
            predicted = UNKNOWN_LABEL
            best_score = 0.0
            best_speaker = UNKNOWN_LABEL
        else:
            emb_pred = embedding_model.predict(chunk_input, verbose=0)
            emb = extract_model_embedding(emb_pred)
            if emb.ndim > 1:
                emb = emb[0]
            emb = normalize_embedding(emb)

            scores = []
            speaker_list = list(voice_profiles.keys())
            for profile_vec in voice_profiles.values():
                scores.append(cosine_similarity(emb, profile_vec))

            # cohort normalization for relative thresholding
            norm_scores = cohort_normalize_scores(scores)
            best_idx = int(np.argmax(norm_scores))
            best_score = float(scores[best_idx])
            best_speaker = speaker_list[best_idx]

            predicted = best_speaker
            if best_score < cosine_threshold:
                predicted = UNKNOWN_LABEL

        # Apply a confidence threshold: if similarity is too low,
        # treat the segment as unknown instead of forcing a match.
        if best_score < cosine_threshold:
            predicted = UNKNOWN_LABEL

        last_predictions.append(predicted)
        last_scores.append(best_score)
        if len(last_predictions) > 3:
            last_predictions.pop(0)
            last_scores.pop(0)

        smoothed_predicted = smooth_prediction(last_predictions, last_scores, cosine_threshold)

        # Map silence/unknown to SILENCE_LABEL as external output
        predicted_label = SILENCE_LABEL if smoothed_predicted == UNKNOWN_LABEL else smoothed_predicted

        actual = ground_truth[i] if i < len(ground_truth) else "?"
        actual_label = SILENCE_LABEL if actual == UNKNOWN_LABEL else actual

        actual = ground_truth[i] if i < len(ground_truth) else "?"
        actual_label = SILENCE_LABEL if actual == UNKNOWN_LABEL else actual

        match = predicted_label == actual_label
        if match:
            matches += 1

        predicted_labels.append(str(predicted_label))
        actual_labels.append(str(actual_label))

        print(f"{i+1:<8} | {predicted_label:<15} | {actual_label:<15} | {best_score:<10.4f} | {'✓' if match else '✗'}")

    accuracy = (matches / max(1, num_full_segments)) * 100.0
    print(f"\nDemo completed. Accuracy: {accuracy:.2f}%")

    # save confusion matrix if possible (useful for model diagnostics)
    try:
        plot_confusion_matrix(actual_labels, predicted_labels, 'output/images/confusion_matrix.png')
        print('Saved confusion matrix to output/images/confusion_matrix.png')
    except Exception as exc:
        print(f'Could not save confusion matrix: {exc}')

    return accuracy

def run_open_set_evaluation(
    embedding_model,
    voice_profiles: Dict[str, np.ndarray],
    test_df,
    known_df=None,
    threshold: float = COSINE_MIN_CONFIDENCE,
    max_samples: int = 500,
):
    """Evaluate open-set speaker verification accuracy on test data.

    If known_df is provided, use a balanced known-vs-unknown sample set
    to compute both known and unknown recall properly.
    """
    if test_df is None or test_df.empty:
        return {
            "open_set_accuracy": 0.0,
            "known_recall": 0.0,
            "unknown_recall": 0.0,
            "samples_evaluated": 0,
            "roc_auc": None,
            "eer": None,
            "eer_threshold": None,
        }

    speaker_ids = set(voice_profiles.keys())

    if known_df is not None and not known_df.empty:
        known_candidates = known_df[known_df["ID"].isin(speaker_ids)]
        unknown_candidates = test_df[~test_df["ID"].isin(speaker_ids)]

        n_half = max(1, max_samples // 2)
        known_samples = known_candidates.sample(n=min(n_half, len(known_candidates)), random_state=42)
        unknown_samples = unknown_candidates.sample(n=min(n_half, len(unknown_candidates)), random_state=42)

        # if there are not enough genuine unknown speakers in test set, generate synthetic unknown samples.
        generated_unknown = pd.DataFrame()
        n_needed = n_half - len(unknown_samples)
        if n_needed > 0:
            generated_unknown = pd.DataFrame({
                "file_path": ["" for _ in range(n_needed)],
                "ID": [UNKNOWN_LABEL for _ in range(n_needed)],
            })

        samples = pd.concat([known_samples, unknown_samples, generated_unknown], ignore_index=True)
        samples = samples.sample(frac=1, random_state=42)
    else:
        samples = test_df.sample(n=min(max_samples, len(test_df)), random_state=42)

    y_true = []
    y_pred = []
    y_scores = []

    for _, row in samples.iterrows():
        path = row["file_path"]
        true_speaker = str(row["ID"])

        try:
            if true_speaker == UNKNOWN_LABEL or not path:
                y = generate_unknown_audio(WINDOW_LENGTH)
            else:
                y, _ = librosa.load(path, sr=SAMPLE_RATE)
                if len(y) < WINDOW_LENGTH:
                    y = np.pad(y, (0, WINDOW_LENGTH - len(y)))
                else:
                    start = np.random.randint(0, len(y) - WINDOW_LENGTH + 1)
                    y = y[start : start + WINDOW_LENGTH]
        except Exception:
            continue

        y_mfcc = extract_mfcc_from_waveform(y)
        y_input = np.expand_dims(y_mfcc, axis=0)
        y_input = np.expand_dims(y_input, axis=-1)
        emb_pred = embedding_model.predict(y_input, verbose=0)
        emb = extract_model_embedding(emb_pred)
        if emb.ndim > 1:
            emb = emb[0]
        emb = normalize_embedding(emb)

        best_score = -1.0
        best_speaker = UNKNOWN_LABEL
        for speaker_id, profile_vec in voice_profiles.items():
            score = cosine_similarity(emb, profile_vec)
            if score > best_score:
                best_score = score
                best_speaker = speaker_id

        pred_speaker = UNKNOWN_LABEL if best_score < threshold else best_speaker

        y_true.append(true_speaker if true_speaker in speaker_ids else UNKNOWN_LABEL)
        y_pred.append(pred_speaker)
        y_scores.append(best_score)

    # Compute open-set metrics for known vs unknown
    y_true_binary = [1 if x != UNKNOWN_LABEL else 0 for x in y_true]
    y_pred_binary = [1 if x != UNKNOWN_LABEL else 0 for x in y_pred]

    known_tp = sum(1 for t, p in zip(y_true_binary, y_pred_binary) if t == 1 and p == 1)
    known_fn = sum(1 for t, p in zip(y_true_binary, y_pred_binary) if t == 1 and p == 0)
    unknown_tn = sum(1 for t, p in zip(y_true_binary, y_pred_binary) if t == 0 and p == 0)
    unknown_fp = sum(1 for t, p in zip(y_true_binary, y_pred_binary) if t == 0 and p == 1)

    known_recall = known_tp / (known_tp + known_fn) if (known_tp + known_fn) > 0 else 0.0
    unknown_recall = unknown_tn / (unknown_tn + unknown_fp) if (unknown_tn + unknown_fp) > 0 else 0.0
    open_set_accuracy = (known_tp + unknown_tn) / max(1, len(y_true))

    report = {
        "open_set_accuracy": open_set_accuracy,
        "known_recall": known_recall,
        "unknown_recall": unknown_recall,
        "threshold": threshold,
        "samples_evaluated": len(y_true),
    }

    if y_true_binary and y_scores and len(set(y_true_binary)) == 2:
        fpr, tpr, thresholds = roc_curve(y_true_binary, y_scores)
        report["roc_auc"] = auc(fpr, tpr)

        fnr = 1 - tpr
        eer_idx = np.nanargmin(np.abs(fnr - fpr))
        report["eer"] = float((fpr[eer_idx] + fnr[eer_idx]) / 2)
        report["eer_threshold"] = float(thresholds[eer_idx])
    else:
        report["roc_auc"] = None
        report["eer"] = None
        report["eer_threshold"] = None

    return report


def plot_confusion_matrix(actual: List[str], predicted: List[str], output_path: str):
    labels = sorted(set(actual) | set(predicted))
    os.makedirs(os.path.dirname(output_path), exist_ok=True)

    # For large numbers of speakers, show a label-level accuracy bar chart rather than a dense matrix.
    if len(labels) > CONFUSION_MATRIX_MAX_SPEAKERS:
        from collections import Counter
    # limit to top N labels for readable output
    if len(labels) > CONFUSION_MATRIX_MAX_SPEAKERS:
        labels = labels[:CONFUSION_MATRIX_MAX_SPEAKERS]

        total = Counter(actual)
        correct = Counter()
        for a, p in zip(actual, predicted):
            if a == p:
                correct[a] += 1

        accuracies = [(label, correct[label] / total[label] if total[label] > 0 else 0.0, total[label]) for label in labels]
        accuracies.sort(key=lambda x: x[1], reverse=True)
        top_n = min(20, len(accuracies))
        top_labels = [x[0] for x in accuracies[:top_n]]
        top_scores = [x[1] for x in accuracies[:top_n]]
        top_counts = [x[2] for x in accuracies[:top_n]]

        plt.figure(figsize=(12, 7))
        bars = plt.barh(range(top_n), top_scores, color='tab:blue', alpha=0.8)
        plt.yticks(range(top_n), top_labels)
        plt.xlabel('Accuracy')
        plt.title(f'Speaker accuracy (top {top_n}) -({len(labels)} speakers total)')
        for i, (bar, score, c) in enumerate(zip(bars, top_scores, top_counts)):
            plt.text(bar.get_width() + 0.01, bar.get_y() + 0.35, f'{score*100:.1f}% ({c})', fontsize=8)

        plt.gca().invert_yaxis()
        plt.tight_layout()
        plt.savefig(output_path, bbox_inches='tight')
        plt.close()
        return

    matrix = confusion_matrix(actual, predicted, labels=labels)
    plt.figure(figsize=(8, 6))
    plt.imshow(matrix, interpolation='nearest', cmap=plt.cm.Blues)
    plt.title('Confusion Matrix')
    plt.colorbar()
    tick_marks = range(len(labels))
    plt.xticks(tick_marks, labels, rotation=45, ha='right')
    plt.yticks(tick_marks, labels)

    thresh = matrix.max() / 2.0 if matrix.size > 0 else 0
    for i in range(matrix.shape[0]):
        for j in range(matrix.shape[1]):
            val = matrix[i, j]
            plt.text(j, i, format(val, 'd'),
                     ha='center', va='center',
                     color='white' if val > thresh else 'black',
                     fontsize=8)

    plt.ylabel('Actual')
    plt.xlabel('Predicted')
    plt.tight_layout()
    plt.savefig(output_path, bbox_inches='tight')
    plt.close()
