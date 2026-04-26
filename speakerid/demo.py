"""Evaluation and demo utilities for speaker identification.

This module contains functions to run open-set evaluation,
visualize confusion matrices, and process stitched audio sequences.
"""

from typing import Dict, List, Optional, Tuple
import matplotlib.pyplot as plt
import numpy as np
import os
import pandas as pd
import librosa
from sklearn.metrics import confusion_matrix, roc_curve, auc
from .mfcc_extraction import extract_mfcc_from_waveform
from .model import extract_model_embedding, get_embedding_model
from .config import (
    WINDOW_LENGTH,
    SAMPLE_RATE,
    NUM_DEMO_SEGMENTS,
    COSINE_MIN_CONFIDENCE,
    COSINE_MARGIN,
    UNKNOWN_LABEL,
    SILENCE_LABEL,
    CONFUSION_MATRIX_MAX_SPEAKERS,
    MFCC_TIME_STEPS,
)

def generate_unknown_audio(target_length: int):
    # Create a silence/noise segment for unknown speaker examples.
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
    unknown_ratio: float = 0.25,
) -> Tuple[np.ndarray, List[str]]:
    """Concatenate random segments from speakers into a single stream."""
    stitched_audio = []
    labels: List[str] = []

    # Mix known-speaker segments with synthetic unknown segments.
    for _ in range(num_segments):
        if np.random.rand() < unknown_ratio:
            stitched_audio.append(generate_unknown_audio(segment_length))
            labels.append(UNKNOWN_LABEL)
            continue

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
    # Scale the vector so its length is 1.
    norm = float(np.linalg.norm(vec))
    if norm <= 0.0:
        return vec
    return vec / norm


def is_voice(segment: np.ndarray, energy_threshold: float = 1e-5) -> bool:
    # Simple energy check for voice activity.
    energy = np.mean(np.square(segment.astype(np.float32)))
    return energy > energy_threshold


def cohort_normalize_scores(scores: List[float]) -> List[float]:
    # Standardize score values relative to the current cohort.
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
    """Smooth recent predictions by majority vote and score threshold."""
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


def _plot_demo_summary(images_dir: str, demo_accuracy: float, open_set_report: Optional[dict] = None) -> None:
    os.makedirs(images_dir, exist_ok=True)
    labels = ['Demo accuracy']
    values = [demo_accuracy * 100]
    colors = ['tab:blue']

    if open_set_report is not None:
        labels.extend(['Open-set accuracy', 'Known recall', 'Unknown recall'])
        values.extend([
            open_set_report.get('open_set_accuracy', 0.0) * 100,
            open_set_report.get('known_recall', 0.0) * 100,
            open_set_report.get('unknown_recall', 0.0) * 100,
        ])
        colors.extend(['tab:orange', 'tab:green', 'tab:purple'])

    fig, ax = plt.subplots(figsize=(8, 3 + 0.5 * len(labels)))
    y = list(range(len(labels)))[::-1]
    ax.barh(y, values[::-1], color=colors[::-1], alpha=0.85)
    ax.set_yticks(y)
    ax.set_yticklabels(labels[::-1])
    ax.set_xlabel('Accuracy (%)')
    ax.set_xlim(0, 100)
    for i, value in enumerate(values[::-1]):
        ax.text(value + 1.0, i, f'{value:.1f}%', va='center', fontsize=9)

    if open_set_report is not None and open_set_report.get('roc_auc') is not None:
        subtitle = f"ROC AUC={open_set_report['roc_auc']:.3f}, EER={open_set_report.get('eer', 0.0):.3f}"
    else:
        subtitle = 'Demo accuracy summary'
    ax.set_title('Demo and open-set accuracy summary')
    ax.text(0.5, -0.15, subtitle, ha='center', va='top', transform=ax.transAxes, fontsize=9, color='gray')
    plt.tight_layout(rect=[0, 0.05, 1, 1])
    file_path = os.path.join(images_dir, 'demo_results.png')
    plt.savefig(file_path, dpi=150)
    plt.close()


def _plot_demo_score_histogram(images_dir: str, scores: List[float], matches: List[bool], threshold: float) -> None:
    if not scores:
        return
    os.makedirs(images_dir, exist_ok=True)
    correct = [s for s, m in zip(scores, matches) if m]
    incorrect = [s for s, m in zip(scores, matches) if not m]
    bins = np.linspace(min(scores) - 0.05, max(scores) + 0.05, 20)

    plt.figure(figsize=(8, 4))
    if correct:
        plt.hist(correct, bins=bins, alpha=0.7, label='correct', color='tab:green')
    if incorrect:
        plt.hist(incorrect, bins=bins, alpha=0.7, label='incorrect', color='tab:red')
    plt.axvline(threshold, color='k', linestyle='--', label='threshold')
    plt.xlabel('Cosine similarity score')
    plt.ylabel('Count')
    plt.title('Demo prediction score distribution')
    plt.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(images_dir, 'demo_score_histogram.png'), dpi=150)
    plt.close()


def _plot_segment_scores(images_dir: str, scores: List[float], predicted: List[str], actual: List[str], threshold: float) -> None:
    if not scores:
        return
    os.makedirs(images_dir, exist_ok=True)
    indices = list(range(len(scores)))
    plt.figure(figsize=(10, 4))
    plt.plot(indices, scores, marker='o', linestyle='-', color='tab:blue', label='score')
    plt.scatter([i for i, (p, a) in enumerate(zip(predicted, actual)) if p == a],
                [scores[i] for i, (p, a) in enumerate(zip(predicted, actual)) if p == a],
                color='tab:green', label='correct', zorder=3)
    plt.scatter([i for i, (p, a) in enumerate(zip(predicted, actual)) if p != a],
                [scores[i] for i, (p, a) in enumerate(zip(predicted, actual)) if p != a],
                color='tab:red', label='incorrect', zorder=3)
    plt.axhline(threshold, color='k', linestyle='--', label='threshold')
    plt.xlabel('Segment index')
    plt.ylabel('Cosine similarity score')
    plt.title('Demo segment scores and match outcomes')
    plt.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(images_dir, 'demo_segment_scores.png'), dpi=150)
    plt.close()


def _select_demo_threshold(cosine_threshold: float, open_set_report: Optional[dict] = None) -> float:
    if open_set_report is None:
        return cosine_threshold

    recommended = open_set_report.get("eer_threshold")
    if recommended is not None and isinstance(recommended, (int, float)):
        return float(recommended)

    return cosine_threshold


def run_demo(
    embedding_model,
    voice_profiles: Dict[str, np.ndarray],
    train_df,
    num_segments: int = NUM_DEMO_SEGMENTS,
    segment_length: int = WINDOW_LENGTH,
    sample_rate: int = SAMPLE_RATE,
    cosine_threshold: float = COSINE_MIN_CONFIDENCE,
    unknown_ratio: float = 0.25,
    images_dir: Optional[str] = None,
    open_set_report: Optional[dict] = None,
) -> float:
    """Run a stitched-stream demo and print per-segment predictions."""
    effective_threshold = _select_demo_threshold(cosine_threshold, open_set_report)
    speaker_ids = list(voice_profiles.keys())
    stream, ground_truth = generate_stitched_audio(
        train_df,
        speaker_ids,
        num_segments=num_segments,
        segment_length=segment_length,
        sample_rate=sample_rate,
        unknown_ratio=unknown_ratio,
    )

    num_full_segments = len(stream) // segment_length
    matches = 0
    predicted_labels = []
    actual_labels = []
    segment_scores: List[float] = []
    segment_matches: List[bool] = []
    last_predictions: List[str] = []
    last_scores: List[float] = []

    if open_set_report is not None and open_set_report.get("eer_threshold") is not None:
        print(f"Using calibrated EER threshold {open_set_report['eer_threshold']:.3f} for demo decisions.")
    print(f"Processing {num_full_segments} segments of stitched audio ({WINDOW_LENGTH / SAMPLE_RATE:.1f}s each)...")
    print(f"{'Segment':<8} | {'Predicted ID':<15} | {'Actual ID':<15} | {'Cosine':<10} | Match")
    print("-" * 70)

    # Use the embedding branch so output is a fixed-size speaker vector.
    embedding_model = get_embedding_model(embedding_model)

    for i in range(num_full_segments):
        start = i * segment_length
        end = start + segment_length
        chunk = stream[start:end].astype("float32")
        if not is_voice(chunk):
            predicted = UNKNOWN_LABEL
            best_score = 0.0
            best_speaker = UNKNOWN_LABEL
            scores = [0.0] * len(voice_profiles)
        else:
            chunk_mfcc = extract_mfcc_from_waveform(chunk)
            chunk_input = np.expand_dims(chunk_mfcc, axis=0)
            chunk_input = np.expand_dims(chunk_input, axis=-1)
            emb_pred = embedding_model.predict(chunk_input, verbose=0)
            emb = extract_model_embedding(emb_pred)
            if emb.ndim > 1:
                emb = emb[0]
            emb = normalize_embedding(emb)

            scores = []
            speaker_list = list(voice_profiles.keys())
            for profile_vec in voice_profiles.values():
                scores.append(cosine_similarity(emb, profile_vec))

            # Pick the speaker with the highest cosine score, then reject if it is too close to the second best.
            sorted_idx = np.argsort(scores)[::-1]
            best_idx = int(sorted_idx[0])
            best_score = float(scores[best_idx])
            best_speaker = speaker_list[best_idx]
            second_best_score = float(scores[sorted_idx[1]]) if len(scores) > 1 else -1.0
            score_gap = best_score - second_best_score

            predicted = best_speaker
            if best_score < effective_threshold or score_gap < COSINE_MARGIN:
                predicted = UNKNOWN_LABEL

        # If the best score is below threshold, mark this segment as unknown.
        if best_score < effective_threshold:
            predicted = UNKNOWN_LABEL

        last_predictions.append(predicted)
        last_scores.append(best_score)
        if len(last_predictions) > 3:
            last_predictions.pop(0)
            last_scores.pop(0)

        smoothed_predicted = smooth_prediction(last_predictions, last_scores, effective_threshold)

        # Convert unknown segments to the external silence label.
        predicted_label = SILENCE_LABEL if smoothed_predicted == UNKNOWN_LABEL else smoothed_predicted

        actual = ground_truth[i] if i < len(ground_truth) else "?"
        actual_label = SILENCE_LABEL if actual == UNKNOWN_LABEL else actual

        match = predicted_label == actual_label
        if match:
            matches += 1

        predicted_labels.append(str(predicted_label))
        actual_labels.append(str(actual_label))
        segment_scores.append(best_score)
        segment_matches.append(match)

        print(f"{i+1:<8} | {predicted_label:<15} | {actual_label:<15} | {best_score:<10.4f} | {'✓' if match else '✗'}")

    accuracy = (matches / max(1, num_full_segments)) * 100.0
    print(f"\nDemo completed. Accuracy: {accuracy:.2f}%")

    if images_dir:
        _plot_demo_summary(images_dir, accuracy / 100.0, open_set_report=open_set_report)
        _plot_demo_score_histogram(images_dir, segment_scores, segment_matches, effective_threshold)
        _plot_segment_scores(images_dir, segment_scores, predicted_labels, actual_labels, effective_threshold)

    # Skip confusion matrix for open-set evaluation with many speaker labels.
    print('Skipping confusion matrix generation for open-set speaker evaluation.')
    return accuracy
def run_open_set_evaluation(
    embedding_model,
    voice_profiles: Dict[str, np.ndarray],
    test_df,
    known_df=None,
    threshold: float = COSINE_MIN_CONFIDENCE,
    max_samples: int = 500,
    segment_length: int = WINDOW_LENGTH,
    mfcc_time_steps: int = MFCC_TIME_STEPS,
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

        # Use a balanced set of known and unknown samples for open-set evaluation.
        n_half = max(1, max_samples // 2)
        known_samples = known_candidates.sample(n=min(n_half, len(known_candidates)), random_state=42)
        unknown_samples = unknown_candidates.sample(n=min(n_half, len(unknown_candidates)), random_state=42)

        # If there are not enough unknown samples, add some synthetic unknown examples.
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

    # Store labels and scores for evaluation metrics.
    y_true = []
    y_best_speakers = []
    y_pred = []
    y_scores = []
    provided_threshold = threshold
    effective_threshold = threshold if threshold is not None else 0.0

    embedding_model = get_embedding_model(embedding_model)
    for _, row in samples.iterrows():
        path = row["file_path"]
        true_speaker = str(row["ID"])

        try:
            if true_speaker == UNKNOWN_LABEL or not path:
                y = generate_unknown_audio(segment_length)
            else:
                y, _ = librosa.load(path, sr=SAMPLE_RATE)
                if len(y) < segment_length:
                    y = np.pad(y, (0, segment_length - len(y)))
                else:
                    start = np.random.randint(0, len(y) - segment_length + 1)
                    y = y[start : start + segment_length]
        except Exception:
            continue

        if not is_voice(y):
            best_score = 0.0
            best_speaker = UNKNOWN_LABEL
            score_gap = 0.0
        else:
            y_mfcc = extract_mfcc_from_waveform(y, mfcc_time_steps=mfcc_time_steps, window_length=segment_length)
            y_input = np.expand_dims(y_mfcc, axis=0)
            y_input = np.expand_dims(y_input, axis=-1)
            emb_pred = embedding_model.predict(y_input, verbose=0)
            emb = extract_model_embedding(emb_pred)
            if emb.ndim > 1:
                emb = emb[0]
            emb = normalize_embedding(emb)

            scores = []
            for profile_vec in voice_profiles.values():
                scores.append(cosine_similarity(emb, profile_vec))

            sorted_idx = np.argsort(scores)[::-1]
            best_idx = int(sorted_idx[0])
            best_score = float(scores[best_idx])
            best_speaker = list(voice_profiles.keys())[best_idx]
            second_best_score = float(scores[sorted_idx[1]]) if len(scores) > 1 else -1.0
            score_gap = best_score - second_best_score

            if best_score < effective_threshold or score_gap < COSINE_MARGIN:
                best_speaker = UNKNOWN_LABEL

        pred_speaker = UNKNOWN_LABEL if best_score < effective_threshold or score_gap < COSINE_MARGIN else best_speaker

        y_true.append(true_speaker if true_speaker in speaker_ids else UNKNOWN_LABEL)
        y_best_speakers.append(best_speaker)
        y_pred.append(pred_speaker)
        y_scores.append(best_score)

    # Compute open-set metrics using the known/unknown binary labels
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
        report["roc_fpr"] = fpr.tolist()
        report["roc_tpr"] = tpr.tolist()
        report["roc_thresholds"] = thresholds.tolist()

        fnr = 1 - tpr
        eer_idx = np.nanargmin(np.abs(fnr - fpr))
        report["eer"] = float((fpr[eer_idx] + fnr[eer_idx]) / 2)
        report["eer_threshold"] = float(thresholds[eer_idx])

        if provided_threshold is None and report["eer_threshold"] is not None:
            effective_threshold = report["eer_threshold"]
            y_pred = [UNKNOWN_LABEL if score < effective_threshold else speaker for score, speaker in zip(y_scores, y_best_speakers)]
            y_pred_binary = [1 if x != UNKNOWN_LABEL else 0 for x in y_pred]
            known_tp = sum(1 for t, p in zip(y_true_binary, y_pred_binary) if t == 1 and p == 1)
            known_fn = sum(1 for t, p in zip(y_true_binary, y_pred_binary) if t == 1 and p == 0)
            unknown_tn = sum(1 for t, p in zip(y_true_binary, y_pred_binary) if t == 0 and p == 0)
            unknown_fp = sum(1 for t, p in zip(y_true_binary, y_pred_binary) if t == 0 and p == 1)
            report["open_set_accuracy"] = (known_tp + unknown_tn) / max(1, len(y_true))
            report["known_recall"] = known_tp / (known_tp + known_fn) if (known_tp + known_fn) > 0 else 0.0
            report["unknown_recall"] = unknown_tn / (unknown_tn + unknown_fp) if (unknown_tn + unknown_fp) > 0 else 0.0
            report["threshold"] = effective_threshold
    else:
        report["roc_auc"] = None
        report["roc_fpr"] = []
        report["roc_tpr"] = []
        report["roc_thresholds"] = []
        report["eer"] = None
        report["eer_threshold"] = None

    return report


def plot_confusion_matrix(actual: List[str], predicted: List[str], output_path: str):
    labels = sorted(set(actual) | set(predicted))
    os.makedirs(os.path.dirname(output_path), exist_ok=True)

    if len(labels) > CONFUSION_MATRIX_MAX_SPEAKERS:
        from collections import Counter
        total = Counter(actual)
        correct = Counter()
        for a, p in zip(actual, predicted):
            if a == p:
                correct[a] += 1

        speaker_stats = [
            (
                label,
                total[label],
                correct[label],
                correct[label] / total[label] if total[label] > 0 else 0.0,
            )
            for label in labels
        ]
        speaker_stats.sort(key=lambda x: (-x[1], -x[3], x[0]))
        top_n = min(CONFUSION_MATRIX_MAX_SPEAKERS, len(speaker_stats))
        top_labels = [f'{label} ({count})' for label, count, _, _ in speaker_stats[:top_n]]
        top_scores = [score for _, _, _, score in speaker_stats[:top_n]]
        top_counts = [count for _, count, _, _ in speaker_stats[:top_n]]

        fig, ax = plt.subplots(figsize=(12, 7))
        bars = ax.barh(range(top_n), top_scores, color='tab:blue', alpha=0.85)
        ax.set_yticks(range(top_n))
        ax.set_yticklabels(top_labels)
        ax.set_xlabel('Accuracy')
        title = f'Top {top_n} speaker accuracies (full confusion matrix not shown)'
        ax.set_title(title)
        ax.set_xlim(0, 1.0)
        ax.invert_yaxis()

        for i, (bar, score, count) in enumerate(zip(bars, top_scores, top_counts)):
            ax.text(bar.get_width() + 0.01, bar.get_y() + 0.35, f'{score*100:.1f}% ({count})', fontsize=8)

        if all(count == 1 for count in top_counts):
            title = 'Speaker accuracy summary (each speaker only seen once; confusion matrix not reliable)'
            ax.set_title(title)

        ax.text(
            0.5,
            -0.12,
            'Note: full confusion matrix is not shown because too many speaker labels or sparse support.',
            transform=ax.transAxes,
            ha='center',
            fontsize=8,
            color='gray',
        )

        plt.tight_layout(rect=[0, 0.03, 1, 1])
        plt.savefig(output_path, bbox_inches='tight', dpi=150)
        plt.close()
        return

    matrix = confusion_matrix(actual, predicted, labels=labels)
    with np.errstate(all='ignore'):
        row_sums = matrix.sum(axis=1, keepdims=True)
        matrix_norm = np.divide(matrix, row_sums, where=row_sums != 0)

    fig, ax = plt.subplots(figsize=(10, 8))
    im = ax.imshow(matrix_norm, interpolation='nearest', cmap=plt.cm.Blues)
    ax.set_title('Confusion Matrix (normalized)')
    cbar = plt.colorbar(im, ax=ax)
    cbar.set_label('Proportion of true class')
    tick_marks = range(len(labels))
    ax.set_xticks(tick_marks)
    ax.set_yticks(tick_marks)
    ax.set_xticklabels(labels, rotation=45, ha='right')
    ax.set_yticklabels(labels)

    thresh = matrix_norm.max() / 2.0 if matrix_norm.size > 0 else 0
    for i in range(matrix.shape[0]):
        for j in range(matrix.shape[1]):
            val = matrix[i, j]
            pct = matrix_norm[i, j] if row_sums[i, 0] > 0 else 0.0
            text = f'{val}\n{pct*100:.1f}%'
            ax.text(j, i, text, ha='center', va='center', color='white' if matrix_norm[i, j] > thresh else 'black', fontsize=8)

    ax.set_ylabel('Actual')
    ax.set_xlabel('Predicted')
    plt.tight_layout()
    plt.savefig(output_path, bbox_inches='tight', dpi=150)
    plt.close()
