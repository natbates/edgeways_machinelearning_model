import argparse
import os
import random
from typing import Optional

import librosa
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import tensorflow as tf

from speakerid.config import (
    SAMPLE_RATE,
    UNKNOWN_LABEL,
    FRAME_LENGTH,
    FRAME_STEP,
    NUM_MFCC,
)
from speakerid.data import build_master_dataframe, train_test_split_speakers
from speakerid.mfcc_extraction import extract_mfcc_from_waveform
from speakerid.model import (
    CosineDense,
    StatsPooling,
    build_embedding_model,
    extract_model_embedding,
    get_embedding_model,
)
from speakerid.profiles import generate_voice_profiles
from speakerid.training import create_datasets, train_embedding_model


def cosine_similarity(vec1: np.ndarray, vec2: np.ndarray) -> float:
    dot = float(np.dot(vec1, vec2))
    norm_a = float(np.linalg.norm(vec1))
    norm_b = float(np.linalg.norm(vec2))
    if norm_a == 0.0 or norm_b == 0.0:
        return 0.0
    return dot / (norm_a * norm_b)


def compute_mfcc_time_steps(window_length: int, frame_length: int = FRAME_LENGTH, frame_step: int = FRAME_STEP) -> int:
    """Compute MFCC time steps for a given waveform duration."""
    return max(1, int(np.ceil((window_length - frame_length) / frame_step)) + 1)


def prepare_dataset(
    duration_s: float,
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    batch_size: int,
):
    duration_samples = int(duration_s * SAMPLE_RATE)
    mfcc_time_steps = compute_mfcc_time_steps(duration_samples)
    print(f"Preparing datasets for {duration_s}s -> {duration_samples} samples, {mfcc_time_steps} MFCC frames")

    train_ds, val_ds = create_datasets(
        train_df,
        val_df,
        batch_size=batch_size,
        target_length=duration_samples,
        sample_rate=SAMPLE_RATE,
        mfcc_time_steps=mfcc_time_steps,
        include_classification=False,
    )
    return train_ds, val_ds, mfcc_time_steps, duration_samples


def train_model(
    duration_s: float,
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    num_classes: int,
    batch_size: int,
    epochs: int,
    profile_speakers: int,
    profile_segments: int,
    models_dir: str,
):
    train_ds, val_ds, mfcc_time_steps, duration_samples = prepare_dataset(
        duration_s,
        train_df,
        val_df,
        batch_size,
    )

    # Always use 40 MFCC coefficients; only the temporal frame count varies with duration.
    model = build_embedding_model(
        num_classes=num_classes,
        num_mfcc=NUM_MFCC,
        mfcc_time_steps=mfcc_time_steps,
    )

    history = train_embedding_model(
        model,
        train_ds,
        val_ds,
        train_size=len(train_df),
        val_size=len(val_df),
        num_classes=num_classes,
        batch_size=batch_size,
        epochs=epochs,
        debug_mode=False,
        checkpoint_path=None,
        train_df=train_df,
        test_df=val_df,
        profile_speakers=profile_speakers,
        segments_per_speaker=profile_segments,
        callback_segment_length=duration_samples,
        callback_mfcc_time_steps=mfcc_time_steps,
    )

    model_path = os.path.join(models_dir, f"speaker_id_{duration_s:.1f}s.keras")
    os.makedirs(models_dir, exist_ok=True)
    model.save(model_path)
    print(f"Saved retrained model to {model_path}")

    return get_embedding_model(model), mfcc_time_steps, model_path


def build_profiles(
    embedding_model,
    train_df: pd.DataFrame,
    num_speakers: int,
    segments_per_speaker: int,
    duration_s: float,
    mfcc_time_steps: Optional[int] = None,
):
    return generate_voice_profiles(
        embedding_model,
        train_df,
        num_speakers=num_speakers,
        segments_per_speaker=segments_per_speaker,
        segment_length=int(duration_s * SAMPLE_RATE),
        mfcc_time_steps=mfcc_time_steps,
    )


def evaluate_model(
    embedding_model,
    voice_profiles,
    test_df: pd.DataFrame,
    duration_s: float,
    max_samples: int = 200,
    mfcc_time_steps: Optional[int] = None,
) -> dict:
    eval_df = sample_test_segments(test_df, max_samples=max_samples)
    duration_samples = int(duration_s * SAMPLE_RATE)
    mfcc_steps = mfcc_time_steps or compute_mfcc_time_steps(duration_samples)
    correct = 0
    total = 0

    for _, row in eval_df.iterrows():
        if not row["file_path"]:
            continue

        try:
            waveform, _ = librosa.load(row["file_path"], sr=SAMPLE_RATE)
        except Exception:
            continue

        if len(waveform) >= duration_samples:
            start = 0 if len(waveform) == duration_samples else random.randint(0, len(waveform) - duration_samples)
            segment = waveform[start : start + duration_samples]
        else:
            segment = np.pad(waveform, (0, duration_samples - len(waveform)))

        mfcc = extract_mfcc_from_waveform(
            segment.astype("float32"),
            mfcc_time_steps=mfcc_steps,
            window_length=duration_samples,
        )
        mfcc = np.expand_dims(mfcc, axis=(0, -1))
        embedding_pred = embedding_model.predict(mfcc, verbose=0)
        emb = extract_model_embedding(embedding_pred)
        if emb.ndim > 1:
            emb = emb[0]

        best_speaker = None
        best_score = -1.0
        for speaker_id, profile_vec in voice_profiles.items():
            score = cosine_similarity(emb, profile_vec)
            if score > best_score:
                best_score = score
                best_speaker = speaker_id

        if best_speaker == row["ID"]:
            correct += 1
        total += 1

    accuracy = float(correct) / float(max(1, total))
    return {duration_s: {"accuracy": accuracy, "samples": total}}


def load_embedding_model(model_path: str):
    if not os.path.exists(model_path):
        raise FileNotFoundError(f"Embedding model not found at {model_path}")

    try:
        model = tf.keras.models.load_model(
            model_path,
            compile=False,
            custom_objects={
                "CosineDense": CosineDense,
                "StatsPooling": StatsPooling,
            },
        )
    except Exception:
        model = tf.keras.models.load_model(model_path, compile=False)

    return get_embedding_model(model)


def sample_test_segments(test_df: pd.DataFrame, max_samples: int = 200):
    if len(test_df) <= max_samples:
        return test_df.reset_index(drop=True)
    return test_df.sample(n=max_samples, random_state=42).reset_index(drop=True)


def build_speaker_profiles(
    embedding_model,
    train_df: pd.DataFrame,
    num_speakers: int = 20,
    segments_per_speaker: int = 16,
    segment_length: int = None,
    mfcc_time_steps: int = None,
):
    return build_profiles(
        embedding_model,
        train_df,
        num_speakers=num_speakers,
        segments_per_speaker=segments_per_speaker,
        duration_s=(segment_length / SAMPLE_RATE) if segment_length is not None else 2.0,
        mfcc_time_steps=mfcc_time_steps,
    )


def evaluate_window_durations(
    embedding_model,
    voice_profiles,
    test_df: pd.DataFrame,
    durations_s: list[float],
    max_samples: int = 200,
    mfcc_time_steps: Optional[int] = None,
) -> dict:
    results = {}
    for duration_s in durations_s:
        results.update(
            evaluate_model(
                embedding_model,
                voice_profiles,
                test_df,
                duration_s,
                max_samples=max_samples,
                mfcc_time_steps=mfcc_time_steps,
            )
        )
    return results


def plot_results(results: dict, output_path: str):
    durations = sorted(results.keys())
    accuracies = [results[d]["accuracy"] for d in durations]

    plt.figure(figsize=(9, 5))
    plt.plot(durations, accuracies, marker="o", linewidth=2, color="#1f77b4")
    plt.title("Longer windows tend to increase speaker accuracy")
    plt.xlabel("Window duration (seconds)")
    plt.ylabel("Top-1 speaker accuracy")
    plt.ylim(0.0, 1.0)
    plt.xticks(durations)
    plt.grid(alpha=0.35)

    for x, y in zip(durations, accuracies):
        plt.text(x, y + 0.02, f"{y*100:.1f}%", ha="center", va="bottom", fontsize=9)

    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    plt.tight_layout()
    plt.savefig(output_path, dpi=150)
    plt.close()


def main():
    parser = argparse.ArgumentParser(
        description="Generate a plot showing how prediction accuracy changes with window duration."
    )
    parser.add_argument(
        "--model-path",
        default=os.path.join("output", "models", "speaker_id_embedding_model.keras"),
        help="Path to the trained Keras embedding model.",
    )
    parser.add_argument(
        "--output",
        default=os.path.join("output", "images", "window_length_accuracy.png"),
        help="Output image path.",
    )
    parser.add_argument(
        "--durations",
        nargs="+",
        type=float,
        default=[0.5, 1.0, 1.5, 2.0, 2.5],
        help="Window durations in seconds to evaluate. Each duration will be trained with 40 MFCCs and its own time steps.",
    )
    parser.add_argument(
        "--max-samples",
        type=int,
        default=200,
        help="Maximum number of test samples to evaluate for each duration.",
    )
    parser.add_argument(
        "--profile-speakers",
        type=int,
        default=20,
        help="Number of training speakers used to build voice profiles.",
    )
    parser.add_argument(
        "--profile-segments",
        type=int,
        default=16,
        help="Number of segments per speaker used to build voice profiles.",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=64,
        help="Batch size for retraining datasets.",
    )
    parser.add_argument(
        "--epochs",
        type=int,
        default=3,
        help="Training epochs for each window-length model.",
    )
    parser.add_argument(
        "--retrain",
        action="store_true",
        help="Retrain a separate model for each window duration before evaluation.",
    )
    parser.add_argument(
        "--models-dir",
        default=os.path.join("output", "models", "window_length"),
        help="Directory to save retrained window-length models.",
    )
    args = parser.parse_args()

    print("Loading dataset and splitting speakers...")
    master_df = build_master_dataframe()
    train_df, test_df, label_encoder = train_test_split_speakers(master_df)

    results = {}
    if args.retrain:
        os.makedirs(args.models_dir, exist_ok=True)
        for duration_s in sorted(args.durations):
            embedding_model, mfcc_steps, model_path = train_model(
                duration_s,
                train_df,
                test_df,
                num_classes=len(label_encoder.classes_),
                batch_size=args.batch_size,
                epochs=args.epochs,
                profile_speakers=args.profile_speakers,
                profile_segments=args.profile_segments,
                models_dir=args.models_dir,
            )

            voice_profiles = build_profiles(
                embedding_model,
                train_df,
                num_speakers=args.profile_speakers,
                segments_per_speaker=args.profile_segments,
                duration_s=duration_s,
                mfcc_time_steps=mfcc_steps,
            )
            eval_df = train_df[train_df["ID"].isin(voice_profiles.keys())].reset_index(drop=True)
            print(f"Evaluating known speakers for {duration_s}s: {eval_df['ID'].nunique()} speakers, {len(eval_df)} segments")
            duration_results = evaluate_model(
                embedding_model,
                voice_profiles,
                eval_df,
                duration_s,
                max_samples=args.max_samples,
                mfcc_time_steps=mfcc_steps,
            )
            results[duration_s] = duration_results[duration_s]
    else:
        print(f"Test speakers: {test_df['ID'].nunique()}, test samples: {len(test_df)}")
        print("Loading embedding model...")
        embedding_model = load_embedding_model(args.model_path)

        print("Building voice profiles from training data...")
        voice_profiles = build_speaker_profiles(
            embedding_model,
            train_df,
            num_speakers=args.profile_speakers,
            segments_per_speaker=args.profile_segments,
        )
        print(f"Generated {len(voice_profiles)} voice profiles.")

        eval_df = train_df[train_df["ID"].isin(voice_profiles.keys())].reset_index(drop=True)
        print(f"Evaluating known speakers: {eval_df['ID'].nunique()} speakers, {len(eval_df)} segments")

        print("Evaluating window durations:")
        results = evaluate_window_durations(
            embedding_model,
            voice_profiles,
            eval_df,
            durations_s=sorted(args.durations),
            max_samples=args.max_samples,
        )

    for duration, stats in results.items():
        print(f"  {duration}s -> accuracy {stats['accuracy']*100:.2f}% ({stats['samples']} samples)")

    print(f"Saving plot to {args.output}")
    plot_results(results, args.output)
    print("Done.")


if __name__ == "__main__":
    main()
