"""Speaker identification pipeline entrypoint (1.5s window, modularized).

This script orchestrates the full workflow using the speakerid package:

- Load LibriSpeech metadata and audio file paths
- Create a stratified train/test split by speaker
- Build and train a single 1.5-second end-to-end model
- Derive 128-d speaker embeddings and voice profiles
- Run a stitched-stream cosine-similarity demo

Run inside the project venv, e.g.:

    source .venv/bin/activate
    python speakeridentification.py
"""

from __future__ import annotations

import os
import sys

import tensorflow as tf

from speakerid.config import (
    WINDOW_LENGTH,
    BATCH_SIZE,
    EPOCHS,
    NUM_PROFILE_SPEAKERS,
    SEGMENTS_PER_PROFILE,
    NUM_DEMO_SEGMENTS,
)
from speakerid.data import build_master_dataframe, train_test_split_speakers
from speakerid.model import build_classification_model, build_embedding_model
from speakerid.training import create_datasets, train_model
from speakerid.profiles import generate_voice_profiles
from speakerid.demo import run_demo
from speakerid.live_demo import run_live_demo
from speakerid.download import ensure_librispeech_available


def main() -> int:
    # 1. Ensure dataset is present (download/extract if necessary)
    print("Checking for LibriSpeech train-clean-100 dataset...")
    try:
        ensure_librispeech_available()
    except Exception as exc:
        print(f"Error ensuring LibriSpeech availability: {exc}")
        return 1

    # 2. Assemble dataset
    print("Building master dataframe from LibriSpeech extracted data...")
    try:
        master_df = build_master_dataframe()
    except Exception as exc:
        print(f"Error while building master dataframe: {exc}")
        return 1

    print(f"Total samples found: {len(master_df)}")
    print(f"Unique speakers: {master_df['ID'].nunique()}")

    # 3. Stratified split by speaker ID
    try:
        train_df, test_df, label_encoder = train_test_split_speakers(master_df)
    except Exception as exc:
        print(f"Error during train/test split: {exc}")
        return 1

    print(
        "Train samples:", len(train_df),
        "| Test samples:", len(test_df),
        "| Train speakers:", train_df["ID"].nunique(),
        "| Test speakers:", test_df["ID"].nunique(),
    )

    num_classes = len(label_encoder.classes_)
    print(f"Number of speaker classes: {num_classes}")

    # 4. Build model and embedding model (single 1.5s architecture)
    print("Building 1.5s speaker identification model...")
    model = build_classification_model(num_classes=num_classes)
    embedding_model = build_embedding_model(model)
    model.summary()

    # 5. Create datasets and train model
    print("Creating training and validation datasets (1.5s windows)...")
    train_ds, val_ds = create_datasets(train_df, test_df)

    print(
        f"Starting training: epochs={EPOCHS}, batch_size={BATCH_SIZE}, "
        f"window_length={WINDOW_LENGTH} samples (1.5s at 16kHz)"
    )
    history = train_model(
        model,
        train_ds,
        val_ds,
        train_size=len(train_df),
        val_size=len(test_df),
        epochs=EPOCHS,
    )

    final_acc = history.history.get("val_accuracy", history.history.get("accuracy", []))
    if final_acc:
        print(f"Finished training. Last recorded accuracy: {final_acc[-1]:.4f}")

    # 6. Save the embedding model in Keras format for fast reuse later
    keras_path = os.path.join(os.path.dirname(__file__), "speaker_id_embedding_model.keras")
    embedding_model.save(keras_path)
    print(f"Saved Keras embedding model to {keras_path}")

    # 7. Export the embedding model to TFLite for deployment
    print("Converting embedding model to TFLite format...")
    converter = tf.lite.TFLiteConverter.from_keras_model(embedding_model)
    converter.target_spec.supported_ops = [
        tf.lite.OpsSet.TFLITE_BUILTINS,
        tf.lite.OpsSet.SELECT_TF_OPS,
    ]
    converter.experimental_enable_resource_variables = True

    tflite_model = converter.convert()

    tflite_path = os.path.join(os.path.dirname(__file__), "speaker_id_embedding_model.tflite")
    with open(tflite_path, "wb") as f:
        f.write(tflite_model)
    print(f"Saved TFLite embedding model to {tflite_path}")

    # 8. Generate tuned voice profiles using the trained embedding model
    print(
        f"Generating voice profiles for {NUM_PROFILE_SPEAKERS} speakers "
        f"with {SEGMENTS_PER_PROFILE} segments each (1.5s)."
    )
    profiles = generate_voice_profiles(
        embedding_model,
        train_df,
    )
    print(f"Generated {len(profiles)} voice profiles.")
    if not profiles:
        print("No voice profiles could be generated; aborting demo.")
        return 1

    # 9. Run stitched-stream cosine-similarity demo
    print(
        f"Running stitched-stream demo with {NUM_DEMO_SEGMENTS} segments "
        "(1.5s each)..."
    )
    accuracy = run_demo(
        embedding_model,
        profiles,
        train_df,
    )

    print(f"Overall demo accuracy: {accuracy:.2f}%")

    # 10. Optional live demo with audio playback
    print("\nStarting live audio demo...")
    print("(Ensure your speakers are on; Ctrl+C to stop early.)")
    try:
        run_live_demo(embedding_model, profiles, train_df)
    except Exception as exc:
        print(f"Live demo failed: {exc}")

    # 11. Write a model description / requirements file
    desc_path = os.path.join(os.path.dirname(__file__), "model_requirements.txt")
    with open(desc_path, "w") as f:
        f.write(
            "Speaker Embedding Model (1.5s) Requirements\n"
            "---------------------------------------------\n"
            f"Sample rate: {WINDOW_LENGTH / 1.5:.0f} Hz (configured SAMPLE_RATE)\n"
            f"Window duration: 1.5 seconds\n"
            f"Window length (samples): {WINDOW_LENGTH}\n"
            "Input tensor shape: (1, WINDOW_LENGTH) float32 (mono PCM)\n"
            "Internal features: MFCCs computed via tf.signal (frame_length=512, frame_step=256, num_mfcc=64)\n"
            "Embedding dimension: 128 (dense layer 'embedding')\n"
            f"Training batch size: {BATCH_SIZE}\n"
            f"Training epochs: {EPOCHS}\n"
            f"Voice profile speakers: {NUM_PROFILE_SPEAKERS}\n"
            f"Segments per profile: {SEGMENTS_PER_PROFILE} (1.5s each)\n"
            f"Demo segments: {NUM_DEMO_SEGMENTS} (stitched 1.5s windows)\n"
            "Cosine similarity: used to match stream embeddings to voice profiles\n"
            "Cosine confidence threshold: COSINE_MIN_CONFIDENCE from config (segments below this may be UNKNOWN)\n"
            "Output tensor shape (TFLite): (1, 128) float32 embedding vector.\n"
        )
    print(f"Wrote model requirements file to {desc_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())