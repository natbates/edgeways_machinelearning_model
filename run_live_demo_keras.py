"""Run the live audio speaker demo using the saved Keras embedding model.

Usage (from project root, inside venv):

    python run_live_demo_keras.py

This script does NOT retrain the model; it expects that
speaker_id_embedding_model.keras already exists (created by
speakeridentification.py).
"""

from __future__ import annotations

import os

import tensorflow as tf

from speakerid.data import build_master_dataframe, train_test_split_speakers
from speakerid.download import ensure_librispeech_available
from speakerid.profiles import generate_voice_profiles
from speakerid.demo import run_demo
from speakerid.live_demo import run_live_demo
from speakerid.model import MFCCLayer
from speakerid.config import OUTPUT_DIR


def main() -> int:
    # 1. Locate Keras embedding model in the configured output directory
    script_dir = os.path.dirname(os.path.abspath(__file__))
    output_dir = os.path.join(script_dir, OUTPUT_DIR)
    models_dir = os.path.join(output_dir, "models")
    os.makedirs(models_dir, exist_ok=True)
    keras_path = os.path.join(models_dir, "speaker_id_embedding_model.keras")
    if not os.path.isfile(keras_path):
        print(
            "Keras embedding model not found at",
            keras_path,
            "\nRun speakeridentification.py once to train and save it.",
        )
        return 1

    print(f"Using Keras embedding model at {keras_path}")

    # 2. Load model with custom MFCCLayer
    embedding_model = tf.keras.models.load_model(
        keras_path,
        custom_objects={"MFCCLayer": MFCCLayer},
    )

    # 3. Ensure dataset is present
    print("Checking for LibriSpeech train-clean-100 dataset...")
    try:
        ensure_librispeech_available()
    except Exception as exc:
        print(f"Error ensuring LibriSpeech availability: {exc}")
        return 1

    # 4. Build master dataframe and train/test split (for profiles + stitched audio)
    print("Building master dataframe from LibriSpeech extracted data...")
    try:
        master_df = build_master_dataframe()
    except Exception as exc:
        print(f"Error while building master dataframe: {exc}")
        return 1

    try:
        train_df, test_df, _ = train_test_split_speakers(master_df)
    except Exception as exc:
        print(f"Error during train/test split: {exc}")
        return 1

    print(
        "Train samples:", len(train_df),
        "| Test samples:", len(test_df),
        "| Train speakers:", train_df["ID"].nunique(),
    )

    # 5. Generate voice profiles from train_df using Keras embeddings
    print("Generating voice profiles from Keras embeddings...")
    profiles = generate_voice_profiles(embedding_model, train_df)
    print(f"Generated {len(profiles)} voice profiles.")
    if not profiles:
        print("No voice profiles could be generated; aborting.")
        return 1

    # 6. Quick stitched-stream text demo
    print("Running stitched-stream text demo (no audio)...")
    _ = run_demo(embedding_model, profiles, train_df)

    # 7. Live audio demo
    print("\nStarting live audio demo using Keras model...")
    print("(Ensure your speakers are on; Ctrl+C to stop early.)")
    try:
        run_live_demo(embedding_model, profiles, train_df)
    except KeyboardInterrupt:
        print("\nLive demo interrupted by user.")
    except Exception as exc:
        print(f"Live demo failed: {exc}")
        return 1

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
