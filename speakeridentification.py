"""Speaker identification pipeline entrypoint (0.5s window, modularized).

This script orchestrates the full workflow using the speakerid package:

- Load LibriSpeech metadata and audio file paths
- Create a stratified train/test split by speaker
- Build and train a single 0.5-second end-to-end model
- Derive 128-d speaker embeddings and voice profiles
- Run a stitched-stream cosine-similarity demo

Run inside the project venv, e.g.:

    source .venv/bin/activate
    python speakeridentification.py
"""

from __future__ import annotations

import json
import os
import sys

import librosa
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.manifold import TSNE
import tensorflow as tf

from speakerid.config import (
    WINDOW_LENGTH,
    WINDOW_DURATION_SECONDS,
    BATCH_SIZE,
    EPOCHS,
    NUM_PROFILE_SPEAKERS,
    SEGMENTS_PER_PROFILE,
    NUM_DEMO_SEGMENTS,
    OUTPUT_DIR,
    OUTPUT_IMAGES_DIR,
    OUTPUT_MODELS_DIR,
    SAMPLE_RATE,
    UNKNOWN_LABEL,
    DATA_ROOT,
)
from speakerid.data import build_master_dataframe, summarize_corpus, train_test_split_speakers
from speakerid.model import build_classification_model, build_embedding_model
from speakerid.training import create_datasets, train_model, generate_unknown_audio
from speakerid.profiles import generate_voice_profiles
from speakerid.demo import run_demo
from speakerid.live_demo import run_live_demo
from speakerid.download import ensure_librispeech_available


def _plot_architecture_info(images_dir: str, model: tf.keras.Model) -> None:
    layer_info = [(layer.name, layer.output_shape, layer.count_params()) for layer in model.layers]
    fig, ax = plt.subplots(figsize=(10, 12))
    ax.axis('off')

    title = 'Model architecture layers and parameters'
    lines = [f'{name}: output={shape}, params={params}' for name, shape, params in layer_info]
    full_text = title + '\n\n' + '\n'.join(lines)

    ax.text(0.01, 0.99, full_text, fontsize=8, va='top', family='monospace')
    file_path = os.path.join(images_dir, 'architecture_layers.png')
    plt.savefig(file_path, bbox_inches='tight')
    plt.close()


def _build_subset_noise_plots(master_df: pd.DataFrame, images_dir: str) -> None:
    subset_keys = ['train-clean-100', 'train-clean-360', 'train-other-500']
    for subset in subset_keys:
        subset_samples = master_df[master_df['file_path'].str.contains(os.path.join(DATA_ROOT, subset))]
        if subset_samples.empty:
            continue

        sample_path = subset_samples.sample(n=1, random_state=42)['file_path'].iloc[0]
        y, _ = librosa.load(sample_path, sr=SAMPLE_RATE)
        if len(y) > WINDOW_LENGTH:
            y = y[:WINDOW_LENGTH]
        else:
            y = np.pad(y, (0, max(0, WINDOW_LENGTH - len(y))))

        fig, ax = plt.subplots(2, 1, figsize=(10, 6))
        t_axis = np.linspace(0, WINDOW_DURATION_SECONDS, len(y))
        ax[0].plot(t_axis, y, color='tab:blue')
        ax[0].set_title(f'{subset} waveform (first 0.5s)')
        ax[0].set_xlabel('Time (s)')
        ax[0].set_ylabel('Amplitude')

        D = librosa.amplitude_to_db(np.abs(librosa.stft(y, n_fft=512, hop_length=256)) + 1e-6)
        img = ax[1].imshow(D, aspect='auto', origin='lower', cmap='magma', extent=[0, WINDOW_DURATION_SECONDS, 0, SAMPLE_RATE/2])
        ax[1].set_title(f'{subset} spectrogram')
        ax[1].set_xlabel('Time (s)')
        ax[1].set_ylabel('Frequency (Hz)')
        fig.colorbar(img, ax=ax[1], format='%+2.0f dB')

        plt.tight_layout()
        filename = os.path.join(images_dir, f'{subset}_noise_waveform_spectrogram.png')
        plt.savefig(filename)
        plt.close()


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

    # 2a. Generate speaker subset summary image (100/360/500 + combined)
    subset_speaker_counts = {}
    for subset in ['train-clean-100', 'train-clean-360', 'train-other-500']:
        subset_df = master_df[master_df['file_path'].str.contains(subset, na=False)]
        subset_speaker_counts[subset] = subset_df['ID'].nunique()
    subset_speaker_counts['combined'] = master_df['ID'].nunique()

    output_dir = os.path.join(os.path.dirname(__file__), OUTPUT_DIR)
    images_dir = os.path.join(os.path.dirname(__file__), OUTPUT_IMAGES_DIR)
    models_dir = os.path.join(os.path.dirname(__file__), OUTPUT_MODELS_DIR)
    os.makedirs(output_dir, exist_ok=True)
    os.makedirs(images_dir, exist_ok=True)
    os.makedirs(models_dir, exist_ok=True)

    # calculate storage usage for subsets
    storage_usage = {}
    for subset in ['train-clean-100', 'train-clean-360', 'train-other-500']:
        subset_dir = os.path.join(DATA_ROOT, subset)
        total_size = 0
        for root, _, files in os.walk(subset_dir):
            for f in files:
                if f.endswith('.flac') or f.endswith('.txt'):
                    try:
                        total_size += os.path.getsize(os.path.join(root, f))
                    except OSError:
                        pass
        storage_usage[subset] = total_size

    fig, ax = plt.subplots(figsize=(8, 5))
    keys = list(subset_speaker_counts.keys())
    values = [subset_speaker_counts[k] for k in keys]
    ax.bar(keys, values, color=['#005494', '#02a8f3', '#f0a500', '#00876c'])
    ax.set_xlabel('LibriSpeech subset')
    ax.set_ylabel('Unique speaker IDs')
    ax.set_title('Subset speaker ID distribution: 100 / 360 / 500 / combined')
    ax.grid(axis='y', linestyle='--', alpha=0.4)

    # add textual summary on plot for storage use
    text_lines = []
    for subset in ['train-clean-100', 'train-clean-360', 'train-other-500']:
        size_mb = storage_usage.get(subset, 0) / (1024**2)
        text_lines.append(f"{subset}: {subset_speaker_counts[subset]} speakers, {size_mb:.1f} MB")
    combined_size = sum(storage_usage.values()) / (1024**2)
    text_lines.append(f"combined: {subset_speaker_counts['combined']} speakers, {combined_size:.1f} MB total")
    constraints = '\n'.join(text_lines)

    ax.text(0.02, 0.95, constraints, transform=ax.transAxes, fontsize=8,
            verticalalignment='top', bbox=dict(facecolor='white', alpha=0.6))
    subset_plot_path = os.path.join(images_dir, 'subset_speaker_distribution.png')
    plt.tight_layout()
    plt.savefig(subset_plot_path)
    plt.close()

    # markdown-style description file for differences
    subset_desc_path = os.path.join(output_dir, 'subset_speaker_summary.txt')
    with open(subset_desc_path, 'w') as f:
        f.write('Subset speaker distribution summary\n')
        f.write('train-clean-100: high quality, small speakers, clean conditions.\n')
        f.write('train-clean-360: 3.6x bigger, still clean, more speakers.\n')
        f.write('train-other-500: bigger noisy training set, best for robustness.\n')
        f.write('\n')
        f.write('Counts:\n')
        for key, val in subset_speaker_counts.items():
            f.write(f'- {key}: {val} unique speakers\n')

    summarize_corpus(master_df, output_dir=output_dir, n_preview=30)

    # Plot histogram for samples-per-speaker
    speaker_counts = master_df[master_df['ID'] != UNKNOWN_LABEL]['ID'].value_counts()
    plt.figure(figsize=(8, 5))
    plt.hist(speaker_counts, bins=50, color='tab:blue', edgecolor='black')
    plt.xlabel('number of audio files per speaker')
    plt.ylabel('speaker count')
    plt.title('LibriSpeech samples-per-speaker distribution')
    hist_path = os.path.join(images_dir, 'speaker_samples_per_speaker_hist.png')
    plt.tight_layout()
    plt.savefig(hist_path)
    plt.close()
    print(f"Saved histogram to {hist_path}")

    # Compare background noise characteristics (silence, white-noise, speech)
    try:
        noise_silence = np.zeros(WINDOW_LENGTH, dtype='float32')
        noise_white = np.random.normal(scale=0.03, size=WINDOW_LENGTH).astype('float32')
        speech_sample_path = master_df[master_df['ID'] != UNKNOWN_LABEL]['file_path'].sample(n=1, random_state=42).iloc[0]
        speech_wave, _ = librosa.load(speech_sample_path, sr=SAMPLE_RATE)
        if len(speech_wave) < WINDOW_LENGTH:
            speech_wave = np.pad(speech_wave, (0, WINDOW_LENGTH - len(speech_wave)))
        else:
            speech_wave = speech_wave[:WINDOW_LENGTH]

        plt.figure(figsize=(10, 6))
        time_axis = np.arange(WINDOW_LENGTH) / SAMPLE_RATE
        plt.plot(time_axis, noise_silence, label='Silence', alpha=0.7)
        plt.plot(time_axis, noise_white, label='White noise', alpha=0.6)
        plt.plot(time_axis, speech_wave, label='Speech sample', alpha=0.8)
        plt.xlabel('Time (s)')
        plt.ylabel('Amplitude')
        plt.title('Background sound comparison: silence / white noise / speech')
        plt.legend()
        plt.grid(True, linestyle='--', alpha=0.4)
        plt.legend(loc='upper right')
        plt.grid(True, alpha=0.2)

        compare_path = os.path.join(images_dir, 'background_noise_comparison.png')
        plt.tight_layout()
        plt.savefig(compare_path)
        plt.close()
        print(f"Saved background noise comparison plot to {compare_path}")

        # Also save a small description text file
        desc_noise_file = os.path.join(output_dir, 'background_noise_comparison.txt')
        with open(desc_noise_file, 'w') as f:
            f.write('Comparison of noise types (silence, white noise, speech):\n')
            f.write('- Silence: zero signal, no energy.\n')
            f.write('- White noise: broad-spectrum audible energy, random fluctuations.\n')
            f.write('- Speech: structured waveform with harmonics and formants.\n')
            f.write('Speech has high autocorrelation and periodic peaks, white noise is flat, silence is near-zero.\n')
        print(f"Saved noise description to {desc_noise_file}")
    except Exception as exc:
        print(f"Could not create background noise comparison plot: {exc}")

    # Build subset-specific noise/waveform/spectrogram figures (100/360/500)
    try:
        _build_subset_noise_plots(master_df, images_dir)
    except Exception as exc:
        print(f"Could not create subset noise plots: {exc}")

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

    # 4. Build model and embedding model (single 0.5s architecture)
    print(f"Building {WINDOW_DURATION_SECONDS}s speaker identification model...")
    model = build_classification_model(num_classes=num_classes)
    embedding_model = build_embedding_model(model)
    model.summary()

    # 5. Create datasets and train model
    print(f"Creating training and validation datasets ({WINDOW_DURATION_SECONDS}s windows)...")
    train_ds, val_ds = create_datasets(train_df, test_df)

    print(
        f"Starting training: epochs={EPOCHS}, batch_size={BATCH_SIZE}, "
        f"window_length={WINDOW_LENGTH} samples ({WINDOW_DURATION_SECONDS}s at 16kHz)"
    )

    # 6. Ensure output folder exists before writing artifacts
    output_dir = os.path.join(os.path.dirname(__file__), OUTPUT_DIR)
    os.makedirs(output_dir, exist_ok=True)

    history = train_model(
        model,
        train_ds,
        val_ds,
        train_size=len(train_df),
        val_size=len(test_df),
        epochs=EPOCHS,
    )

    # Save training history for later analysis
    history_path = os.path.join(output_dir, "training_history.json")
    with open(history_path, "w") as f:
        json.dump(history.history, f, indent=2)
    print(f"Saved training history to {history_path}")

    final_acc = history.history.get("val_accuracy", history.history.get("accuracy", []))
    if final_acc:
        print(f"Finished training. Last recorded accuracy: {final_acc[-1]:.4f}")

    # Save training loss/accuracy plots
    try:
        plt.figure(figsize=(10, 5))
        plt.plot(history.history.get('loss', []), label='train_loss')
        plt.plot(history.history.get('val_loss', []), label='val_loss')
        plt.xlabel('Epoch')
        plt.ylabel('Loss')
        plt.legend()
        plt.title('Training/Validation Loss')
        plt.grid(True, linestyle='--', alpha=0.3)
        plt.savefig(os.path.join(images_dir, 'training_val_loss.png'))
        plt.close()

        plt.figure(figsize=(10, 5))
        plt.plot(history.history.get('accuracy', []), label='train_accuracy')
        plt.plot(history.history.get('val_accuracy', []), label='val_accuracy')
        plt.xlabel('Epoch')
        plt.ylabel('Accuracy')
        plt.legend()
        plt.title('Training/Validation Accuracy')
        plt.grid(True, linestyle='--', alpha=0.3)
        plt.savefig(os.path.join(images_dir, 'training_val_accuracy.png'))
        plt.close()

        print('Saved training curves to images folder.')
    except Exception as exc:
        print(f'Could not save training curve plots: {exc}')

    # Recommendations: save model improvement notes for report
    notes = [
        'Run longer training (30-50 epochs) with ReduceLROnPlateau + EarlyStopping.',
        'Use class weights or sampler to address speaker balance.',
        'Add metric learning loss (triplet/arcface) for tight clusters.',
        'Use additional augmentation for reverberation and environmental noise.',
        'Consider larger, depthwise separable conv architecture with batch normalization.',
    ]
    notes_path = os.path.join(output_dir, 'model_improvements.txt')
    with open(notes_path, 'w') as f:
        f.write('Model improvement recommendations:\n')
        for item in notes:
            f.write(f'- {item}\n')
    print(f'Saved model improvement notes to {notes_path}')

    # show architecture diagrams
    try:
        _plot_cnn_structure(images_dir)
        _plot_architecture_info(images_dir, model)
        print('Saved architecture diagrams.')
    except Exception as exc:
        print(f'Could not plot architecture diagrams: {exc}')

    # 6a. Embedding space scatter to visualize speaker separability
    vis_speakers = train_df[train_df["ID"] != UNKNOWN_LABEL]["ID"].value_counts().nlargest(11).index.tolist()
    vis_df = train_df[train_df["ID"].isin(vis_speakers)].sample(n=min(240, len(train_df[train_df["ID"].isin(vis_speakers)])), random_state=42)
    unknown_df = train_df[train_df["ID"] == UNKNOWN_LABEL].sample(n=min(60, len(train_df[train_df["ID"] == UNKNOWN_LABEL])), random_state=42)
    vis_df = pd.concat([vis_df, unknown_df], ignore_index=True)

    audio_samples = []
    speaker_labels = []
    for _, row in vis_df.iterrows():
        if row["ID"] == UNKNOWN_LABEL:
            audio_samples.append(generate_unknown_audio(WINDOW_LENGTH))
            speaker_labels.append(UNKNOWN_LABEL)
            continue

        try:
            y, _ = librosa.load(row["file_path"], sr=SAMPLE_RATE)
            if len(y) < WINDOW_LENGTH:
                y = np.pad(y, (0, WINDOW_LENGTH - len(y)))
            else:
                start = np.random.randint(0, max(1, len(y) - WINDOW_LENGTH + 1))
                y = y[start : start + WINDOW_LENGTH]
            audio_samples.append(y.astype("float32"))
            speaker_labels.append(row["ID"])
        except Exception:
            continue

    if audio_samples:
        X_vis = np.stack(audio_samples)
        embeddings = embedding_model.predict(X_vis, batch_size=32)
        tsne_coords = TSNE(n_components=2, init="pca", random_state=42, perplexity=30).fit_transform(embeddings)

        plt.figure(figsize=(8, 8))
        label_names = np.array(speaker_labels)
        unique_labels = np.unique(label_names)
        colors = plt.cm.get_cmap("tab20", len(unique_labels))
        for idx, lbl in enumerate(unique_labels):
            mask = label_names == lbl
            plt.scatter(tsne_coords[mask, 0], tsne_coords[mask, 1], s=12, c=[colors(idx)], label=lbl, alpha=0.7)
        plt.legend(markerscale=2, fontsize="small")
        plt.title("Embedding t-SNE: speaker clusters with UNKNOWN/noise")
        plt.xlabel("t-SNE dimension 1")
        plt.ylabel("t-SNE dimension 2")
        plt.grid(True, linestyle='--', alpha=0.4)
        plt.tight_layout()
        tsne_path = os.path.join(images_dir, "embedding_tsne.png")
        plt.savefig(tsne_path)
        plt.close()
        print(f"Saved embedding t-SNE scatter to {tsne_path}")

    keras_path = os.path.join(models_dir, "speaker_id_embedding_model.keras")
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

    tflite_path = os.path.join(models_dir, "speaker_id_embedding_model.tflite")
    with open(tflite_path, "wb") as f:
        f.write(tflite_model)
    print(f"Saved TFLite embedding model to {tflite_path}")

    # 8. Generate tuned voice profiles using the trained embedding model
    print(
        f"Generating voice profiles for {NUM_PROFILE_SPEAKERS} speakers "
        f"with {SEGMENTS_PER_PROFILE} segments each ({WINDOW_DURATION_SECONDS}s)."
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
        f"({WINDOW_DURATION_SECONDS}s each)..."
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
    desc_path = os.path.join(output_dir, "model_requirements.txt")
    with open(desc_path, "w") as f:
        f.write(
            f"Speaker Embedding Model ({WINDOW_DURATION_SECONDS}s) Requirements\n"
            "---------------------------------------------\n"
            f"Sample rate: {WINDOW_LENGTH / WINDOW_DURATION_SECONDS:.0f} Hz (configured SAMPLE_RATE)\n"
            f"Window duration: {WINDOW_DURATION_SECONDS} seconds\n"
            f"Window length (samples): {WINDOW_LENGTH}\n"
            "Input tensor shape: (1, WINDOW_LENGTH) float32 (mono PCM)\n"
            "Internal features: MFCCs computed via tf.signal (frame_length=512, frame_step=256, num_mfcc=64)\n"
            "Embedding dimension: 128 (dense layer 'embedding')\n"
            f"Training batch size: {BATCH_SIZE}\n"
            f"Training epochs: {EPOCHS}\n"
            f"Voice profile speakers: {NUM_PROFILE_SPEAKERS}\n"
            f"Segments per profile: {SEGMENTS_PER_PROFILE} ({WINDOW_DURATION_SECONDS}s each)\n"
            f"Demo segments: {NUM_DEMO_SEGMENTS} (stitched {WINDOW_DURATION_SECONDS}s windows)\n"
            "Cosine similarity: used to match stream embeddings to voice profiles\n"
            "Cosine confidence threshold: COSINE_MIN_CONFIDENCE from config (segments below this may be UNKNOWN)\n"
            "Output tensor shape (TFLite): (1, 128) float32 embedding vector.\n"
        )
    print(f"Wrote model requirements file to {desc_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())