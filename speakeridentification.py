"""Speaker identification pipeline entrypoint (1s window, modularized).

This script orchestrates the full workflow using the speakerid package:

- Load LibriSpeech metadata and audio file paths
- Create a stratified train/test split by speaker
- Build and train a single 1-second end-to-end model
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
import shutil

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
    OUTPUT_RESULTS_DIR,
    OUTPUT_CORPUS_DIR,
    SAMPLE_RATE,
    UNKNOWN_LABEL,
    COSINE_MIN_CONFIDENCE,
    DATA_ROOT,
    DEBUG_MODE,
    CLEAN_OUTPUT,
    HYPERPARAM_TUNING,
    OPEN_SET_MODE,
    MFCC_TIME_STEPS,
    NUM_MFCC,
)
from speakerid.data import build_master_dataframe, summarize_corpus, train_test_split_speakers
from speakerid.model import build_embedding_model
from speakerid.mfcc_extraction import extract_mfcc_from_waveform
from speakerid.training import create_datasets, train_embedding_model, hyperparameter_search, generate_unknown_audio
from speakerid.profiles import generate_voice_profiles
from speakerid.demo import run_demo, run_open_set_evaluation
from speakerid.live_demo import run_live_demo
from speakerid.download import ensure_librispeech_available


def get_output_path(*parts: str) -> str:
    base = os.path.join(os.path.dirname(__file__), OUTPUT_DIR)
    return os.path.join(base, *parts)


def _plot_architecture_info(images_dir: str, model: tf.keras.Model) -> None:
    layer_info = []
    for layer in model.layers:
        try:
            output_shape = layer.output_shape
        except AttributeError:
            output_shape = getattr(layer, 'batch_input_shape', 'unknown')
        layer_info.append((layer.name, output_shape, layer.count_params()))
    fig, ax = plt.subplots(figsize=(10, 12))
    ax.axis('off')

    title = 'Model architecture layers and parameters'
    lines = [f'{name}: output={shape}, params={params}' for name, shape, params in layer_info]
    full_text = title + '\n\n' + '\n'.join(lines)

    ax.text(0.01, 0.99, full_text, fontsize=8, va='top', family='monospace')
    file_path = os.path.join(images_dir, 'architecture_layers.png')
    plt.savefig(file_path, bbox_inches='tight')
    plt.close()


def _plot_tdnn_structure(images_dir: str, model: tf.keras.Model) -> None:
    """Plot a model architecture diagram to the images directory."""
    os.makedirs(images_dir, exist_ok=True)
    file_path = os.path.join(images_dir, 'tdnn_structure.png')

    # Ensure Graphviz executable is in PATH for plot_model
    graphviz_bin = '/opt/homebrew/bin'
    if graphviz_bin not in os.environ.get('PATH', ''):
        os.environ['PATH'] = graphviz_bin + os.pathsep + os.environ.get('PATH', '')

    # Prefer graph picture if available (via graphviz). If unavailable, create a text summary.
    try:
        from tensorflow.keras.utils import plot_model
        plot_model(model, to_file=file_path, show_shapes=True, show_layer_names=True, dpi=120)
        print(f'Saved CNN model plot to {file_path}')
        return
    except Exception as exc:
        print(f'plot_model unavailable or failed: {exc}. Using fallback text plot.')

    # Fallback to text summary. Produces an image even when graphviz not installed.
    layer_info = [(layer.name, layer.output_shape, layer.count_params()) for layer in model.layers]
    fig, ax = plt.subplots(figsize=(10, 12))
    ax.axis('off')

    title = 'CNN structure (fallback summary)'
    lines = [f'{name}: output={shape}, params={params:,}' for name, shape, params in layer_info]
    full_text = title + '\n\n' + '\n'.join(lines)

    ax.text(0.01, 0.99, full_text, fontsize=8, va='top', family='monospace')
    plt.savefig(file_path, bbox_inches='tight')
    plt.close()
    print(f'Saved CNN text summary to {file_path}')


def _build_subset_noise_plots(master_df: pd.DataFrame, images_dir: str) -> None:
    subset_keys = ['train-clean-100', 'train-clean-360', 'train-other-500']
    subset_noise_dir = os.path.join(images_dir, 'subset_noise')
    os.makedirs(subset_noise_dir, exist_ok=True)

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
        ax[0].set_title(f'{subset} waveform (first {WINDOW_DURATION_SECONDS}s)')
        ax[0].set_xlabel('Time (s)')
        ax[0].set_ylabel('Amplitude')

        D = librosa.amplitude_to_db(np.abs(librosa.stft(y, n_fft=512, hop_length=256)) + 1e-6)
        img = ax[1].imshow(D, aspect='auto', origin='lower', cmap='magma', extent=[0, WINDOW_DURATION_SECONDS, 0, SAMPLE_RATE/2])
        ax[1].set_title(f'{subset} spectrogram')
        ax[1].set_xlabel('Time (s)')
        ax[1].set_ylabel('Frequency (Hz)')
        fig.colorbar(img, ax=ax[1], format='%+2.0f dB')

        plt.tight_layout()
        filename = os.path.join(subset_noise_dir, f'{subset}_noise_waveform_spectrogram.png')
        plt.savefig(filename)
        plt.close()


def main() -> int:
    # deterministic seeds for debug/repeatable behavior
    np.random.seed(42)
    tf.random.set_seed(42)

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

    output_dir = os.path.join(os.path.dirname(__file__), OUTPUT_DIR)
    images_dir = os.path.join(os.path.dirname(__file__), OUTPUT_IMAGES_DIR)
    models_dir = os.path.join(os.path.dirname(__file__), OUTPUT_MODELS_DIR)
    corpus_dir = os.path.join(os.path.dirname(__file__), OUTPUT_CORPUS_DIR)

    results_dir = os.path.join(os.path.dirname(__file__), OUTPUT_RESULTS_DIR)
    saved_tuning_path = os.path.join(results_dir, "hyperparameter_tuning_results.json")
    use_saved_tuned_config = None

    # Ensure results_dir exists so we can check for saved tuning file
    os.makedirs(results_dir, exist_ok=True)

    if os.path.exists(saved_tuning_path):
        while True:
            answer = input(
                "Saved tuned parameters found in output/results. Use them? (Y/N): "
            ).strip().upper()
            if answer in {"Y", "N"}:
                break
            print("Please answer Y or N.")

        if answer == "Y":
            try:
                with open(saved_tuning_path, "r") as f:
                    saved = json.load(f)
                    use_saved_tuned_config = saved.get("best_config")
                    if not use_saved_tuned_config:
                        print("No best_config found in saved tuning file; retuning.")
                        use_saved_tuned_config = None
            except Exception as exc:
                print(f"Could not load saved tuning config: {exc}. Retuning.")
                use_saved_tuned_config = None
    else:
        answer = None
        print("No saved tuning file found: auto-running hyperparameter tuning.")
        use_saved_tuned_config = None

    # Decide whether to wipe output files based on tuning prompt response.
    temp_tuning = None
    perform_hyperparam_tuning = HYPERPARAM_TUNING

    if os.path.exists(saved_tuning_path) and answer == "Y":
        print("Using saved tuning: preserving output directory contents (no wipe).")
        perform_hyperparam_tuning = False
        # Keep the current config file and outputs as-is.
        use_saved_tuned_config = use_saved_tuned_config or None
    elif os.path.exists(saved_tuning_path) and answer == "N":
        print("User chose N: wiping entire output directory and forcing new tuning.")
        # Delete all outputs and old tuning file so we retrain from scratch.
        shutil.rmtree(output_dir, ignore_errors=True)
        if os.path.exists(saved_tuning_path):
            try:
                os.remove(saved_tuning_path)
            except OSError:
                pass
        use_saved_tuned_config = None
        perform_hyperparam_tuning = True
    else:
        # No saved tuning file: follow CLEAN_OUTPUT behavior.
        if CLEAN_OUTPUT and os.path.exists(output_dir):
            print("CLEAN_OUTPUT enabled: wiping entire output directory.")
            shutil.rmtree(output_dir, ignore_errors=True)
        use_saved_tuned_config = None

    # Re-create directory tree
    os.makedirs(output_dir, exist_ok=True)
    os.makedirs(images_dir, exist_ok=True)
    os.makedirs(models_dir, exist_ok=True)
    os.makedirs(corpus_dir, exist_ok=True)
    os.makedirs(results_dir, exist_ok=True)

    # If hyperparameter JSON was backed up and we preserved it, restore it.
    if temp_tuning is not None:
        tuning_file = os.path.join(results_dir, "hyperparameter_tuning_results.json")
        with open(tuning_file, "wb") as f:
            f.write(temp_tuning)

    # subset speaker summary is now generated after train/test split,
    # so it reflects actual selected training speakers by target config.


    # Subset summary text file output removed by request

    summarize_corpus(master_df, output_dir=corpus_dir, n_preview=30)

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

    # Background noise comparison removed per request (not needed).
    pass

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
    print(f"Number of speaker classes: {num_classes} (used for dataset class coverage analysis)")

    # 2a. Generate speaker subset summary using selected training speakers
    subset_speaker_counts = {}
    for subset in ['train-clean-100', 'train-clean-360', 'train-other-500']:
        subset_speaker_counts[subset] = train_df[train_df['file_path'].str.contains(subset, na=False)]['ID'].nunique()
    subset_speaker_counts['combined'] = train_df[train_df['ID'] != UNKNOWN_LABEL]['ID'].nunique()

    subset_summary_path = os.path.join(corpus_dir, 'subset_speaker_summary.txt')
    with open(subset_summary_path, 'w') as f:
        f.write('Subset speaker distribution summary (post-target filtering)\n')
        for key, val in subset_speaker_counts.items():
            f.write(f'{key}: {val} unique speakers\n')
    print(f'Saved subset speaker summary to {subset_summary_path}')

    fig, ax = plt.subplots(figsize=(8, 5))
    keys = list(subset_speaker_counts.keys())
    values = [subset_speaker_counts[k] for k in keys]
    ax.bar(keys, values, color=['#005494', '#02a8f3', '#f0a500', '#00876c'])
    ax.set_xlabel('LibriSpeech subset')
    ax.set_ylabel('Unique speaker IDs')
    ax.set_title('Selected subset speaker ID distribution: 100 / 360 / 500 / combined')
    ax.grid(axis='y', linestyle='--', alpha=0.4)

    text_lines = []
    for subset in ['train-clean-100', 'train-clean-360', 'train-other-500']:
        text_lines.append(f"{subset}: {subset_speaker_counts[subset]} speakers")
    text_lines.append(f"combined: {subset_speaker_counts['combined']} speakers")
    constraints = '\n'.join(text_lines)

    ax.text(0.02, 0.95, constraints, transform=ax.transAxes, fontsize=8,
            verticalalignment='top', bbox=dict(facecolor='white', alpha=0.6))
    subset_plot_path = os.path.join(images_dir, 'subset_speaker_distribution.png')
    plt.tight_layout()
    plt.savefig(subset_plot_path)
    plt.close()
    print(f'Saved subset speaker distribution to {subset_plot_path}')

    # 4. Build model and embedding model (TDNN architecture)
    print(f"Building {WINDOW_DURATION_SECONDS}s speaker identification model...")

    # 5. Create datasets and train model
    effective_batch_size = BATCH_SIZE
    print(f"Creating training and validation datasets ({WINDOW_DURATION_SECONDS}s windows, batch_size={effective_batch_size})...")
    train_ds, val_ds = create_datasets(train_df, test_df, batch_size=effective_batch_size)

    # Embedding training path only
    if perform_hyperparam_tuning:
        if use_saved_tuned_config is not None:
            print(f"Using saved tuned parameters from {saved_tuning_path}: {use_saved_tuned_config}")
            embedding_model = build_embedding_model(
                num_classes=num_classes,
                dense_units=use_saved_tuned_config.get("dense_units", 96),
                dropout_rate=use_saved_tuned_config.get("dropout_rate", 0.3),
                embedding_dim=use_saved_tuned_config.get("embedding_dim", 64),
                learning_rate=use_saved_tuned_config.get("learning_rate", 0.0008),
            )
            best_config = use_saved_tuned_config
        else:
            embedding_model, best_config = hyperparameter_search(
                train_ds=train_ds,
                val_ds=val_ds,
                train_size=len(train_df),
                val_size=len(test_df),
                num_classes=num_classes,
                results_dir=OUTPUT_RESULTS_DIR,
            )
            print(f"Using tuned hyperparams: {best_config}")
    else:
        # Build embedding model directly.
        embedding_model = build_embedding_model(num_classes=num_classes)

    embedding_model.summary()

    effective_epochs = EPOCHS  # use the configured normal epoch count
    print(
        f"Starting training: epochs={effective_epochs}, batch_size={effective_batch_size}, "
        f"window_length={WINDOW_LENGTH} samples ({WINDOW_DURATION_SECONDS}s at 16kHz)"
    )

    # 6. Output folder already exists, no need to recreate it.
    # skip intermediate checkpoint file to keep model folder minimal
    history = train_embedding_model(
        embedding_model,
        train_ds,
        val_ds,
        train_size=len(train_df),
        val_size=len(test_df),
        epochs=effective_epochs,
        debug_mode=DEBUG_MODE,
        checkpoint_path=None,
        train_df=train_df,
        test_df=test_df,
        profile_speakers=NUM_PROFILE_SPEAKERS,
        segments_per_speaker=SEGMENTS_PER_PROFILE,
    )

    # remove existing old checkpoint if found (cleanup from previous runs)
    old_checkpoint = os.path.join(models_dir, 'best_speaker_id_model.keras')
    if os.path.exists(old_checkpoint):
        try:
            os.remove(old_checkpoint)
            print(f"Removed deprecated checkpoint file {old_checkpoint}")
        except OSError:
            pass

    # Save training history for later analysis
    history_path = os.path.join(results_dir, "training_history.json")
    with open(history_path, "w") as f:
        json.dump(history.history, f, indent=2)
    print(f"Saved training history to {history_path}")

    # also save CSV training history for easy analysis
    history_csv_path = os.path.join(results_dir, "training_history.csv")
    history_df = pd.DataFrame(history.history)
    history_df.to_csv(history_csv_path, index=False)
    print(f"Saved training history CSV to {history_csv_path}")

    if OPEN_SET_MODE:
        final_acc = history.history.get("accuracy", [])
        if final_acc:
            print(f"Finished training. Last recorded training accuracy: {final_acc[-1]:.4f}")
    else:
        final_acc = history.history.get("val_accuracy", history.history.get("accuracy", []))
        if final_acc:
            print(f"Finished training. Last recorded accuracy: {final_acc[-1]:.4f}")

    # Save training loss/accuracy plots
    try:
        plt.figure(figsize=(10, 5))
        plt.plot(history.history.get('loss', []), label='train_loss')
        if not OPEN_SET_MODE:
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
        if not OPEN_SET_MODE:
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

    # 5a. Evaluation step (embedding-only path)
    try:
        print("Skipping per-class closed-set evaluation in embedding-only mode.")
        # Open-set evaluation is performed later after profiles are generated.
    except Exception as exc:
        print(f"Embedding evaluation placeholder failed: {exc}")

    # Recommendations: model improvement notes file removed by request

    # show architecture diagrams
    try:
        _plot_tdnn_structure(images_dir, embedding_model)
        _plot_architecture_info(images_dir, embedding_model)
        print('Saved architecture diagrams.')
    except Exception as exc:
        print(f'Could not plot architecture diagrams: {exc}')

    # 6a. Embedding space scatter to visualize speaker separability
    vis_speakers = train_df[train_df["ID"] != UNKNOWN_LABEL]["ID"].value_counts().nlargest(8).index.tolist()
    vis_df = (
        train_df[train_df["ID"].isin(vis_speakers)]
        .groupby("ID")
        .sample(n=min(20, train_df[train_df["ID"].isin(vis_speakers)].groupby('ID').size().min()), random_state=42)
        .reset_index(drop=True)
    )
    unknown_df = train_df[train_df["ID"] == UNKNOWN_LABEL].sample(n=min(20, len(train_df[train_df["ID"] == UNKNOWN_LABEL])), random_state=42)
    vis_df = pd.concat([vis_df, unknown_df], ignore_index=True)

    audio_samples = []
    speaker_labels = []
    for _, row in vis_df.iterrows():
        if row["ID"] == UNKNOWN_LABEL:
            y = generate_unknown_audio(WINDOW_LENGTH)
            speaker_labels.append(UNKNOWN_LABEL)
        else:
            try:
                y, _ = librosa.load(row["file_path"], sr=SAMPLE_RATE)
                if len(y) < WINDOW_LENGTH:
                    y = np.pad(y, (0, WINDOW_LENGTH - len(y)))
                else:
                    start = np.random.randint(0, max(1, len(y) - WINDOW_LENGTH + 1))
                    y = y[start : start + WINDOW_LENGTH]
                speaker_labels.append(row["ID"])
            except Exception:
                continue
        # Always convert to MFCCs for model input
        from speakerid.mfcc_extraction import extract_mfcc_from_waveform
        mfcc = extract_mfcc_from_waveform(y)
        mfcc = np.expand_dims(mfcc, axis=-1)  # (time, n_mfcc, 1)
        audio_samples.append(mfcc)

    if audio_samples:
        X_vis = np.stack(audio_samples)
        embeddings = embedding_model.predict(X_vis, batch_size=32)
        if isinstance(embeddings, dict):
            embeddings = embeddings.get('embedding', next(iter(embeddings.values())))

        tsne_coords = TSNE(n_components=2, init="pca", random_state=42, perplexity=30, n_iter=2500, learning_rate='auto').fit_transform(embeddings)

        plt.figure(figsize=(8, 8))
        label_names = np.array(speaker_labels)
        unique_labels = np.unique(label_names)
        colors = plt.cm.get_cmap("tab20", len(unique_labels))

        for idx, lbl in enumerate(unique_labels):
            mask = label_names == lbl
            plt.scatter(
                tsne_coords[mask, 0],
                tsne_coords[mask, 1],
                s=40,
                c=[colors(idx)],
                label=lbl,
                alpha=0.75,
            )

        plt.legend(markerscale=1.5, fontsize='small')
        plt.title('Embedding t-SNE: speaker clusters with UNKNOWN/noise')
        plt.xlabel('t-SNE dimension 1')
        plt.ylabel('t-SNE dimension 2')
        plt.grid(True, linestyle='--', alpha=0.4)
        plt.tight_layout()
        tsne_path = os.path.join(images_dir, 'embedding_tsne.png')
        plt.savefig(tsne_path, dpi=150)
        plt.close()
        print(f"Saved embedding t-SNE scatter to {tsne_path}")

        # Plot ROC curve for open-set evaluation (if available)
        from speakerid.demo import run_open_set_evaluation
        # You may need to pass test_df and voice_profiles here, adjust as needed
        # Example: report = run_open_set_evaluation(embedding_model, voice_profiles, test_df)
        # If report contains 'roc_auc' and 'eer', plot ROC
        # (This is a placeholder, adapt to your actual open-set eval usage)
        # if report.get('roc_auc') is not None and 'fpr' in report and 'tpr' in report:
        #     plt.figure()
        #     plt.plot(report['fpr'], report['tpr'], label=f"ROC curve (AUC = {report['roc_auc']:.2f})")
        #     plt.plot([0, 1], [0, 1], 'k--', label='Chance')
        #     plt.xlabel('False Positive Rate')
        #     plt.ylabel('True Positive Rate')
        #     plt.title('Open-set ROC Curve')
        #     plt.legend(loc='lower right')
        #     roc_path = os.path.join(images_dir, 'open_set_roc_curve.png')
        #     plt.savefig(roc_path, dpi=150)
        #     plt.close()
        #     print(f"Saved open-set ROC curve to {roc_path}")

    keras_path = os.path.join(models_dir, "speaker_id_embedding_model.keras")
    embedding_model.save(keras_path)
    print(f"Saved Keras embedding model to {keras_path}")

    # 7. Export the embedding model to TFLite for deployment
    # Print and assert input shape before export
    expected_shape = (None, ) + embedding_model.input_shape[1:]
    print(f"Exporting model with input shape: {embedding_model.input_shape}")
    assert embedding_model.input_shape[1:] == (MFCC_TIME_STEPS, NUM_MFCC, 1), (
        f"Model input shape is {embedding_model.input_shape}, expected (None, {MFCC_TIME_STEPS}, {NUM_MFCC}, 1). "
        "Check that you are not passing waveform data to the model before export."
    )
    print("Converting embedding model to TFLite format...")
    converter = tf.lite.TFLiteConverter.from_keras_model(embedding_model)
    converter.target_spec.supported_ops = [
        tf.lite.OpsSet.TFLITE_BUILTINS,
        tf.lite.OpsSet.SELECT_TF_OPS,
    ]
    converter.experimental_enable_resource_variables = True
    converter.optimizations = [tf.lite.Optimize.DEFAULT]

    # try float16 quantization for mobile efficiency (best for resource-constrained apps)
    converter.target_spec.supported_types = [tf.float16]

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
    cosine_threshold = COSINE_MIN_CONFIDENCE
    if OPEN_SET_MODE:
        open_set_report = run_open_set_evaluation(embedding_model, profiles, test_df, known_df=train_df)
        print("Open-set evaluation:")
        print(f"  samples evaluated: {open_set_report['samples_evaluated']}")
        print(f"  open-set accuracy: {open_set_report['open_set_accuracy']:.4f}")
        print(f"  known (seen speaker) recall: {open_set_report['known_recall']:.4f}")
        print(f"  unknown (unseen speaker) recall: {open_set_report['unknown_recall']:.4f}")
        print(f"  cosine threshold: {open_set_report['threshold']:.2f}")

        if open_set_report.get('eer_threshold') is not None:
            cosine_threshold = float(open_set_report['eer_threshold'])
            print(f"  using EER threshold for demo: {cosine_threshold:.4f}")
    else:
        print("Closed-set mode: skipping open-set evaluation, using classic val accuracy instead")

    accuracy = run_demo(
        embedding_model,
        profiles,
        train_df,
        cosine_threshold=cosine_threshold,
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
    desc_path = os.path.join(models_dir, "model_requirements.txt")
    with open(desc_path, "w") as f:
        f.write(
            f"Speaker Embedding Model ({WINDOW_DURATION_SECONDS}s) Requirements\n"
            "---------------------------------------------\n"
            f"Sample rate: {WINDOW_LENGTH / WINDOW_DURATION_SECONDS:.0f} Hz (configured SAMPLE_RATE)\n"
            f"Window duration: {WINDOW_DURATION_SECONDS} seconds\n"
            f"Window length (samples): {WINDOW_LENGTH}\n"
            "Input tensor shape: (1, WINDOW_LENGTH) float32 (mono PCM)\n"
            "Internal features: MFCCs computed via tf.signal (frame_length=512, frame_step=256, num_mfcc=64)\n"
            "Embedding dimension: 64 (dense layer 'embedding')\n"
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