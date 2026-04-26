"""Speaker identification pipeline entrypoint using 2s audio windows.

This script orchestrates the full workflow using the speakerid package:

- Load LibriSpeech metadata and audio file paths
- Create a stratified train/test split by speaker
- Build and train a single 2-second end-to-end model
- Derive 128-d speaker embeddings and voice profiles
- Run a stitched-stream cosine-similarity demo

Run inside the project venv, e.g.:

    source .venv/bin/activate
    python speakeridentification.py
"""

from __future__ import annotations

import argparse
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
from speakerid.model import CosineDense, StatsPooling, build_embedding_model, get_embedding_model
from speakerid.mfcc_extraction import extract_mfcc_from_waveform
from speakerid.training import create_datasets, train_embedding_model, hyperparameter_search, generate_unknown_audio
from speakerid.profiles import generate_voice_profiles
from speakerid.demo import run_demo, run_open_set_evaluation
from speakerid.download import ensure_librispeech_available


def get_output_path(*parts: str) -> str:
    base = os.path.join(os.path.dirname(__file__), OUTPUT_DIR)
    return os.path.join(base, *parts)


def _plot_architecture_info(images_dir: str, model: tf.keras.Model) -> None:
    os.makedirs(images_dir, exist_ok=True)
    rows = []
    for layer in model.layers:
        output_shape = None
        try:
            output_shape = layer.output_shape
        except Exception:
            pass

        if output_shape is None:
            try:
                output_shape = layer.output.shape
            except Exception:
                pass

        if output_shape is None and hasattr(layer, 'get_output_shape_at'):
            try:
                output_shape = layer.get_output_shape_at(0)
            except Exception:
                pass

        if output_shape is None:
            output_shape = 'unknown'

        if not isinstance(output_shape, str):
            output_shape = str(output_shape)

        rows.append([
            layer.name,
            layer.__class__.__name__,
            output_shape,
            f"{layer.count_params():,}",
        ])

    num_rows = len(rows)
    fig_height = max(4, 0.35 * num_rows + 2.5)
    fig, ax = plt.subplots(figsize=(12, fig_height))
    ax.axis('off')

    summary_text = (
        f'Total layers: {num_rows}\n'
        f'Total params: {model.count_params():,}\n'
        f'Input shape: {model.input_shape}\n'
        f'Output shape: {model.output_shape}'
    )
    ax.text(
        0.01,
        0.98,
        summary_text,
        fontsize=10,
        va='top',
        family='monospace',
        bbox=dict(facecolor='white', alpha=0.7, edgecolor='black', boxstyle='round'),
    )

    table = ax.table(
        cellText=rows,
        colLabels=['Layer', 'Type', 'Output Shape', 'Parameters'],
        cellLoc='left',
        colLoc='left',
        loc='center',
    )
    table.auto_set_font_size(False)
    table.set_fontsize(9)
    table.scale(1.0, 1.1)

    for (row, col), cell in table.get_celld().items():
        cell.set_edgecolor('grey')
        cell.set_linewidth(0.5)
        if row == 0:
            cell.set_text_props(weight='bold', color='black')
            cell.set_facecolor('#f2f2f2')
        elif col == 3:
            cell._text.set_ha('right')
        elif col == 2:
            cell._text.set_ha('left')

    ax.set_title('Model architecture layers and parameters', pad=20, fontsize=14)
    plt.tight_layout()

    file_path = os.path.join(images_dir, 'architecture_layers.png')
    plt.savefig(file_path, bbox_inches='tight', dpi=150)
    plt.close()


def _get_history_series(history, keys, default=None):
    for key in keys:
        if key in history.history:
            return history.history[key]
    return default if default is not None else []


def _series_has_nonzero(values):
    return any(value != 0 and value is not None for value in values)


def _save_history_plot(history, images_dir, train_keys, val_keys, title, ylabel, filename):
    train_values = _get_history_series(history, train_keys)
    val_values = _get_history_series(history, val_keys)
    if not train_values and not val_values:
        return

    show_train = bool(train_values)
    show_val = bool(val_values)

    if not show_train and not show_val:
        return

    plt.figure(figsize=(10, 5))
    if show_train:
        plt.plot(train_values, label='train', marker='o', linewidth=1.5)
    if show_val:
        plt.plot(val_values, label='validation', marker='o', linewidth=1.5)
    plt.xlabel('Epoch')
    plt.ylabel(ylabel)
    plt.title(title)
    if show_train and show_val:
        plt.legend()
    elif show_val:
        plt.legend(["validation"])
    plt.grid(True, linestyle='--', alpha=0.3)
    plt.tight_layout()
    file_path = os.path.join(images_dir, filename)
    plt.savefig(file_path, dpi=150)
    plt.close()


def _save_history_multi_plot(history, images_dir, series, title, ylabel, filename):
    plt.figure(figsize=(10, 5))
    plotted = False
    for key_list, label, style in series:
        values = _get_history_series(history, key_list)
        if not values:
            continue
        plt.plot(values, label=label, marker='o', linewidth=1.5, **style)
        plotted = True

    if not plotted:
        return

    plt.xlabel('Epoch')
    plt.ylabel(ylabel)
    plt.title(title)
    plt.legend()
    plt.grid(True, linestyle='--', alpha=0.3)
    plt.tight_layout()
    file_path = os.path.join(images_dir, filename)
    plt.savefig(file_path, dpi=150)
    plt.close()


def _plot_training_history(history, images_dir: str) -> None:
    os.makedirs(images_dir, exist_ok=True)
    _save_history_plot(history, images_dir, ['loss'], ['val_loss'], 'Training Loss', 'Loss', 'training_loss.png')
    _save_history_plot(
        history,
        images_dir,
        ['classification_accuracy', 'accuracy'],
        ['val_classification_accuracy', 'val_accuracy'],
        'Classification Accuracy',
        'Accuracy',
        'training_accuracy.png',
    )
    _save_history_multi_plot(
        history,
        images_dir,
        [
            (['open_set_accuracy'], 'Open-set Accuracy', {'color': 'tab:blue'}),
            (['known_recall'], 'Known Recall', {'color': 'tab:green'}),
            (['unknown_recall'], 'Unknown Recall', {'color': 'tab:orange'}),
            (['roc_auc'], 'ROC AUC', {'color': 'tab:purple'}),
            (['eer'], 'EER', {'color': 'tab:red'}),
        ],
        'Open-set Metrics',
        'Value',
        'training_open_set_metrics.png',
    )

def _plot_demo_results(images_dir: str, demo_accuracy: float, open_set_report: dict | None = None) -> None:
    os.makedirs(images_dir, exist_ok=True)
    labels = ['Demo accuracy']
    values = [demo_accuracy]
    colors = ['tab:blue']

    if open_set_report is not None:
        labels.extend(['Open-set accuracy', 'Known recall', 'Unknown recall'])
        values.extend([
            open_set_report.get('open_set_accuracy', 0.0) * 100,
            open_set_report.get('known_recall', 0.0) * 100,
            open_set_report.get('unknown_recall', 0.0) * 100,
        ])
        colors.extend(['tab:orange', 'tab:green', 'tab:purple'])

    fig, ax = plt.subplots(figsize=(8, 4 + 0.5 * len(labels)))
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
    ax.text(0.5, -0.12, subtitle, ha='center', va='top', transform=ax.transAxes, fontsize=9, color='gray')
    plt.tight_layout(rect=[0, 0.05, 1, 1])
    file_path = os.path.join(images_dir, 'demo_results.png')
    plt.savefig(file_path, dpi=150)
    plt.close()


def _build_subset_noise_plots(master_df: pd.DataFrame, images_dir: str) -> None:
    subset_keys = ['train-clean-100', 'train-clean-360', 'train-other-500']
    os.makedirs(images_dir, exist_ok=True)

    all_samples = []
    for subset in subset_keys:
        subset_samples = master_df[master_df['file_path'].str.contains(os.path.join(DATA_ROOT, subset), na=False)]
        if subset_samples.empty:
            continue

        sample_path = subset_samples.sample(n=1, random_state=42)['file_path'].iloc[0]
        y, _ = librosa.load(sample_path, sr=SAMPLE_RATE)
        if len(y) > WINDOW_LENGTH:
            y = y[:WINDOW_LENGTH]
        else:
            y = np.pad(y, (0, max(0, WINDOW_LENGTH - len(y))))

        rms = librosa.feature.rms(y=y, frame_length=512, hop_length=256)[0]
        centroid = librosa.feature.spectral_centroid(y=y, sr=SAMPLE_RATE, n_fft=512, hop_length=256)[0]

        all_samples.append((subset, y, rms, centroid))

    if len(all_samples) < 2:
        return

    fig, axes = plt.subplots(len(all_samples), 2, figsize=(16, 5 * len(all_samples)), squeeze=False)
    for row, (subset, y, rms, centroid) in enumerate(all_samples):
        t_axis = np.linspace(0, WINDOW_DURATION_SECONDS, len(y))
        axes[row, 0].plot(t_axis, y, color='tab:blue')
        axes[row, 0].set_title(f'{subset} waveform')
        axes[row, 0].set_xlabel('Time (s)')
        axes[row, 0].set_ylabel('Amplitude')
        axes[row, 0].set_ylim(-1.0, 1.0)

        frames = np.linspace(0, WINDOW_DURATION_SECONDS, len(rms))
        axes[row, 1].plot(frames, rms / np.max(rms + 1e-9), label='RMS (normalized)', color='tab:green')
        axes[row, 1].plot(frames, centroid / (SAMPLE_RATE / 2), label='Spectral centroid', color='tab:orange')
        axes[row, 1].set_title('Normalized RMS and spectral centroid')
        axes[row, 1].set_xlabel('Time (s)')
        axes[row, 1].set_ylabel('Normalized value')
        axes[row, 1].legend(loc='upper right', fontsize='small')
        axes[row, 1].grid(True, linestyle='--', alpha=0.3)

    fig.suptitle('Subset audio comparison: waveform plus normalized energy/centroid', fontsize=16)
    plt.tight_layout(rect=[0, 0, 1, 0.96])
    comparison_path = os.path.join(images_dir, 'subset_noise_comparison.png')
    plt.savefig(comparison_path, dpi=150, bbox_inches='tight')
    plt.close()


def _load_saved_embedding_model(model_path: str) -> tf.keras.Model:
    if not os.path.exists(model_path):
        raise FileNotFoundError(f"Saved model not found: {model_path}")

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


def main() -> int:
    parser = argparse.ArgumentParser(description="Train or run demo for speaker identification.")
    parser.add_argument(
        "--demo-only",
        action="store_true",
        help="Skip training and run the demo using a saved embedding model.",
    )
    parser.add_argument(
        "--model-path",
        default=os.path.join(os.path.dirname(__file__), OUTPUT_MODELS_DIR, "speaker_id_embedding_model.keras"),
        help="Path to a saved Keras embedding model used for --demo-only mode.",
    )
    parser.add_argument(
        "--unknown-ratio",
        type=float,
        default=0.25,
        help="Fraction of stitched demo segments to synthesize as unknown audio.",
    )
    args = parser.parse_args()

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
        try:
            with open(saved_tuning_path, "r") as f:
                saved = json.load(f)
                use_saved_tuned_config = saved.get("best_config")
                if use_saved_tuned_config is None:
                    print("No best_config found in saved tuning file; retuning.")
        except Exception as exc:
            print(f"Could not load saved tuning config: {exc}. Retuning.")
            use_saved_tuned_config = None

    perform_hyperparam_tuning = HYPERPARAM_TUNING
    if use_saved_tuned_config is not None:
        print("Using saved tuning config from output/results.")
        perform_hyperparam_tuning = False
    else:
        if CLEAN_OUTPUT and os.path.exists(output_dir):
            print("CLEAN_OUTPUT enabled: wiping entire output directory.")
            shutil.rmtree(output_dir, ignore_errors=True)

    # Re-create directory tree
    os.makedirs(output_dir, exist_ok=True)
    os.makedirs(images_dir, exist_ok=True)
    os.makedirs(models_dir, exist_ok=True)
    os.makedirs(corpus_dir, exist_ok=True)
    os.makedirs(results_dir, exist_ok=True)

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

    # Create a validation split from the training speakers so validation metrics
    # reflect the same speaker classes used during training.
    val_ratio = 0.10
    train_known = train_df[train_df["ID"] != UNKNOWN_LABEL]
    val_df = train_known.sample(frac=val_ratio, random_state=42).reset_index(drop=True)
    train_known = train_known.drop(val_df.index)
    unknown_train = train_df[train_df["ID"] == UNKNOWN_LABEL]
    train_df = pd.concat([train_known, unknown_train], ignore_index=True).reset_index(drop=True)

    print(
        "Validation samples:", len(val_df),
        "| Validation speakers:", val_df["ID"].nunique(),
        "| Training speakers after split:", train_df["ID"].nunique(),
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

    if args.demo_only:
        print(f"Loading saved model for demo-only run: {args.model_path}")
        try:
            embedding_model = _load_saved_embedding_model(args.model_path)
        except Exception as exc:
            print(f"Could not load saved model: {exc}")
            return 1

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

        cosine_threshold = COSINE_MIN_CONFIDENCE
        open_set_report = None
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

        accuracy = run_demo(
            embedding_model,
            profiles,
            train_df,
            cosine_threshold=cosine_threshold,
            unknown_ratio=args.unknown_ratio,
            images_dir=images_dir,
            open_set_report=open_set_report if OPEN_SET_MODE else None,
        )
        print(f"Overall demo accuracy: {accuracy:.2f}%")
        _plot_demo_results(images_dir, accuracy, open_set_report if OPEN_SET_MODE else None)
        return 0

    # 4. Build model and embedding model (TDNN architecture)
    print(f"Building {WINDOW_DURATION_SECONDS}s speaker identification model...")

    # 5. Create datasets and train model
    effective_batch_size = BATCH_SIZE
    print(f"Creating training and validation datasets ({WINDOW_DURATION_SECONDS}s windows, batch_size={effective_batch_size})...")
    train_ds, val_ds = create_datasets(
        train_df,
        val_df,
        batch_size=effective_batch_size,
        include_classification=False,
    )
    # val_ds is used for validation metrics during training and for plotting

    # Train a speaker-classification model and then export the embedding branch.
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
            embedding_model, best_config, trial_reports = hyperparameter_search(
                train_ds=train_ds,
                val_ds=val_ds,
                train_size=len(train_df),
                val_size=len(test_df),
                num_classes=num_classes,
                results_dir=results_dir,
            )
            print(f"Using tuned hyperparams: {best_config}")
    else:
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
        num_classes=num_classes,
        epochs=effective_epochs,
        debug_mode=DEBUG_MODE,
        checkpoint_path=None,
        train_df=train_df,
        test_df=test_df,
        profile_speakers=NUM_PROFILE_SPEAKERS,
        segments_per_speaker=SEGMENTS_PER_PROFILE,
        save_profile_heatmap=False,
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
    print(f"Training history keys: {list(history.history.keys())}")
    if 'val_classification_accuracy' in history.history:
        print(f"Last val_classification_accuracy: {history.history['val_classification_accuracy'][-1]:.4f}")
    elif 'val_accuracy' in history.history:
        print(f"Last val_accuracy: {history.history['val_accuracy'][-1]:.4f}")
    else:
        print("Warning: validation accuracy not found in history. Ensure the classification output is included and validation data is properly configured.")

    if OPEN_SET_MODE:
        final_acc = history.history.get("accuracy", [])
        if final_acc:
            print(f"Finished training. Last recorded training accuracy: {final_acc[-1]:.4f}")
    else:
        final_acc = history.history.get("val_classification_accuracy", history.history.get("classification_accuracy", history.history.get("accuracy", [])))
        if final_acc:
            print(f"Finished training. Last recorded accuracy: {final_acc[-1]:.4f}")

    try:
        _plot_training_history(history, images_dir)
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
        _plot_architecture_info(images_dir, embedding_model)
        print('Saved architecture layers diagram.')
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

        label_names = np.array(speaker_labels)
        unique_labels = np.unique(label_names)
        num_labels = len(unique_labels)
        fig_width = max(10, min(24, num_labels * 1.0))
        fig_height = 8

        fig, ax = plt.subplots(figsize=(fig_width, fig_height), constrained_layout=True)
        colors = plt.cm.get_cmap("tab20", num_labels)

        for idx, lbl in enumerate(unique_labels):
            mask = label_names == lbl
            ax.scatter(
                tsne_coords[mask, 0],
                tsne_coords[mask, 1],
                s=40,
                c=[colors(idx)],
                label=lbl,
                alpha=0.75,
                edgecolors='none',
            )

        legend_cols = min(4, max(1, num_labels // 5))
        ax.legend(
            loc='upper left',
            bbox_to_anchor=(1.02, 1.0),
            ncol=legend_cols,
            markerscale=1.5,
            fontsize='small',
            frameon=False,
        )
        ax.set_title('Embedding t-SNE: speaker clusters with UNKNOWN/noise')
        ax.set_xlabel('t-SNE dimension 1')
        ax.set_ylabel('t-SNE dimension 2')
        ax.grid(True, linestyle='--', alpha=0.4)
        tsne_path = os.path.join(images_dir, 'embedding_tsne.png')
        fig.savefig(tsne_path, dpi=150, bbox_inches='tight')
        plt.close(fig)
        print(f"Saved embedding t-SNE scatter to {tsne_path}")


    os.makedirs(models_dir, exist_ok=True)

    export_model = embedding_model
    if "classification" in embedding_model.output_names:
        export_model = tf.keras.Model(
            inputs=embedding_model.input,
            outputs=embedding_model.get_layer("embedding").output,
            name="speaker_id_embedding_export",
        )
        print("Exporting classification-trained model as an embedding-only export model.")

    keras_path = os.path.join(models_dir, "speaker_id_embedding_model.keras")
    export_model.save(keras_path)
    print(f"Saved Keras embedding model to {keras_path}")

    # 7. Export the embedding model to TFLite for deployment
    # Print and assert input shape before export
    expected_shape = (None,) + export_model.input_shape[1:]
    print(f"Exporting model with input shape: {export_model.input_shape}")
    assert export_model.input_shape[1:] == (MFCC_TIME_STEPS, NUM_MFCC, 1), (
        f"Model input shape is {export_model.input_shape}, expected (None, {MFCC_TIME_STEPS}, {NUM_MFCC}, 1). "
        "Check that you are not passing waveform data to the model before export."
    )
    print("Converting embedding model to TFLite format...")
    converter = tf.lite.TFLiteConverter.from_keras_model(export_model)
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

        if open_set_report.get('roc_fpr') and open_set_report.get('roc_tpr'):
            try:
                plt.figure(figsize=(8, 6))
                plt.plot(open_set_report['roc_fpr'], open_set_report['roc_tpr'], label=f"ROC AUC = {open_set_report['roc_auc']:.3f}")
                plt.plot([0, 1], [0, 1], 'k--', label='Chance')
                plt.xlabel('False Positive Rate')
                plt.ylabel('True Positive Rate')
                plt.title('Open-set ROC Curve')
                plt.legend(loc='lower right')
                plt.grid(True, linestyle='--', alpha=0.3)
                roc_path = os.path.join(images_dir, 'open_set_roc_curve.png')
                plt.tight_layout()
                plt.savefig(roc_path, dpi=150)
                plt.close()
                print(f"Saved open-set ROC curve to {roc_path}")
            except Exception as exc:
                print(f"Could not save open-set ROC curve: {exc}")
    else:
        print("Closed-set mode: skipping open-set evaluation, using classic val accuracy instead")

    accuracy = run_demo(
        embedding_model,
        profiles,
        train_df,
        cosine_threshold=cosine_threshold,
        unknown_ratio=args.unknown_ratio,
        images_dir=images_dir,
        open_set_report=open_set_report if OPEN_SET_MODE else None,
    )

    print(f"Overall demo accuracy: {accuracy:.2f}%")
    _plot_demo_results(images_dir, accuracy, open_set_report if OPEN_SET_MODE else None)

    # 10. Write a model description / requirements file
    desc_path = os.path.join(models_dir, "model_requirements.txt")
    with open(desc_path, "w") as f:
        f.write(
            f"Speaker Embedding Model ({WINDOW_DURATION_SECONDS}s) Requirements: \n"
            f"- Sample rate: {WINDOW_LENGTH / WINDOW_DURATION_SECONDS:.0f} Hz (configured SAMPLE_RATE)\n"
            f"- Window duration: {WINDOW_DURATION_SECONDS} seconds\n"
            f"- Window length (samples): {WINDOW_LENGTH}\n"
            f"- Input tensor shape: (1, {MFCC_TIME_STEPS}, {NUM_MFCC}, 1) float32 (MFCC features)\n"
            f"- Internal features: MFCCs computed via tf.signal (frame_length=512, frame_step=160, num_mfcc=40)\n"
            f"- Embedding dimension: 128 (dense layer 'embedding')\n"
            f"- Training batch size: {BATCH_SIZE}\n"
            f"- Training epochs: {EPOCHS}\n"
            f"- Voice profile speakers: {NUM_PROFILE_SPEAKERS}\n"
            f"- Segments per profile: {SEGMENTS_PER_PROFILE} ({WINDOW_DURATION_SECONDS}s each)\n"
            f"- Demo segments: {NUM_DEMO_SEGMENTS} (stitched {WINDOW_DURATION_SECONDS}s windows)\n"
            f"- Cosine similarity: used to match stream embeddings to voice profiles\n"
            f"- Cosine confidence threshold: COSINE_MIN_CONFIDENCE from config (segments below this may be UNKNOWN)\n"
            f"- Output tensor shape (TFLite): (1, 128) float32 embedding vector.\n"
        )
    print(f"Wrote model requirements file to {desc_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())