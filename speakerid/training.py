from typing import Tuple

import os
import json
import numpy as np
import tensorflow as tf
import librosa

from .mfcc_extraction import extract_mfcc_from_waveform
from .config import (
    OUTPUT_IMAGES_DIR,
    WINDOW_LENGTH,
    SAMPLE_RATE,
    NUM_MFCC,
    MFCC_TIME_STEPS,
    EMBEDDING_DIM,
    BATCH_SIZE,
    TRIPLET_BATCH_CLASSES,
    TRIPLET_SAMPLES_PER_CLASS,
    TSNE_PROFILE_SEGMENTS,
    TSNE_PROFILE_SPEAKERS,
    EPOCHS,
    UNKNOWN_LABEL,
    COSINE_MIN_CONFIDENCE,
    DEBUG_MODE,
    DEBUG_EPOCHS,
    DEBUG_STEPS_PER_EPOCH,
    DEBUG_VALIDATION_STEPS,
    HYPERPARAM_TUNING_TRIALS,
    HYPERPARAM_TUNING_EPOCHS,
    TRIPLET_MARGIN,
    ARC_FACE_SCALE,
    ARC_FACE_MARGIN,
    ARC_FACE_LABEL_SMOOTHING,
    AUGMENT_REVERB_PROB,
    AUGMENT_SPEC_MASK_PROB,
    AUGMENT_BACKGROUND_NOISE_PROB,
    AUGMENT_MAX_SPEED_DELTA,
    AUGMENT_MAX_PITCH_STEPS,
)
from tensorflow.keras import mixed_precision
from .model import build_embedding_model, get_embedding_model
from .demo import run_open_set_evaluation
from .profiles import generate_voice_profiles


def _get_history_scalar(history, keys, default=0.0):
    for key in keys:
        values = history.history.get(key)
        if values:
            return float(values[-1])
    return float(default)


def _pairwise_distances(embeddings: tf.Tensor, squared: bool = False) -> tf.Tensor:
    """Compute pairwise distances between embeddings."""
    # Efficient pairwise dot product
    dot = tf.matmul(embeddings, embeddings, transpose_b=True)
    square_norm = tf.linalg.diag_part(dot)
    distances = tf.expand_dims(square_norm, axis=1) - 2.0 * dot + tf.expand_dims(square_norm, axis=0)
    distances = tf.maximum(distances, 0.0)

    if not squared:
        # Numerical stability
        mask = tf.equal(distances, 0.0)
        distances = tf.sqrt(distances + tf.cast(mask, tf.float32) * 1e-16)
        distances = distances * (1.0 - tf.cast(mask, tf.float32))

    return distances


def _batch_hard_triplet_loss(labels: tf.Tensor, embeddings: tf.Tensor, margin: float = TRIPLET_MARGIN) -> tf.Tensor:
    """Batch-hard triplet loss using cosine similarity for verification-style embeddings."""
    labels = tf.cast(tf.reshape(labels, [-1]), tf.int32)
    embeddings = tf.math.l2_normalize(embeddings, axis=1)

    cosine_sim = tf.matmul(embeddings, embeddings, transpose_b=True)

    adjacency = tf.equal(tf.expand_dims(labels, axis=0), tf.expand_dims(labels, axis=1))
    adjacency_not = tf.logical_not(adjacency)

    batch_size = tf.shape(labels)[0]
    mask_anchor_positive = tf.cast(adjacency, tf.float32) - tf.eye(batch_size, dtype=tf.float32)
    mask_anchor_negative = tf.cast(adjacency_not, tf.float32)

    neg_inf = tf.constant(-1e9, dtype=cosine_sim.dtype)
    hardest_positive = tf.reduce_max(cosine_sim * mask_anchor_positive + neg_inf * (1.0 - mask_anchor_positive), axis=1)
    hardest_negative = tf.reduce_max(cosine_sim * mask_anchor_negative + neg_inf * (1.0 - mask_anchor_negative), axis=1)

    tloss = tf.maximum(hardest_negative - hardest_positive + margin, 0.0)
    return tf.reduce_mean(tloss)


@tf.keras.utils.register_keras_serializable(package='speakerid')
def _triplet_loss(y_true: tf.Tensor, y_pred: tf.Tensor) -> tf.Tensor:
    # Keep the same signature/name used in model compile/config persisted in saved model.
    return _batch_hard_triplet_loss(y_true, y_pred, margin=TRIPLET_MARGIN)


class ArcFaceLoss(tf.keras.losses.Loss):
    """ArcFace-style classification loss using cosine logits and angular margin."""

    def __init__(self, num_classes: int, scale: float = ARC_FACE_SCALE, margin: float = ARC_FACE_MARGIN, reduction=tf.keras.losses.Reduction.SUM_OVER_BATCH_SIZE, name='arc_face_loss'):
        super().__init__(reduction=reduction, name=name)
        self.num_classes = num_classes
        self.scale = scale
        self.margin = margin
        self.label_smoothing = ARC_FACE_LABEL_SMOOTHING
        try:
            self.cross_entropy = tf.keras.losses.SparseCategoricalCrossentropy(
                from_logits=True,
                label_smoothing=self.label_smoothing,
                reduction=tf.keras.losses.Reduction.NONE,
            )
        except TypeError:
            self.cross_entropy = tf.keras.losses.SparseCategoricalCrossentropy(
                from_logits=True,
                reduction=tf.keras.losses.Reduction.NONE,
            )

    def call(self, y_true: tf.Tensor, y_pred: tf.Tensor) -> tf.Tensor:
        y_true = tf.cast(tf.reshape(y_true, [-1]), tf.int32)
        logits = tf.cast(y_pred, tf.float32)
        cosine = logits / self.scale
        cosine = tf.clip_by_value(cosine, -1.0 + 1e-7, 1.0 - 1e-7)
        theta = tf.acos(cosine)
        cos_theta_m = tf.cos(theta + self.margin)

        one_hot = tf.one_hot(y_true, depth=self.num_classes, dtype=tf.float32)
        margin_logits = logits * (1.0 - one_hot) + cos_theta_m * self.scale * one_hot
        loss = self.cross_entropy(y_true, margin_logits)
        return tf.reduce_mean(loss)

    def get_config(self):
        config = super().get_config()
        config.update(
            {
                "num_classes": self.num_classes,
                "scale": self.scale,
                "margin": self.margin,
                "label_smoothing": self.label_smoothing,
            }
        )
        return config


def _infer_num_classes_from_model(model: tf.keras.Model) -> int:
    output_shape = model.output_shape
    if isinstance(output_shape, dict) and "classification" in output_shape:
        return int(output_shape["classification"][-1])
    if isinstance(output_shape, (list, tuple)) and len(output_shape) >= 2:
        return int(output_shape[1][-1])
    raise ValueError("Unable to infer num_classes from the model output shape.")


class ProfileDistanceAndOpenSetCallback(tf.keras.callbacks.Callback):
    def __init__(
        self,
        train_df,
        test_df,
        profile_speakers: int,
        segments_per_speaker: int,
        segment_length: int = WINDOW_LENGTH,
        mfcc_time_steps: int = MFCC_TIME_STEPS,
        threshold: float = COSINE_MIN_CONFIDENCE,
        max_samples: int = 200,
    ):
        super().__init__()
        self.train_df = train_df
        self.test_df = test_df
        self.profile_speakers = profile_speakers
        self.segments_per_speaker = segments_per_speaker
        self.segment_length = segment_length
        self.mfcc_time_steps = mfcc_time_steps
        self.threshold = threshold
        self.max_samples = max_samples

    def on_epoch_end(self, epoch, logs=None):
        logs = logs or {}
        if self.train_df is None or self.test_df is None:
            return

        try:
            voice_profiles = generate_voice_profiles(
                self.model,
                self.train_df,
                num_speakers=self.profile_speakers,
                segments_per_speaker=self.segments_per_speaker,
                segment_length=self.segment_length,
                mfcc_time_steps=self.mfcc_time_steps,
            )

            if len(voice_profiles) < 2:
                print(f"Epoch {epoch + 1}: not enough profiles for open-set metrics.")
                return

            embedding_model = get_embedding_model(self.model)
            open_set_report = run_open_set_evaluation(
                embedding_model,
                voice_profiles,
                self.test_df,
                known_df=self.train_df,
                threshold=self.threshold,
                max_samples=self.max_samples,
                segment_length=self.segment_length,
                mfcc_time_steps=self.mfcc_time_steps,
            )
            logs["open_set_accuracy"] = float(open_set_report.get("open_set_accuracy", 0.0))
            logs["known_recall"] = float(open_set_report.get("known_recall", 0.0))
            logs["unknown_recall"] = float(open_set_report.get("unknown_recall", 0.0))
            logs["roc_auc"] = float(open_set_report.get("roc_auc") or 0.0)
            logs["eer"] = float(open_set_report.get("eer") or 0.0)
            logs["eer_threshold"] = float(open_set_report.get("eer_threshold") or 0.0)

            print(
                f"Epoch {epoch + 1}: open_set_accuracy={logs['open_set_accuracy']:.4f}, "
                f"known_recall={logs['known_recall']:.4f}, unknown_recall={logs['unknown_recall']:.4f}, "
                f"eer={logs['eer']:.4f}, roc_auc={logs['roc_auc']:.4f}, "
                f"eer_threshold={logs['eer_threshold']:.4f}"
            )
        except Exception as exc:
            print(f"Profile/EER callback failed on epoch {epoch + 1}: {exc}")


# Enable mixed precision when a GPU is available for higher throughput
if tf.config.list_physical_devices("GPU"):
    mixed_precision.set_global_policy("mixed_float16")


def _generate_unknown_audio(target_length: int) -> np.ndarray:
    """Generate a random non-speech audio segment (silence, noise, clicks)."""
    r = np.random.rand()
    if r < 0.5:
        return np.zeros(target_length, dtype="float32")

    if r < 0.78:
        return np.random.normal(scale=0.03, size=target_length).astype("float32")

    if r < 0.92:
        base = np.random.normal(scale=0.02, size=target_length + 200)
        filtered = np.convolve(base, np.ones(11) / 11, mode="valid")[:target_length]
        return np.clip(filtered.astype("float32"), -1.0, 1.0)

    y = np.random.normal(scale=0.004, size=target_length).astype("float32")
    for _ in range(np.random.randint(4, 10)):
        pos = np.random.randint(0, max(1, target_length - 25))
        y[pos : pos + 25] += np.random.uniform(-0.4, 0.4, size=25)
    return np.clip(y, -1.0, 1.0)


def _apply_reverberation(y: np.ndarray, decay: float = 0.4) -> np.ndarray:
    """Simulate a mild reverberation effect by convolving with a short decaying impulse."""
    impulse_length = min(1600, len(y) // 4)
    impulse = np.exp(-np.linspace(0.0, decay, impulse_length)).astype(np.float32)
    impulse *= np.random.uniform(0.4, 0.8, size=impulse_length).astype(np.float32)
    reverbed = np.convolve(y, impulse, mode="full")[: len(y)]
    return np.clip(reverbed, -1.0, 1.0)


def _apply_spec_augment(mfcc: np.ndarray) -> np.ndarray:
    """Apply simple time and frequency masking to MFCC features."""
    augmented = mfcc.copy()
    time_steps = augmented.shape[0]
    freq_bins = augmented.shape[1]

    num_masks = np.random.randint(1, 3)
    for _ in range(num_masks):
        if np.random.rand() < 0.6:
            t = np.random.randint(2, min(12, time_steps // 2 + 1))
            start = np.random.randint(0, max(1, time_steps - t + 1))
            augmented[start : start + t, :] = 0.0
        if np.random.rand() < 0.6:
            f = np.random.randint(2, min(8, freq_bins // 2 + 1))
            start = np.random.randint(0, max(1, freq_bins - f + 1))
            augmented[:, start : start + f] = 0.0
    return augmented


def _prepare_audio_for_training(
    row,
    target_length: int = WINDOW_LENGTH,
    sample_rate: int = SAMPLE_RATE,
    augment: bool = True,
    mfcc_time_steps: int = MFCC_TIME_STEPS,
) -> np.ndarray:
    if row["ID"] == UNKNOWN_LABEL or not row["file_path"]:
        y = _generate_unknown_audio(target_length)
    else:
        try:
            y, _ = librosa.load(row["file_path"], sr=sample_rate)
        except Exception as exc:
            raise RuntimeError(f"Failed to load audio {row['file_path']}: {exc}") from exc

        if len(y) < target_length:
            y = np.pad(y, (0, target_length - len(y)))
        else:
            if augment:
                max_start = len(y) - target_length
                start = np.random.randint(0, max_start + 1) if max_start > 0 else 0
            else:
                start = 0
            y = y[start : start + target_length]

        if augment:
            if np.random.rand() < 0.35:
                speed = np.random.uniform(1.0 - AUGMENT_MAX_SPEED_DELTA, 1.0 + AUGMENT_MAX_SPEED_DELTA)
                try:
                    y = librosa.effects.time_stretch(y.astype(np.float32), speed)
                except Exception:
                    pass

            if np.random.rand() < 0.20:
                steps = np.random.randint(-AUGMENT_MAX_PITCH_STEPS, AUGMENT_MAX_PITCH_STEPS + 1)
                try:
                    y = librosa.effects.pitch_shift(y.astype(np.float32), sr=sample_rate, n_steps=steps)
                except Exception:
                    pass

            if np.random.rand() < AUGMENT_BACKGROUND_NOISE_PROB:
                y = y + np.random.normal(scale=0.015, size=y.shape)

            if np.random.rand() < AUGMENT_REVERB_PROB:
                y = _apply_reverberation(y)

            if np.random.rand() < 0.10:
                offset = np.random.randint(-100, 101)
                y = np.roll(y, offset)

        y = np.clip(y, -1.0, 1.0)

    y = extract_mfcc_from_waveform(y.astype(np.float32), mfcc_time_steps=mfcc_time_steps)
    if augment and np.random.rand() < AUGMENT_SPEC_MASK_PROB:
        y = _apply_spec_augment(y)
    return np.expand_dims(y, axis=-1)


def _build_label_index_map(df):
    label_map = {}
    for label in df["label"].unique():
        label_map[int(label)] = df.index[df["label"] == label].tolist()
    return label_map


def _balanced_batch_generator(
    df,
    batch_size: int = BATCH_SIZE,
    target_length: int = WINDOW_LENGTH,
    sample_rate: int = SAMPLE_RATE,
    augment: bool = True,
    mfcc_time_steps: int = MFCC_TIME_STEPS,
):
    labels = df["label"].unique()
    label_map = _build_label_index_map(df)
    class_candidates = list(label_map.keys())
    classes_per_batch = min(len(class_candidates), TRIPLET_BATCH_CLASSES)
    samples_per_class = min(TRIPLET_SAMPLES_PER_CLASS, max(1, batch_size // classes_per_batch))
    actual_batch_size = classes_per_batch * samples_per_class

    while True:
        chosen_labels = np.random.choice(class_candidates, size=classes_per_batch, replace=False)
        batch_indices = []
        for label in chosen_labels:
            indices = label_map[label]
            replace = len(indices) < samples_per_class
            sampled = list(np.random.choice(indices, size=samples_per_class, replace=replace))
            batch_indices.extend(sampled)

        np.random.shuffle(batch_indices)
        batch_x = np.zeros((actual_batch_size, mfcc_time_steps, NUM_MFCC, 1), dtype=np.float32)
        batch_y = np.zeros((actual_batch_size,), dtype=np.int32)

        for idx, row_index in enumerate(batch_indices):
            retries = 0
            target_label = int(df.loc[row_index]["label"])
            while True:
                row = df.loc[row_index]
                try:
                    batch_x[idx] = _prepare_audio_for_training(row, target_length, sample_rate, augment, mfcc_time_steps)
                    break
                except Exception as exc:
                    retries += 1
                    if row["ID"] == UNKNOWN_LABEL or not row["file_path"]:
                        batch_x[idx] = _generate_unknown_audio(target_length)
                        break
                    if retries >= 3:
                        batch_x[idx] = _generate_unknown_audio(target_length)
                        break
                    print(f"Warning: failed to load {row['file_path']} (retry {retries}/3): {exc}")
                    same_indices = label_map[target_label]
                    if len(same_indices) > 1:
                        row_index = int(np.random.choice([i for i in same_indices if i != row_index]))
                    else:
                        row_index = int(np.random.choice(same_indices))

            batch_y[idx] = target_label

        yield batch_x, batch_y


def _augment_audio(y: np.ndarray, sample_rate: int = SAMPLE_RATE) -> np.ndarray:
    """Augmentation: mild gain, speed, pitch, and additive noise."""
    # Mild random gain (loudness variation) to preserve the core speech content.
    gain = np.random.uniform(0.85, 1.15)
    y = y * gain

    # Occasional mild speed perturbation.
    if np.random.rand() < 0.12:
        speed = np.random.uniform(0.97, 1.03)
        try:
            y = librosa.effects.time_stretch(y.astype(np.float32), speed)
        except Exception:
            pass

    # Occasional mild pitch perturbation.
    if np.random.rand() < 0.1:
        steps = np.random.randint(-1, 2)
        try:
            y = librosa.effects.pitch_shift(y.astype(np.float32), sr=sample_rate, n_steps=steps)
        except Exception:
            pass

    # Add a small amount of ambient noise occasionally.
    if np.random.rand() < 0.20:
        y = y + np.random.normal(scale=0.008, size=y.shape)

    # Clip to [-1, 1] to avoid numerical issues.
    y = np.clip(y, -1.0, 1.0)

    return y


def _inject_background_noise(y: np.ndarray, scale: float = 0.08) -> np.ndarray:
    """Add low-level background noise to real speech segments."""
    noise = np.random.normal(scale=scale, size=y.shape).astype("float32")
    y_noise = y + noise
    y_noise = np.clip(y_noise, -1.0, 1.0)
    return y_noise


def generate_unknown_audio(target_length: int = WINDOW_LENGTH) -> np.ndarray:
    """Generate unknown (silence or white noise) sample for outside classes."""
    return _generate_unknown_audio(target_length)


def audio_generator(
    df,
    target_length: int = WINDOW_LENGTH,
    sample_rate: int = SAMPLE_RATE,
    augment: bool = True,
    mfcc_time_steps: int = MFCC_TIME_STEPS,
):
    """Yield MFCC segments and corresponding speaker labels."""
    while True:
        if augment:
            df_shuffled = df.sample(frac=1).reset_index(drop=True)
        else:
            df_shuffled = df.reset_index(drop=True)
        for i in range(len(df_shuffled)):
            path = df_shuffled.iloc[i]["file_path"]
            label = int(df_shuffled.iloc[i]["label"])
            speaker_id = str(df_shuffled.iloc[i].get("ID", ""))

            try:
                if speaker_id == UNKNOWN_LABEL or not path:
                    y = _generate_unknown_audio(target_length)
                else:
                    try:
                        y, _ = librosa.load(path, sr=sample_rate)
                    except Exception as exc:
                        print(f"Warning: failed to load validation audio {path}: {exc}")
                        continue
                    if len(y) < target_length:
                        y = np.pad(y, (0, target_length - len(y)))
                    else:
                        if augment:
                            max_start = len(y) - target_length
                            start = np.random.randint(0, max_start + 1)
                        else:
                            start = 0
                        y = y[start : start + target_length]

                    if augment:
                        y = _augment_audio(y, sample_rate=sample_rate)

                        # inject low-level background/nuisance noise to improve noise robustness
                        if np.random.rand() < 0.25:
                            y = _inject_background_noise(y, scale=np.random.uniform(0.02, 0.1))

                y = y.astype("float32")
                y = extract_mfcc_from_waveform(y, mfcc_time_steps=mfcc_time_steps)
                y = np.expand_dims(y, axis=-1)
                yield y, label
            except Exception:
                continue


def create_datasets(
    train_df,
    test_df,
    batch_size: int = BATCH_SIZE,
    target_length: int = WINDOW_LENGTH,
    sample_rate: int = SAMPLE_RATE,
    mfcc_time_steps: int = MFCC_TIME_STEPS,
    include_classification: bool = False,
) -> Tuple[tf.data.Dataset, tf.data.Dataset]:
    """Create tf.data.Dataset objects for MFCC training and validation.

    For verification-style embedding training, return (x, y) pairs where y is
    the integer speaker label used by the triplet loss.
    For optional classification training, return a dict with both embedding and
    classification labels.
    """
    batch_output_signature = (
        tf.TensorSpec(shape=(None, mfcc_time_steps, NUM_MFCC, 1), dtype=tf.float32),
        tf.TensorSpec(shape=(None,), dtype=tf.int32),
    )
    sample_output_signature = (
        tf.TensorSpec(shape=(mfcc_time_steps, NUM_MFCC, 1), dtype=tf.float32),
        tf.TensorSpec(shape=(), dtype=tf.int32),
    )

    # Ensure the batch generator uses the configured batch size.
    train_ds = tf.data.Dataset.from_generator(
        lambda: _balanced_batch_generator(
            train_df,
            batch_size=batch_size,
            target_length=target_length,
            sample_rate=sample_rate,
            augment=True,
            mfcc_time_steps=mfcc_time_steps,
        ),
        output_signature=batch_output_signature,
    )

    # Validation dataset is deterministic and mirrors deployed inference preprocessing.
    # This helps prevent train / inference mismatch from augmentation and random-crop behavior.
    val_ds = tf.data.Dataset.from_generator(
        lambda: audio_generator(
            test_df,
            target_length=target_length,
            sample_rate=sample_rate,
            augment=False,
            mfcc_time_steps=mfcc_time_steps,
        ),
        output_signature=sample_output_signature,
    )
    val_ds = val_ds.batch(batch_size)

    # Wrap labels for multi-output model training (embedding + classification)
    if include_classification:
        train_ds = train_ds.map(lambda x, y: (x, {"embedding": y, "classification": y}))
        val_ds = val_ds.map(lambda x, y: (x, {"embedding": y, "classification": y}))

    train_ds = train_ds.prefetch(tf.data.AUTOTUNE)
    val_ds = val_ds.prefetch(tf.data.AUTOTUNE)

    return train_ds, val_ds


def hyperparameter_search(
    train_ds: tf.data.Dataset,
    val_ds: tf.data.Dataset,
    train_size: int,
    val_size: int,
    num_classes: int = None,
    results_dir: str = None,
):
    """Brute-force grid-like tuning for key TDNN hyperparameters for embedding model."""
    best_model = None
    best_val_loss = float("inf")
    best_config = None

    trial_reports = []

    candidate_configs = [
        {"learning_rate": 0.0005, "dropout_rate": 0.20},
        {"learning_rate": 0.0006, "dropout_rate": 0.20},
        {"learning_rate": 0.0007, "dropout_rate": 0.25},
        {"learning_rate": 0.0008, "dropout_rate": 0.25},
    ]

    # Limit to configured trials if smaller than candidate list.
    # This is intentionally small for a practical tuning workflow.
    candidate_configs = candidate_configs[:HYPERPARAM_TUNING_TRIALS]

    for idx, config in enumerate(candidate_configs, 1):
        print(f"Tuning trial {idx}/{len(candidate_configs)}: {config}")
        model = build_embedding_model(
            num_classes=num_classes,
            dense_units=96,
            dropout_rate=config["dropout_rate"],
            embedding_dim=EMBEDDING_DIM,
            learning_rate=config["learning_rate"],
        )

        history = train_embedding_model(
            model,
            train_ds,
            val_ds,
            train_size=train_size,
            val_size=val_size,
            num_classes=num_classes,
            epochs=HYPERPARAM_TUNING_EPOCHS,
            debug_mode=False,
            checkpoint_path=None,
        )

        val_loss = history.history.get("val_loss", [float("inf")])[-1]
        trial_reports.append({
            "trial": idx,
            "config": config,
            "val_loss": float(val_loss),
            "train_loss": float(history.history.get("loss", [float("inf")])[-1]),
            "val_accuracy": _get_history_scalar(history, ["val_classification_accuracy", "val_accuracy"]),
            "train_accuracy": _get_history_scalar(history, ["classification_accuracy", "accuracy"]),
        })

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            best_model = model
            best_config = config
            print(f"New best hyperparams (val_loss={val_loss:.4f}): {config}")

    print(f"Best tuning config: {best_config}, val_loss={best_val_loss:.4f}")

    if results_dir:
        try:
            os.makedirs(results_dir, exist_ok=True)
            output_path = os.path.join(results_dir, "hyperparameter_tuning_results.json")
            with open(output_path, "w") as f:
                json.dump(
                    {
                        "best_config": best_config,
                        "best_val_loss": float(best_val_loss),
                        "trials": trial_reports,
                    },
                    f,
                    indent=2,
                )
            print(f"Saved tuning results to {output_path}")
        except Exception as exc:
            print(f"Failed to save tuning results: {exc}")

    return best_model, best_config, trial_reports


def train_embedding_model(
    embedding_model: tf.keras.Model,
    train_ds: tf.data.Dataset,
    val_ds: tf.data.Dataset,
    train_size: int,
    val_size: int,
    num_classes: int = None,
    batch_size: int = BATCH_SIZE,
    epochs: int = EPOCHS,
    debug_mode: bool = DEBUG_MODE,
    checkpoint_path: str = None,
    train_df=None,
    test_df=None,
    profile_speakers: int = None,
    segments_per_speaker: int = None,
    callback_segment_length: int = WINDOW_LENGTH,
    callback_mfcc_time_steps: int = MFCC_TIME_STEPS,
):
    """Train the speaker embedding model for verification-style matching.

    The training objective is primarily embedding separation via triplet loss.
    This keeps the model compatible with mobile TFLite deployment and voice
    profile matching without requiring a fixed speaker classification head.
    """
    if debug_mode:
        batch_size = BATCH_SIZE
        epochs = DEBUG_EPOCHS
        steps_per_epoch = DEBUG_STEPS_PER_EPOCH
        validation_steps = DEBUG_VALIDATION_STEPS
    else:
        batch_size = batch_size
        steps_per_epoch = max(1, train_size // batch_size)
        validation_steps = max(1, val_size // batch_size)

    callbacks = []

    if checkpoint_path:
        callbacks.append(
            tf.keras.callbacks.ModelCheckpoint(
                filepath=checkpoint_path,
                monitor='val_loss',
                save_best_only=True,
                verbose=1,
                save_weights_only=False,
            )
        )

    callbacks.append(
        tf.keras.callbacks.ReduceLROnPlateau(
            monitor='val_loss',
            factor=0.5,
            patience=2,
            min_lr=1e-6,
            verbose=1,
        )
    )
    callbacks.append(
        tf.keras.callbacks.EarlyStopping(
            monitor='val_loss',
            patience=5,
            restore_best_weights=True,
            verbose=1,
        )
    )
    if train_df is not None and test_df is not None and not debug_mode:
        callbacks.append(
            ProfileDistanceAndOpenSetCallback(
                train_df=train_df,
                test_df=test_df,
                profile_speakers=profile_speakers or TSNE_PROFILE_SPEAKERS,
                segments_per_speaker=segments_per_speaker or TSNE_PROFILE_SEGMENTS,
                segment_length=callback_segment_length,
                mfcc_time_steps=callback_mfcc_time_steps,
                threshold=None,
                max_samples=200,
            )
        )

    if debug_mode:
        print(f"[DEBUG] train_size={train_size}, val_size={val_size}")
        print(f"[DEBUG] steps_per_epoch={steps_per_epoch}, validation_steps={validation_steps}")
        print("[DEBUG] validation dataset: augment=False, deterministic start offset")

    if "classification" in embedding_model.output_names:
        learning_rate_value = 0.0006
        if hasattr(embedding_model, 'optimizer') and hasattr(embedding_model.optimizer, 'learning_rate'):
            learning_rate_value = float(tf.keras.backend.get_value(embedding_model.optimizer.learning_rate))
        optimizer = tf.keras.optimizers.Adam(learning_rate=learning_rate_value)
        try:
            classification_loss = tf.keras.losses.SparseCategoricalCrossentropy(
                from_logits=True,
                label_smoothing=ARC_FACE_LABEL_SMOOTHING,
            )
        except TypeError:
            classification_loss = tf.keras.losses.SparseCategoricalCrossentropy(from_logits=True)
        embedding_model.compile(
            optimizer=optimizer,
            loss=classification_loss,
            metrics=[tf.keras.metrics.SparseCategoricalAccuracy(name="accuracy")],
        )
    else:
        embedding_model.compile(
            optimizer=tf.keras.optimizers.Adam(),
            loss=_triplet_loss,
        )

    history = embedding_model.fit(
        train_ds,
        epochs=epochs,
        steps_per_epoch=steps_per_epoch,
        validation_data=val_ds,
        validation_steps=validation_steps,
        callbacks=callbacks,
    )

    if train_df is not None and not debug_mode:
        try:
            from .profiles import plot_profile_similarity_heatmap

            plot_path = os.path.join(OUTPUT_IMAGES_DIR, 'profile_similarity_heatmap.png')
            plot_profile_similarity_heatmap(
                embedding_model,
                train_df,
                num_speakers=TSNE_PROFILE_SPEAKERS,
                segments_per_speaker=TSNE_PROFILE_SEGMENTS,
                segment_length=callback_segment_length,
                mfcc_time_steps=callback_mfcc_time_steps,
                output_path=plot_path,
            )
        except Exception as exc:
            print(f'Profile similarity heatmap generation failed: {exc}')

    return history
