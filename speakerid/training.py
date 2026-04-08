from typing import Tuple

import os
import json
import numpy as np
import tensorflow as tf
import librosa

from .mfcc_extraction import extract_mfcc_from_waveform
from .config import (
    TRAIN_WINDOW_LENGTH,
    SAMPLE_RATE,
    NUM_MFCC,
    MFCC_TIME_STEPS,
    EMBEDDING_DIM,
    BATCH_SIZE,
    EPOCHS,
    UNKNOWN_LABEL,
    DEBUG_MODE,
    DEBUG_EPOCHS,
    DEBUG_STEPS_PER_EPOCH,
    DEBUG_VALIDATION_STEPS,
    HYPERPARAM_TUNING_TRIALS,
    HYPERPARAM_TUNING_EPOCHS,
)
from tensorflow.keras import mixed_precision
from .model import build_embedding_model
from .demo import run_open_set_evaluation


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


def _batch_hard_triplet_loss(labels: tf.Tensor, embeddings: tf.Tensor, margin: float = 1.0) -> tf.Tensor:
    """Batch-hard triplet loss (no tensorflow-addons dependency)."""
    labels = tf.cast(tf.reshape(labels, [-1]), tf.int32)
    embeddings = tf.math.l2_normalize(embeddings, axis=1)

    pairwise_dist = _pairwise_distances(embeddings, squared=True)

    # pairwise binary adjacency matrix for positive/negative
    adjacency = tf.equal(tf.expand_dims(labels, axis=0), tf.expand_dims(labels, axis=1))
    adjacency_not = tf.logical_not(adjacency)

    batch_size = tf.shape(labels)[0]
    mask_anchor_positive = tf.cast(adjacency, tf.float32) - tf.eye(batch_size)
    mask_anchor_negative = tf.cast(adjacency_not, tf.float32)

    # hardest positive for each anchor
    hardest_positive_dist = tf.reduce_max(pairwise_dist * mask_anchor_positive, axis=1)

    # hardest negative for each anchor
    max_dist = tf.reduce_max(pairwise_dist, axis=1, keepdims=True)
    masked_neg_dist = pairwise_dist + max_dist * (1.0 - mask_anchor_negative)
    hardest_negative_dist = tf.reduce_min(masked_neg_dist, axis=1)

    tloss = tf.maximum(hardest_positive_dist - hardest_negative_dist + margin, 0.0)
    return tf.reduce_mean(tloss)


@tf.keras.utils.register_keras_serializable(package='speakerid')
def _triplet_loss(y_true: tf.Tensor, y_pred: tf.Tensor) -> tf.Tensor:
    # Keep the same signature/name used in model compile/config persisted in saved model.
    return _batch_hard_triplet_loss(y_true, y_pred, margin=1.0)


# Enable mixed precision when a GPU is available for higher throughput
if tf.config.list_physical_devices("GPU"):
    mixed_precision.set_global_policy("mixed_float16")


def _generate_unknown_audio(target_length: int) -> np.ndarray:
    """Generate a random non-speech audio segment (silence, noise, clicks)."""
    r = np.random.rand()
    if r < 0.5:
        # Pure silence (stronger emphasis for silence detection)
        return np.zeros(target_length, dtype="float32")

    if r < 0.80:
        # White noise
        return np.random.normal(scale=0.03, size=target_length).astype("float32")

    if r < 0.95:
        # Colored noise (low-pass filtered white noise)
        base = np.random.normal(scale=0.02, size=target_length + 200)
        filtered = np.convolve(base, np.ones(11) / 11, mode="valid")[:target_length]
        return np.clip(filtered.astype("float32"), -1.0, 1.0)

    # Random intermittent click/pop noise
    y = np.random.normal(scale=0.004, size=target_length).astype("float32")
    for _ in range(np.random.randint(4, 12)):
        pos = np.random.randint(0, target_length - 25)
        y[pos : pos + 25] += np.random.uniform(-0.7, 0.7, size=25)
    return np.clip(y, -1.0, 1.0)


def _augment_audio(y: np.ndarray, sample_rate: int = SAMPLE_RATE) -> np.ndarray:
    """Augmentation: random gain, pitch, speed, and additive noise."""
    # Random gain (loudness variation)
    gain = np.random.uniform(0.7, 1.3)
    y = y * gain

    # Occasional speed perturbation
    if np.random.rand() < 0.2:
        speed = np.random.uniform(0.88, 1.12)
        try:
            y = librosa.effects.time_stretch(y.astype(np.float32), speed)
        except Exception:
            pass

    # Occasional pitch perturbation
    if np.random.rand() < 0.2:
        steps = np.random.randint(-2, 3)
        try:
            y = librosa.effects.pitch_shift(y.astype(np.float32), sr=sample_rate, n_steps=steps)
        except Exception:
            pass

    # Add a little ambient noise occasionally
    if np.random.rand() < 0.35:
        y = y + np.random.normal(scale=0.02, size=y.shape)

    # Clip to [-1, 1] to avoid numerical issues
    y = np.clip(y, -1.0, 1.0)

    return y


def _inject_background_noise(y: np.ndarray, scale: float = 0.08) -> np.ndarray:
    """Add low-level background noise to real speech segments."""
    noise = np.random.normal(scale=scale, size=y.shape).astype("float32")
    y_noise = y + noise
    y_noise = np.clip(y_noise, -1.0, 1.0)
    return y_noise


def generate_unknown_audio(target_length: int = TRAIN_WINDOW_LENGTH) -> np.ndarray:
    """Generate unknown (silence or white noise) sample for outside classes."""
    return _generate_unknown_audio(target_length)


def audio_generator(df, target_length: int = TRAIN_WINDOW_LENGTH, sample_rate: int = SAMPLE_RATE):
    """Yield MFCC segments and corresponding speaker labels."""
    while True:
        df_shuffled = df.sample(frac=1).reset_index(drop=True)
        for i in range(len(df_shuffled)):
            path = df_shuffled.iloc[i]["file_path"]
            label = int(df_shuffled.iloc[i]["label"])
            speaker_id = str(df_shuffled.iloc[i].get("ID", ""))

            try:
                if speaker_id == UNKNOWN_LABEL or not path:
                    y = _generate_unknown_audio(target_length)
                else:
                    y, _ = librosa.load(path, sr=sample_rate)
                    if len(y) < target_length:
                        y = np.pad(y, (0, target_length - len(y)))
                    else:
                        max_start = len(y) - target_length
                        start = np.random.randint(0, max_start + 1)
                        y = y[start : start + target_length]

                    y = _augment_audio(y, sample_rate=sample_rate)

                    # inject low-level background/nuisance noise to improve noise robustness
                    if np.random.rand() < 0.25:
                        y = _inject_background_noise(y, scale=np.random.uniform(0.02, 0.1))

                y = y.astype("float32")
                y = extract_mfcc_from_waveform(y)
                y = np.expand_dims(y, axis=-1)
                yield y, label
            except Exception:
                continue


def create_datasets(
    train_df,
    test_df,
    batch_size: int = BATCH_SIZE,
    target_length: int = TRAIN_WINDOW_LENGTH,
    sample_rate: int = SAMPLE_RATE,
    include_unknown_class: bool = True,
) -> Tuple[tf.data.Dataset, tf.data.Dataset]:
    """Create tf.data.Dataset objects for MFCC training and validation."""
    output_signature = (
        tf.TensorSpec(shape=(MFCC_TIME_STEPS, NUM_MFCC, 1), dtype=tf.float32),
        tf.TensorSpec(shape=(), dtype=tf.int32),
    )

    # For development: a smaller subset can dramatically speed turn-around.
    # The datasets are shuffled and cached to avoid repeated expensive generation.
    train_ds = tf.data.Dataset.from_generator(
        lambda: audio_generator(train_df, target_length=target_length, sample_rate=sample_rate),
        output_signature=output_signature,
    )
    train_ds = train_ds.shuffle(buffer_size=1024)
    train_ds = train_ds.batch(batch_size)

    val_ds = tf.data.Dataset.from_generator(
        lambda: audio_generator(test_df, target_length=target_length, sample_rate=sample_rate),
        output_signature=output_signature,
    )
    val_ds = val_ds.batch(batch_size)

    # Wrap labels for multi-output model training (embedding + classification)
    if include_unknown_class:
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
        {"dense_units": 64, "dropout_rate": 0.2, "learning_rate": 0.0009},
        {"dense_units": 96, "dropout_rate": 0.3, "learning_rate": 0.0008},
        {"dense_units": 128, "dropout_rate": 0.3, "learning_rate": 0.0007},
        {"dense_units": 96, "dropout_rate": 0.4, "learning_rate": 0.0006},
    ]

    # Limit to configured trials if smaller than candidate list
    candidate_configs = candidate_configs[:HYPERPARAM_TUNING_TRIALS]

    for idx, config in enumerate(candidate_configs, 1):
        print(f"Tuning trial {idx}/{len(candidate_configs)}: {config}")
        model = build_embedding_model(
            num_classes=num_classes,
            dense_units=config.get("dense_units", 96),
            dropout_rate=config.get("dropout_rate", 0.3),
            embedding_dim=config.get("embedding_dim", EMBEDDING_DIM),
            learning_rate=config.get("learning_rate", 0.0008),
        )

        history = train_embedding_model(
            model,
            train_ds,
            val_ds,
            train_size=train_size,
            val_size=val_size,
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
            "val_accuracy": float(history.history.get("val_accuracy", [0.0])[-1]) if "val_accuracy" in history.history else 0.0,
            "train_accuracy": float(history.history.get("accuracy", [0.0])[-1]) if "accuracy" in history.history else 0.0,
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

    return best_model, best_config


def train_embedding_model(
    embedding_model: tf.keras.Model,
    train_ds: tf.data.Dataset,
    val_ds: tf.data.Dataset,
    train_size: int,
    val_size: int,
    epochs: int = EPOCHS,
    debug_mode: bool = DEBUG_MODE,
    checkpoint_path: str = None,
    train_df=None,
    test_df=None,
    profile_speakers: int = None,
    segments_per_speaker: int = None,
):
    """Train embedding model with triplet loss and optional open-set evaluation at each epoch."""
    if debug_mode:
        batch_size = BATCH_SIZE
        epochs = DEBUG_EPOCHS
        steps_per_epoch = DEBUG_STEPS_PER_EPOCH
        validation_steps = DEBUG_VALIDATION_STEPS
    else:
        batch_size = BATCH_SIZE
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

    # open-set evaluation callback for embedding-based training
    if train_df is not None and test_df is not None:
        class EmbeddingClusteringCallback(tf.keras.callbacks.Callback):
            def on_epoch_end(self, epoch, logs=None):
                try:
                    # Sample a batch of embeddings and labels from the validation set
                    val_embeddings = []
                    val_labels = []
                    for batch in val_ds.take(5):  # Take 5 batches for a quick summary
                        x, y = batch
                        emb_out = self.model.predict(x, verbose=0)
                        if isinstance(emb_out, (list, tuple)):
                            emb = emb_out[0]
                        elif isinstance(emb_out, dict):
                            emb = emb_out.get("embedding", emb_out.get("classification"))
                        else:
                            emb = emb_out

                        if isinstance(y, dict):
                            y_label = y.get("classification", y.get("embedding"))
                        else:
                            y_label = y

                        val_embeddings.append(emb)
                        val_labels.append(y_label.numpy() if hasattr(y_label, "numpy") else np.array(y_label))
                    val_embeddings = np.concatenate(val_embeddings, axis=0)
                    val_labels = np.concatenate(val_labels, axis=0)
                    from .embedding_stats import print_embedding_clustering_stats
                    print(f"\nEpoch {epoch+1} embedding clustering summary:")
                    print_embedding_clustering_stats(val_embeddings, val_labels)
                except Exception as exc:
                    print(f"Embedding clustering callback failed at epoch {epoch+1}: {exc}")

        callbacks.append(EmbeddingClusteringCallback())

    # Use registered triplet loss for embedding, with optional classification head
    if "classification" in embedding_model.output_names:
        embedding_model.compile(
            optimizer=tf.keras.optimizers.Adam(),
            loss={
                "embedding": _triplet_loss,
                "classification": "sparse_categorical_crossentropy",
            },
            loss_weights={"embedding": 0.5, "classification": 1.0},
            metrics={"classification": "accuracy"},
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
    return history
