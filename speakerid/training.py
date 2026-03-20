from typing import Tuple

import numpy as np
import tensorflow as tf
import librosa

from .config import WINDOW_LENGTH, SAMPLE_RATE, BATCH_SIZE, EPOCHS, UNKNOWN_LABEL


def _generate_unknown_audio(target_length: int) -> np.ndarray:
    """Generate a random non-speech audio segment (silence or white noise)."""
    if np.random.rand() < 0.5:
        # Pure silence
        return np.zeros(target_length, dtype="float32")
    # White noise (keep amplitude small so it doesn't dominate training)
    return (np.random.normal(scale=0.03, size=target_length)).astype("float32")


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


def generate_unknown_audio(target_length: int = WINDOW_LENGTH) -> np.ndarray:
    """Generate unknown (silence or white noise) sample for outside classes."""
    return _generate_unknown_audio(target_length)


def audio_generator(df, target_length: int = WINDOW_LENGTH, sample_rate: int = SAMPLE_RATE):
    """Yield random 0.5s segments and their labels from a dataframe."""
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

                yield y.astype("float32"), label
            except Exception:
                continue


def create_datasets(train_df, test_df) -> Tuple[tf.data.Dataset, tf.data.Dataset]:
    """Create tf.data.Dataset objects for training and validation."""
    output_signature = (
        tf.TensorSpec(shape=(WINDOW_LENGTH,), dtype=tf.float32),
        tf.TensorSpec(shape=(), dtype=tf.int32),
    )

    train_ds = (
        tf.data.Dataset.from_generator(
            lambda: audio_generator(train_df), output_signature=output_signature
        )
        .batch(BATCH_SIZE)
        .prefetch(tf.data.AUTOTUNE)
    )

    val_ds = (
        tf.data.Dataset.from_generator(
            lambda: audio_generator(test_df), output_signature=output_signature
        )
        .batch(BATCH_SIZE)
        .prefetch(tf.data.AUTOTUNE)
    )

    return train_ds, val_ds


def train_model(
    model: tf.keras.Model,
    train_ds: tf.data.Dataset,
    val_ds: tf.data.Dataset,
    train_size: int,
    val_size: int,
    epochs: int = EPOCHS,
):
    steps_per_epoch = max(1, train_size // BATCH_SIZE)
    validation_steps = max(1, val_size // BATCH_SIZE)

    callbacks = [
        tf.keras.callbacks.ReduceLROnPlateau(
            monitor="val_loss",
            factor=0.5,
            patience=2,
            min_lr=1e-6,
            verbose=1,
        ),
        tf.keras.callbacks.EarlyStopping(
            monitor="val_loss",
            patience=4,
            restore_best_weights=True,
            verbose=1,
        ),
    ]

    history = model.fit(
        train_ds,
        epochs=epochs,
        steps_per_epoch=steps_per_epoch,
        validation_data=val_ds,
        validation_steps=validation_steps,
        callbacks=callbacks,
    )
    return history
