from typing import Tuple

import tensorflow as tf
from tensorflow.keras import layers, models

from .config import WINDOW_LENGTH, SAMPLE_RATE, FRAME_LENGTH, FRAME_STEP, NUM_MFCC


class MFCCLayer(layers.Layer):
    """Keras layer that computes MFCCs from raw audio."""

    def __init__(
        self,
        sample_rate: int = SAMPLE_RATE,
        num_mfccs: int = NUM_MFCC,
        frame_length: int = FRAME_LENGTH,
        frame_step: int = FRAME_STEP,
        **kwargs,
    ):
        super().__init__(**kwargs)
        self.sample_rate = sample_rate
        self.num_mfccs = num_mfccs
        self.frame_length = frame_length
        self.frame_step = frame_step

    def call(self, audio: tf.Tensor) -> tf.Tensor:
        # STFT
        stfts = tf.signal.stft(
            audio,
            frame_length=self.frame_length,
            frame_step=self.frame_step,
            fft_length=self.frame_length,
        )
        spectrograms = tf.abs(stfts)

        # Mel filter bank
        num_spectrogram_bins = self.frame_length // 2 + 1
        mel_weight_matrix = tf.signal.linear_to_mel_weight_matrix(
            num_mel_bins=self.num_mfccs,
            num_spectrogram_bins=num_spectrogram_bins,
            sample_rate=self.sample_rate,
            lower_edge_hertz=80.0,
            upper_edge_hertz=7600.0,
        )

        mel_spectrograms = tf.tensordot(spectrograms, mel_weight_matrix, axes=1)
        mel_spectrograms.set_shape(
            mel_spectrograms.shape.as_list()[:-1] + [self.num_mfccs]
        )

        log_mel_spectrograms = tf.math.log(mel_spectrograms + 1e-6)
        mfccs = tf.signal.mfccs_from_log_mel_spectrograms(log_mel_spectrograms)
        # Keep the first num_mfccs coefficients
        mfccs = mfccs[..., : self.num_mfccs]
        return mfccs


def build_classification_model(num_classes: int) -> tf.keras.Model:
    """Build the end-to-end speaker ID model using the configured window duration."""
    inputs = layers.Input(shape=(WINDOW_LENGTH,), name="audio_input_1p5s")

    x = MFCCLayer(name="mfccs")(inputs)
    x = layers.Reshape((-1, NUM_MFCC))(x)

    # 1D conv blocks with batch norm and residual connections
    def conv_block(x, filters, kernel_size=3, pool_size=2):
        y = layers.Conv1D(filters, kernel_size, padding="same")(x)
        y = layers.BatchNormalization()(y)
        y = layers.ReLU()(y)
        y = layers.Conv1D(filters, kernel_size, padding="same")(y)
        y = layers.BatchNormalization()(y)
        y = layers.Add()([x, y]) if x.shape[-1] == filters else y
        y = layers.ReLU()(y)
        y = layers.MaxPooling1D(pool_size)(y)
        return y

    x = conv_block(x, 64)
    x = conv_block(x, 128)
    x = conv_block(x, 256)

    x = layers.GlobalAveragePooling1D()(x)
    x = layers.Dense(256, activation="relu")(x)
    x = layers.BatchNormalization()(x)
    x = layers.Dropout(0.5)(x)

    embedding = layers.Dense(128, activation="relu", name="embedding")(x)
    x = layers.Dropout(0.5)(embedding)
    outputs = layers.Dense(num_classes, activation="softmax", name="output")(x)

    model = models.Model(inputs=inputs, outputs=outputs, name="speaker_id_1p5s_model")
    optimizer = tf.keras.optimizers.Adam(learning_rate=0.0008)
    model.compile(optimizer=optimizer, loss="sparse_categorical_crossentropy", metrics=["accuracy"])
    return model


def build_embedding_model(classification_model: tf.keras.Model) -> tf.keras.Model:
    """Create an embedding model that outputs the 128-d embedding layer."""
    embedding_output = classification_model.get_layer("embedding").output
    embedding_model = tf.keras.Model(
        inputs=classification_model.input,
        outputs=embedding_output,
        name="speaker_id_1p5s_embedding",
    )
    return embedding_model
