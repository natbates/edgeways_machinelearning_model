"""Speaker embedding model components.

This module defines the neural network layers and embedding model
used to convert MFCC features into fixed-size speaker vectors.
"""

import tensorflow as tf
from tensorflow.keras import layers, models
from .config import NUM_MFCC, MFCC_TIME_STEPS, EMBEDDING_DIM

@tf.keras.utils.register_keras_serializable(package='speakerid')
class CosineDense(layers.Layer):
    """Cosine-based linear projection layer for margin softmax training."""

    def __init__(self, units: int, scale: float = 30.0, **kwargs):
        super().__init__(**kwargs)
        self.units = units
        self.scale = scale

    def build(self, input_shape):
        self.w = self.add_weight(
            name="weights",
            shape=(int(input_shape[-1]), self.units),
            initializer="glorot_uniform",
            trainable=True,
        )

    def call(self, inputs):
        x = tf.nn.l2_normalize(inputs, axis=1)
        w = tf.nn.l2_normalize(self.w, axis=0)
        cosine = tf.matmul(x, w)
        cosine = tf.clip_by_value(cosine, -1.0 + 1e-7, 1.0 - 1e-7)
        return cosine * self.scale


@tf.keras.utils.register_keras_serializable(package='speakerid')
class StatsPooling(layers.Layer):
    """Statistics pooling layer for speaker embeddings."""

    def __init__(self, epsilon: float = 1e-6, **kwargs):
        super().__init__(**kwargs)
        self.epsilon = epsilon

    def call(self, inputs):
        mean = tf.reduce_mean(inputs, axis=1)
        variance = tf.reduce_mean(tf.square(inputs - tf.expand_dims(mean, axis=1)), axis=1)
        std = tf.sqrt(variance + self.epsilon)
        return tf.concat([mean, std], axis=1)

    def get_config(self):
        config = super().get_config()
        config.update({"epsilon": self.epsilon})
        return config


def _se_block(inputs: tf.Tensor, se_ratio: float = 0.25, name: str = 'se') -> tf.Tensor:
    channels = int(inputs.shape[-1])
    x = layers.GlobalAveragePooling1D(name=f'{name}_pool')(inputs)
    x = layers.Dense(max(1, int(channels * se_ratio)), activation='relu', name=f'{name}_reduce')(x)
    x = layers.Dense(channels, activation='sigmoid', name=f'{name}_expand')(x)
    x = layers.Reshape((1, channels), name=f'{name}_reshape')(x)
    return layers.Multiply(name=f'{name}_scale')([inputs, x])


def _residual_tdnn_block(x, filters: int, kernel_size: int, dilation_rate: int, dropout_rate: float, block_name: str):
    shortcut = x
    y = layers.Conv1D(
        filters,
        kernel_size,
        dilation_rate=dilation_rate,
        padding='same',
        kernel_regularizer=tf.keras.regularizers.l2(1e-4),
        name=f'{block_name}_conv',
    )(x)
    y = layers.LayerNormalization(name=f'{block_name}_ln')(y)
    y = layers.ReLU(name=f'{block_name}_relu')(y)
    y = _se_block(y, se_ratio=0.25, name=f'{block_name}_se')
    if int(shortcut.shape[-1]) != filters:
        shortcut = layers.Conv1D(filters, 1, padding='same', name=f'{block_name}_proj')(shortcut)
    y = layers.Add(name=f'{block_name}_add')([shortcut, y])
    y = layers.Dropout(dropout_rate, name=f'{block_name}_drop')(y)
    return y


def _build_tdnn_backbone(x, dense_units=96, embedding_dim=EMBEDDING_DIM, dropout_rate=0.3):
    x = layers.Conv1D(
        80,
        kernel_size=5,
        padding='same',
        kernel_regularizer=tf.keras.regularizers.l2(1e-4),
        name='initial_conv',
    )(x)
    x = layers.LayerNormalization(name='initial_ln')(x)
    x = layers.ReLU(name='initial_relu')(x)

    x = _residual_tdnn_block(x, 80, kernel_size=5, dilation_rate=1, dropout_rate=dropout_rate, block_name='res1')
    x = _residual_tdnn_block(x, 80, kernel_size=5, dilation_rate=2, dropout_rate=dropout_rate, block_name='res2')
    x = _residual_tdnn_block(x, 96, kernel_size=3, dilation_rate=3, dropout_rate=dropout_rate, block_name='res3')
    x = _residual_tdnn_block(x, 96, kernel_size=1, dilation_rate=1, dropout_rate=dropout_rate, block_name='res4')

    # Replace the LSTM stage with another convolutional residual TDNN block
    # to keep the model compatible with TFLite builtin operators.
    x = _residual_tdnn_block(
        x,
        filters=128,
        kernel_size=3,
        dilation_rate=2,
        dropout_rate=dropout_rate,
        block_name='res5',
    )

    x = StatsPooling(name='stats_pool')(x)

    x = layers.Dense(dense_units, activation='relu', name='dense_projection')(x)
    x = layers.LayerNormalization(name='dense_ln')(x)
    x = layers.Dropout(dropout_rate, name='dense_dropout')(x)

    embedding = layers.Dense(embedding_dim, activation=None, name='embedding')(x)
    embedding = layers.LayerNormalization(name='embedding_ln')(embedding)
    return embedding


def build_embedding_model(
    num_classes: int = None,
    dense_units=128,
    embedding_dim=EMBEDDING_DIM,
    dropout_rate=0.2,
    learning_rate=0.0006,
    class_scale: float = 30.0,
    mfcc_time_steps: int = MFCC_TIME_STEPS,
    num_mfcc: int = NUM_MFCC,
) -> tf.keras.Model:
    """Build a compact speaker embedding model from MFCC input.

    If num_classes is provided, the model is built as a speaker classification
    model with a cosine-softmax output. The internal embedding layer remains
    available for later inference and TFLite export.
    """
    inputs = layers.Input(shape=(mfcc_time_steps, num_mfcc, 1), name="mfcc_input")
    x = layers.Reshape((mfcc_time_steps, num_mfcc))(inputs)

    embedding = _build_tdnn_backbone(
        x,
        dense_units=dense_units,
        embedding_dim=embedding_dim,
        dropout_rate=dropout_rate,
    )

    if num_classes is None or num_classes <= 0:
        model = models.Model(inputs=inputs, outputs=embedding, name="speaker_id_embedding_model")
        optimizer = tf.keras.optimizers.Adam(learning_rate=learning_rate)
        model.compile(optimizer=optimizer, loss="mse")
        return model

    classification = CosineDense(num_classes, scale=class_scale, name="classification")(embedding)
    model = models.Model(inputs=inputs, outputs=classification, name="speaker_id_classification_model")

    optimizer = tf.keras.optimizers.Adam(learning_rate=learning_rate)
    try:
        classification_loss = tf.keras.losses.SparseCategoricalCrossentropy(
            from_logits=True,
            label_smoothing=0.08,
        )
    except TypeError:
        classification_loss = tf.keras.losses.SparseCategoricalCrossentropy(from_logits=True)

    model.compile(
        optimizer=optimizer,
        loss=classification_loss,
        metrics=[tf.keras.metrics.SparseCategoricalAccuracy(name="accuracy")],
    )
    return model


def get_embedding_model(model: tf.keras.Model) -> tf.keras.Model:
    """Return an embedding-only model from a trained classification or embedding model."""
    if isinstance(model.output, list) or isinstance(model.output, dict):
        if "embedding" in model.output_names:
            return tf.keras.Model(inputs=model.input, outputs=model.get_layer("embedding").output)
    if model.output_names == ["classification"] or model.output_names == "classification":
        return tf.keras.Model(inputs=model.input, outputs=model.get_layer("embedding").output)
    return model


def extract_model_embedding(output):
    """Extract embedding vector from model predict output of various forms."""
    if isinstance(output, dict):
        if 'embedding' in output:
            return output['embedding']
        return next(iter(output.values()))

    if isinstance(output, (list, tuple)):
        return output[0]

    return output
