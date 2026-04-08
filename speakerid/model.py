from typing import Tuple

import tensorflow as tf
from tensorflow.keras import layers, models

from .config import NUM_MFCC, MFCC_TIME_STEPS, EMBEDDING_DIM


def _build_tdnn_backbone(x, dense_units=96, embedding_dim=EMBEDDING_DIM, dropout_rate=0.3):
    def tdnn_block(x, filters, kernel_size=5, dilation_rate=1):
        y = layers.Conv1D(
            filters,
            kernel_size,
            dilation_rate=dilation_rate,
            padding="same",
            kernel_regularizer=tf.keras.regularizers.l2(1e-4),
        )(x)
        y = layers.BatchNormalization()(y)
        y = layers.ReLU()(y)
        return y

    x = tdnn_block(x, 64, kernel_size=5, dilation_rate=1)
    x = tdnn_block(x, 64, kernel_size=3, dilation_rate=2)
    x = tdnn_block(x, 96, kernel_size=3, dilation_rate=4)
    x = tdnn_block(x, 128, kernel_size=1, dilation_rate=1)

    x = layers.GlobalAveragePooling1D()(x)
    x = layers.Dense(dense_units, activation="relu")(x)
    x = layers.BatchNormalization()(x)
    x = layers.Dropout(dropout_rate)(x)

    embedding = layers.Dense(embedding_dim, activation="relu", name="embedding")(x)
    embedding = layers.BatchNormalization()(embedding)
    return embedding


def build_embedding_model(
    num_classes: int = None,
    dense_units=96,
    embedding_dim=EMBEDDING_DIM,
    dropout_rate=0.3,
    learning_rate=0.0008,
) -> tf.keras.Model:
    """Build a lightweight TDNN-like speaker embedding model from MFCC input.

    If num_classes is provided, the model additionally includes a classification
    head (`classification`) for joint classification + embedding training.
    """
    inputs = layers.Input(shape=(MFCC_TIME_STEPS, NUM_MFCC, 1), name="mfcc_input")
    x = layers.Reshape((MFCC_TIME_STEPS, NUM_MFCC))(inputs)

    embedding = _build_tdnn_backbone(
        x,
        dense_units=dense_units,
        embedding_dim=embedding_dim,
        dropout_rate=dropout_rate,
    )

    if num_classes is None or num_classes <= 0:
        model = models.Model(inputs=inputs, outputs=embedding, name="speaker_id_embedding_model")
        optimizer = tf.keras.optimizers.Adam(learning_rate=learning_rate)
        model.compile(optimizer=optimizer, loss="mse")  # placeholder - replaced in train_embedding_model
        return model

    classification = layers.Dense(num_classes, activation="softmax", name="classification")(embedding)
    model = models.Model(
        inputs=inputs,
        outputs={"embedding": embedding, "classification": classification},
        name="speaker_id_embedding_model",
    )

    # This compile serves default; train_embedding_model will re-compile with combined loss.
    optimizer = tf.keras.optimizers.Adam(learning_rate=learning_rate)
    model.compile(
        optimizer=optimizer,
        loss={
            "embedding": "mse",
            "classification": "sparse_categorical_crossentropy",
        },
        loss_weights={"embedding": 0.5, "classification": 1.0},
        metrics={"classification": "accuracy"},
    )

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
