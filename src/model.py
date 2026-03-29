"""
CNN model builder for Traffic Sign Recognition.

Architecture:
  Block 1: Conv2D(32) -> ReLU -> MaxPooling2D
  Block 2: Conv2D(64) -> ReLU -> MaxPooling2D
  Block 3: Conv2D(128) -> ReLU -> MaxPooling2D
  Flatten -> Dense(256, ReLU) -> Dropout -> Dense(43, softmax)
"""

import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers


def build_model(num_classes: int = 43, dropout_rate: float = 0.3) -> keras.Model:
    """
    Build and compile a CNN for traffic sign classification.

    Args:
        num_classes:  Number of output classes (43 for GTSRB).
        dropout_rate: Dropout probability (must be in [0.25, 0.5]).

    Returns:
        Compiled Keras Model.
    """
    assert 0.25 <= dropout_rate <= 0.5, "dropout_rate must be in [0.25, 0.5]"

    model = keras.Sequential(
        [
            # ── Input ──────────────────────────────────────────────────────
            layers.Input(shape=(32, 32, 3)),

            # ── Block 1: 32 filters ────────────────────────────────────────
            layers.Conv2D(32, (3, 3), padding="same", activation="relu"),
            layers.MaxPooling2D(pool_size=(2, 2)),

            # ── Block 2: 64 filters ────────────────────────────────────────
            layers.Conv2D(64, (3, 3), padding="same", activation="relu"),
            layers.MaxPooling2D(pool_size=(2, 2)),

            # ── Block 3: 128 filters ───────────────────────────────────────
            layers.Conv2D(128, (3, 3), padding="same", activation="relu"),
            layers.MaxPooling2D(pool_size=(2, 2)),

            # ── Classifier head ────────────────────────────────────────────
            layers.Flatten(),
            layers.Dense(256, activation="relu"),
            layers.Dropout(rate=dropout_rate),

            # ── Output: softmax over 43 classes ───────────────────────────
            layers.Dense(num_classes, activation="softmax"),
        ],
        name="traffic_sign_cnn",
    )

    # Compile with Adam optimizer and categorical cross-entropy loss
    model.compile(
        optimizer="adam",
        loss="categorical_crossentropy",
        metrics=["accuracy"],
    )

    return model
