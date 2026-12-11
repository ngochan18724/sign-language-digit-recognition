"""Landmark-based classifier model builder for sign language recognition."""

from __future__ import annotations

from tensorflow import keras
from tensorflow.keras import layers


def build_landmark_classifier(
    input_dim: int,
    num_classes: int,
    hidden_units: tuple[int, ...] = (128, 64),
    dropout_rate: float = 0.25,
    learning_rate: float = 1e-3,
) -> keras.Model:
    """Build and compile a lightweight MLP classifier on normalized hand landmarks.

    Args:
        input_dim: Feature length (e.g. 42 for 21 x (x, y) or 63 for 21 x (x, y, z)).
        num_classes: Number of target gesture classes.
        hidden_units: Tuple of dense layer sizes.
        dropout_rate: Dropout fraction applied after each hidden layer.
        learning_rate: Adam optimizer learning rate.
    """
    if input_dim <= 0:
        raise ValueError(f"input_dim must be positive, got {input_dim}.")
    if num_classes < 2:
        raise ValueError(f"num_classes must be at least 2, got {num_classes}.")

    inputs = keras.Input(shape=(input_dim,), name="landmark_features")
    x = inputs

    for idx, units in enumerate(hidden_units):
        x = layers.Dense(units, activation="relu", name=f"dense_{idx}")(x)
        x = layers.BatchNormalization(name=f"bn_{idx}")(x)
        if dropout_rate > 0.0:
            x = layers.Dropout(dropout_rate, name=f"dropout_{idx}")(x)

    outputs = layers.Dense(num_classes, activation="softmax", name="gesture_probs")(x)

    model = keras.Model(inputs=inputs, outputs=outputs, name="landmark_mlp")
    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=learning_rate),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )
    return model
