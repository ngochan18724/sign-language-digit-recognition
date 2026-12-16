from __future__ import annotations

from tensorflow import keras


def build_mlp(
    input_dim: int,
    num_classes: int,
    hidden_units: tuple[int, ...] = (128, 64),
    dropout_rate: float = 0.2,
    name_prefix: str = "mlp",
) -> keras.Model:
    """Build MLP with activations folded into Dense layers for clean TF.js export."""
    inputs = keras.Input(shape=(input_dim,), name=f"{name_prefix}_input")
    x = inputs
    for idx, units in enumerate(hidden_units):
        x = keras.layers.Dense(units, activation="relu", name=f"dense_{idx}")(x)
        if dropout_rate > 0.0:
            x = keras.layers.Dropout(dropout_rate, name=f"dropout_{idx}")(x)
    outputs = keras.layers.Dense(
        num_classes, activation="softmax", name="output_probs"
    )(x)
    return keras.Model(inputs=inputs, outputs=outputs, name=f"{name_prefix}_model")
