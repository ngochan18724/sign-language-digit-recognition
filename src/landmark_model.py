from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
from tensorflow import keras

from src.landmarks import normalize_landmarks_63
from src.model import build_mlp


def build_landmark_classifier(
    input_dim: int = 63,
    num_classes: int = 11,
    hidden_units: tuple[int, ...] = (128, 64),
    dropout_rate: float = 0.2,
    learning_rate: float = 1e-3,
) -> keras.Model:
    """Build and compile a landmark MLP classifier model."""
    model = build_mlp(
        input_dim=input_dim,
        num_classes=num_classes,
        hidden_units=hidden_units,
        dropout_rate=dropout_rate,
        name_prefix="landmark_classifier",
    )
    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=learning_rate),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )
    return model


class LandmarkClassifier:
    """Inference wrapper for a trained landmark MLP model and class label list."""

    def __init__(self, model: keras.Model, class_names: list[str]) -> None:
        self.model = model
        self.class_names = [str(c) for c in class_names]

    @classmethod
    def from_paths(
        cls, model_path: Path, labels_path: Path | None = None
    ) -> LandmarkClassifier:
        if not model_path.exists():
            msg = f"Model file not found: {model_path}"
            raise FileNotFoundError(msg)
        model = keras.models.load_model(model_path)
        num_classes = int(model.output_shape[-1])

        class_names: list[str] | None = None
        if labels_path and labels_path.exists():
            with labels_path.open("r", encoding="utf-8") as f:
                raw_labels: Any = json.load(f)
            if isinstance(raw_labels, list):
                class_names = [str(x) for x in raw_labels]
            elif isinstance(raw_labels, dict):
                pairs = sorted(raw_labels.items(), key=lambda kv: int(kv[0]))
                class_names = [str(v) for _, v in pairs]

        if not class_names:
            class_names = [str(i) for i in range(num_classes)]

        return cls(model=model, class_names=class_names)

    def predict_proba(self, landmarks_batch: np.ndarray) -> np.ndarray:
        arr = np.asarray(landmarks_batch, dtype=np.float32)
        if arr.ndim == 1:
            arr = normalize_landmarks_63(arr)[None, :]
        else:
            arr = np.vstack([normalize_landmarks_63(item) for item in arr]).astype(
                np.float32
            )
        probs = self.model.predict(arr, verbose=0)
        return np.asarray(probs, dtype=np.float32)

    def predict_one(
        self, landmarks: Any, confidence_threshold: float = 0.0
    ) -> tuple[str, float]:
        probs = self.predict_proba(np.asarray(landmarks, dtype=np.float32))[0]
        best_idx = int(np.argmax(probs))
        conf = float(probs[best_idx])
        label = (
            self.class_names[best_idx]
            if best_idx < len(self.class_names)
            else str(best_idx)
        )
        if conf < confidence_threshold:
            return "none", conf
        return label, conf
