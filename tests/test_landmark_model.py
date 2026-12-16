from __future__ import annotations

from pathlib import Path

import numpy as np

from src.landmark_model import LandmarkClassifier, build_landmark_classifier


def test_build_landmark_classifier_output_shape() -> None:
    model = build_landmark_classifier(
        input_dim=63,
        num_classes=4,
        hidden_units=(16, 8),
        dropout_rate=0.0,
    )
    x = np.zeros((2, 63), dtype=np.float32)
    probs = model.predict(x, verbose=0)
    assert probs.shape == (2, 4)


def test_landmark_classifier_from_paths_and_predict(tmp_path: Path) -> None:
    model = build_landmark_classifier(
        input_dim=63,
        num_classes=3,
        hidden_units=(16, 8),
        dropout_rate=0.0,
    )
    model_path = tmp_path / "tiny.keras"
    labels_path = tmp_path / "labels.json"
    model.save(model_path)
    labels_path.write_text('["0", "1", "none"]', encoding="utf-8")

    clf = LandmarkClassifier.from_paths(model_path=model_path, labels_path=labels_path)
    sample = np.linspace(0.1, 0.9, 63, dtype=np.float32)
    label, conf = clf.predict_one(sample, confidence_threshold=0.0)

    assert label in {"0", "1", "none"}
    assert 0.0 <= conf <= 1.0
