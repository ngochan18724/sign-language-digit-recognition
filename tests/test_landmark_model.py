"""Unit tests for the landmark classifier model."""

import numpy as np
import pytest

from src.landmark_model import build_landmark_classifier
from src.landmarks import NUM_HAND_LANDMARKS, normalize_landmarks


def test_landmark_classifier_forward_pass() -> None:
    feature_dim = NUM_HAND_LANDMARKS * 3
    num_classes = 10
    model = build_landmark_classifier(input_dim=feature_dim, num_classes=num_classes)

    rng = np.random.default_rng(123)
    raw_batch = rng.normal(size=(4, NUM_HAND_LANDMARKS, 3)).astype(np.float32)
    features = np.stack([normalize_landmarks(item) for item in raw_batch], axis=0)

    probs = model.predict(features, verbose=0)
    assert probs.shape == (4, num_classes)
    assert np.allclose(np.sum(probs, axis=1), 1.0, atol=1e-5)


def test_landmark_classifier_invalid_args() -> None:
    with pytest.raises(ValueError, match="input_dim must be positive"):
        build_landmark_classifier(input_dim=0, num_classes=10)

    with pytest.raises(ValueError, match="num_classes must be at least 2"):
        build_landmark_classifier(input_dim=42, num_classes=1)
