"""Unit tests for hand landmark normalization."""

import numpy as np
import pytest

from src.landmarks import NUM_HAND_LANDMARKS, normalize_landmarks


def test_normalize_landmarks_shape_and_range() -> None:
    raw = np.arange(NUM_HAND_LANDMARKS * 3, dtype=np.float32).reshape(
        NUM_HAND_LANDMARKS, 3
    )
    vec = normalize_landmarks(raw)

    assert vec.shape == (NUM_HAND_LANDMARKS * 3,)
    assert vec.dtype == np.float32
    assert np.allclose(vec[:3], [0.0, 0.0, 0.0])
    assert np.max(np.abs(vec)) == pytest.approx(1.0)


def test_normalize_landmarks_translation_and_scale_invariance() -> None:
    rng = np.random.default_rng(42)
    base = rng.normal(size=(NUM_HAND_LANDMARKS, 2)).astype(np.float32)
    shifted_and_scaled = base * 3.5 + np.array([120.0, -45.0], dtype=np.float32)

    vec_base = normalize_landmarks(base)
    vec_transformed = normalize_landmarks(shifted_and_scaled)

    assert np.allclose(vec_base, vec_transformed, atol=1e-5)


def test_normalize_landmarks_zero_hand() -> None:
    zeros = np.zeros((NUM_HAND_LANDMARKS, 2), dtype=np.float32)
    vec = normalize_landmarks(zeros)

    assert vec.shape == (NUM_HAND_LANDMARKS * 2,)
    assert np.all(vec == 0.0)


def test_normalize_landmarks_invalid_shape() -> None:
    bad_shape = np.zeros((20, 3), dtype=np.float32)
    with pytest.raises(ValueError, match="Expected landmarks of shape"):
        normalize_landmarks(bad_shape)
