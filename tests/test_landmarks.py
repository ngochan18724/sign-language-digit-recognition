from __future__ import annotations

import numpy as np
import pytest

from src.landmarks import (
    FEATURE_DIM,
    NUM_HAND_LANDMARKS,
    NUM_LANDMARKS,
    augment_landmarks,
    mirror_landmarks_63,
    normalize_landmarks,
    normalize_landmarks_63,
)


def test_landmark_constants() -> None:
    assert NUM_LANDMARKS == 21
    assert NUM_HAND_LANDMARKS == 21
    assert FEATURE_DIM == 63


def test_normalize_landmarks_scale_and_origin_invariance() -> None:
    pts = np.zeros((21, 3), dtype=np.float32)
    pts[0] = [10.0, 20.0, 5.0]
    pts[9] = [12.0, 20.0, 5.0]
    pts[8] = [14.0, 24.0, 5.0]

    vec = normalize_landmarks(pts)
    assert vec.shape == (63,)
    assert np.allclose(vec[0:3], [0.0, 0.0, 0.0])
    assert np.allclose(vec[9 * 3 : 9 * 3 + 3], [1.0, 0.0, 0.0])
    assert np.allclose(vec[8 * 3 : 8 * 3 + 3], [2.0, 2.0, 0.0])


def test_normalize_landmarks_63_flat_input() -> None:
    flat = np.arange(63, dtype=np.float32) * 0.1
    vec = normalize_landmarks_63(flat)
    assert vec.shape == (63,)
    assert np.allclose(vec[0:3], [0.0, 0.0, 0.0])


def test_mirror_and_augment_landmarks() -> None:
    vec = np.arange(63, dtype=np.float32)
    mirrored = mirror_landmarks_63(vec)
    assert np.allclose(mirrored[0::3], -vec[0::3])
    assert np.allclose(mirrored[1::3], vec[1::3])

    rng = np.random.default_rng(123)
    batch = np.stack([vec, mirrored], axis=0)
    aug = augment_landmarks(batch, rng=rng, jitter_std=0.0, mirror_prob=0.0)
    assert aug.shape == batch.shape


def test_normalize_invalid_shape_raises_value_error() -> None:
    with pytest.raises(ValueError, match="Expected 63 landmark values"):
        normalize_landmarks([1.0, 2.0, 3.0])
