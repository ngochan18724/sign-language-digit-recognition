from __future__ import annotations

from typing import Any

import numpy as np

WRIST_INDEX = 0
MIDDLE_MCP_INDEX = 9
NUM_LANDMARKS = 21
LANDMARK_DIMS = 3
FEATURE_DIM = NUM_LANDMARKS * LANDMARK_DIMS


def normalize_landmarks_63(landmarks: Any) -> np.ndarray:
    """Normalize 21 hand landmarks (63 floats: x, y, z) relative to wrist (0) and middle MCP (9)."""
    arr = np.asarray(landmarks, dtype=np.float32)
    if arr.shape == (NUM_LANDMARKS, LANDMARK_DIMS):
        pts = arr
    elif arr.size == FEATURE_DIM:
        pts = arr.reshape(NUM_LANDMARKS, LANDMARK_DIMS)
    else:
        msg = f"Expected {FEATURE_DIM} landmark values, got shape {arr.shape}."
        raise ValueError(msg)

    wrist = pts[WRIST_INDEX]
    mid_mcp = pts[MIDDLE_MCP_INDEX]
    scale = max(float(np.linalg.norm(mid_mcp - wrist)), 1e-5)
    normed = (pts - wrist) / scale
    return normed.reshape(FEATURE_DIM).astype(np.float32)


def mirror_landmarks_63(vec63: Any) -> np.ndarray:
    """Flip horizontal x-coordinates of a 63-D normalized landmark vector."""
    arr = np.asarray(vec63, dtype=np.float32)
    if arr.size != FEATURE_DIM:
        msg = (
            f"Expected {FEATURE_DIM} landmark values for mirror, got shape {arr.shape}."
        )
        raise ValueError(msg)

    out = arr.reshape(FEATURE_DIM).copy()
    out[0::3] *= -1.0
    return out.astype(np.float32)


def augment_landmarks(
    x: np.ndarray,
    rng: np.random.Generator,
    jitter_std: float = 0.008,
    mirror_prob: float = 0.5,
) -> np.ndarray:
    """Apply horizontal x-axis mirroring, mild scale jitter, and Gaussian noise."""
    if len(x) == 0:
        return np.asarray(x, dtype=np.float32).copy()

    out = np.asarray(x, dtype=np.float32).copy()

    if mirror_prob > 0.0:
        flip_mask = rng.random(len(out)) < mirror_prob
        if np.any(flip_mask):
            out[flip_mask, 0::3] *= -1.0

    scale = rng.uniform(0.94, 1.06, size=(len(out), 1)).astype(np.float32)
    out *= scale

    if jitter_std > 0.0:
        noise = rng.normal(0.0, jitter_std, size=out.shape).astype(np.float32)
        out += noise

    return out.astype(np.float32)


NUM_HAND_LANDMARKS = NUM_LANDMARKS


def normalize_landmarks(landmarks: Any) -> np.ndarray:
    """Alias for normalize_landmarks_63 to preserve compatibility with landmark tests."""
    return normalize_landmarks_63(landmarks)
