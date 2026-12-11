"""Hand landmark normalization utilities for sign language recognition."""

from __future__ import annotations

import numpy as np

NUM_HAND_LANDMARKS = 21


def normalize_landmarks(landmarks: np.ndarray | list[list[float]]) -> np.ndarray:
    """Normalize 21 hand landmarks relative to wrist position and hand scale.

    Steps:
    1. Validate shape is (21, 2) or (21, 3).
    2. Translate all points so landmark 0 (wrist) is at the origin.
    3. Scale by the maximum absolute coordinate value so output stays in [-1, 1].
    4. Flatten into a 1D feature vector (length 42 or 63).
    """
    pts = np.asarray(landmarks, dtype=np.float32)
    if (
        pts.ndim != 2
        or pts.shape[0] != NUM_HAND_LANDMARKS
        or pts.shape[1] not in (2, 3)
    ):
        raise ValueError(
            f"Expected landmarks of shape ({NUM_HAND_LANDMARKS}, 2) or "
            f"({NUM_HAND_LANDMARKS}, 3), got {pts.shape}."
        )

    wrist = pts[0].copy()
    centered = pts - wrist

    max_val = float(np.max(np.abs(centered)))
    if max_val > 0.0:
        centered = centered / max_val

    return centered.reshape(-1)
