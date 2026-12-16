from __future__ import annotations

import numpy as np
import pytest

from src.config import RoiConfig
from src.vision_roi import compute_hand_roi_bbox, extract_hand_roi


def _make_sample_landmarks() -> np.ndarray:
    pts = np.zeros((21, 3), dtype=np.float32)
    pts[:, 0] = np.linspace(0.3, 0.7, 21)
    pts[:, 1] = np.linspace(0.2, 0.8, 21)
    return pts


def test_compute_hand_roi_bbox_clips_to_image_bounds() -> None:
    pts = _make_sample_landmarks()
    pts[:, 0] = np.linspace(-0.2, 0.25, 21)
    x1, y1, x2, y2 = compute_hand_roi_bbox(pts, image_width=320, image_height=240)
    assert 0 <= x1 < x2 <= 320
    assert 0 <= y1 < y2 <= 240


def test_extract_hand_roi_output_shape_and_range() -> None:
    frame = np.full((240, 320, 3), 128, dtype=np.uint8)
    pts = _make_sample_landmarks()
    roi, bbox = extract_hand_roi(
        frame, pts, cfg=RoiConfig(image_size=96), normalize_float=True
    )

    assert roi.shape == (96, 96, 3)
    assert roi.dtype == np.float32
    assert float(roi.min()) >= 0.0 and float(roi.max()) <= 1.0
    assert len(bbox) == 4


def test_extract_hand_roi_invalid_image_shape_raises() -> None:
    bad_img = np.zeros((64, 64), dtype=np.uint8)
    pts = _make_sample_landmarks()
    with pytest.raises(ValueError, match="Expected HxWx1 or HxWx3"):
        extract_hand_roi(bad_img, pts)
