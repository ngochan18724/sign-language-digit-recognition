from __future__ import annotations

from typing import Any

import numpy as np

from src.config import RoiConfig
from src.landmarks import FEATURE_DIM, LANDMARK_DIMS, NUM_LANDMARKS


def _to_points_21x3(landmarks: Any) -> np.ndarray:
    arr = np.asarray(landmarks, dtype=np.float32)
    if arr.shape == (NUM_LANDMARKS, LANDMARK_DIMS):
        return arr
    if arr.size == FEATURE_DIM:
        return arr.reshape(NUM_LANDMARKS, LANDMARK_DIMS)
    msg = f"Expected {FEATURE_DIM} landmark values, got shape {arr.shape}."
    raise ValueError(msg)


def compute_hand_roi_bbox(
    landmarks: Any,
    image_width: int,
    image_height: int,
    margin_ratio: float = 0.25,
    min_box_px: int = 24,
) -> tuple[int, int, int, int]:
    """Compute clipped (x1, y1, x2, y2) bounding box around normalized [0..1] or pixel landmarks."""
    if image_width <= 0 or image_height <= 0:
        msg = f"Invalid image dimensions: {(image_width, image_height)}"
        raise ValueError(msg)

    pts = _to_points_21x3(landmarks)
    xs = pts[:, 0]
    ys = pts[:, 1]

    # Support normalized [0, 1] coordinates as well as pixel coordinates
    is_normalized = (
        float(np.max(np.abs(xs))) <= 1.5 and float(np.max(np.abs(ys))) <= 1.5
    )
    px_x = xs * float(image_width) if is_normalized else xs
    px_y = ys * float(image_height) if is_normalized else ys

    min_x = float(np.min(px_x))
    max_x = float(np.max(px_x))
    min_y = float(np.min(px_y))
    max_y = float(np.max(px_y))

    box_w = max(max_x - min_x, float(min_box_px))
    box_h = max(max_y - min_y, float(min_box_px))
    side = max(box_w, box_h) * (1.0 + 2.0 * margin_ratio)

    cx = 0.5 * (min_x + max_x)
    cy = 0.5 * (min_y + max_y)

    x1 = max(0, int(np.floor(cx - 0.5 * side)))
    y1 = max(0, int(np.floor(cy - 0.5 * side)))
    x2 = min(image_width, int(np.ceil(cx + 0.5 * side)))
    y2 = min(image_height, int(np.ceil(cy + 0.5 * side)))

    if x2 <= x1:
        x2 = min(image_width, x1 + 1)
    if y2 <= y1:
        y2 = min(image_height, y1 + 1)

    return x1, y1, x2, y2


def _resize_nearest_rgb(patch: np.ndarray, out_h: int, out_w: int) -> np.ndarray:
    """Resize HxWxC uint8 image to (out_h, out_w, C) using pure NumPy nearest-neighbor."""
    in_h, in_w = patch.shape[:2]
    y_idx = np.clip(
        np.floor((np.arange(out_h) + 0.5) * in_h / out_h).astype(np.int64),
        0,
        in_h - 1,
    )
    x_idx = np.clip(
        np.floor((np.arange(out_w) + 0.5) * in_w / out_w).astype(np.int64),
        0,
        in_w - 1,
    )
    return patch[np.ix_(y_idx, x_idx)]


def extract_hand_roi(
    image: np.ndarray,
    landmarks: Any,
    cfg: RoiConfig | None = None,
    normalize_float: bool = True,
) -> tuple[np.ndarray, tuple[int, int, int, int]]:
    """Crop hand ROI from an HxWx3 image using 21 landmarks and resize to (image_size, image_size)."""
    cfg = cfg or RoiConfig()
    img_arr = np.asarray(image)
    if img_arr.ndim != 3 or img_arr.shape[2] not in (1, 3):
        msg = f"Expected HxWx1 or HxWx3 image, got shape {img_arr.shape}."
        raise ValueError(msg)

    h, w = img_arr.shape[:2]
    x1, y1, x2, y2 = compute_hand_roi_bbox(
        landmarks=landmarks,
        image_width=w,
        image_height=h,
        margin_ratio=cfg.margin_ratio,
        min_box_px=cfg.min_box_px,
    )

    crop = img_arr[y1:y2, x1:x2]
    if crop.size == 0:
        crop = img_arr

    if crop.ndim == 3 and crop.shape[2] == 1:
        crop = np.repeat(crop, 3, axis=2)

    resized = _resize_nearest_rgb(
        crop.astype(np.uint8, copy=False), cfg.image_size, cfg.image_size
    )
    if normalize_float:
        return resized.astype(np.float32) / 255.0, (x1, y1, x2, y2)
    return resized.astype(np.uint8), (x1, y1, x2, y2)
