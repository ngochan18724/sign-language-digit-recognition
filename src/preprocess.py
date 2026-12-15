from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np

from src.landmarks import normalize_landmarks_63


def load_json_datasets(paths: list[Path]) -> list[dict[str, Any]]:
    """Load and merge samples from one or more JSON dataset files."""
    merged: list[dict[str, Any]] = []
    for path in paths:
        if not path.exists():
            msg = f"Dataset file not found: {path}"
            raise FileNotFoundError(msg)
        with path.open("r", encoding="utf-8") as f:
            payload = json.load(f)

        if isinstance(payload, list):
            merged.extend(payload)
        elif isinstance(payload, dict) and isinstance(payload.get("samples"), list):
            merged.extend(payload["samples"])
        else:
            msg = f"Unsupported dataset format in {path}: expected list or dict with 'samples' list."
            raise TypeError(msg)
    return merged


def infer_label_order(labels: list[str]) -> list[str]:
    """Order numeric digit labels naturally first, followed by non-digit labels sorted."""
    digits = sorted({lbl for lbl in labels if lbl.isdigit()}, key=int)
    others = sorted({lbl for lbl in labels if not lbl.isdigit()})
    return digits + others


def prepare_dataset(
    raw_samples: list[dict[str, Any]],
    label_order: list[str] | None = None,
) -> tuple[np.ndarray, np.ndarray, dict[int, str]]:
    """Convert raw landmark dictionaries into normalized X, integer y_indices, and {idx: label} map."""
    features: list[np.ndarray] = []
    labels: list[str] = []

    for item in raw_samples:
        if not isinstance(item, dict):
            continue
        lbl = str(item.get("label", "")).strip()
        lm = item.get("landmarks")
        if not lbl or lm is None:
            continue
        vec = normalize_landmarks_63(lm)
        if not np.all(np.isfinite(vec)):
            continue
        features.append(vec)
        labels.append(lbl)

    if not features:
        msg = "No valid landmark samples found in dataset."
        raise ValueError(msg)

    ordered = (
        infer_label_order(labels)
        if label_order is None
        else [str(lbl) for lbl in label_order]
    )
    label_to_idx = {lbl: idx for idx, lbl in enumerate(ordered)}
    idx_to_label = {idx: lbl for idx, lbl in enumerate(ordered)}

    x_filtered: list[np.ndarray] = []
    y_filtered: list[int] = []
    for feat, lbl in zip(features, labels, strict=False):
        if lbl in label_to_idx:
            x_filtered.append(feat)
            y_filtered.append(label_to_idx[lbl])

    if not x_filtered:
        msg = "No samples matched the target class labels."
        raise ValueError(msg)

    x_data = np.vstack(x_filtered).astype(np.float32)
    y_indices = np.asarray(y_filtered, dtype=np.int64)
    return x_data, y_indices, idx_to_label
