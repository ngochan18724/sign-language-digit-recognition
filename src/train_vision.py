from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from tensorflow import keras

from src.config import RoiConfig
from src.preprocess import infer_label_order
from src.vision_roi import extract_hand_roi


@dataclass
class VisionTrainingConfig:
    image_size: int = 128
    batch_size: int = 32
    epochs: int = 25
    learning_rate: float = 5e-4
    horizontal_flip_prob: float = 0.5
    brightness_delta: float = 0.12
    seed: int = 42


def _augment_roi_batch(
    images: np.ndarray,
    rng: np.random.Generator,
    horizontal_flip_prob: float = 0.5,
    brightness_delta: float = 0.12,
) -> np.ndarray:
    """Apply lightweight CV augmentation on float32 [0..1] ROI images."""
    if len(images) == 0:
        return np.asarray(images, dtype=np.float32).copy()

    out = np.asarray(images, dtype=np.float32).copy()

    if horizontal_flip_prob > 0.0:
        flip_mask = rng.random(len(out)) < horizontal_flip_prob
        if np.any(flip_mask):
            out[flip_mask] = out[flip_mask, :, ::-1, :]

    if brightness_delta > 0.0:
        shifts = rng.uniform(
            -brightness_delta,
            brightness_delta,
            size=(len(out), 1, 1, 1),
        ).astype(np.float32)
        out = np.clip(out + shifts, 0.0, 1.0)

    return out.astype(np.float32)


def build_roi_classifier(
    num_classes: int,
    image_size: int = 128,
    dropout_rate: float = 0.25,
) -> keras.Model:
    """Build lightweight CNN / MobileNetV2 classifier for hand ROI images."""
    inputs = keras.Input(shape=(image_size, image_size, 3), name="roi_image")
    # MobileNetV2 expects inputs in [-1, 1]; incoming ROI tensors are normalized in [0, 1].
    x = keras.layers.Rescaling(scale=2.0, offset=-1.0, name="to_mobilenet_range")(
        inputs
    )
    backbone = keras.applications.MobileNetV2(
        input_shape=(image_size, image_size, 3),
        include_top=False,
        weights=None,
        pooling="avg",
    )
    x = backbone(x)
    if dropout_rate > 0.0:
        x = keras.layers.Dropout(dropout_rate, name="roi_dropout")(x)
    outputs = keras.layers.Dense(num_classes, activation="softmax", name="roi_probs")(x)
    return keras.Model(inputs=inputs, outputs=outputs, name="vision_roi_model")


def load_roi_records(
    manifest_path: Path,
    roi_cfg: RoiConfig,
    label_order: list[str] | None = None,
) -> tuple[np.ndarray, np.ndarray, dict[int, str]]:
    """Load a JSON manifest of {image_path, landmarks, label} items and crop hand ROIs."""
    if not manifest_path.exists():
        msg = f"ROI manifest not found: {manifest_path}"
        raise FileNotFoundError(msg)

    with manifest_path.open("r", encoding="utf-8") as f:
        payload: Any = json.load(f)

    items = (
        payload["samples"]
        if isinstance(payload, dict) and "samples" in payload
        else payload
    )
    if not isinstance(items, list):
        msg = f"Unsupported ROI manifest format in {manifest_path}"
        raise TypeError(msg)

    base_dir = manifest_path.parent
    rois: list[np.ndarray] = []
    labels: list[str] = []

    for rec in items:
        if not isinstance(rec, dict):
            continue
        lbl = str(rec.get("label", "")).strip()
        img_rel = rec.get("image_path")
        lm = rec.get("landmarks")
        if not lbl or not img_rel or lm is None:
            continue

        img_path = Path(str(img_rel))
        if not img_path.is_absolute():
            img_path = base_dir / img_path
        if not img_path.exists():
            continue

        try:
            from PIL import Image  # optional dependency when loading image files
        except ImportError as exc:
            msg = "Pillow is required to load ROI images from disk. Install `pillow`."
            raise ImportError(msg) from exc

        with Image.open(img_path) as im:
            rgb = np.asarray(im.convert("RGB"), dtype=np.uint8)

        roi, _bbox = extract_hand_roi(rgb, lm, cfg=roi_cfg, normalize_float=True)
        rois.append(roi)
        labels.append(lbl)

    if not rois:
        msg = "No valid ROI image samples could be loaded."
        raise ValueError(msg)

    ordered = (
        infer_label_order(labels)
        if label_order is None
        else [str(x) for x in label_order]
    )
    label_to_idx = {name: idx for idx, name in enumerate(ordered)}
    idx_to_label = {idx: name for idx, name in enumerate(ordered)}

    x_out: list[np.ndarray] = []
    y_out: list[int] = []
    for roi, lbl in zip(rois, labels, strict=False):
        if lbl in label_to_idx:
            x_out.append(roi)
            y_out.append(label_to_idx[lbl])

    if not x_out:
        msg = "No ROI samples matched target class labels."
        raise ValueError(msg)

    return (
        np.stack(x_out, axis=0).astype(np.float32),
        np.asarray(y_out, dtype=np.int64),
        idx_to_label,
    )


def train_vision_model(
    x_images: np.ndarray,
    y_indices: np.ndarray,
    label_map: dict[int, str],
    cfg: VisionTrainingConfig,
) -> keras.Model:
    """Train ROI vision classifier with lightweight image augmentation."""
    rng = np.random.default_rng(cfg.seed)
    num_classes = len(label_map)
    model = build_roi_classifier(num_classes=num_classes, image_size=cfg.image_size)
    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=cfg.learning_rate),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )

    x_aug = _augment_roi_batch(
        x_images,
        rng=rng,
        horizontal_flip_prob=cfg.horizontal_flip_prob,
        brightness_delta=cfg.brightness_delta,
    )
    x_train = np.concatenate([x_images, x_aug], axis=0)
    y_train = np.concatenate([y_indices, y_indices], axis=0)

    model.fit(
        x_train,
        y_train,
        batch_size=min(cfg.batch_size, len(x_train)),
        epochs=cfg.epochs,
        shuffle=True,
        verbose=0,
    )
    return model


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train Direct ROI Vision model.")
    parser.add_argument(
        "--manifest", type=Path, required=True, help="JSON manifest path."
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=Path("artifacts/vision_roi.keras"),
        help="Output path for trained ROI model.",
    )
    parser.add_argument("--image-size", type=int, default=128, help="Square ROI size.")
    parser.add_argument("--epochs", type=int, default=25, help="Training epochs.")
    parser.add_argument("--batch-size", type=int, default=32, help="Batch size.")
    parser.add_argument("--seed", type=int, default=42, help="Random seed.")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    args = _parse_args(argv)
    roi_cfg = RoiConfig(image_size=args.image_size)
    train_cfg = VisionTrainingConfig(
        image_size=args.image_size,
        epochs=args.epochs,
        batch_size=args.batch_size,
        seed=args.seed,
    )

    x_img, y_idx, label_map = load_roi_records(args.manifest, roi_cfg=roi_cfg)
    model = train_vision_model(x_img, y_idx, label_map=label_map, cfg=train_cfg)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    model.save(args.out)

    labels_path = args.out.with_name("vision_labels.json")
    ordered_labels = [label_map[i] for i in sorted(label_map.keys(), key=int)]
    with labels_path.open("w", encoding="utf-8") as f:
        json.dump(ordered_labels, f, indent=2, ensure_ascii=False)

    print(f"Saved ROI vision model to {args.out} and labels to {labels_path}")


if __name__ == "__main__":
    main()
