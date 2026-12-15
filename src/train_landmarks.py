from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from tensorflow import keras

CONFUSED_GROUPS: tuple[tuple[str, ...], ...] = (
    ("8", "9", "none"),
    ("3", "6", "9", "none"),
)


@dataclass
class TwoStageTrainingConfig:
    epochs_group: int = 35
    epochs_joint: int = 60
    epochs_finetune: int = 30
    batch_size: int = 32
    lr_group: float = 1e-3
    lr_joint: float = 1e-3
    lr_finetune: float = 2e-4
    hard_digit_boost: float = 1.5
    max_weight_ratio: float = 3.0
    jitter_std: float = 0.008
    mirror_prob: float = 0.5
    seed: int = 42


def normalize_landmarks_63(landmarks: Any) -> np.ndarray:
    """Normalize 21 hand landmarks (63 floats: x, y, z) relative to wrist (0) and middle MCP (9)."""
    arr = np.asarray(landmarks, dtype=np.float32)
    if arr.shape == (21, 3):
        pts = arr
    elif arr.size == 63:
        pts = arr.reshape(21, 3)
    else:
        raise ValueError(f"Expected 63 landmark values, got shape {arr.shape}")

    wrist = pts[0]
    mid_mcp = pts[9]
    scale = max(float(np.linalg.norm(mid_mcp - wrist)), 1e-5)
    normed = (pts - wrist) / scale
    return normed.reshape(63).astype(np.float32)


def _load_json_datasets(paths: list[Path]) -> list[dict[str, Any]]:
    """Load and merge samples from one or more JSON dataset files."""
    merged: list[dict[str, Any]] = []
    for path in paths:
        if not path.exists():
            raise FileNotFoundError(f"Dataset file not found: {path}")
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
        raise ValueError("No valid landmark samples found in dataset.")

    if label_order is None:
        digits = sorted({lbl for lbl in labels if lbl.isdigit()}, key=int)
        others = sorted({lbl for lbl in labels if not lbl.isdigit()})
        ordered = digits + others
    else:
        ordered = [str(lbl) for lbl in label_order]

    label_to_idx = {lbl: idx for idx, lbl in enumerate(ordered)}
    idx_to_label = {idx: lbl for idx, lbl in enumerate(ordered)}

    x_filtered: list[np.ndarray] = []
    y_filtered: list[int] = []
    for feat, lbl in zip(features, labels):
        if lbl in label_to_idx:
            x_filtered.append(feat)
            y_filtered.append(label_to_idx[lbl])

    if not x_filtered:
        raise ValueError("No samples matched the target class labels.")

    x_data = np.vstack(x_filtered).astype(np.float32)
    y_indices = np.asarray(y_filtered, dtype=np.int64)
    return x_data, y_indices, idx_to_label


def _augment_landmarks(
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


def _build_mlp(
    input_dim: int,
    num_classes: int,
    hidden_units: tuple[int, ...] = (128, 64),
    dropout_rate: float = 0.2,
    name_prefix: str = "mlp",
) -> keras.Model:
    """Build MLP with activations folded into Dense layers for clean TF.js export."""
    inputs = keras.Input(shape=(input_dim,), name=f"{name_prefix}_input")
    x = inputs
    for idx, units in enumerate(hidden_units):
        x = keras.layers.Dense(units, activation="relu", name=f"dense_{idx}")(x)
        if dropout_rate > 0.0:
            x = keras.layers.Dropout(dropout_rate, name=f"dropout_{idx}")(x)
    outputs = keras.layers.Dense(
        num_classes, activation="softmax", name="output_probs"
    )(x)
    return keras.Model(inputs=inputs, outputs=outputs, name=f"{name_prefix}_model")


def _compute_class_weights(
    y_indices: np.ndarray,
    label_map: dict[Any, Any],
    confused_labels: set[str],
    boost: float,
    max_weight_ratio: float = 3.0,
) -> dict[int, float]:
    """Compute balanced, capped class weights with optional boost on confused labels."""
    y_arr = np.asarray(y_indices, dtype=np.int64)
    num_classes = max(len(label_map), int(y_arr.max()) + 1 if len(y_arr) > 0 else 1)
    counts = np.bincount(y_arr, minlength=num_classes)

    raw_weights: dict[int, float] = {}
    for k, v in label_map.items():
        if isinstance(k, int) or (isinstance(k, str) and k.isdigit()):
            cls_idx = int(k)
            label_str = str(v)
        else:
            cls_idx = int(v)
            label_str = str(k)

        cnt = max(int(counts[cls_idx]), 1)
        base_w = 1.0 / cnt
        mult = boost if label_str in confused_labels else 1.0
        raw_weights[cls_idx] = float(base_w * mult)

    if not raw_weights:
        return {}

    median_w = float(np.median(list(raw_weights.values())))
    if median_w > 0.0 and max_weight_ratio > 0.0:
        upper = median_w * max_weight_ratio
        lower = median_w / max_weight_ratio
        raw_weights = {
            int(idx): float(np.clip(w, lower, upper)) for idx, w in raw_weights.items()
        }

    mean_w = float(np.mean(list(raw_weights.values())))
    if mean_w > 0.0:
        return {int(idx): float(w / mean_w) for idx, w in raw_weights.items()}
    return {int(idx): float(w) for idx, w in raw_weights.items()}


def train_specialist_groups(
    x_data: np.ndarray,
    y_indices: np.ndarray,
    label_map: dict[int, str],
    cfg: TwoStageTrainingConfig,
) -> dict[tuple[str, ...], keras.Model]:
    """Train separate specialist models on confused digit subsets first."""
    rng = np.random.default_rng(cfg.seed)
    inv_map = {str(v): int(k) for k, v in label_map.items()}
    specialist_models: dict[tuple[str, ...], keras.Model] = {}
    input_dim = int(x_data.shape[1])

    for group in CONFUSED_GROUPS:
        target_global_ids = [inv_map[lbl] for lbl in group if lbl in inv_map]
        if len(target_global_ids) < 2:
            continue

        mask = np.isin(y_indices, target_global_ids)
        x_sub = x_data[mask]
        y_sub_global = y_indices[mask]
        if len(x_sub) < 4:
            continue

        local_remap = {
            gid: local_idx for local_idx, gid in enumerate(target_global_ids)
        }
        y_local = np.array(
            [local_remap[int(gid)] for gid in y_sub_global], dtype=np.int32
        )

        x_aug = np.vstack(
            [
                x_sub,
                _augment_landmarks(
                    x_sub,
                    rng,
                    jitter_std=cfg.jitter_std,
                    mirror_prob=cfg.mirror_prob,
                ),
            ]
        )
        y_aug = np.concatenate([y_local, y_local])

        model = _build_mlp(
            input_dim=input_dim,
            num_classes=len(target_global_ids),
            hidden_units=(64, 32),
            dropout_rate=0.15,
            name_prefix="specialist",
        )
        model.compile(
            optimizer=keras.optimizers.Adam(learning_rate=cfg.lr_group),
            loss="sparse_categorical_crossentropy",
            metrics=["accuracy"],
        )
        model.fit(
            x_aug,
            y_aug,
            batch_size=min(cfg.batch_size, len(x_aug)),
            epochs=cfg.epochs_group,
            shuffle=True,
            verbose=0,
        )
        specialist_models[group] = model

    return specialist_models


def train_two_stage_and_finetune(
    x_data: np.ndarray,
    y_indices: np.ndarray,
    label_map: dict[int, str],
    specialist_models: dict[tuple[str, ...], keras.Model] | None = None,
    cfg: TwoStageTrainingConfig | None = None,
) -> tuple[keras.Model, dict[str, keras.callbacks.History]]:
    """Train full classifier jointly, then fine-tune with augmented data and class weights."""
    cfg = cfg or TwoStageTrainingConfig()
    rng = np.random.default_rng(cfg.seed + 1)
    num_classes = len(label_map)
    input_dim = int(x_data.shape[1])
    confused_labels = {lbl for grp in CONFUSED_GROUPS for lbl in grp}

    model = _build_mlp(
        input_dim=input_dim,
        num_classes=num_classes,
        hidden_units=(128, 64),
        dropout_rate=0.2,
        name_prefix="digits_mlp",
    )

    if specialist_models:
        first_spec = next(iter(specialist_models.values()))
        for layer_name in ("dense_0", "dense_1"):
            try:
                src_layer = first_spec.get_layer(layer_name)
                dst_layer = model.get_layer(layer_name)
            except ValueError:
                continue
            src_w, dst_w = src_layer.get_weights(), dst_layer.get_weights()
            if len(src_w) == len(dst_w) and all(
                a.shape == b.shape for a, b in zip(src_w, dst_w)
            ):
                dst_layer.set_weights(src_w)

    class_weights = _compute_class_weights(
        y_indices=y_indices,
        label_map=label_map,
        confused_labels=confused_labels,
        boost=cfg.hard_digit_boost,
        max_weight_ratio=cfg.max_weight_ratio,
    )

    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=cfg.lr_joint),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )
    joint_hist = model.fit(
        x_data,
        y_indices,
        batch_size=min(cfg.batch_size, len(x_data)),
        epochs=cfg.epochs_joint,
        class_weight=class_weights,
        shuffle=True,
        verbose=0,
    )

    x_ft = np.vstack(
        [
            x_data,
            _augment_landmarks(
                x_data,
                rng,
                jitter_std=cfg.jitter_std,
                mirror_prob=cfg.mirror_prob,
            ),
        ]
    )
    y_ft = np.concatenate([y_indices, y_indices])
    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=cfg.lr_finetune),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )
    ft_hist = model.fit(
        x_ft,
        y_ft,
        batch_size=min(cfg.batch_size, len(x_ft)),
        epochs=cfg.epochs_finetune,
        class_weight=class_weights,
        shuffle=True,
        verbose=0,
    )

    return model, {"joint": joint_hist, "finetune": ft_hist}


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Train two-stage landmark MLP for sign language digit recognition."
    )
    parser.add_argument(
        "--data",
        type=Path,
        nargs="+",
        required=True,
        help="One or more paths to JSON landmark dataset files.",
    )
    parser.add_argument(
        "--out",
        "--model-out",
        dest="out_path",
        type=Path,
        default=Path("artifacts/digits_mlp.keras"),
        help="Output path for the trained Keras model.",
    )
    parser.add_argument(
        "--labels-out",
        type=Path,
        default=None,
        help="Optional path to save class label ordering JSON (defaults next to model).",
    )
    parser.add_argument(
        "--mirror-prob",
        type=float,
        default=0.5,
        help="Probability of horizontal x-axis mirroring during augmentation (0.0 to 1.0).",
    )
    parser.add_argument(
        "--jitter-std",
        type=float,
        default=0.008,
        help="Gaussian noise standard deviation for landmark augmentation.",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=32,
        help="Mini-batch size for training and fine-tuning.",
    )
    parser.add_argument(
        "--epochs-group",
        type=int,
        default=35,
        help="Epochs per confused-digit specialist group.",
    )
    parser.add_argument(
        "--epochs-joint",
        type=int,
        default=60,
        help="Epochs for joint full-class training.",
    )
    parser.add_argument(
        "--epochs-finetune",
        type=int,
        default=30,
        help="Epochs for augmented fine-tuning.",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed for augmentation and weight initialization.",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    args = _parse_args(argv)

    cfg = TwoStageTrainingConfig(
        epochs_group=args.epochs_group,
        epochs_joint=args.epochs_joint,
        epochs_finetune=args.epochs_finetune,
        batch_size=args.batch_size,
        jitter_std=args.jitter_std,
        mirror_prob=args.mirror_prob,
        seed=args.seed,
    )

    raw_samples = _load_json_datasets(args.data)
    x_data, y_indices, label_map = prepare_dataset(raw_samples)

    specialist_models = train_specialist_groups(
        x_data=x_data,
        y_indices=y_indices,
        label_map=label_map,
        cfg=cfg,
    )
    model, _histories = train_two_stage_and_finetune(
        x_data=x_data,
        y_indices=y_indices,
        label_map=label_map,
        specialist_models=specialist_models,
        cfg=cfg,
    )

    args.out_path.parent.mkdir(parents=True, exist_ok=True)
    model.save(args.out_path)
    print(f"Saved trained model to {args.out_path}")

    labels_path = args.labels_out or args.out_path.with_name("labels.json")
    ordered_labels = [label_map[i] for i in sorted(label_map.keys(), key=int)]
    with labels_path.open("w", encoding="utf-8") as f:
        json.dump(ordered_labels, f, indent=2, ensure_ascii=False)
    print(f"Saved class labels to {labels_path}")


if __name__ == "__main__":
    main()
