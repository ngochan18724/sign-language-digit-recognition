"""Dataset loading, initial training, and incremental fine-tuning for landmark models."""

from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from tensorflow import keras

from src.landmark_model import build_landmark_classifier
from src.landmarks import NUM_HAND_LANDMARKS


def load_landmark_dataset(
    json_path: str | Path,
    label_to_id: dict[str, int] | None = None,
) -> tuple[np.ndarray, np.ndarray, dict[str, int]]:
    """Load normalized 21-point landmark samples from a JSON file exported by the web app.

    Expected JSON structure:
    {
        "version": 1,
        "feature_dim": 63,
        "samples": [{"label": "1", "features": [...]}, ...]
    }
    """
    path = Path(json_path)
    if not path.is_file():
        raise FileNotFoundError(f"Dataset file not found: {path}")

    with path.open("r", encoding="utf-8") as f:
        payload: Any = json.load(f)

    if isinstance(payload, list):
        raw_samples = payload
    elif isinstance(payload, dict):
        raw_samples = payload.get("samples", [])
    else:
        raise TypeError(f"Unsupported dataset format: {type(payload).__name__}")

    expected_dims = {NUM_HAND_LANDMARKS * 2, NUM_HAND_LANDMARKS * 3}
    x_list: list[np.ndarray] = []
    raw_labels: list[str] = []

    for idx, item in enumerate(raw_samples):
        if not isinstance(item, dict) or "label" not in item:
            raise ValueError(f"Invalid sample format at index {idx}.")

        raw_vec = item.get("landmarks") if "landmarks" in item else item.get("features")
        if raw_vec is None:
            raise ValueError(f"Invalid sample format at index {idx}.")

        feat = np.asarray(raw_vec, dtype=np.float32)
        if feat.ndim != 1 or feat.shape[0] not in expected_dims:
            raise ValueError(
                f"Sample {idx} has invalid feature shape {feat.shape}; "
                f"expected length 42 or 63."
            )
        x_list.append(feat)
        raw_labels.append(str(item["label"]))

    feature_lengths = {arr.shape[0] for arr in x_list}
    if len(feature_lengths) != 1:
        raise ValueError(
            f"Inconsistent feature lengths across samples: {sorted(feature_lengths)}."
        )

    if label_to_id is None:
        unique_labels = sorted(set(raw_labels))
        label_to_id = {lbl: i for i, lbl in enumerate(unique_labels)}

    y_list: list[int] = []
    for idx, lbl in enumerate(raw_labels):
        if lbl not in label_to_id:
            raise ValueError(
                f"Sample {idx} has unknown label '{lbl}' not in mapping {label_to_id}."
            )
        y_list.append(label_to_id[lbl])

    x_arr = np.stack(x_list, axis=0).astype(np.float32)
    y_arr = np.asarray(y_list, dtype=np.int64)
    return x_arr, y_arr, label_to_id


def train_initial_model(
    json_path: str | Path,
    output_model_path: str | Path,
    epochs: int = 30,
    batch_size: int = 32,
    learning_rate: float = 1e-3,
    val_split: float = 0.2,
    random_state: int = 42,
) -> tuple[keras.Model, dict[str, int], dict[str, list[float]]]:
    """Train a landmark classifier from scratch on a JSON dataset and save it."""

    def _split_train_val(
        x_arr: np.ndarray,
        y_arr: np.ndarray,
        split_ratio: float,
        seed: int,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray] | None:
        num_samples = len(x_arr)
        num_classes = len(np.unique(y_arr))
        if num_samples < num_classes * 3 or not (0.0 < split_ratio < 0.5):
            return None

        rng = np.random.default_rng(seed)
        val_indices_list: list[np.ndarray] = []
        train_indices_list: list[np.ndarray] = []

        for cls_id in np.unique(y_arr):
            cls_idx = np.flatnonzero(y_arr == cls_id)
            shuffled = rng.permutation(cls_idx)
            n_val = max(1, round(len(shuffled) * split_ratio))
            if len(shuffled) - n_val < 1:
                return None
            val_indices_list.append(shuffled[:n_val])
            train_indices_list.append(shuffled[n_val:])

        train_idx = rng.permutation(np.concatenate(train_indices_list))
        val_idx = rng.permutation(np.concatenate(val_indices_list))
        return x_arr[train_idx], x_arr[val_idx], y_arr[train_idx], y_arr[val_idx]

    x_data, y_data, label_map = load_landmark_dataset(json_path)
    num_classes = len(label_map)
    if num_classes < 2:
        raise ValueError(f"Need at least 2 classes to train, got {num_classes}.")

    split = _split_train_val(
        x_data,
        y_data,
        split_ratio=val_split,
        seed=random_state,
    )
    if split is not None:
        x_train, x_val, y_train, y_val = split
        validation_data: tuple[np.ndarray, np.ndarray] | None = (x_val, y_val)
    else:
        x_train, y_train = x_data, y_data
        validation_data = None

    model = build_landmark_classifier(
        input_dim=int(x_train.shape[1]),
        num_classes=num_classes,
        learning_rate=learning_rate,
    )

    history = model.fit(
        x_train,
        y_train,
        epochs=epochs,
        batch_size=batch_size,
        validation_data=validation_data,
        verbose=0,
    )
    out_path = Path(output_model_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    model.save(out_path)

    label_map_path = out_path.with_suffix(".labels.json")
    with label_map_path.open("w", encoding="utf-8") as f:
        json.dump(label_map, f, ensure_ascii=False, indent=2)

    return (
        model,
        label_map,
        {k: [float(v) for v in vals] for k, vals in history.history.items()},
    )


def continue_training_model(
    model_path: str | Path,
    json_path: str | Path,
    output_model_path: str | Path | None = None,
    epochs: int = 15,
    batch_size: int = 32,
    learning_rate: float = 1e-4,
) -> tuple[keras.Model, dict[str, list[float]]]:
    """Load a previously saved Keras model and continue training on new/additional JSON samples."""
    ckpt_path = Path(model_path)
    if not ckpt_path.is_file():
        raise FileNotFoundError(f"Saved model not found: {ckpt_path}")

    label_map_path = ckpt_path.with_suffix(".labels.json")
    label_map: dict[str, int] | None = None
    if label_map_path.is_file():
        with label_map_path.open("r", encoding="utf-8") as f:
            loaded_map = json.load(f)
            label_map = {str(k): int(v) for k, v in loaded_map.items()}

    x_data, y_data, _ = load_landmark_dataset(json_path, label_to_id=label_map)

    model = keras.models.load_model(ckpt_path)
    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=learning_rate),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )

    history = model.fit(
        x_data,
        y_data,
        epochs=epochs,
        batch_size=batch_size,
        verbose=0,
    )

    target_path = (
        Path(output_model_path) if output_model_path is not None else ckpt_path
    )
    target_path.parent.mkdir(parents=True, exist_ok=True)
    model.save(target_path)

    if label_map is not None:
        target_label_path = target_path.with_suffix(".labels.json")
        with target_label_path.open("w", encoding="utf-8") as f:
            json.dump(label_map, f, ensure_ascii=False, indent=2)

    return model, {k: [float(v) for v in vals] for k, vals in history.history.items()}


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Train or fine-tune landmark sign model."
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    train_p = subparsers.add_parser(
        "train", help="Train initial model from JSON dataset."
    )
    train_p.add_argument("--data", required=True, help="Path to landmarks JSON file.")
    train_p.add_argument("--out", required=True, help="Path to save .keras model.")
    train_p.add_argument("--epochs", type=int, default=30)
    train_p.add_argument("--batch-size", type=int, default=32)
    train_p.add_argument("--lr", type=float, default=1e-3)

    cont_p = subparsers.add_parser(
        "continue", help="Load existing model and train further."
    )
    cont_p.add_argument("--model", required=True, help="Path to existing .keras model.")
    cont_p.add_argument(
        "--data", required=True, help="Path to new/additional landmarks JSON."
    )
    cont_p.add_argument(
        "--out", default=None, help="Optional path to save updated .keras model."
    )
    cont_p.add_argument("--epochs", type=int, default=15)
    cont_p.add_argument("--batch-size", type=int, default=32)
    cont_p.add_argument("--lr", type=float, default=1e-4)

    return parser.parse_args()


def main() -> None:
    args = _parse_args()
    x_data, y_indices, label_map = load_landmark_dataset(args.data)

    if args.command == "train":
        cfg = TwoStageTrainingConfig(
            epochs_group=max(10, args.epochs // 2),
            epochs_joint=args.epochs,
            epochs_finetune=max(10, args.epochs // 2),
            batch_size=args.batch_size,
            lr_group=args.lr,
            lr_joint=args.lr,
            lr_finetune=min(args.lr * 0.2, 2e-4),
        )
        specialists = train_specialist_groups(x_data, y_indices, label_map, cfg)
        model, histories = train_two_stage_and_finetune(
            x_data,
            y_indices,
            label_map,
            specialists,
            cfg,
        )
        out_path = Path(args.out)

    elif args.command == "continue":
        model = keras.models.load_model(args.model)
        class_weights = _compute_class_weights(
            y_indices=y_indices,
            label_map=label_map,
            confused_labels={lbl for grp in CONFUSED_GROUPS for lbl in grp},
            boost=1.5,
        )
        model.compile(
            optimizer=keras.optimizers.Adam(learning_rate=args.lr),
            loss="sparse_categorical_crossentropy",
            metrics=["accuracy"],
        )
        ft_hist = model.fit(
            x_data,
            y_indices,
            batch_size=args.batch_size,
            epochs=args.epochs,
            class_weight=class_weights,
            shuffle=True,
            verbose=0,
        )
        histories = {"finetune": ft_hist}
        out_path = Path(args.out) if args.out else Path(args.model)

    else:
        raise ValueError(f"Unsupported command: {args.command}")

    out_path.parent.mkdir(parents=True, exist_ok=True)
    model.save(out_path)

    last_stage = histories.get("finetune") or next(iter(histories.values()))
    final_acc = last_stage.history.get("accuracy", [0.0])[-1]
    print(f"Saved model to {out_path} | final_acc={final_acc:.4f}")


CONFUSED_GROUPS: tuple[tuple[str, ...], ...] = (
    ("8", "9"),
    ("3", "6", "9"),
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
    jitter_std: float = 0.008
    mirror_prob: float = 0.5
    seed: int = 42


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
    input_dim: int, num_classes: int, hidden_units: tuple[int, ...] = (128, 64)
) -> keras.Model:
    inputs = keras.Input(shape=(input_dim,), dtype="float32", name="landmark_features")
    x = inputs
    for idx, units in enumerate(hidden_units):
        x = keras.layers.Dense(units, use_bias=True, name=f"dense_{idx}")(x)
        x = keras.layers.BatchNormalization(name=f"bn_{idx}")(x)
        x = keras.layers.Activation("relu")(x)
        x = keras.layers.Dropout(0.25, name=f"dropout_{idx}")(x)
    outputs = keras.layers.Dense(
        num_classes, activation="softmax", name="gesture_probs"
    )(x)
    return keras.Model(inputs=inputs, outputs=outputs, name="landmark_mlp")


def _compute_class_weights(
    y_indices: np.ndarray,
    label_map: dict[Any, Any],
    confused_labels: set[str],
    boost: float,
) -> dict[int, float]:
    y_arr = np.asarray(y_indices, dtype=np.int64)
    num_classes = max(len(label_map), int(y_arr.max()) + 1 if len(y_arr) > 0 else 1)
    counts = np.bincount(y_arr, minlength=num_classes)

    weights: dict[int, float] = {}
    for k, v in label_map.items():
        # Support both {class_idx: label_str} and {label_str: class_idx}
        if isinstance(k, int) or (isinstance(k, str) and k.isdigit()):
            cls_idx = int(k)
            label_str = str(v)
        else:
            cls_idx = int(v)
            label_str = str(k)

        base_w = 1.0 / max(int(counts[cls_idx]), 1)
        mult = boost if label_str in confused_labels else 1.0
        weights[cls_idx] = float(base_w * mult)

    mean_w = float(np.mean(list(weights.values()))) if weights else 1.0
    if mean_w > 0.0:
        weights = {cls_idx: w / mean_w for cls_idx, w in weights.items()}
    return weights


def train_specialist_groups(
    x_data: np.ndarray,
    y_indices: np.ndarray,
    label_map: dict[int, str],
    cfg: TwoStageTrainingConfig,
) -> dict[tuple[str, ...], keras.Model]:
    """Train separate specialist models on confused digit subsets first."""
    rng = np.random.default_rng(cfg.seed)
    inv_map = {v: k for k, v in label_map.items()}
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
    """Train full 10-class model jointly, then fine-tune with emphasis on hard digits."""
    cfg = cfg or TwoStageTrainingConfig()
    rng = np.random.default_rng(cfg.seed + 1)
    num_classes = len(label_map)
    input_dim = int(x_data.shape[1])
    confused_labels = {lbl for grp in CONFUSED_GROUPS for lbl in grp}

    model = _build_mlp(
        input_dim=input_dim, num_classes=num_classes, hidden_units=(128, 64)
    )

    if specialist_models:
        first_spec = next(iter(specialist_models.values()))
        for layer_name in ("dense_0", "dense_1"):
            src_layer = first_spec.get_layer(layer_name)
            dst_layer = model.get_layer(layer_name)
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
    )

    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=cfg.lr_joint),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )
    joint_hist = model.fit(
        x_data,
        y_indices,
        batch_size=cfg.batch_size,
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
        batch_size=cfg.batch_size,
        epochs=cfg.epochs_finetune,
        class_weight=class_weights,
        shuffle=True,
        verbose=0,
    )

    return model, {"joint": joint_hist, "finetune": ft_hist}


if __name__ == "__main__":
    main()
