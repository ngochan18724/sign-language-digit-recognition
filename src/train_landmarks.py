"""Dataset loading, initial training, and incremental fine-tuning for landmark models."""

from __future__ import annotations

import argparse
import json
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
    if args.command == "train":
        _, label_map, hist = train_initial_model(
            json_path=args.data,
            output_model_path=args.out,
            epochs=args.epochs,
            batch_size=args.batch_size,
            learning_rate=args.lr,
        )
        final_acc = hist["accuracy"][-1] if hist.get("accuracy") else 0.0
        print(
            f"Saved initial model to {args.out} | labels={label_map} | acc={final_acc:.4f}"
        )
    elif args.command == "continue":
        _, hist = continue_training_model(
            model_path=args.model,
            json_path=args.data,
            output_model_path=args.out,
            epochs=args.epochs,
            batch_size=args.batch_size,
            learning_rate=args.lr,
        )
        out_file = args.out or args.model
        final_acc = hist["accuracy"][-1] if hist.get("accuracy") else 0.0
        print(f"Updated model saved to {out_file} | acc={final_acc:.4f}")


if __name__ == "__main__":
    main()
