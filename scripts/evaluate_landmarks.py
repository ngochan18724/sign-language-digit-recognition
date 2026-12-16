from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np
from tensorflow import keras

from src.landmarks import normalize_landmarks_63
from src.preprocess import infer_label_order


def compute_classification_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    class_names: list[str],
) -> dict[str, Any]:
    """Compute overall accuracy, macro/weighted F1, per-class metrics, and confusion matrix."""
    num_classes = len(class_names)
    cm = np.zeros((num_classes, num_classes), dtype=np.int64)
    for t, p in zip(y_true, y_pred, strict=False):
        if 0 <= t < num_classes and 0 <= p < num_classes:
            cm[int(t), int(p)] += 1

    total = int(cm.sum())
    accuracy = float(np.trace(cm) / total) if total > 0 else 0.0

    per_class: dict[str, dict[str, float | int]] = {}
    precisions: list[float] = []
    recalls: list[float] = []
    f1_scores: list[float] = []
    supports: list[int] = []

    for i, name in enumerate(class_names):
        tp = int(cm[i, i])
        fp = int(cm[:, i].sum() - tp)
        fn = int(cm[i, :].sum() - tp)
        sup = int(cm[i, :].sum())

        prec = float(tp / (tp + fp)) if (tp + fp) > 0 else 0.0
        rec = float(tp / (tp + fn)) if (tp + fn) > 0 else 0.0
        f1 = float(2.0 * prec * rec / (prec + rec)) if (prec + rec) > 0.0 else 0.0

        precisions.append(prec)
        recalls.append(rec)
        f1_scores.append(f1)
        supports.append(sup)
        per_class[name] = {
            "precision": round(prec, 4),
            "recall": round(rec, 4),
            "f1": round(f1, 4),
            "support": sup,
        }

    sup_arr = np.asarray(supports, dtype=np.float64)
    weights = sup_arr / sup_arr.sum() if sup_arr.sum() > 0 else np.zeros_like(sup_arr)

    return {
        "total_samples": total,
        "accuracy": round(accuracy, 4),
        "macro_precision": round(float(np.mean(precisions)) if precisions else 0.0, 4),
        "macro_recall": round(float(np.mean(recalls)) if recalls else 0.0, 4),
        "macro_f1": round(float(np.mean(f1_scores)) if f1_scores else 0.0, 4),
        "weighted_f1": round(float(np.sum(np.asarray(f1_scores) * weights)), 4),
        "per_class": per_class,
        "confusion_matrix": cm.tolist(),
    }


def _load_test_samples(
    paths: list[Path],
    class_names: list[str],
) -> tuple[np.ndarray, np.ndarray]:
    raw_items: list[dict[str, Any]] = []
    for path in paths:
        if not path.exists():
            msg = f"Test dataset file not found: {path}"
            raise FileNotFoundError(msg)
        with path.open("r", encoding="utf-8") as f:
            data = json.load(f)
        if isinstance(data, list):
            raw_items.extend(data)
        elif isinstance(data, dict) and isinstance(data.get("samples"), list):
            raw_items.extend(data["samples"])
        else:
            msg = f"Unsupported dataset format in {path}: expected list or dict with 'samples'."
            raise TypeError(msg)

    label_to_idx = {name: idx for idx, name in enumerate(class_names)}
    features: list[np.ndarray] = []
    targets: list[int] = []

    for item in raw_items:
        if not isinstance(item, dict):
            continue
        lbl = str(item.get("label", "")).strip()
        lm = item.get("landmarks")
        if lbl not in label_to_idx or lm is None:
            continue
        vec = normalize_landmarks_63(lm)
        if np.all(np.isfinite(vec)):
            features.append(vec)
            targets.append(label_to_idx[lbl])

    if not features:
        msg = "No valid test samples matched the model's class labels."
        raise ValueError(msg)

    return np.vstack(features).astype(np.float32), np.asarray(targets, dtype=np.int64)


def _resolve_class_names(model: keras.Model, labels_path: Path | None) -> list[str]:
    num_classes = int(model.output_shape[-1])
    if labels_path and labels_path.exists():
        with labels_path.open("r", encoding="utf-8") as f:
            raw: Any = json.load(f)
        if isinstance(raw, list):
            return [str(x) for x in raw]
        if isinstance(raw, dict):
            pairs = sorted(raw.items(), key=lambda kv: int(kv[0]))
            return [str(v) for _, v in pairs]
    return infer_label_order([str(i) for i in range(num_classes)])


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate trained landmark MLP on test data.")
    parser.add_argument("--model", type=Path, required=True, help="Path to .keras model.")
    parser.add_argument(
        "--test-data",
        type=Path,
        nargs="+",
        required=True,
        help="One or more JSON test dataset files.",
    )
    parser.add_argument(
        "--labels",
        type=Path,
        default=None,
        help="Optional labels.json path (defaults to sibling of --model).",
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=Path("artifacts/test_eval_report.json"),
        help="Output JSON path for evaluation report.",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    args = _parse_args(argv)
    if not args.model.exists():
        msg = f"Model file not found: {args.model}"
        raise FileNotFoundError(msg)

    model = keras.models.load_model(args.model)
    labels_path = args.labels or args.model.with_name("labels.json")
    class_names = _resolve_class_names(model, labels_path)

    x_test, y_true = _load_test_samples(args.test_data, class_names=class_names)
    probs = model.predict(x_test, verbose=0)
    y_pred = np.argmax(probs, axis=-1)

    report = compute_classification_metrics(
        y_true=y_true,
        y_pred=y_pred,
        class_names=class_names,
    )
    report["classes"] = class_names

    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w", encoding="utf-8") as f:
        json.dump(report, f, indent=2, ensure_ascii=False)

    print(
        f"Accuracy: {report['accuracy']:.4f} | "
        f"Macro F1: {report['macro_f1']:.4f} | "
        f"Weighted F1: {report['weighted_f1']:.4f}"
    )
    print(f"Saved evaluation report to {args.out}")


if __name__ == "__main__":
    main()
