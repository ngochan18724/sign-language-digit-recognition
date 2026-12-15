from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np
from tensorflow import keras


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


def load_test_dataset(
    dataset_paths: list[Path],
    label_order: list[str] | None = None,
) -> tuple[np.ndarray, np.ndarray, list[str]]:
    """Load one or more JSON dataset files into (X, y_true, class_names)."""
    raw_items: list[dict[str, Any]] = []
    for path in dataset_paths:
        with path.open("r", encoding="utf-8") as f:
            data = json.load(f)
        if isinstance(data, list):
            raw_items.extend(data)
        elif isinstance(data, dict) and isinstance(data.get("samples"), list):
            raw_items.extend(data["samples"])
        else:
            msg = f"Unsupported dataset format in {path}: expected list or dict with 'samples' list."
            raise TypeError(msg)

    features: list[np.ndarray] = []
    labels: list[str] = []
    for item in raw_items:
        if not isinstance(item, dict):
            continue
        lbl = str(item.get("label", "")).strip()
        lm = item.get("landmarks")
        if not lbl or lm is None:
            continue
        features.append(normalize_landmarks_63(lm))
        labels.append(lbl)

    if not features:
        raise ValueError("No valid samples found in the provided test dataset files.")

    if label_order is None:
        digits = sorted({lbl for lbl in labels if lbl.isdigit()}, key=int)
        others = sorted({lbl for lbl in labels if not lbl.isdigit()})
        class_names = digits + others
    else:
        class_names = [str(lbl) for lbl in label_order]

    label_to_idx = {name: idx for idx, name in enumerate(class_names)}
    y_true = np.array([label_to_idx[lbl] for lbl in labels if lbl in label_to_idx], dtype=np.int64)
    x_test = np.vstack([feat for feat, lbl in zip(features, labels) if lbl in label_to_idx]).astype(
        np.float32
    )
    return x_test, y_true, class_names


def compute_classification_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    class_names: list[str],
) -> dict[str, Any]:
    """Compute overall accuracy, confusion matrix, and per-class precision, recall, and F1."""
    num_classes = len(class_names)
    y_true = np.asarray(y_true, dtype=np.int64)
    y_pred = np.asarray(y_pred, dtype=np.int64)

    cm = np.zeros((num_classes, num_classes), dtype=np.int64)
    for t, p in zip(y_true, y_pred):
        if 0 <= t < num_classes and 0 <= p < num_classes:
            cm[t, p] += 1

    total = int(cm.sum())
    correct = int(np.trace(cm))
    accuracy = float(correct / total) if total > 0 else 0.0

    per_class: dict[str, dict[str, Any]] = {}
    precisions: list[float] = []
    recalls: list[float] = []
    f1s: list[float] = []
    supports: list[int] = []

    for i, name in enumerate(class_names):
        tp = int(cm[i, i])
        fp = int(cm[:, i].sum() - tp)
        fn = int(cm[i, :].sum() - tp)
        support = int(cm[i, :].sum())

        precision = float(tp / (tp + fp)) if (tp + fp) > 0 else 0.0
        recall = float(tp / (tp + fn)) if (tp + fn) > 0 else 0.0
        f1 = (
            float(2.0 * precision * recall / (precision + recall))
            if (precision + recall) > 0.0
            else 0.0
        )

        per_class[name] = {
            "precision": round(precision, 4),
            "recall": round(recall, 4),
            "f1_score": round(f1, 4),
            "support": support,
        }
        precisions.append(precision)
        recalls.append(recall)
        f1s.append(f1)
        supports.append(support)

    macro_precision = float(np.mean(precisions)) if precisions else 0.0
    macro_recall = float(np.mean(recalls)) if recalls else 0.0
    macro_f1 = float(np.mean(f1s)) if f1s else 0.0

    support_arr = np.asarray(supports, dtype=np.float64)
    if support_arr.sum() > 0:
        weights = support_arr / support_arr.sum()
        weighted_precision = float(np.sum(np.asarray(precisions) * weights))
        weighted_recall = float(np.sum(np.asarray(recalls) * weights))
        weighted_f1 = float(np.sum(np.asarray(f1s) * weights))
    else:
        weighted_precision = weighted_recall = weighted_f1 = 0.0

    return {
        "accuracy": round(accuracy, 4),
        "total_samples": total,
        "macro_avg": {
            "precision": round(macro_precision, 4),
            "recall": round(macro_recall, 4),
            "f1_score": round(macro_f1, 4),
        },
        "weighted_avg": {
            "precision": round(weighted_precision, 4),
            "recall": round(weighted_recall, 4),
            "f1_score": round(weighted_f1, 4),
        },
        "per_class": per_class,
        "confusion_matrix": cm.tolist(),
        "class_names": class_names,
    }


def print_evaluation_report(metrics: dict[str, Any]) -> None:
    class_names: list[str] = metrics["class_names"]
    cm = np.asarray(metrics["confusion_matrix"], dtype=np.int64)

    print(f"Test Samples : {metrics['total_samples']}")
    print(f"Accuracy     : {metrics['accuracy']:.4f} ({metrics['accuracy'] * 100:.2f}%)")
    print(
        f"Macro Avg    : P={metrics['macro_avg']['precision']:.4f} | "
        f"R={metrics['macro_avg']['recall']:.4f} | "
        f"F1={metrics['macro_avg']['f1_score']:.4f}"
    )
    print(
        f"Weighted Avg : P={metrics['weighted_avg']['precision']:.4f} | "
        f"R={metrics['weighted_avg']['recall']:.4f} | "
        f"F1={metrics['weighted_avg']['f1_score']:.4f}"
    )
    print("\nPer-Class Metrics:")
    print(f"{'Label':<8} {'Precision':>10} {'Recall':>10} {'F1-Score':>10} {'Support':>8}")
    print("-" * 52)
    for name in class_names:
        row = metrics["per_class"][name]
        print(
            f"{name:<8} {row['precision']:>10.4f} {row['recall']:>10.4f} "
            f"{row['f1_score']:>10.4f} {row['support']:>8d}"
        )

    col_w = max(4, *(len(n) for n in class_names)) + 1
    header = f"{'T\\P':<6}" + "".join(f"{n:>{col_w}}" for n in class_names)
    print("\nConfusion Matrix (Rows = True, Cols = Predicted):")
    print(header)
    for r_idx, r_name in enumerate(class_names):
        vals = "".join(f"{int(cm[r_idx, c_idx]):>{col_w}d}" for c_idx in range(len(class_names)))
        print(f"{r_name:<6}{vals}")


def evaluate_model_on_test(
    model_path: Path,
    test_paths: list[Path],
    labels_json: Path | None = None,
    report_out: Path | None = None,
) -> dict[str, Any]:
    label_order: list[str] | None = None
    if labels_json and labels_json.exists():
        with labels_json.open("r", encoding="utf-8") as f:
            raw_labels = json.load(f)
        if isinstance(raw_labels, list):
            label_order = [str(x) for x in raw_labels]
        elif isinstance(raw_labels, dict):
            sorted_pairs = sorted(raw_labels.items(), key=lambda kv: int(kv[0]))
            label_order = [str(v) for _, v in sorted_pairs]

    x_test, y_true, class_names = load_test_dataset(test_paths, label_order=label_order)
    model = keras.models.load_model(model_path)
    probs = model.predict(x_test, verbose=0)
    y_pred = np.argmax(probs, axis=-1)

    metrics = compute_classification_metrics(y_true=y_true, y_pred=y_pred, class_names=class_names)
    print_evaluation_report(metrics)

    if report_out is not None:
        report_out.parent.mkdir(parents=True, exist_ok=True)
        with report_out.open("w", encoding="utf-8") as f:
            json.dump(metrics, f, indent=2, ensure_ascii=False)
        print(f"\nSaved evaluation report to {report_out}")

    return metrics


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate landmark MLP model on a test dataset.")
    parser.add_argument("--model", type=Path, required=True, help="Path to saved .keras model.")
    parser.add_argument(
        "--test-data",
        type=Path,
        nargs="+",
        required=True,
        help="One or more held-out test JSON files.",
    )
    parser.add_argument(
        "--labels",
        type=Path,
        default=None,
        help="Optional labels.json defining class index order.",
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=Path("artifacts/test_eval_report.json"),
        help="Where to write JSON evaluation report.",
    )
    return parser.parse_args()


def main() -> None:
    args = _parse_args()
    evaluate_model_on_test(
        model_path=args.model,
        test_paths=args.test_data,
        labels_json=args.labels,
        report_out=args.out,
    )


if __name__ == "__main__":
    main()
