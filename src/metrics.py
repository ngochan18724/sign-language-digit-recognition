from __future__ import annotations

import time
from typing import Any

import numpy as np
from tensorflow import keras


def compute_classification_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    class_names: list[str],
) -> dict[str, Any]:
    """Compute overall accuracy, macro/weighted metrics, per-class stats, and confusion matrix."""
    y_t = np.asarray(y_true, dtype=np.int64).reshape(-1)
    y_p = np.asarray(y_pred, dtype=np.int64).reshape(-1)

    inferred_classes = max(
        len(class_names),
        int(y_t.max()) + 1 if y_t.size > 0 else 0,
        int(y_p.max()) + 1 if y_p.size > 0 else 0,
    )
    names = [str(x) for x in class_names]
    while len(names) < inferred_classes:
        names.append(str(len(names)))

    num_classes = len(names)
    cm = np.zeros((num_classes, num_classes), dtype=np.int64)
    for t, p in zip(y_t, y_p, strict=False):
        if 0 <= t < num_classes and 0 <= p < num_classes:
            cm[int(t), int(p)] += 1

    total = int(cm.sum())
    accuracy = float(np.trace(cm) / total) if total > 0 else 0.0

    per_class: dict[str, dict[str, float | int]] = {}
    precisions: list[float] = []
    recalls: list[float] = []
    f1_scores: list[float] = []
    supports: list[int] = []

    for i, name in enumerate(names):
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


def measure_model_inference(
    model: keras.Model,
    x: np.ndarray,
) -> tuple[np.ndarray, float, int, float]:
    """Run prediction and return (y_pred, latency_ms_per_sample, total_params, weights_size_mb)."""
    x_arr = np.asarray(x, dtype=np.float32)
    if len(x_arr) > 0:
        _ = model.predict(x_arr[:1], verbose=0)

    t0 = time.perf_counter()
    probs = model.predict(x_arr, verbose=0)
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    ms_per_sample = float(elapsed_ms / max(len(x_arr), 1))

    total_params = int(model.count_params())
    size_mb = float(sum(np.asarray(w).nbytes for w in model.get_weights()) / (1024.0 * 1024.0))
    y_pred = np.argmax(np.asarray(probs, dtype=np.float32), axis=-1)
    return y_pred, round(ms_per_sample, 3), total_params, round(size_mb, 4)


def format_comparison_table(results: dict[str, dict[str, Any]]) -> str:
    """Format a side-by-side comparison table for Landmark MLP vs. Computer Vision ROI."""
    header = (
        f"{'Model':<16} {'Acc':>7} {'MacroF1':>8} {'W-F1':>7} "
        f"{'ms/sample':>10} {'Params':>10} {'Size(MB)':>9}"
    )
    sep = "-" * len(header)
    lines = [header, sep]
    for model_name, metrics in results.items():
        lines.append(
            f"{model_name:<16} "
            f"{metrics.get('accuracy', 0.0):>7.4f} "
            f"{metrics.get('macro_f1', 0.0):>8.4f} "
            f"{metrics.get('weighted_f1', 0.0):>7.4f} "
            f"{metrics.get('latency_ms_per_sample', 0.0):>10.3f} "
            f"{int(metrics.get('total_params', 0)):>10d} "
            f"{metrics.get('weights_size_mb', 0.0):>9.4f}"
        )
    return "\n".join(lines)
