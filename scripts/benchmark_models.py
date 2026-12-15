from __future__ import annotations

import argparse
import json
from pathlib import Path
import time
from typing import Any

import numpy as np
from tensorflow import keras

from src.config import RoiConfig
from src.preprocess import load_json_datasets, prepare_dataset
from src.train_vision import load_roi_records


def _compute_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    class_names: list[str],
) -> dict[str, Any]:
    num_classes = len(class_names)
    cm = np.zeros((num_classes, num_classes), dtype=np.int64)
    for t, p in zip(y_true, y_pred, strict=False):
        if 0 <= t < num_classes and 0 <= p < num_classes:
            cm[int(t), int(p)] += 1

    total = int(cm.sum())
    accuracy = float(np.trace(cm) / total) if total > 0 else 0.0

    f1_scores: list[float] = []
    precisions: list[float] = []
    recalls: list[float] = []
    supports: list[int] = []

    for i in range(num_classes):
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

    macro_f1 = float(np.mean(f1_scores)) if f1_scores else 0.0
    sup_arr = np.asarray(supports, dtype=np.float64)
    if sup_arr.sum() > 0:
        weights = sup_arr / sup_arr.sum()
        weighted_f1 = float(np.sum(np.asarray(f1_scores) * weights))
    else:
        weighted_f1 = 0.0

    return {
        "accuracy": round(accuracy, 4),
        "macro_f1": round(macro_f1, 4),
        "weighted_f1": round(weighted_f1, 4),
        "samples": total,
        "confusion_matrix": cm.tolist(),
    }


def _measure_inference(model: keras.Model, x: np.ndarray) -> tuple[np.ndarray, float, float]:
    """Return predicted class indices, average latency in ms/sample, and model size in MB."""
    if len(x) > 0:
        # Warm-up run on first sample
        _ = model.predict(x[:1], verbose=0)

    t0 = time.perf_counter()
    probs = model.predict(x, verbose=0)
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    ms_per_sample = float(elapsed_ms / max(len(x), 1))

    size_mb = float(sum(np.asarray(w).nbytes for w in model.get_weights()) / (1024.0 * 1024.0))
    return np.argmax(probs, axis=-1), round(ms_per_sample, 3), round(size_mb, 3)


def run_benchmark(
    landmark_model_path: Path | None,
    landmark_test_paths: list[Path] | None,
    vision_model_path: Path | None,
    vision_manifest_path: Path | None,
    image_size: int = 128,
    report_out: Path | None = None,
) -> dict[str, Any]:
    results: dict[str, Any] = {}

    if landmark_model_path and landmark_test_paths:
        raw = load_json_datasets(landmark_test_paths)
        x_lm, y_lm, label_map = prepare_dataset(raw)
        class_names = [label_map[i] for i in sorted(label_map.keys(), key=int)]
        lm_model = keras.models.load_model(landmark_model_path)
        y_pred_lm, ms_lm, mb_lm = _measure_inference(lm_model, x_lm)
        metrics_lm = _compute_metrics(y_lm, y_pred_lm, class_names)
        metrics_lm["latency_ms_per_sample"] = ms_lm
        metrics_lm["weights_size_mb"] = mb_lm
        results["landmark_mlp"] = metrics_lm

    if vision_model_path and vision_manifest_path:
        roi_cfg = RoiConfig(image_size=image_size)
        x_img, y_img, v_map = load_roi_records(vision_manifest_path, roi_cfg=roi_cfg)
        v_names = [v_map[i] for i in sorted(v_map.keys(), key=int)]
        v_model = keras.models.load_model(vision_model_path)
        y_pred_v, ms_v, mb_v = _measure_inference(v_model, x_img)
        metrics_v = _compute_metrics(y_img, y_pred_v, v_names)
        metrics_v["latency_ms_per_sample"] = ms_v
        metrics_v["weights_size_mb"] = mb_v
        results["vision_roi"] = metrics_v

    print(f"{'Model':<16} {'Acc':>8} {'MacroF1':>9} {'ms/sample':>10} {'Size(MB)':>9}")
    print("-" * 56)
    for name, m in results.items():
        print(
            f"{name:<16} {m['accuracy']:>8.4f} {m['macro_f1']:>9.4f} "
            f"{m['latency_ms_per_sample']:>10.3f} {m['weights_size_mb']:>9.3f}"
        )

    if report_out is not None:
        report_out.parent.mkdir(parents=True, exist_ok=True)
        with report_out.open("w", encoding="utf-8") as f:
            json.dump(results, f, indent=2, ensure_ascii=False)
        print(f"\nSaved benchmark report to {report_out}")

    return results


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Benchmark Landmark MLP vs. Direct ROI Vision.")
    parser.add_argument("--landmark-model", type=Path, default=None)
    parser.add_argument("--landmark-test", type=Path, nargs="+", default=None)
    parser.add_argument("--vision-model", type=Path, default=None)
    parser.add_argument("--vision-manifest", type=Path, default=None)
    parser.add_argument("--image-size", type=int, default=128)
    parser.add_argument(
        "--out",
        type=Path,
        default=Path("artifacts/benchmark_report.json"),
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    args = _parse_args(argv)
    run_benchmark(
        landmark_model_path=args.landmark_model,
        landmark_test_paths=args.landmark_test,
        vision_model_path=args.vision_model,
        vision_manifest_path=args.vision_manifest,
        image_size=args.image_size,
        report_out=args.out,
    )


if __name__ == "__main__":
    main()
