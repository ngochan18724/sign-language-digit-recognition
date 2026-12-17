from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from tensorflow import keras

from src.config import PathConfig, RoiConfig
from src.metrics import (
    compute_classification_metrics,
    format_comparison_table,
    measure_model_inference,
)
from src.preprocess import load_json_datasets, prepare_dataset
from src.train_vision import load_roi_records


def run_benchmark(
    landmark_model_path: Path | None,
    landmark_test_paths: list[Path] | None,
    vision_model_path: Path | None,
    vision_manifest_path: Path | None,
    image_size: int = 128,
    report_out: Path | None = None,
) -> dict[str, Any]:
    """Evaluate and compare Landmark MLP vs. Computer Vision ROI models side by side."""
    results: dict[str, Any] = {}

    if landmark_model_path and landmark_test_paths:
        raw = load_json_datasets(landmark_test_paths)
        x_lm, y_lm, label_map = prepare_dataset(raw)
        class_names = [label_map[i] for i in sorted(label_map.keys(), key=int)]
        lm_model = keras.models.load_model(landmark_model_path)
        y_pred_lm, ms_lm, params_lm, mb_lm = measure_model_inference(lm_model, x_lm)
        metrics_lm = compute_classification_metrics(y_lm, y_pred_lm, class_names)
        metrics_lm["modality"] = "hand_landmarks_63d_mlp"
        metrics_lm["classes"] = class_names
        metrics_lm["latency_ms_per_sample"] = ms_lm
        metrics_lm["total_params"] = params_lm
        metrics_lm["weights_size_mb"] = mb_lm
        results["landmark_mlp"] = metrics_lm

    if vision_model_path and vision_manifest_path:
        roi_cfg = RoiConfig(image_size=image_size)
        x_img, y_img, v_map = load_roi_records(vision_manifest_path, roi_cfg=roi_cfg)
        v_names = [v_map[i] for i in sorted(v_map.keys(), key=int)]
        v_model = keras.models.load_model(vision_model_path)
        y_pred_v, ms_v, params_v, mb_v = measure_model_inference(v_model, x_img)
        metrics_v = compute_classification_metrics(y_img, y_pred_v, v_names)
        metrics_v["modality"] = "hand_roi_rgb_mobilenetv2"
        metrics_v["classes"] = v_names
        metrics_v["latency_ms_per_sample"] = ms_v
        metrics_v["total_params"] = params_v
        metrics_v["weights_size_mb"] = mb_v
        results["vision_roi"] = metrics_v

    if "landmark_mlp" in results and "vision_roi" in results:
        lm = results["landmark_mlp"]
        vr = results["vision_roi"]
        results["comparison_delta"] = {
            "accuracy_diff_vision_minus_landmark": round(
                float(vr["accuracy"]) - float(lm["accuracy"]), 4
            ),
            "macro_f1_diff_vision_minus_landmark": round(
                float(vr["macro_f1"]) - float(lm["macro_f1"]), 4
            ),
            "latency_ratio_vision_over_landmark": round(
                float(vr["latency_ms_per_sample"]) / max(float(lm["latency_ms_per_sample"]), 1e-6),
                2,
            ),
            "size_ratio_vision_over_landmark": round(
                float(vr["weights_size_mb"]) / max(float(lm["weights_size_mb"]), 1e-6),
                2,
            ),
        }

    table_metrics = {k: v for k, v in results.items() if isinstance(v, dict) and "accuracy" in v}
    if table_metrics:
        print(format_comparison_table(table_metrics))

    if report_out is not None:
        report_out.parent.mkdir(parents=True, exist_ok=True)
        with report_out.open("w", encoding="utf-8") as f:
            json.dump(results, f, indent=2, ensure_ascii=False)
        print(f"\nSaved benchmark report to {report_out}")

    return results


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    defaults = PathConfig()
    parser = argparse.ArgumentParser(description="Benchmark Landmark MLP vs. Direct ROI Vision.")
    parser.add_argument("--landmark-model", type=Path, default=None)
    parser.add_argument("--landmark-test", type=Path, nargs="+", default=None)
    parser.add_argument("--vision-model", type=Path, default=None)
    parser.add_argument("--vision-manifest", type=Path, default=None)
    parser.add_argument("--image-size", type=int, default=128)
    parser.add_argument("--out", type=Path, default=defaults.default_benchmark_path)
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
