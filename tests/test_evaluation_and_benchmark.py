from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from PIL import Image

from scripts.benchmark_models import run_benchmark
from src.landmark_model import build_landmark_classifier
from src.metrics import compute_classification_metrics, format_comparison_table
from src.preprocess import load_json_datasets, prepare_dataset
from src.train_vision import (
    VisionTrainingConfig,
    build_roi_classifier,
    train_vision_model,
)


def test_compute_classification_metrics_per_class_and_macro() -> None:
    y_true = np.array([0, 0, 1, 2])
    y_pred = np.array([0, 1, 1, 2])
    metrics = compute_classification_metrics(y_true, y_pred, class_names=["0", "1", "2"])

    assert metrics["total_samples"] == 4
    assert metrics["accuracy"] == 0.75
    assert metrics["per_class"]["0"]["recall"] == 0.5
    assert metrics["per_class"]["2"]["f1"] == 1.0
    assert len(metrics["confusion_matrix"]) == 3


def test_benchmark_landmark_and_vision_models(tmp_path: Path) -> None:
    lm_samples = []
    for lbl in ["0", "1", "none"]:
        for i in range(4):
            vec = (
                np.arange(63, dtype=np.float32) + float(i) * 0.01 + int(lbl.isdigit()) * 0.2
            ).tolist()
            lm_samples.append({"label": lbl, "landmarks": vec})

    lm_path = tmp_path / "lm_test.json"
    lm_path.write_text(json.dumps(lm_samples), encoding="utf-8")

    raw = load_json_datasets([lm_path])
    _x_lm, _y_lm, lm_map = prepare_dataset(raw)
    lm_model = build_landmark_classifier(
        input_dim=63,
        num_classes=len(lm_map),
        hidden_units=(16, 8),
        dropout_rate=0.0,
    )
    lm_model_path = tmp_path / "lm.keras"
    lm_model.save(lm_model_path)

    manifest_items = []
    pts = np.zeros((21, 3), dtype=np.float32)
    pts[:, 0] = np.linspace(0.25, 0.75, 21)
    pts[:, 1] = np.linspace(0.25, 0.75, 21)
    for idx, lbl in enumerate(["0", "1", "none"]):
        img_file = tmp_path / f"hand_{idx}.png"
        arr = np.full((96, 96, 3), 40 * (idx + 1), dtype=np.uint8)
        Image.fromarray(arr, mode="RGB").save(img_file)
        manifest_items.append(
            {
                "image_path": img_file.name,
                "landmarks": pts.reshape(63).tolist(),
                "label": lbl,
            }
        )

    manifest_path = tmp_path / "manifest.json"
    manifest_path.write_text(json.dumps({"samples": manifest_items}), encoding="utf-8")

    v_model = build_roi_classifier(num_classes=3, image_size=64, dropout_rate=0.0)
    v_model.compile(optimizer="adam", loss="sparse_categorical_crossentropy")
    v_model_path = tmp_path / "vision.keras"
    v_model.save(v_model_path)

    report_path = tmp_path / "bench.json"
    results = run_benchmark(
        landmark_model_path=lm_model_path,
        landmark_test_paths=[lm_path],
        vision_model_path=v_model_path,
        vision_manifest_path=manifest_path,
        image_size=64,
        report_out=report_path,
    )

    assert "landmark_mlp" in results
    assert "vision_roi" in results
    assert "comparison_delta" in results
    assert report_path.exists()

    table_str = format_comparison_table(
        {
            "landmark_mlp": results["landmark_mlp"],
            "vision_roi": results["vision_roi"],
        }
    )
    assert "landmark_mlp" in table_str and "vision_roi" in table_str
    _ = VisionTrainingConfig(image_size=64, epochs=1, batch_size=2)
    _ = train_vision_model
