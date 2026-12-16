from __future__ import annotations

import json
from pathlib import Path

from scripts.evaluate_landmarks import compute_classification_metrics
from src.preprocess import load_json_datasets, prepare_dataset


def test_prepare_and_evaluate_metrics(tmp_path: Path) -> None:
    sample_lm = [0.1 * i for i in range(63)]
    data = [
        {"label": "1", "landmarks": sample_lm},
        {"label": "2", "landmarks": sample_lm},
        {"label": "none", "landmarks": sample_lm},
    ]
    path = tmp_path / "sample.json"
    path.write_text(json.dumps(data), encoding="utf-8")

    loaded = load_json_datasets([path])
    x, y_true, label_map = prepare_dataset(loaded)
    class_names = [label_map[i] for i in sorted(label_map.keys(), key=int)]

    assert x.shape == (3, 63)
    metrics = compute_classification_metrics(
        y_true=y_true, y_pred=y_true, class_names=class_names
    )
    assert metrics["accuracy"] == 1.0
    assert metrics["total_samples"] == 3
