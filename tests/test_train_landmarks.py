"""Unit tests for landmark dataset loading, initial training, and continued training."""

import json
from pathlib import Path

import numpy as np

from src.landmarks import NUM_HAND_LANDMARKS, normalize_landmarks
from src.train_landmarks import (
    continue_training_model,
    load_landmark_dataset,
    train_initial_model,
)


def _write_sample_json(path: Path, samples_per_class: int = 6, seed: int = 7) -> None:
    rng = np.random.default_rng(seed)
    items: list[dict[str, object]] = []
    for digit in ("0", "1", "2"):
        offset = float(digit) * 2.0
        for _ in range(samples_per_class):
            raw = rng.normal(loc=offset, scale=0.25, size=(NUM_HAND_LANDMARKS, 3)).astype(
                np.float32
            )
            vec = normalize_landmarks(raw).tolist()
            items.append({"label": digit, "features": vec})

    payload = {
        "version": 1,
        "feature_dim": NUM_HAND_LANDMARKS * 3,
        "total_samples": len(items),
        "samples": items,
    }
    path.write_text(json.dumps(payload), encoding="utf-8")


def test_load_and_train_then_continue(tmp_path: Path) -> None:
    initial_json = tmp_path / "digits_init.json"
    extra_json = tmp_path / "digits_extra.json"
    model_file = tmp_path / "digits_mlp.keras"

    _write_sample_json(initial_json, samples_per_class=6, seed=10)
    _write_sample_json(extra_json, samples_per_class=4, seed=20)

    x_loaded, y_loaded, label_map = load_landmark_dataset(initial_json)
    assert x_loaded.shape == (18, NUM_HAND_LANDMARKS * 3)
    assert y_loaded.shape == (18,)
    assert label_map == {"0": 0, "1": 1, "2": 2}

    _, _, init_hist = train_initial_model(
        json_path=initial_json,
        output_model_path=model_file,
        epochs=2,
        batch_size=6,
    )
    assert model_file.is_file()
    assert model_file.with_suffix(".labels.json").is_file()
    assert len(init_hist["accuracy"]) == 2

    _, cont_hist = continue_training_model(
        model_path=model_file,
        json_path=extra_json,
        epochs=2,
        batch_size=6,
        learning_rate=1e-4,
    )
    assert len(cont_hist["accuracy"]) == 2
