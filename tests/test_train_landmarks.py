from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from src.config import TwoStageTrainingConfig
from src.landmarks import mirror_landmarks_63, normalize_landmarks_63
from src.preprocess import load_json_datasets, prepare_dataset
from src.train_landmarks import train_specialist_groups, train_two_stage_and_finetune


def _fake_landmarks(seed_offset: float = 0.0) -> list[float]:
    pts = np.zeros((21, 3), dtype=np.float32)
    pts[:, 0] = np.linspace(0.2 + seed_offset, 0.8 + seed_offset, 21)
    pts[:, 1] = np.linspace(0.3, 0.7, 21)
    pts[:, 2] = np.linspace(-0.05, 0.05, 21)
    return pts.reshape(63).tolist()


def test_normalize_and_mirror_63() -> None:
    raw = _fake_landmarks()
    normed = normalize_landmarks_63(raw)
    mirrored = mirror_landmarks_63(normed)

    assert normed.shape == (63,)
    assert mirrored.shape == (63,)
    assert np.allclose(mirrored[0::3], -normed[0::3], atol=1e-6)
    assert np.allclose(mirrored[1::3], normed[1::3], atol=1e-6)


def test_load_json_datasets_invalid_type_raises_type_error(tmp_path: Path) -> None:
    bad_file = tmp_path / "bad.json"
    bad_file.write_text(json.dumps({"not_samples": 123}), encoding="utf-8")

    with pytest.raises(TypeError, match="Unsupported dataset format"):
        load_json_datasets([bad_file])


def test_two_stage_training_smoke(tmp_path: Path) -> None:
    samples = []
    for idx, lbl in enumerate(["0", "1", "8", "9", "none"]):
        for rep in range(6):
            samples.append(
                {
                    "label": lbl,
                    "landmarks": _fake_landmarks(seed_offset=0.02 * (idx + 1) + 0.003 * rep),
                }
            )

    ds_path = tmp_path / "mini_landmarks.json"
    ds_path.write_text(json.dumps(samples), encoding="utf-8")

    raw = load_json_datasets([ds_path])
    x_data, y_indices, label_map = prepare_dataset(raw)
    cfg = TwoStageTrainingConfig(
        epochs_group=2,
        epochs_joint=2,
        epochs_finetune=2,
        batch_size=8,
        seed=7,
    )

    spec = train_specialist_groups(x_data, y_indices, label_map, cfg)
    model, histories = train_two_stage_and_finetune(
        x_data=x_data,
        y_indices=y_indices,
        label_map=label_map,
        specialist_models=spec,
        cfg=cfg,
    )

    preds = model.predict(x_data[:4], verbose=0)
    assert preds.shape == (4, len(label_map))
    assert "joint" in histories and "finetune" in histories
