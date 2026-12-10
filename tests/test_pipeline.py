from pathlib import Path

import numpy as np

from src.config import DEFAULT_GESTURE_NAMES, IMG_SIZE
from src.model import build_classifier
from src.preprocess import extract_roi, preprocess_frame_for_model


def test_preprocess_and_roi():
    frame = np.random.randint(0, 255, size=(480, 640, 3), dtype=np.uint8)
    roi, box = extract_roi(frame)
    assert roi.size > 0
    assert len(box) == 4

    tensor = preprocess_frame_for_model(roi, use_otsu=False, img_size=IMG_SIZE)
    assert tensor.shape == (1, IMG_SIZE[0], IMG_SIZE[1], 3)
    assert tensor.dtype == np.float32
    assert 0.0 <= float(tensor.min()) and float(tensor.max()) <= 1.0


def test_model_save_load_and_predict(tmp_path: Path):
    model = build_classifier(
        num_classes=len(DEFAULT_GESTURE_NAMES),
        img_size=IMG_SIZE,
        use_pretrained_weights=False,
    )
    model_file = tmp_path / "model.keras"
    model.save(model_file)

    sample = np.full((240, 320, 3), 127, dtype=np.uint8)
    x = preprocess_frame_for_model(sample, img_size=IMG_SIZE)
    probs = model.predict(x, verbose=0)[0]
    assert probs.shape == (len(DEFAULT_GESTURE_NAMES),)
    assert np.isclose(np.sum(probs), 1.0, atol=1e-4)
