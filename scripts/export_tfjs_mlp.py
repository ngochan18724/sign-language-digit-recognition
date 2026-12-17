from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path
from typing import Any

from tensorflow import keras

from src.config import PathConfig


def _load_labels_list(labels_path: Path | None, num_classes: int) -> list[str]:
    if labels_path and labels_path.exists():
        with labels_path.open("r", encoding="utf-8") as f:
            raw: Any = json.load(f)
        if isinstance(raw, list):
            return [str(x) for x in raw]
        if isinstance(raw, dict):
            pairs = sorted(raw.items(), key=lambda kv: int(kv[0]))
            return [str(v) for _, v in pairs]
    return [str(i) for i in range(num_classes)]


def export_to_tfjs(
    model_path: Path,
    out_dir: Path,
    labels_path: Path | None = None,
) -> Path:
    """Export Keras model to TensorFlow.js format and write labels.json alongside model.json."""
    if not model_path.exists():
        msg = f"Keras model not found: {model_path}"
        raise FileNotFoundError(msg)

    model = keras.models.load_model(model_path)
    out_dir.mkdir(parents=True, exist_ok=True)

    try:
        import tensorflowjs as tfjs  # type: ignore[import-not-found]
    except ImportError as exc:
        msg = "tensorflowjs package is required to export TF.js models. Install `tensorflowjs`."
        raise ImportError(msg) from exc

    tfjs.converters.save_keras_model(model, str(out_dir))

    inferred_labels_src = labels_path or model_path.with_name("labels.json")
    dst_labels = out_dir / "labels.json"
    if inferred_labels_src.exists():
        shutil.copyfile(inferred_labels_src, dst_labels)
    else:
        num_classes = int(model.output_shape[-1])
        fallback_labels = _load_labels_list(None, num_classes=num_classes)
        with dst_labels.open("w", encoding="utf-8") as f:
            json.dump(fallback_labels, f, indent=2, ensure_ascii=False)

    return out_dir


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    defaults = PathConfig()
    parser = argparse.ArgumentParser(description="Export Keras MLP model to TensorFlow.js.")
    parser.add_argument("--model", type=Path, required=True, help="Input .keras model path.")
    parser.add_argument(
        "--out",
        type=Path,
        default=defaults.web_model_dir,
        help="Output directory for TF.js model artifacts.",
    )
    parser.add_argument(
        "--labels",
        type=Path,
        default=None,
        help="Optional labels.json path to copy into output directory.",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    args = _parse_args(argv)
    exported = export_to_tfjs(model_path=args.model, out_dir=args.out, labels_path=args.labels)
    print(f"Exported TF.js model and labels.json to {exported}")


if __name__ == "__main__":
    main()
