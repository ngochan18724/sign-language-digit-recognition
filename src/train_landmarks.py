from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np


def _load_json_datasets(paths: list[Path]) -> list[dict[str, Any]]:
    """Load and merge samples from one or more JSON dataset files."""
    merged: list[dict[str, Any]] = []
    for path in paths:
        if not path.exists():
            raise FileNotFoundError(f"Dataset file not found: {path}")
        with path.open("r", encoding="utf-8") as f:
            payload = json.load(f)

        if isinstance(payload, list):
            merged.extend(payload)
        elif isinstance(payload, dict) and isinstance(payload.get("samples"), list):
            merged.extend(payload["samples"])
        else:
            raise ValueError(f"Unsupported dataset format in {path}")
    return merged


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Train two-stage landmark MLP for sign language digit recognition."
    )
    parser.add_argument(
        "--data",
        type=Path,
        nargs="+",
        required=True,
        help="One or more paths to JSON landmark dataset files.",
    )
    parser.add_argument(
        "--out",
        "--model-out",
        dest="out_path",
        type=Path,
        default=Path("artifacts/digits_mlp.keras"),
        help="Output path for the trained Keras model.",
    )
    parser.add_argument(
        "--labels-out",
        type=Path,
        default=None,
        help="Optional path to save class label ordering JSON (defaults next to model).",
    )
    parser.add_argument(
        "--mirror-prob",
        type=float,
        default=0.5,
        help="Probability of horizontal x-axis mirroring during augmentation (0.0 to 1.0).",
    )
    parser.add_argument(
        "--jitter-std",
        type=float,
        default=0.008,
        help="Gaussian noise standard deviation for landmark augmentation.",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=32,
        help="Mini-batch size for training and fine-tuning.",
    )
    parser.add_argument(
        "--epochs-group",
        type=int,
        default=35,
        help="Epochs per confused-digit specialist group.",
    )
    parser.add_argument(
        "--epochs-joint",
        type=int,
        default=60,
        help="Epochs for joint full-class training.",
    )
    parser.add_argument(
        "--epochs-finetune",
        type=int,
        default=30,
        help="Epochs for augmented fine-tuning.",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed for augmentation and weight initialization.",
    )
    return parser.parse_args(argv)
