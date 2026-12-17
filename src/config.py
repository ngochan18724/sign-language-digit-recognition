from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

DEFAULT_LABELS: tuple[str, ...] = (
    "0",
    "1",
    "2",
    "3",
    "4",
    "5",
    "6",
    "7",
    "8",
    "9",
    "none",
)

CONFUSED_GROUPS: tuple[tuple[str, ...], ...] = (
    ("8", "9", "none"),
    ("3", "6", "9", "none"),
)


@dataclass(frozen=True)
class PathConfig:
    project_root: Path = Path(".")
    data_dir: Path = Path("data")
    artifacts_dir: Path = Path("artifacts")
    web_model_dir: Path = Path("web/model")
    default_model_path: Path = Path("artifacts/digits_mlp.keras")
    default_vision_model_path: Path = Path("artifacts/vision_roi.keras")
    default_labels_path: Path = Path("artifacts/labels.json")
    default_report_path: Path = Path("artifacts/test_eval_report.json")
    default_benchmark_path: Path = Path("artifacts/benchmark_report.json")


@dataclass
class TwoStageTrainingConfig:
    epochs_group: int = 35
    epochs_joint: int = 60
    epochs_finetune: int = 30
    batch_size: int = 32
    lr_group: float = 1e-3
    lr_joint: float = 1e-3
    lr_finetune: float = 2e-4
    hard_digit_boost: float = 1.5
    max_weight_ratio: float = 3.0
    jitter_std: float = 0.008
    mirror_prob: float = 0.5
    seed: int = 42


@dataclass(frozen=True)
class RoiConfig:
    image_size: int = 128
    margin_ratio: float = 0.25
    min_box_px: int = 24
