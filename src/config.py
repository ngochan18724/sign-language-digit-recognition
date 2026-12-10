from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
MODELS_DIR = BASE_DIR / "models"
MODEL_PATH = MODELS_DIR / "mymodel.h5"

IMG_SIZE = (224, 224)
CONFIDENCE_THRESHOLD = 0.85

DEFAULT_GESTURE_NAMES = {
    0: "1",
    1: "2",
    2: "3",
    3: "4",
    4: "5",
    5: "6",
    6: "7",
    7: "8",
    8: "9",
    9: "10",
}
