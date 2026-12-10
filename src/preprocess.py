import cv2
import numpy as np

from src.config import IMG_SIZE


def preprocess_frame_for_model(
    bgr_image: np.ndarray,
    use_otsu: bool = False,
    img_size: tuple[int, int] = IMG_SIZE,
) -> np.ndarray:
    """Chuẩn hóa ảnh BGR sang tensor (1, H, W, 3) trong khoảng [0.0, 1.0]."""
    if bgr_image is None or bgr_image.size == 0:
        raise ValueError("Ảnh đầu vào rỗng hoặc không hợp lệ.")

    resized = cv2.resize(bgr_image, img_size, interpolation=cv2.INTER_AREA)

    if use_otsu:
        gray = cv2.cvtColor(resized, cv2.COLOR_BGR2GRAY)
        blurred = cv2.GaussianBlur(gray, (5, 5), 0)
        _, thresh = cv2.threshold(
            blurred, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU
        )
        rgb = cv2.cvtColor(thresh, cv2.COLOR_GRAY2RGB)
    else:
        rgb = cv2.cvtColor(resized, cv2.COLOR_BGR2RGB)

    normalized = rgb.astype(np.float32) / 255.0
    return np.expand_dims(normalized, axis=0)


def extract_roi(frame: np.ndarray) -> tuple[np.ndarray, tuple[int, int, int, int]]:
    """Cắt vùng ROI bên phải màn hình để người dùng đưa tay vào nhận diện."""
    h, w, _ = frame.shape
    x1, y1 = int(0.5 * w), int(0.1 * h)
    x2, y2 = int(0.95 * w), int(0.85 * h)
    roi = frame[y1:y2, x1:x2]
    return roi, (x1, y1, x2, y2)
