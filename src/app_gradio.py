from pathlib import Path
import cv2
import gradio as gr
import numpy as np
import tensorflow as tf

from src.config import CONFIDENCE_THRESHOLD, DEFAULT_GESTURE_NAMES, MODEL_PATH
from src.preprocess import extract_roi, preprocess_frame_for_model

_MODEL: tf.keras.Model | None = None


def get_model(model_path: Path = MODEL_PATH) -> tf.keras.Model:
    global _MODEL
    if _MODEL is None:
        if not model_path.exists():
            raise FileNotFoundError(
                f"Không tìm thấy file mô hình tại '{model_path}'. Hãy upload file model vào thư mục models/."
            )
        _MODEL = tf.keras.models.load_model(model_path, compile=False)
    return _MODEL


def predict_from_web(
    rgb_image: np.ndarray | None,
    use_otsu: bool = False,
    threshold: float = CONFIDENCE_THRESHOLD,
) -> tuple[np.ndarray | None, dict[str, float], str]:
    if rgb_image is None:
        return None, {}, "Hãy bật webcam hoặc tải ảnh lên để bắt đầu nhận diện."

    model = get_model()
    bgr = cv2.cvtColor(rgb_image, cv2.COLOR_RGB2BGR)
    bgr = cv2.flip(bgr, 1)
    roi, (x1, y1, x2, y2) = extract_roi(bgr)

    x = preprocess_frame_for_model(roi, use_otsu=use_otsu)
    probs = model.predict(x, verbose=0)[0]

    score_dict = {
        DEFAULT_GESTURE_NAMES.get(i, str(i)): float(probs[i])
        for i in range(len(probs))
    }
    best_idx = int(np.argmax(probs))
    best_conf = float(probs[best_idx])
    best_label = DEFAULT_GESTURE_NAMES.get(best_idx, str(best_idx))

    annotated_bgr = bgr.copy()
    cv2.rectangle(annotated_bgr, (x1, y1), (x2, y2), (0, 220, 0), 2)
    annotated_rgb = cv2.cvtColor(annotated_bgr, cv2.COLOR_BGR2RGB)

    if best_conf >= threshold:
        summary = f"Dự đoán: Số {best_label} (Độ tin cậy: {best_conf * 100:.1f}%)"
    else:
        summary = f"Độ tin cậy cao nhất ({best_conf * 100:.1f}%) chưa đạt ngưỡng {threshold * 100:.0f}%."

    return annotated_rgb, score_dict, summary


def build_demo() -> gr.Blocks:
    with gr.Blocks(title="Sign Language Digit Recognition") as demo:
        gr.Markdown("# Nhận diện ký hiệu số (1–10) qua Webcam")
        gr.Markdown("Mở webcam trực tiếp trên trình duyệt để kiểm thử nhận diện.")

        with gr.Row():
            with gr.Column():
                img_input = gr.Image(
                    sources=["webcam", "upload"],
                    streaming=True,
                    label="Webcam trình duyệt",
                )
                use_otsu = gr.Checkbox(label="Dùng Otsu threshold", value=False)
                threshold = gr.Slider(
                    minimum=0.1,
                    maximum=0.99,
                    step=0.01,
                    value=CONFIDENCE_THRESHOLD,
                    label="Ngưỡng tin cậy",
                )
                btn = gr.Button("Nhận diện", variant="primary")

            with gr.Column():
                img_output = gr.Image(label="Vùng ROI")
                label_output = gr.Label(num_top_classes=5, label="Xác suất")
                text_output = gr.Textbox(label="Kết quả", interactive=False)

        img_input.stream(
            fn=predict_from_web,
            inputs=[img_input, use_otsu, threshold],
            outputs=[img_output, label_output, text_output],
        )
        btn.click(
            fn=predict_from_web,
            inputs=[img_input, use_otsu, threshold],
            outputs=[img_output, label_output, text_output],
        )

    return demo


if __name__ == "__main__":
    build_demo().launch()
