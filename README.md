# sign-language-digit-recognition
# Sign Language Digit Recognition (1–10)

Ứng dụng nhận diện ký hiệu bàn tay tương ứng các chữ số từ **1 đến 10**, triển khai chạy trực tiếp trên trình duyệt qua **GitHub Pages** bằng **TensorFlow.js** (mở webcam của thiết bị người dùng, không cần chạy ứng dụng trên máy tính) và kiểm tra mã nguồn tự động bằng **GitHub Actions**.

## Live Demo (GitHub Pages)

Sau khi bật GitHub Pages cho nhánh `main` và đặt file mô hình TensorFlow.js (`model.json` + các file `.bin`) vào thư mục `web/model/`, truy cập:

- `https://ngochan18724.github.io/sign-language-digit-recognitio/web/`

> Lưu ý: Trình duyệt yêu cầu kết nối **HTTPS** và quyền **Camera** để mở webcam. Dữ liệu hình ảnh được xử lý cục bộ trên trình duyệt của người dùng.

## Cấu trúc dự án

- `web/index.html`: Giao diện web mở webcam, cắt vùng ROI và suy luận thời gian thực bằng TensorFlow.js.
- `web/model/`: Chứa `model.json` và các file trọng số `.bin` phục vụ trình duyệt.
- `src/`: Các module cấu hình (`config.py`), tiền xử lý ảnh (`preprocess.py`) và xây dựng mô hình (`model.py`).
- `tests/`: Unit test kiểm thử tiền xử lý và luồng mô hình trên CI.
- `.github/workflows/ci.yml`: Pipeline tự động chạy `ruff` (lint/format) và `pytest` trên GitHub.

## Cách cập nhật trực tiếp trên GitHub

1. **Cập nhật mô hình web**: Upload `model.json` và toàn bộ file `.bin` vào thư mục `web/model/` qua giao diện **Add file -> Upload files** trên GitHub.
2. **Sửa giao diện hoặc code**: Chỉnh sửa trực tiếp trên trình duyệt GitHub và commit lên nhánh `main`.
3. **Bật GitHub Pages**: Vào **Settings -> Pages**, chọn **Deploy from a branch**, branch **`main`**, folder **`/ (root)**, rồi lưu.
