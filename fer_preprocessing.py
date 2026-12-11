"""
fer_preprocessing.py
---------------------
Module tiền xử lý DÙNG CHUNG cho cả train_fer.py và run_webcam.py.

Lý do tách riêng file này: tiền xử lý lúc train và lúc dự đoán thực tế (webcam) BẮT BUỘC
phải giống hệt nhau. Nếu viết trùng lặp ở 2 nơi, dễ bị lệch nhau và khiến model dự đoán
gần như ngẫu nhiên khi chạy webcam dù test-accuracy vẫn tốt. Import chung 1 module này
ở cả 2 file đảm bảo điều đó không xảy ra.

Pipeline chuẩn (bám theo tài liệu đề tài):
    1. Face Detection (Haar Cascade Frontal Face, có sẵn trong OpenCV — không cần cài
       thêm thư viện gì khác) + mở rộng biên (padding ~20%)
    2. Chuyển xám -> CLAHE (cân bằng histogram thích nghi) -> Resize 48x48 -> Chuẩn hóa [0,1]
    3. Data Augmentation (chỉ áp dụng lúc train, xem train_fer.py)
"""

import numpy as np
import cv2

# ----------------------------------------------------------------------------
# Cấu hình chung
# ----------------------------------------------------------------------------
IMG_SIZE = 48  # FER-2013 gốc là ảnh xám 48x48
CLASS_NAMES = ["angry", "disgust", "fear", "happy", "sad", "surprise", "neutral"]

FACE_PADDING_RATIO = 0.20  # mở rộng thêm ~20% mỗi cạnh quanh khung Haar Cascade

# Haar Cascade Frontal Face (Bước 1 của pipeline chuẩn) - có sẵn trong OpenCV
face_cascade = cv2.CascadeClassifier(
    cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
)

# CLAHE - cân bằng histogram thích nghi (Bước 2)
clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))


# ----------------------------------------------------------------------------
# Bước 1: Face Detection + padding
# ----------------------------------------------------------------------------
def expand_box(x, y, w, h, img_shape, ratio=FACE_PADDING_RATIO):
    """Mở rộng khung bounding box (x, y, w, h) thêm `ratio` mỗi cạnh, giới hạn trong ảnh."""
    pad_w, pad_h = int(w * ratio), int(h * ratio)
    x0 = max(0, x - pad_w)
    y0 = max(0, y - pad_h)
    x1 = min(img_shape[1], x + w + pad_w)
    y1 = min(img_shape[0], y + h + pad_h)
    return x0, y0, x1, y1


def detect_faces(gray_image, padding_ratio=FACE_PADDING_RATIO):
    """Phát hiện khuôn mặt bằng Haar Cascade, trả về danh sách box đã mở rộng (padding).

    Trả về list các tuple (x0, y0, x1, y1) — toạ độ đã padding, dùng để CẢ crop ROI
    lẫn vẽ khung hiển thị, đảm bảo nhất quán.
    """
    faces = face_cascade.detectMultiScale(
        gray_image, scaleFactor=1.1, minNeighbors=5, minSize=(30, 30)
    )
    return [expand_box(x, y, w, h, gray_image.shape, padding_ratio) for (x, y, w, h) in faces]


def detect_face_roi(image_bgr_or_gray, return_all=False, padding_ratio=FACE_PADDING_RATIO):
    """Phát hiện khuôn mặt + trả về (các) ROI đã cắt (có padding).

    - Tự chuyển ảnh màu (BGR) sang grayscale nếu cần.
    - Nếu không phát hiện được khuôn mặt (ảnh cắt sẵn quá khít, độ phân giải thấp...),
      dùng fallback là nguyên ảnh — đúng hạn chế đã biết của Haar Cascade.
    """
    if image_bgr_or_gray.ndim == 3:
        gray = cv2.cvtColor(image_bgr_or_gray, cv2.COLOR_BGR2GRAY)
    else:
        gray = image_bgr_or_gray

    boxes = detect_faces(gray, padding_ratio=padding_ratio)

    if not boxes:
        return [gray] if return_all else gray

    rois = [gray[y0:y1, x0:x1] for (x0, y0, x1, y1) in boxes]
    return rois if return_all else rois[0]


# ----------------------------------------------------------------------------
# Bước 2: CLAHE + Resize + Chuẩn hóa
# ----------------------------------------------------------------------------
def apply_clahe(img_gray_uint8):
    """Cân bằng histogram thích nghi (CLAHE) để giảm chênh lệch ánh sáng/tương phản."""
    return clahe.apply(img_gray_uint8.astype("uint8"))


def preprocess_face(roi_gray, img_size=IMG_SIZE):
    """Resize ROI -> CLAHE -> chuẩn hóa pixel về [0, 1].

    Thứ tự PHẢI khớp với `clahe_preprocessing_function` (dùng trong ImageDataGenerator
    lúc train): resize -> CLAHE -> rescale /255.
    """
    roi_resized = cv2.resize(roi_gray, (img_size, img_size))
    roi_eq = apply_clahe(roi_resized)
    roi_normalized = roi_eq.astype("float32") / 255.0
    return roi_normalized


def validate_preprocessed_face(face, img_size=IMG_SIZE, warn=True):
    """Kiểm tra mềm tensor đầu vào CNN; chỉ cảnh báo, không làm dừng chương trình."""
    arr = np.asarray(face)
    issues = []
    if arr.shape != (img_size, img_size, 1):
        issues.append(f"shape={arr.shape}, expected={(img_size, img_size, 1)}")
    if arr.dtype != np.float32:
        issues.append(f"dtype={arr.dtype}, expected=float32")
    if arr.size and (not np.isfinite(arr).all() or arr.min() < -1e-6 or arr.max() > 1.0 + 1e-6):
        issues.append(f"range=[{np.nanmin(arr):.4f}, {np.nanmax(arr):.4f}], expected=[0, 1]")
    if issues and warn:
        print("CẢNH BÁO preprocessing: " + "; ".join(issues))
    return not issues


def preprocess_pipeline(image_bgr_or_gray, img_size=IMG_SIZE, padding_ratio=FACE_PADDING_RATIO):
    """Pipeline tiền xử lý đầy đủ: Face Detection (+padding) -> CLAHE/Resize -> Chuẩn hóa."""
    roi_gray = detect_face_roi(image_bgr_or_gray, padding_ratio=padding_ratio)
    return preprocess_face(roi_gray, img_size=img_size)


def clahe_preprocessing_function(img_array):
    """Hàm dùng làm `preprocessing_function` cho ImageDataGenerator lúc train.

    Keras gọi hàm này SAU khi ảnh đã được load + resize về target_size, và TRƯỚC khi
    áp dụng `rescale` — nên ở đây ảnh vẫn ở thang giá trị gốc [0, 255] (uint8), đúng
    định dạng CLAHE cần.
    """
    img_uint8 = img_array.astype("uint8").squeeze(-1)  # (H, W, 1) -> (H, W)
    img_eq = apply_clahe(img_uint8)
    return np.expand_dims(img_eq, axis=-1).astype("float32")
