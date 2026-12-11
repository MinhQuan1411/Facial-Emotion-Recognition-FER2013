"""
run_webcam.py
--------------
Script nhận diện cảm xúc khuôn mặt thời gian thực bằng webcam (hoặc trên 1 ảnh tĩnh),
dùng mô hình đã huấn luyện từ train_fer.py.

Cách chạy:
    python run_webcam.py                       # chạy webcam thời gian thực
    python run_webcam.py --image duong_dan.jpg # dự đoán trên 1 ảnh tĩnh (không cần webcam)
    python run_webcam.py --model fer_model.keras   # chỉ định file model khác (mặc định: best_fer_model.keras)

Nhấn phím 'q' để thoát cửa sổ webcam.

QUAN TRỌNG: script này import fer_preprocessing.py (dùng chung với train_fer.py) để đảm bảo
tiền xử lý lúc dự đoán thực tế GIỐNG HỆT lúc huấn luyện (Face Detection + padding -> CLAHE ->
resize -> chuẩn hóa). Đừng tự viết lại logic tiền xử lý riêng ở đây — nếu 2 nơi lệch nhau,
model sẽ dự đoán gần như ngẫu nhiên (đã từng gặp: confidence ~14.5%, xấp xỉ 1/7).
"""

import argparse
import json
import os
import tempfile
import time
import zipfile
from collections import deque

import cv2
import numpy as np
import tensorflow as tf

from fer_preprocessing import (
    IMG_SIZE, CLASS_NAMES, face_cascade, detect_faces, preprocess_face,
    validate_preprocessed_face,
)

CONFIDENCE_THRESHOLD = 0.45
SMOOTHING_WINDOW = 5
EVALUATION_DIR = "evaluation_results"


class EmotionSmoother:
    """Moving average trên vector xác suất của một khuôn mặt chính."""

    def __init__(self, window_size=SMOOTHING_WINDOW):
        self.history = deque(maxlen=window_size)

    def update(self, probabilities):
        self.history.append(np.asarray(probabilities, dtype=np.float32))
        return np.mean(self.history, axis=0)

    def reset(self):
        self.history.clear()


def load_fer_model(model_path):
    print(f"Loading model: {model_path}")
    try:
        model = tf.keras.models.load_model(model_path)
    except TypeError as exc:
        if "quantization_config" not in str(exc):
            raise
        model = _load_model_without_quantization_config(model_path)
    if model.output_shape[-1] != len(CLASS_NAMES):
        raise ValueError(f"Model có {model.output_shape[-1]} outputs, cần {len(CLASS_NAMES)} lớp FER2013")
    print("Model loaded successfully.")
    return model


def _remove_quantization_config(value):
    if isinstance(value, dict):
        value.pop("quantization_config", None)
        for item in value.values():
            _remove_quantization_config(item)
    elif isinstance(value, list):
        for item in value:
            _remove_quantization_config(item)


def _load_model_without_quantization_config(model_path):
    """Load .keras files saved by a newer Keras that added quantization_config metadata."""
    with tempfile.NamedTemporaryFile(suffix=".keras", delete=False) as temp_file:
        temp_path = temp_file.name

    try:
        with zipfile.ZipFile(model_path, "r") as source, zipfile.ZipFile(temp_path, "w") as target:
            for info in source.infolist():
                data = source.read(info.filename)
                if info.filename == "config.json":
                    config = json.loads(data.decode("utf-8"))
                    _remove_quantization_config(config)
                    data = json.dumps(config).encode("utf-8")
                target.writestr(info, data)
        return tf.keras.models.load_model(temp_path)
    finally:
        try:
            os.remove(temp_path)
        except OSError:
            pass


def predict_probabilities(face_roi_gray, model, img_size=IMG_SIZE):
    face = preprocess_face(face_roi_gray, img_size=img_size)
    face = np.expand_dims(face, axis=-1)
    validate_preprocessed_face(face)
    face = np.expand_dims(face, axis=0)
    start = time.perf_counter()
    preds = model.predict(face, verbose=0)[0]
    inference_ms = (time.perf_counter() - start) * 1000.0
    return preds, inference_ms


def predict_emotion(face_roi_gray, model, img_size=IMG_SIZE):
    preds, _ = predict_probabilities(face_roi_gray, model, img_size)
    idx = np.argmax(preds)
    return CLASS_NAMES[idx], float(preds[idx])


def annotate_frame(frame, gray, model):
    """Phát hiện mặt (đã padding), dự đoán cảm xúc, và vẽ khung + nhãn lên frame (in-place)."""
    boxes = detect_faces(gray)
    for (x0, y0, x1, y1) in boxes:
        roi_gray = gray[y0:y1, x0:x1]
        label, confidence = predict_emotion(roi_gray, model)

        cv2.rectangle(frame, (x0, y0), (x1, y1), (0, 255, 0), 2)
        text = f"{label} ({confidence * 100:.1f}%)"
        cv2.putText(frame, text, (x0, max(0, y0 - 10)), cv2.FONT_HERSHEY_SIMPLEX,
                    0.8, (0, 255, 0), 2)
    return frame


def process_camera_frame(frame, model, smoother=None, confidence_threshold=CONFIDENCE_THRESHOLD):
    """Detect the largest face, predict emotion, and return an annotated BGR frame plus metadata."""
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    boxes = detect_faces(gray)
    result = {
        "faces": len(boxes),
        "label": None,
        "confidence": 0.0,
        "inference_ms": 0.0,
        "probabilities": None,
    }

    if not boxes:
        if smoother is not None:
            smoother.reset()
        return frame, result

    x0, y0, x1, y1 = max(boxes, key=lambda b: (b[2] - b[0]) * (b[3] - b[1]))
    probabilities, inference_ms = predict_probabilities(gray[y0:y1, x0:x1], model)
    if smoother is not None:
        probabilities = smoother.update(probabilities)

    idx = int(np.argmax(probabilities))
    confidence = float(probabilities[idx])
    label = CLASS_NAMES[idx] if confidence >= confidence_threshold else "uncertain"

    result.update({
        "label": label,
        "confidence": confidence,
        "inference_ms": float(inference_ms),
        "probabilities": probabilities,
    })

    color = (0, 200, 80) if label != "uncertain" else (0, 180, 255)
    cv2.rectangle(frame, (x0, y0), (x1, y1), color, 2)
    cv2.putText(
        frame,
        f"{label} ({confidence * 100:.1f}%)",
        (x0, max(20, y0 - 10)),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.8,
        color,
        2,
    )
    return frame, result


def _write_webcam_report(stats, scenario=None):
    os.makedirs(EVALUATION_DIR, exist_ok=True)
    filename = f"robustness_{scenario}.txt" if scenario else "webcam_performance.txt"
    path = os.path.join(EVALUATION_DIR, filename)
    lines = ([f"scenario: {scenario}"] if scenario else []) + [
        f"total_frames: {stats['total_frames']}",
        f"average_fps: {stats['average_fps']:.3f}",
        f"average_latency_ms: {stats['average_latency_ms']:.3f}",
        f"average_inference_ms: {stats['average_inference_ms']:.3f}",
        f"minimum_fps: {stats['minimum_fps']:.3f}",
        f"maximum_fps: {stats['maximum_fps']:.3f}",
        f"label_switch_count: {stats['label_switch_count']}",
        f"label_switch_rate: {stats['label_switch_rate']:.3f}%",
        f"average_confidence: {stats['average_confidence']:.4f}",
        f"uncertain_frame_count: {stats['uncertain_frame_count']}",
        f"uncertain_frame_rate: {stats['uncertain_frame_rate']:.3f}%",
    ]
    with open(path, "w", encoding="utf-8") as report_file:
        report_file.write("\n".join(lines) + "\n")
    return path


def run_webcam(model, scenario=None, camera_index=0):
    cap = cv2.VideoCapture(camera_index)
    smoother = EmotionSmoother()
    frame_latencies, inference_latencies, rolling_latencies = [], [], deque(maxlen=30)
    confidences = []
    label_switch_count = uncertain_frame_count = prediction_count = 0
    previous_label = None
    try:
        if not cap.isOpened():
            print("Không mở được webcam. Kiểm tra lại thiết bị camera hoặc quyền truy cập.")
            return

        print("Đang chạy webcam... nhấn 'q' để thoát.")
        while True:
            frame_start = time.perf_counter()
            ret, frame = cap.read()
            if not ret:
                break

            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            boxes = detect_faces(gray)
            # Smoothing dành cho khuôn mặt lớn nhất (kịch bản demo chính).
            if boxes:
                x0, y0, x1, y1 = max(boxes, key=lambda b: (b[2] - b[0]) * (b[3] - b[1]))
                probs, inference_ms = predict_probabilities(gray[y0:y1, x0:x1], model)
                inference_latencies.append(inference_ms)
                smooth_probs = smoother.update(probs)
                idx = int(np.argmax(smooth_probs))
                confidence = float(smooth_probs[idx])
                label = CLASS_NAMES[idx] if confidence >= CONFIDENCE_THRESHOLD else "uncertain"
                confidences.append(confidence)
                prediction_count += 1
                if label == "uncertain":
                    uncertain_frame_count += 1
                if previous_label is not None and label != previous_label:
                    label_switch_count += 1
                previous_label = label
                cv2.rectangle(frame, (x0, y0), (x1, y1), (0, 255, 0), 2)
                cv2.putText(frame, f"{label} ({confidence * 100:.1f}%)",
                            (x0, max(20, y0 - 10)), cv2.FONT_HERSHEY_SIMPLEX,
                            0.8, (0, 255, 0), 2)
            else:
                smoother.reset()
                previous_label = None

            frame_ms = (time.perf_counter() - frame_start) * 1000.0
            frame_latencies.append(frame_ms)
            rolling_latencies.append(frame_ms)
            rolling_fps = 1000.0 / np.mean(rolling_latencies)
            avg_inference = np.mean(inference_latencies) if inference_latencies else 0.0
            cv2.putText(frame, f"FPS: {rolling_fps:.1f}", (10, 25),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 255, 255), 2)
            cv2.putText(frame, f"Frame latency: {np.mean(rolling_latencies):.1f} ms", (10, 50),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 255, 255), 2)
            cv2.putText(frame, f"Inference: {avg_inference:.1f} ms", (10, 75),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 255, 255), 2)

            cv2.imshow("Nhan dien cam xuc khuon mat - Nhan 'q' de thoat", frame)
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break
    finally:
        cap.release()
        cv2.destroyAllWindows()
        fps_values = [1000.0 / value for value in frame_latencies if value > 0]
        total = len(frame_latencies)
        stats = {
            "total_frames": total,
            "average_fps": 1000.0 / np.mean(frame_latencies) if total else 0.0,
            "average_latency_ms": float(np.mean(frame_latencies)) if total else 0.0,
            "average_inference_ms": float(np.mean(inference_latencies)) if inference_latencies else 0.0,
            "minimum_fps": min(fps_values, default=0.0),
            "maximum_fps": max(fps_values, default=0.0),
            "label_switch_count": label_switch_count,
            "label_switch_rate": 100.0 * label_switch_count / max(1, prediction_count - 1),
            "average_confidence": float(np.mean(confidences)) if confidences else 0.0,
            "uncertain_frame_count": uncertain_frame_count,
            "uncertain_frame_rate": 100.0 * uncertain_frame_count / max(1, prediction_count),
        }
        print("\n=== WEBCAM PERFORMANCE SUMMARY ===")
        print(f"Total frames: {stats['total_frames']}")
        print(f"Average FPS: {stats['average_fps']:.2f}")
        print(f"Average frame latency: {stats['average_latency_ms']:.2f} ms")
        print(f"Average model inference latency: {stats['average_inference_ms']:.2f} ms")
        print(f"Minimum FPS: {stats['minimum_fps']:.2f}")
        print(f"Maximum FPS: {stats['maximum_fps']:.2f}")
        print(f"Label switches: {label_switch_count}")
        print(f"Label switch rate: {stats['label_switch_rate']:.2f}%")
        print(f"Đã lưu báo cáo: {_write_webcam_report(stats, scenario)}")


def run_on_image(image_path, model, save_path="prediction_output.png"):
    frame = cv2.imread(image_path)
    if frame is None:
        print(f"Không đọc được ảnh: {image_path}")
        return

    try:
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        annotate_frame(frame, gray, model)

        cv2.imwrite(save_path, frame)
        print(f"Đã lưu kết quả: {save_path}")

        # Hiển thị nếu môi trường hỗ trợ GUI (bỏ qua lỗi nếu chạy headless/server)
        try:
            cv2.imshow("Ket qua nhan dien - Nhan phim bat ky de dong", frame)
            cv2.waitKey(0)
        except cv2.error:
            pass
    finally:
        cv2.destroyAllWindows()


def main():
    parser = argparse.ArgumentParser(description="Nhận diện cảm xúc khuôn mặt - webcam hoặc ảnh tĩnh")
    parser.add_argument("--model", default="best_fer_model.keras",
                         help="Đường dẫn file model .keras (mặc định: best_fer_model.keras)")
    parser.add_argument("--image", default=None,
                         help="Đường dẫn ảnh tĩnh để dự đoán thay vì chạy webcam")
    args = parser.parse_args()

    model = load_fer_model(args.model)

    # Sanity check nhanh: nếu môi trường có sẵn vài ảnh test, có thể tự thêm đoạn kiểm tra ở đây.
    print(f"Face cascade: {'OK' if not face_cascade.empty() else 'LỖI - không load được Haar Cascade'}")

    if args.image:
        run_on_image(args.image, model)
    else:
        run_webcam(model)


if __name__ == "__main__":
    main()
