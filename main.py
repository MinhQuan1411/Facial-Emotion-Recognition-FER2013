"""
main.py
--------
File CHẠY CHÍNH DUY NHẤT của đồ án Phân loại cảm xúc khuôn mặt (Đề tài 13).

Chỉ cần chạy:
    python main.py

rồi chọn số theo menu hiện ra. Không cần nhớ tên file/tham số dòng lệnh nào khác.

Cấu trúc project (chỉ 4 file, để cùng 1 thư mục):
    fer_preprocessing.py   - tiền xử lý dùng chung (Face Detection + CLAHE), KHÔNG chạy trực tiếp
    train_fer.py            - huấn luyện mô hình, KHÔNG cần chạy trực tiếp (main.py gọi giúp)
    run_webcam.py           - nhận diện qua webcam/ảnh, KHÔNG cần chạy trực tiếp (main.py gọi giúp)
    main.py                 - CHẠY FILE NÀY

Yêu cầu trước khi train (mục 1 trong menu):
    - Giải nén dataset FER-2013 (archive.zip) sao cho có:
        data/train/<angry|disgust|fear|happy|sad|surprise|neutral>/*.jpg
        data/test/<...>/*.jpg
      (nếu đặt ở nơi khác, sửa 2 dòng RAW_TRAIN_DIR / RAW_TEST_DIR đầu file train_fer.py)
    - Cài thư viện (chạy 1 lần):
        pip install tensorflow opencv-python scikit-learn matplotlib pandas
"""

import os
import traceback

import train_fer
import run_webcam


DEFAULT_MODEL_PATH = "best_fer_model.keras"


def run_and_return_to_menu(label, func, *args, **kwargs):
    try:
        func(*args, **kwargs)
    except KeyboardInterrupt:
        print(f"\n[{label}] Bị dừng bởi Ctrl+C. Quay lại menu...")
    except Exception as exc:
        print(f"\n[{label}] Đã xảy ra lỗi: {exc}")
        traceback.print_exc()
    else:
        print(f"\n[{label}] Hoàn tất. Quay lại menu...")


def print_menu():
    print("\n" + "=" * 55)
    print("  ĐỀ TÀI 13 - PHÂN LOẠI CẢM XÚC KHUÔN MẶT (FER-2013)")
    print("=" * 55)
    print("  1. Huấn luyện mô hình (train)")
    print("     - Có thể dừng bất kỳ lúc nào bằng Ctrl+C và chạy lại")
    print("       để tiếp tục huấn luyện từ chỗ đã dừng.")
    print("  2. Chạy nhận diện cảm xúc qua WEBCAM")
    print("  3. Chạy nhận diện cảm xúc trên 1 ẢNH TĨNH")
    print("  4. Kiểm thử độ ổn định webcam (Robustness Test)")
    print("  0. Thoát")
    print("=" * 55)


def do_train():
    print("\n>>> Bắt đầu huấn luyện mô hình...\n")
    train_fer.main()


def do_webcam():
    if not os.path.exists(DEFAULT_MODEL_PATH):
        print(f"\n!!! Không tìm thấy '{DEFAULT_MODEL_PATH}'. "
              f"Bạn cần train mô hình trước (chọn mục 1).")
        return
    model = run_webcam.load_fer_model(DEFAULT_MODEL_PATH)
    run_webcam.run_webcam(model)


def do_image():
    if not os.path.exists(DEFAULT_MODEL_PATH):
        print(f"\n!!! Không tìm thấy '{DEFAULT_MODEL_PATH}'. "
              f"Bạn cần train mô hình trước (chọn mục 1).")
        return
    image_path = input("Nhập đường dẫn ảnh cần nhận diện: ").strip().strip('"')
    if not os.path.exists(image_path):
        print(f"!!! Không tìm thấy file ảnh: {image_path}")
        return
    model = run_webcam.load_fer_model(DEFAULT_MODEL_PATH)
    run_webcam.run_on_image(image_path, model)


def do_robustness_test():
    if not os.path.exists(DEFAULT_MODEL_PATH):
        print(f"\n!!! Không tìm thấy '{DEFAULT_MODEL_PATH}'. Bạn cần train mô hình trước.")
        return
    scenarios = ["normal", "low_light", "face_left", "face_right", "near", "far", "partial_occlusion"]
    print("\nChọn điều kiện kiểm thử:")
    for index, scenario in enumerate(scenarios, 1):
        print(f"  {index}. {scenario}")
    choice = input("Chọn (1-7): ").strip()
    if not choice.isdigit() or not 1 <= int(choice) <= len(scenarios):
        print("Lựa chọn không hợp lệ.")
        return
    scenario = scenarios[int(choice) - 1]
    print(f"Hãy tạo điều kiện '{scenario}' trước webcam rồi nhấn q khi hoàn tất.")
    model = run_webcam.load_fer_model(DEFAULT_MODEL_PATH)
    run_webcam.run_webcam(model, scenario=scenario)


def main():
    actions = {
        "1": do_train,
        "2": do_webcam,
        "3": do_image,
        "4": do_robustness_test,
    }
    while True:
        print_menu()
        choice = input("Chọn (0-4): ").strip()
        if choice == "0":
            print("Tạm biệt!")
            break
        action = actions.get(choice)
        if action is None:
            print("Lựa chọn không hợp lệ, thử lại.")
            continue

        label = {
            "1": "Huấn luyện",
            "2": "Webcam",
            "3": "Ảnh",
            "4": "Robustness Test",
        }.get(choice, "Chức năng")
        run_and_return_to_menu(label, action)


if __name__ == "__main__":
    main()
