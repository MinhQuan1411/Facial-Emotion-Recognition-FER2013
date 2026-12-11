"""
train_fer.py
-------------
Script huấn luyện mô hình CNN phân loại cảm xúc khuôn mặt (FER-2013).
Đề tài 13 - Trí tuệ nhân tạo và ứng dụng.

Cách chạy:
    python train_fer.py

Dừng giữa chừng và tiếp tục huấn luyện sau:
    - Nhấn Ctrl+C bất kỳ lúc nào trong lúc train -> script sẽ lưu lại trạng thái
      (model + epoch hiện tại) vào "last_epoch_model.keras" và "training_state.json",
      rồi thoát an toàn.
    - Chạy lại `python train_fer.py` lần nữa -> script TỰ ĐỘNG phát hiện checkpoint dở
      dang và tiếp tục huấn luyện đúng từ epoch đã dừng (giữ nguyên trọng số + trạng
      thái optimizer, không train lại từ đầu).
    - Muốn train lại từ đầu: xoá "last_epoch_model.keras" và "training_state.json".

Yêu cầu trước khi chạy:
    - Giải nén archive.zip (dataset FER-2013) sao cho có:
        data/train/<class>/*.jpg
        data/test/<class>/*.jpg
    - Cài thư viện: pip install tensorflow opencv-python scikit-learn matplotlib pandas

Script sẽ:
    1. Gộp data/train + data/test và chia lại theo tỉ lệ 70% train / 15% val / 15% test
       (ghi ra thư mục data_split/).
    2. Xây dựng ImageDataGenerator với CLAHE (đồng nhất với run_webcam.py) + augmentation.
    3. Xây dựng, huấn luyện, và đánh giá CNN.
    4. Lưu mô hình tốt nhất ra "best_fer_model.keras" và bản cuối "fer_model.keras".
"""

import os
import json
import random
import shutil

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

import tensorflow as tf
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import (
    Conv2D, MaxPooling2D, Dense, Dropout, BatchNormalization,
    GlobalAveragePooling2D,
)
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau, ModelCheckpoint
from sklearn.metrics import confusion_matrix, classification_report, ConfusionMatrixDisplay
from sklearn.utils import class_weight

from fer_preprocessing import IMG_SIZE, CLASS_NAMES, clahe_preprocessing_function

# ==============================================================================
# 1. Cấu hình
# ==============================================================================
SEED = 42
random.seed(SEED)
np.random.seed(SEED)
tf.random.set_seed(SEED)

BATCH_SIZE = 64
NUM_CLASSES = 7
EPOCHS = 60

RAW_TRAIN_DIR = r"E:\phyton\thị giác máy tính\kiemtracuoiky\archive\train"   # 2 thư mục gốc từ archive.zip (FER-2013 Kaggle)
RAW_TEST_DIR = r"E:\phyton\thị giác máy tính\kiemtracuoiky\archive\test"
SPLIT_DIR = "data_split"        # thư mục đầu ra sau khi chia lại 70/15/15
TRAIN_RATIO, VAL_RATIO, TEST_RATIO = 0.70, 0.15, 0.15

# --- Cấu hình cho tính năng Dừng / Tiếp tục huấn luyện (resume) ---
LAST_MODEL_PATH = "last_epoch_model.keras"   # lưu sau MỖI epoch, dùng để tiếp tục train
STATE_PATH = "training_state.json"            # lưu số epoch đã hoàn thành
BEST_MODEL_PATH = "best_fer_model.keras"
EVALUATION_DIR = "evaluation_results"

try:
    tf.config.experimental.enable_op_determinism()
except (AttributeError, RuntimeError):
    print("Cảnh báo: phiên bản TensorFlow hiện tại không hỗ trợ deterministic ops đầy đủ.")



class EpochStateSaver(tf.keras.callbacks.Callback):
    """Ghi lại epoch vừa hoàn thành vào training_state.json sau mỗi epoch.

    Kết hợp với ModelCheckpoint(LAST_MODEL_PATH, save_best_only=False) để có thể
    tiếp tục huấn luyện đúng chỗ đã dừng (kể cả khi bị ngắt đột ngột giữa chừng).
    """

    def on_epoch_end(self, epoch, logs=None):
        with open(STATE_PATH, "w") as f:
            json.dump({"last_epoch": epoch + 1}, f)


# ==============================================================================
# 2. Gộp + chia lại dữ liệu 70/15/15
# ==============================================================================
def rebuild_70_15_15_split(raw_dirs, out_dir, class_names):
    if os.path.exists(out_dir):
        shutil.rmtree(out_dir)
    for split in ["train", "val", "test"]:
        for cls in class_names:
            os.makedirs(os.path.join(out_dir, split, cls), exist_ok=True)

    summary = {}
    for cls in class_names:
        files = []
        seen_basenames = set()
        for raw_dir in raw_dirs:
            cls_dir = os.path.join(raw_dir, cls)
            if os.path.isdir(cls_dir):
                for fn in os.listdir(cls_dir):
                    source = os.path.join(cls_dir, fn)
                    if not os.path.isfile(source):
                        continue
                    basename_key = fn.casefold()
                    if basename_key in seen_basenames:
                        print(f"CẢNH BÁO: basename trùng trong lớp '{cls}', bỏ qua: {fn}")
                        continue
                    seen_basenames.add(basename_key)
                    files.append(source)

        random.shuffle(files)
        n = len(files)
        n_train = int(n * TRAIN_RATIO)
        n_val = int(n * VAL_RATIO)
        split_files = {
            "train": files[:n_train],
            "val": files[n_train:n_train + n_val],
            "test": files[n_train + n_val:],  # phần còn lại -> test, giữ đúng tổng số ảnh
        }
        for split, flist in split_files.items():
            for f in flist:
                shutil.copy(f, os.path.join(out_dir, split, cls, os.path.basename(f)))

        summary[cls] = {k: len(v) for k, v in split_files.items()}
        summary[cls]["total"] = n

    return summary


def summarize_existing_split(out_dir, class_names):
    summary = {}
    global_split_names = {split: set() for split in ("train", "val", "test")}
    for cls in class_names:
        counts = {}
        split_names = {}
        for split in ("train", "val", "test"):
            folder = os.path.join(out_dir, split, cls)
            names = {name.casefold() for name in os.listdir(folder)} if os.path.isdir(folder) else set()
            split_names[split] = names
            global_split_names[split].update(names)
            counts[split] = len(names)
        overlaps = ((split_names["train"] & split_names["val"]) |
                    (split_names["train"] & split_names["test"]) |
                    (split_names["val"] & split_names["test"]))
        if overlaps:
            print(f"CẢNH BÁO DATA LEAKAGE lớp '{cls}': {len(overlaps)} basename xuất hiện ở nhiều split")
        counts["total"] = counts["train"] + counts["val"] + counts["test"]
        summary[cls] = counts
    global_overlaps = ((global_split_names["train"] & global_split_names["val"]) |
                       (global_split_names["train"] & global_split_names["test"]) |
                       (global_split_names["val"] & global_split_names["test"]))
    if global_overlaps:
        print(f"CẢNH BÁO DATA LEAKAGE toàn bộ dataset: {len(global_overlaps)} basename trùng giữa các split")
    return summary


def save_split_summary(summary):
    os.makedirs(EVALUATION_DIR, exist_ok=True)
    frame = pd.DataFrame(summary).T[["train", "val", "test", "total"]]
    frame.loc["TOTAL"] = frame.sum()
    frame.index.name = "class"
    frame.to_csv(os.path.join(EVALUATION_DIR, "data_split_summary.csv"))
    return frame


def main():
    print("TensorFlow version:", tf.__version__)
    print("GPU available:", tf.config.list_physical_devices("GPU"))

    if os.path.exists(SPLIT_DIR) and os.path.exists(STATE_PATH):
        # Đang resume từ checkpoint dở dang -> dùng lại đúng data_split đã tạo trước đó,
        # không copy lại ~36.000 ảnh cho nhanh (split vẫn xác định vì SEED cố định).
        print(f"\n=== Bước 1: Tái sử dụng '{SPLIT_DIR}/' đã có sẵn (đang resume huấn luyện) ===")
    else:
        print("\n=== Bước 1: Gộp và chia lại dữ liệu 70% train / 15% val / 15% test ===")
        split_summary = rebuild_70_15_15_split(
            raw_dirs=[RAW_TRAIN_DIR, RAW_TEST_DIR],
            out_dir=SPLIT_DIR,
            class_names=CLASS_NAMES,
        )
    split_summary = summarize_existing_split(SPLIT_DIR, CLASS_NAMES)
    df_summary = save_split_summary(split_summary)
    print(df_summary)

    train_dir = os.path.join(SPLIT_DIR, "train")
    val_dir = os.path.join(SPLIT_DIR, "val")
    test_dir = os.path.join(SPLIT_DIR, "test")

    # ==========================================================================
    # 3. Data generators (CLAHE đồng nhất với run_webcam.py qua fer_preprocessing.py)
    # ==========================================================================
    print("\n=== Bước 2: Tạo Data Generators (CLAHE + Augmentation) ===")
    train_datagen = ImageDataGenerator(
        preprocessing_function=clahe_preprocessing_function,
        rescale=1. / 255,
        rotation_range=15,
        width_shift_range=0.1,
        height_shift_range=0.1,
        zoom_range=0.15,
        horizontal_flip=True,
        fill_mode="nearest",
    )
    val_test_datagen = ImageDataGenerator(
        preprocessing_function=clahe_preprocessing_function,
        rescale=1. / 255,
    )

    train_generator = train_datagen.flow_from_directory(
        train_dir, target_size=(IMG_SIZE, IMG_SIZE), color_mode="grayscale",
        batch_size=BATCH_SIZE, class_mode="categorical", classes=CLASS_NAMES,
        shuffle=True, seed=SEED,
    )
    val_generator = val_test_datagen.flow_from_directory(
        val_dir, target_size=(IMG_SIZE, IMG_SIZE), color_mode="grayscale",
        batch_size=BATCH_SIZE, class_mode="categorical", classes=CLASS_NAMES,
        shuffle=False,
    )
    test_generator = val_test_datagen.flow_from_directory(
        test_dir, target_size=(IMG_SIZE, IMG_SIZE), color_mode="grayscale",
        batch_size=BATCH_SIZE, class_mode="categorical", classes=CLASS_NAMES,
        shuffle=False,
    )
    print("Class indices:", train_generator.class_indices)
    expected_indices = {name: index for index, name in enumerate(CLASS_NAMES)}
    for generator_name, generator in (("train", train_generator), ("val", val_generator),
                                      ("test", test_generator)):
        if generator.class_indices != expected_indices:
            raise ValueError(f"Class index mismatch ở {generator_name}: {generator.class_indices}")
    sample_images, _ = next(iter(test_generator))
    if sample_images.shape[1:] != (IMG_SIZE, IMG_SIZE, 1) or sample_images.dtype != np.float32:
        raise ValueError(f"Preprocessing train/test không hợp lệ: {sample_images.shape}, {sample_images.dtype}")
    if sample_images.min() < -1e-6 or sample_images.max() > 1.0 + 1e-6:
        raise ValueError("Pixel sau preprocessing train/test nằm ngoài [0, 1]")
    test_generator.reset()

    # ==========================================================================
    # 4. Kiến trúc CNN
    # ==========================================================================
    print("\n=== Bước 3: Xây dựng kiến trúc CNN ===")

    def build_cnn(input_shape=(48, 48, 1), num_classes=7):
        return Sequential([
            Conv2D(32, (3, 3), activation="relu", padding="same", input_shape=input_shape),
            BatchNormalization(),
            Conv2D(32, (3, 3), activation="relu", padding="same"),
            BatchNormalization(),
            MaxPooling2D(2, 2),
            Dropout(0.25),

            Conv2D(64, (3, 3), activation="relu", padding="same"),
            BatchNormalization(),
            Conv2D(64, (3, 3), activation="relu", padding="same"),
            BatchNormalization(),
            MaxPooling2D(2, 2),
            Dropout(0.25),

            Conv2D(128, (3, 3), activation="relu", padding="same"),
            BatchNormalization(),
            Conv2D(128, (3, 3), activation="relu", padding="same"),
            BatchNormalization(),
            MaxPooling2D(2, 2),
            Dropout(0.3),

            Conv2D(256, (3, 3), activation="relu", padding="same"),
            BatchNormalization(),
            MaxPooling2D(2, 2),
            Dropout(0.3),

            GlobalAveragePooling2D(),
            Dense(256, activation="relu"),
            BatchNormalization(),
            Dropout(0.5),
            Dense(num_classes, activation="softmax"),
        ])

    # --- Xây dựng model MỚI, hoặc NẠP LẠI checkpoint dở dang để tiếp tục train ---
    if os.path.exists(LAST_MODEL_PATH) and os.path.exists(STATE_PATH):
        with open(STATE_PATH) as f:
            state = json.load(f)
        initial_epoch = state.get("last_epoch", 0)
        print(f"\n>>> Phát hiện checkpoint dở dang tại epoch {initial_epoch}/{EPOCHS}.")
        print(f">>> Đang tiếp tục huấn luyện từ '{LAST_MODEL_PATH}' (giữ nguyên trọng số + optimizer)...")
        model = tf.keras.models.load_model(LAST_MODEL_PATH)  # đã compile sẵn, không cần compile lại
    else:
        initial_epoch = 0
        model = build_cnn(input_shape=(IMG_SIZE, IMG_SIZE, 1), num_classes=NUM_CLASSES)
        model.compile(
            optimizer=Adam(learning_rate=1e-3),
            loss="categorical_crossentropy",
            metrics=["accuracy"],
        )

    model.summary()

    callbacks = [
        EarlyStopping(monitor="val_loss", patience=15, restore_best_weights=True),
        ReduceLROnPlateau(monitor="val_loss", factor=0.5, patience=5, min_lr=1e-6, verbose=1),
        ModelCheckpoint(BEST_MODEL_PATH, monitor="val_accuracy", save_best_only=True, verbose=1),
        ModelCheckpoint(LAST_MODEL_PATH, save_best_only=False, verbose=0),  # lưu MỌI epoch để resume
        EpochStateSaver(),
    ]

    # ==========================================================================
    # 5. Huấn luyện (có class_weight để xử lý mất cân bằng, đặc biệt lớp 'disgust')
    # ==========================================================================
    print("\n=== Bước 4: Huấn luyện mô hình (Ctrl+C để dừng an toàn, chạy lại script để tiếp tục) ===")
    y_train_labels = train_generator.classes
    class_weights_array = class_weight.compute_class_weight(
        class_weight="balanced", classes=np.unique(y_train_labels), y=y_train_labels,
    )
    class_weights = dict(enumerate(class_weights_array))
    print("Trọng số lớp (class_weight):", class_weights)

    try:
        history = model.fit(
            train_generator,
            validation_data=val_generator,
            epochs=EPOCHS,
            initial_epoch=initial_epoch,
            class_weight=class_weights,
            callbacks=callbacks,
        )
    except KeyboardInterrupt:
        print("\n\n>>> Đã dừng huấn luyện theo yêu cầu (Ctrl+C).")
        print(f">>> Tiến trình được lưu tới epoch gần nhất trong '{LAST_MODEL_PATH}' / '{STATE_PATH}'.")
        print(">>> Chạy lại `python train_fer.py` để tiếp tục huấn luyện đúng từ epoch đã dừng.")
        return  # thoát sớm, bỏ qua phần đánh giá/lưu model cuối cùng bên dưới

    # Đã huấn luyện xong đủ EPOCHS (không bị dừng giữa chừng) -> dọn file trạng thái resume
    for f in (LAST_MODEL_PATH, STATE_PATH):
        if os.path.exists(f):
            os.remove(f)

    # Biểu đồ accuracy/loss
    fig, ax = plt.subplots(1, 2, figsize=(14, 5))
    ax[0].plot(history.history["accuracy"], label="Train Accuracy")
    ax[0].plot(history.history["val_accuracy"], label="Val Accuracy")
    ax[0].set_title("Độ chính xác qua các epoch")
    ax[0].set_xlabel("Epoch")
    ax[0].legend()
    ax[1].plot(history.history["loss"], label="Train Loss")
    ax[1].plot(history.history["val_loss"], label="Val Loss")
    ax[1].set_title("Hàm mất mát qua các epoch")
    ax[1].set_xlabel("Epoch")
    ax[1].legend()
    plt.tight_layout()
    os.makedirs(EVALUATION_DIR, exist_ok=True)
    history_path = os.path.join(EVALUATION_DIR, "training_history.png")
    plt.savefig(history_path)
    plt.close(fig)
    print(f"Đã lưu biểu đồ huấn luyện: {history_path}")

    # ==========================================================================
    # 6. Đánh giá
    # ==========================================================================
    print("\n=== Bước 5: Đánh giá trên tập Test ===")
    if not os.path.exists(BEST_MODEL_PATH):
        raise FileNotFoundError(f"Không tìm thấy checkpoint bắt buộc: {BEST_MODEL_PATH}")
    best_model = tf.keras.models.load_model(BEST_MODEL_PATH)
    test_generator.reset()
    test_loss, test_acc = best_model.evaluate(test_generator)
    print(f"Test Accuracy: {test_acc * 100:.2f}%")
    print(f"Test Loss: {test_loss:.4f}")

    test_generator.reset()
    y_pred_probs = best_model.predict(test_generator)
    y_pred = np.argmax(y_pred_probs, axis=1)
    y_true = test_generator.classes
    report_text = classification_report(y_true, y_pred, target_names=CLASS_NAMES, digits=3, zero_division=0)
    report_dict = classification_report(y_true, y_pred, target_names=CLASS_NAMES,
                                        output_dict=True, zero_division=0)
    print(report_text)
    with open(os.path.join(EVALUATION_DIR, "classification_report.txt"), "w", encoding="utf-8") as file:
        file.write(report_text)
    pd.DataFrame(report_dict).T.to_csv(os.path.join(EVALUATION_DIR, "classification_report.csv"))
    per_class = pd.DataFrame([
        {"class": name, "precision": report_dict[name]["precision"],
         "recall": report_dict[name]["recall"], "f1_score": report_dict[name]["f1-score"],
         "support": int(report_dict[name]["support"])}
        for name in CLASS_NAMES
    ])
    per_class.to_csv(os.path.join(EVALUATION_DIR, "per_class_metrics.csv"), index=False)

    cm = confusion_matrix(y_true, y_pred)
    pd.DataFrame(cm, index=CLASS_NAMES, columns=CLASS_NAMES).to_csv(
        os.path.join(EVALUATION_DIR, "confusion_matrix.csv"), index_label="actual/predicted")
    disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=CLASS_NAMES)
    fig, ax = plt.subplots(figsize=(8, 8))
    disp.plot(ax=ax, cmap="Blues", xticks_rotation=45, colorbar=False)
    plt.title("Ma trận nhầm lẫn (Confusion Matrix) - Tập Test")
    plt.tight_layout()
    cm_path = os.path.join(EVALUATION_DIR, "confusion_matrix.png")
    plt.savefig(cm_path)
    plt.close(fig)
    print(f"Đã lưu ma trận nhầm lẫn: {cm_path}")

    lowest_recall = per_class.loc[per_class["recall"].idxmin()]
    lowest_f1 = per_class.loc[per_class["f1_score"].idxmin()]
    off_diagonal = cm.copy()
    np.fill_diagonal(off_diagonal, 0)
    confused_true, confused_pred = np.unravel_index(np.argmax(off_diagonal), off_diagonal.shape)
    confusion_description = (
        f"{CLASS_NAMES[confused_true]} -> {CLASS_NAMES[confused_pred]} "
        f"({off_diagonal[confused_true, confused_pred]} samples)"
        if off_diagonal.max() > 0 else "none (0 samples)"
    )
    summary_lines = [
        f"Best checkpoint: {BEST_MODEL_PATH}", f"Test loss: {test_loss:.6f}",
        f"Test accuracy: {test_acc:.6f}",
        f"Lowest recall: {lowest_recall['class']} ({lowest_recall['recall']:.6f})",
        f"Lowest F1-score: {lowest_f1['class']} ({lowest_f1['f1_score']:.6f})",
        f"Most confused pair (actual -> predicted): {confusion_description}",
    ]
    with open(os.path.join(EVALUATION_DIR, "test_summary.txt"), "w", encoding="utf-8") as file:
        file.write("\n".join(summary_lines) + "\n")

    print("\n=== PHÂN TÍCH CÁC LỚP CẦN CHÚ Ý ===")
    for name in ("disgust", "fear", "sad"):
        metrics = report_dict[name]
        print(f"\n{name}:\nPrecision: {metrics['precision']:.4f}\nRecall: {metrics['recall']:.4f}"
              f"\nF1: {metrics['f1-score']:.4f}\nSupport: {int(metrics['support'])}")

    # ==========================================================================
    # 7. Lưu mô hình (.keras — khuyến nghị)
    # ==========================================================================
    print("\n=== Bước 6: Lưu mô hình ===")
    model.save("fer_model.keras")
    print("Đã lưu: fer_model.keras (bản cuối) và best_fer_model.keras (checkpoint tốt nhất)")
    print("-> Dùng best_fer_model.keras trong run_webcam.py để nhận diện thời gian thực.")

    # ==========================================================================
    # 8. Sanity check: nạp lại checkpoint tốt nhất và đối chiếu kết quả
    # ==========================================================================
    print("\n=== Bước 7: Kiểm tra lại checkpoint đã lưu ===")
    reloaded = tf.keras.models.load_model(BEST_MODEL_PATH)
    test_generator.reset()
    check_loss, check_acc = reloaded.evaluate(test_generator, verbose=0)
    print(f"[Kiểm tra lại] Test Accuracy sau khi nạp lại best_fer_model.keras: {check_acc * 100:.2f}%")
    if not np.isclose(check_acc, test_acc, atol=1e-7) or not np.isclose(check_loss, test_loss, atol=1e-7):
        print("CẢNH BÁO: kết quả checkpoint sau khi nạp lại không khớp lần đánh giá đầu.")


if __name__ == "__main__":
    main()
