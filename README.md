# Facial Emotion Recognition (FER-2013) – CNN nhận diện 7 cảm xúc khuôn mặt qua webcam

Đồ án môn **Thị giác máy tính – Đề tài 13: Phân loại cảm xúc khuôn mặt**. Dự án dùng một **CNN tự thiết kế** (TensorFlow/Keras), huấn luyện trên **FER-2013** để nhận diện 7 cảm xúc: *angry, disgust, fear, happy, sad, surprise, neutral*. Mô hình chạy **thời gian thực qua webcam**, trên ảnh tĩnh, hoặc trên giao diện web **Streamlit**. Repo có sẵn mô hình đã huấn luyện `best_fer_model.keras` (8 MB) và bộ kết quả đánh giá đầy đủ, kể cả kiểm thử độ ổn định trong nhiều điều kiện thực tế.

![Training history](evaluation_results/training_history.png)

---

## 👥 Sinh viên thực hiện

| STT | Họ và tên | GitHub |
|:-:|---|---|
| 1 | Lại Đỗ Minh Quân | [@MinhQuan1411](https://github.com/MinhQuan1411) |
| 2 | Nguyễn Vũ Thanh | [@JustStarbon112](https://github.com/JustStarbon112) |
| 3 | Hồ Ấn Triệu | [@HoAnTrieu](https://github.com/HoAnTrieu) |
| 4 | Nguyễn Thị Thủy Tiên | [@ohgum998-max](https://github.com/ohgum998-max) |

## 1. Kiến trúc hệ thống

```mermaid
flowchart TB
    subgraph PRE["🧹 Tiền xử lý"]
        direction LR
        IN["📷 Webcam / ảnh"] --> HC["Haar Cascade<br/>frontal face"] --> EX["Mở rộng khung +20%"] --> ROI["ROI xám<br/>resize 48×48"] --> CL["CLAHE → /255"]
    end
    subgraph NET["🧠 CNN"]
        M["4 khối Conv + BN + MaxPool + Dropout<br/>→ GAP → Dense 256 → Softmax 7"]
    end
    subgraph POST["🎯 Hậu xử lý"]
        direction LR
        SM["Trung bình 5 khung gần nhất"] --> TH{"Tin cậy ≥ 0.45?"}
        TH -->|"Có"| LB["Nhãn cảm xúc"]
        TH -->|"Không"| UN["'uncertain'"]
        LB & UN --> DR["🖼️ Vẽ lên khung hình"]
    end
    CL --> M -->|"xác suất 7 lớp"| SM

    classDef input fill:#E3F2FD,stroke:#1E88E5,stroke-width:2px,color:#0D47A1
    classDef ctrl fill:#E8F5E9,stroke:#43A047,stroke-width:2px,color:#1B5E20
    classDef comm fill:#FFF8E1,stroke:#F9A825,stroke-width:2px,color:#E65100
    classDef proc fill:#EDE7F6,stroke:#5E35B1,stroke-width:2px,color:#311B92
    classDef store fill:#E0F7FA,stroke:#00ACC1,stroke-width:2px,color:#006064
    classDef out fill:#FFEBEE,stroke:#E53935,stroke-width:2px,color:#B71C1C
    class IN input
    class HC,EX,ROI,CL,M,SM,TH proc
    class LB,UN,DR out
    style PRE fill:#F8FAFC,stroke:#94A3B8,stroke-width:1px,stroke-dasharray:5 3,color:#334155
    style NET fill:#F8FAFC,stroke:#94A3B8,stroke-width:1px,stroke-dasharray:5 3,color:#334155
    style POST fill:#F8FAFC,stroke:#94A3B8,stroke-width:1px,stroke-dasharray:5 3,color:#334155
```

<sub>🟦 Đầu vào / cảm biến · 🟩 Vi điều khiển / bộ điều khiển · 🟨 Truyền thông · 🟪 Xử lý / AI · 🩵 Lưu trữ / Cloud · 🟥 Đầu ra / cơ cấu chấp hành</sub>

- **`fer_preprocessing.py` là module tiền xử lý dùng chung** cho cả huấn luyện lẫn suy luận. Lý do: tiền xử lý lúc train và lúc chạy webcam phải giống hệt nhau. Trước đây hai nơi bị lệch nhau khiến mô hình đoán gần như ngẫu nhiên (độ tin cậy ~14.5 % ≈ 1/7).
- **CLAHE** (clip 2.0, lưới 8×8) giảm ảnh hưởng của ánh sáng không đều.
- **Làm mượt theo thời gian** (`EmotionSmoother`, cửa sổ 5 khung) và **ngưỡng tin cậy 0.45** giúp nhãn không nhảy liên tục giữa các khung hình.

## 📊 Dữ liệu & tiền xử lý

### Bộ dữ liệu FER-2013

| Mục | Giá trị |
|---|---|
| Nguồn | **FER-2013** (Kaggle, bản `archive.zip` có thư mục `train/` và `test/`) |
| Số ảnh | **35.887** ảnh khuôn mặt, đã cắt sẵn, **xám 48×48** |
| Số lớp | 7: angry · disgust · fear · happy · sad · surprise · neutral |
| Nhãn | Theo tên thư mục lớp |
| Chia dữ liệu | Gộp train + test gốc rồi **chia lại 70/15/15 trong từng lớp** (giữ tỉ lệ lớp), seed 42 → `evaluation_results/data_split_summary.csv` |
| Có trong repo? | Không (dữ liệu của bên thứ ba). Repo có mô hình đã huấn luyện `best_fer_model.keras` |

| Lớp | Train | Val | Test | Tổng | Tỉ lệ |
|---|---:|---:|---:|---:|---:|
| happy | 6.292 | 1.348 | 1.349 | 8.989 | 25,0 % |
| neutral | 4.338 | 929 | 931 | 6.198 | 17,3 % |
| sad | 4.253 | 911 | 913 | 6.077 | 16,9 % |
| fear | 3.584 | 768 | 769 | 5.121 | 14,3 % |
| angry | 3.467 | 742 | 744 | 4.953 | 13,8 % |
| surprise | 2.801 | 600 | 601 | 4.002 | 11,2 % |
| disgust | 382 | 82 | 83 | **547** | **1,5 %** |
| **Tổng** | **25.117** | **5.380** | **5.390** | **35.887** | |

Lớp **disgust ít hơn happy khoảng 16 lần**, nên khi huấn luyện dùng `class_weight="balanced"`.

### Các bước tiền xử lý

```mermaid
flowchart TB
    subgraph TR["🏋️ Lúc huấn luyện · train_fer.py"]
        direction LR
        D0["📥 FER-2013 Kaggle<br/>train/ + test/ · 35.887 ảnh<br/>48×48 xám · 7 lớp"] --> D1["🔀 Gộp 2 thư mục<br/>bỏ tên file trùng"] --> D2["🎲 Xáo trộn seed 42<br/>chia 70/15/15 theo từng lớp"] --> D3["📂 data_split/<br/>train · val · test"]
        D3 --> G1["📐 Đọc xám 48×48<br/>flow_from_directory"] --> G2["🔄 Tăng cường (chỉ train)<br/>xoay ±15° · dịch 10% · zoom 15% · lật ngang"] --> G3["🔆 CLAHE 2.0 · 8×8"] --> G4["➗ ÷ 255"] --> G5["🧠 CNN<br/>batch 64 · class_weight balanced"]
    end
    subgraph INF["📷 Lúc suy luận · fer_preprocessing.preprocess_pipeline"]
        direction LR
        W0["📷 Khung BGR webcam / ảnh"] --> W1["⚫ Chuyển xám"] --> W2["🙂 Haar Cascade<br/>scale 1.1 · minNeighbors 5 · ≥ 30 px"] --> W3["🔲 Mở rộng khung 20%<br/>cắt ROI"] --> W4["📐 Resize 48×48"] --> W5["🔆 CLAHE"] --> W6["➗ ÷ 255 → 48×48×1<br/>validate_preprocessed_face"]
    end
    G5 -.-> M["💾 best_fer_model.keras"]
    W6 --> M --> O["🎯 Xác suất 7 cảm xúc"]
    classDef input fill:#E3F2FD,stroke:#1E88E5,stroke-width:2px,color:#0D47A1
    classDef ctrl fill:#E8F5E9,stroke:#43A047,stroke-width:2px,color:#1B5E20
    classDef comm fill:#FFF8E1,stroke:#F9A825,stroke-width:2px,color:#E65100
    classDef proc fill:#EDE7F6,stroke:#5E35B1,stroke-width:2px,color:#311B92
    classDef store fill:#E0F7FA,stroke:#00ACC1,stroke-width:2px,color:#006064
    classDef out fill:#FFEBEE,stroke:#E53935,stroke-width:2px,color:#B71C1C
    class D0,W0 input
    class D1,D2,G1,G2,G3,G4,W1,W2,W3,W4,W5,W6 comm
    class D3,M store
    class G5 proc
    class O out
    style TR fill:#F8FAFC,stroke:#94A3B8,stroke-width:1px,stroke-dasharray:5 3,color:#334155
    style INF fill:#F8FAFC,stroke:#94A3B8,stroke-width:1px,stroke-dasharray:5 3,color:#334155
```

<sub>🟦 Dữ liệu vào · 🟨 Tiền xử lý · 🟪 Trích đặc trưng / mô hình · 🩵 Lưu trữ · 🟥 Đầu ra</sub>

| # | Việc làm | Code | Lý do | Kết quả |
|:-:|---|---|---|---|
| 1 | Gộp `train/` + `test/` gốc, bỏ ảnh trùng **tên file** trong cùng lớp | `rebuild_70_15_15_split()` | Tự chia lại để có tập **validation** riêng (FER Kaggle chỉ có train/test) | 35.887 ảnh |
| 2 | Xáo trộn (seed 42) và chia **70/15/15 trong từng lớp**; kiểm tra tên trùng giữa các tập | như trên | Giữ tỉ lệ lớp ở cả 3 tập; phát hiện rò rỉ dữ liệu | 25.117 / 5.380 / 5.390 ảnh |
| 3 | Đọc ảnh **xám 48×48** | `flow_from_directory(color_mode="grayscale", target_size=(48,48))` | Đúng định dạng gốc của FER-2013; mô hình nhỏ, chạy nhanh | Tensor 48×48×1 |
| 4 | **Tăng cường dữ liệu** (chỉ tập train) | `ImageDataGenerator(rotation_range=15, width/height_shift 0.1, zoom 0.15, horizontal_flip, fill_mode="nearest")` | Mô phỏng mặt nghiêng, lệch khung, gần/xa; giảm overfit | Mỗi epoch thấy biến thể mới của ảnh |
| 5 | **CLAHE** (clip 2.0, lưới 8×8) | `clahe_preprocessing_function` (train) · `apply_clahe` (suy luận) | Giảm ảnh hưởng ánh sáng không đều giữa các ảnh | Tương phản cục bộ đồng đều hơn |
| 6 | **Chuẩn hoá ÷ 255** | `rescale=1/255` · `preprocess_face` | Đưa điểm ảnh về [0, 1] cho mạng học ổn định | float32 trong [0, 1] |
| 7 | (Suy luận) **Phát hiện mặt** bằng Haar Cascade, **mở rộng khung 20 %** rồi cắt | `detect_faces`, `expand_box` | Ảnh webcam có cả nền; cần cắt đúng vùng mặt như ảnh FER | ROI khuôn mặt |
| 8 | (Suy luận) Resize 48×48 → CLAHE → ÷ 255, **kiểm tra** shape/dtype/miền giá trị | `preprocess_face`, `validate_preprocessed_face` | Bảo đảm tensor đưa vào mô hình **giống hệt** lúc huấn luyện | 48×48×1, float32, [0, 1] |

> Toàn bộ bước 5–8 nằm trong **một module dùng chung** `fer_preprocessing.py` cho cả huấn luyện và webcam, để tránh lệch tiền xử lý giữa hai giai đoạn.

### 🎯 Đầu vào → đầu ra của mô hình

| Thành phần | Mô tả |
|---|---|
| **Đầu vào** | 1 ảnh khuôn mặt **48 × 48 × 1** (2.304 giá trị độ sáng đã CLAHE, thang 0–1) |
| **Đầu ra** | Vector **7 xác suất** (Softmax, tổng = 1) theo thứ tự `angry, disgust, fear, happy, sad, surprise, neutral` |
| **Hậu xử lý** | Trung bình 5 khung gần nhất → lấy lớp xác suất cao nhất; nếu < 0,45 thì báo **"uncertain"** |

**Vì sao chọn như vậy:**
- **48×48 xám** là kích thước gốc của FER-2013. Phóng to không thêm thông tin, còn ảnh màu thì không có trong dữ liệu.
- Mô hình dùng 4 khối tích chập để biến 2.304 điểm ảnh thành đặc trưng hình dạng (mắt, miệng, lông mày), sau đó **GlobalAveragePooling** gom lại thành vector, rồi Dense 256 → **7 đầu ra**, mỗi đầu ra ứng với một cảm xúc của bộ dữ liệu.
- Đầu ra là **xác suất** chứ không chỉ nhãn, để làm mượt theo thời gian và từ chối khi không chắc chắn.

## 2. Huấn luyện (`train_fer.py`)

| Thành phần | Cấu hình |
|---|---|
| Dữ liệu | Gộp train + test của FER-2013 (35 887 ảnh), **chia lại 70/15/15** theo từng lớp, kiểm tra trùng tên file giữa các tập để phát hiện rò rỉ |
| Tăng cường | xoay ±15°, dịch 10 %, zoom 15 %, lật ngang, kèm CLAHE (val/test chỉ áp dụng CLAHE) |
| Mô hình | Conv32×2 → Conv64×2 → Conv128×2 → Conv256, mỗi khối có BatchNorm + MaxPool + Dropout 0.25–0.3; GlobalAveragePooling → Dense 256 → Dropout 0.5 → Softmax 7 |
| Tối ưu | Adam lr 1e-3, batch 64, tối đa 60 epoch, **class_weight = "balanced"** (lớp disgust chỉ có 547 ảnh) |
| Callbacks | EarlyStopping (val_loss, patience 15), ReduceLROnPlateau (×0.5, patience 5), ModelCheckpoint (lưu mô hình có val_accuracy tốt nhất) |
| Tiếp tục huấn luyện | Lưu mô hình sau mỗi epoch và số epoch vào `training_state.json`. Dừng bằng Ctrl+C rồi chạy lại sẽ train tiếp |
| Đánh giá | Classification report, ma trận nhầm lẫn (CSV + PNG), biểu đồ lịch sử huấn luyện, tóm tắt các lớp và cặp lớp dễ nhầm nhất |

## 3. Kết quả

### Trên tập test (5 390 ảnh)
**Accuracy = 62.8 %**, loss = 0.970, macro-F1 = 0.596.

| Cảm xúc | Precision | Recall | F1 | Số ảnh |
|---|---|---|---|---|
| happy | 0.875 | 0.830 | **0.852** | 1 349 |
| surprise | 0.704 | 0.780 | 0.740 | 601 |
| neutral | 0.494 | 0.747 | 0.594 | 931 |
| disgust | 0.449 | 0.735 | 0.557 | 83 |
| angry | 0.555 | 0.554 | 0.554 | 744 |
| sad | 0.560 | 0.428 | 0.485 | 913 |
| fear | 0.520 | **0.311** | **0.389** | 769 |

- Cặp lớp bị nhầm nhiều nhất: **sad → neutral (287 ảnh)**, kế đến angry → neutral (149) và fear → sad/neutral/angry.
- Để tham khảo: độ chính xác của con người trên FER-2013 vào khoảng 65 ± 5 %. Mức 62.8 % của một CNN nhỏ tự huấn luyện là kết quả hợp lý.

![Confusion matrix](evaluation_results/confusion_matrix.png)

### Kiểm thử webcam thời gian thực (`evaluation_results/`)

| Điều kiện | FPS TB | Thời gian suy luận | Độ tin cậy TB | Khung "uncertain"* | Tỷ lệ đổi nhãn* |
|---|---|---|---|---|---|
| Bình thường | 25.4 | 86 ms | 0.44 | 62.3 % | 8.5 % |
| Gần camera | 38.6 | 101 ms | 0.41 | 70.0 % | 5.3 % |
| Xa camera | 20.2 | 86 ms | 0.47 | 62.8 % | 7.8 % |
| Che một phần mặt | 14.8 | 86 ms | 0.55 | 39.1 % | 6.8 % |
| Phiên dài (5 525 khung) | 22.9 | 88 ms | 0.47 | 51.9 % | 8.3 % |

\* Tính trên các khung **có phát hiện được khuôn mặt**. FPS và độ trễ trung bình tính trên **mọi** khung hình, kể cả khung không có mặt (không chạy mô hình), nên độ trễ trung bình có thể nhỏ hơn thời gian suy luận.

## 4. Cài đặt và chạy

```bash
pip install -r requirements.txt
python main.py            # menu: 1 Train | 2 Webcam | 3 Ảnh tĩnh | 4 Robustness test
streamlit run app.py      # giao diện web xem camera + biểu đồ xác suất 7 cảm xúc
```
- Có thể **dùng ngay** mô hình `best_fer_model.keras` cho mục 2, 3, 4 mà không cần huấn luyện lại.
- Muốn huấn luyện lại thì tải **FER-2013** (Kaggle, `archive.zip`), giải nén, rồi sửa `RAW_TRAIN_DIR` / `RAW_TEST_DIR` ở đầu `train_fer.py`. Dataset không có trong repo.
- `make_report_docx.py` và các file `make_chapter3_*` sinh lại báo cáo và bài nói `.docx` từ thư mục `evaluation_results/`. Bản đã sinh nằm trong `docs/`.

## 5. Ưu điểm
- **Pipeline tiền xử lý dùng chung** cho huấn luyện và suy luận, tránh lỗi lệch tiền xử lý rất hay gặp. Có hàm kiểm tra kích thước, kiểu dữ liệu và miền giá trị của tensor đầu vào.
- Xử lý **mất cân bằng lớp** bằng class weight. Chia lại dữ liệu 70/15/15 có **kiểm tra rò rỉ** theo tên file. Đặt seed để tái lập.
- Huấn luyện có thể **dừng và tiếp tục** (checkpoint mỗi epoch). Có EarlyStopping và giảm learning rate tự động.
- Suy luận ổn định hơn nhờ **làm mượt 5 khung và ngưỡng uncertain**: thà báo "uncertain" còn hơn báo sai.
- **Đánh giá rất đầy đủ**: chỉ số từng lớp, ma trận nhầm lẫn, cặp lớp dễ nhầm, và **kiểm thử độ ổn định có định lượng** (FPS, độ trễ, tỷ lệ đổi nhãn, độ tin cậy) theo các tình huống gần, xa, che mặt.
- Có 3 cách dùng (menu console, webcam, Streamlit) và bộ script tự sinh báo cáo.

## 6. Nhược điểm / hạn chế
1. **Accuracy 62.8 %**. Lớp **fear** chỉ đạt recall 31 %, lớp sad 43 %. Mô hình **thiên về đoán neutral** (precision của neutral chỉ 0.49).
2. Trên webcam, **độ tin cậy trung bình chỉ 0.41–0.55**, và **khoảng 50–70 % khung có mặt bị gắn nhãn "uncertain"**. Trong thực tế mô hình thường không đưa ra được kết luận chắc chắn.
3. **Lệch miền dữ liệu (domain gap)**: FER-2013 gồm ảnh xám 48×48 lấy từ Internet, phần lớn là biểu cảm "diễn". Khuôn mặt từ webcam thật (biểu cảm tự nhiên, ánh sáng và góc khác) khác hẳn, nên độ tin cậy giảm.
4. **Haar Cascade** chỉ bắt tốt mặt nhìn thẳng, kém khi mặt nghiêng, thiếu sáng hoặc bị che. Nếu không tìm thấy mặt trong ảnh tĩnh, chương trình **dùng nguyên ảnh** làm khuôn mặt, nên kết quả có thể vô nghĩa.
5. Kiểm tra rò rỉ dữ liệu chỉ dựa trên **tên file**. FER-2013 có nhiều **ảnh trùng nội dung** nằm ở cả train lẫn test, nên vẫn có thể rò rỉ.
6. **Thời gian suy luận ~86–100 ms** cho một mô hình 48×48 khá chậm, do gọi `model.predict()` cho từng khung (overhead lớn). Mỗi khung chỉ xử lý một mặt trong phần đo hiệu năng.
7. Đường dẫn dữ liệu tuyệt đối `E:\phyton\...`. Mô hình chỉ có định dạng `.keras`, chưa tối ưu cho thiết bị nhúng.
8. **Khung cắt mặt lúc huấn luyện và lúc chạy webcam khác nhau**: ảnh FER-2013 đã được **cắt sát mặt sẵn** (không chạy Haar khi huấn luyện), còn webcam cắt theo khung Haar **mở rộng thêm 20 % mỗi cạnh**. Vì vậy khuôn mặt webcam chiếm diện tích nhỏ hơn trong ảnh 48×48, cộng thêm vào lệch miền dữ liệu ở mục 3.
9. **CLAHE lưới 8×8 trên ảnh chỉ 48×48** nên mỗi ô chỉ có 6×6 điểm ảnh. Cân bằng ở mức rất cục bộ có thể khuếch đại nhiễu nén JPEG và làm mất độ chuyển sáng tự nhiên của khuôn mặt.
10. Danh sách file được lấy bằng `os.listdir` (thứ tự **phụ thuộc hệ điều hành**) trước khi xáo trộn, nên cùng seed 42 nhưng chạy trên máy khác có thể ra **cách chia khác**. Nên sắp xếp (`sorted`) trước khi xáo trộn.

## 7. Hướng khắc phục & tối ưu
- **Mô hình mạnh hơn**: transfer learning (VGG-Face, ResNet18, EfficientNet-B0, MobileNetV3) với ảnh phóng lên 96–112 px; dùng **FER+** (nhãn đã làm sạch) hoặc **AffectNet / RAF-DB** cho biểu cảm tự nhiên. Trên FER-2013 các mô hình tốt hiện đạt khoảng 73–76 %.
- Xử lý các lớp yếu: **focal loss**, label smoothing, tăng cường mạnh hơn (MixUp/CutMix, đổi độ sáng, che ngẫu nhiên). Tăng dữ liệu cho fear/sad. Test-time augmentation (ảnh + ảnh lật).
- **Phát hiện mặt tốt hơn**: thay Haar bằng **YuNet** (OpenCV DNN), MediaPipe Face Detection hoặc RetinaFace. **Căn chỉnh mặt** theo landmark mắt trước khi cắt. Báo "không thấy mặt" thay vì dùng nguyên ảnh.
- **Tăng tốc**: gọi trực tiếp `model(x, training=False)` hoặc dồn nhiều mặt vào một batch; chuyển sang **TFLite/ONNX** kèm lượng tử hoá INT8; chỉ chạy mô hình mỗi N khung kết hợp theo dõi khuôn mặt (tracking).
- Loại ảnh trùng bằng **perceptual hash** trước khi chia tập. Hiệu chỉnh độ tin cậy (temperature scaling) để ngưỡng 0.45 có ý nghĩa hơn.
- Dùng đường dẫn tương đối hoặc tham số dòng lệnh. Thêm script tải dataset tự động.

## 🔐 Lỗ hổng còn tồn tại & hướng khắc phục (dành cho người tải về sử dụng)

> Đánh giá tĩnh mã nguồn ngày 13/12/2026. Dự án phục vụ **học tập**, chưa được kiểm thử bảo mật để dùng trong môi trường thật. Nếu tải về sử dụng, hãy đọc bảng dưới và khắc phục các mục 🔴 trước khi triển khai.

| # | Lỗ hổng | Vị trí | Mức | Rủi ro | Cách khắc phục |
|:-:|---|---|:-:|---|---|
| 1 | Nạp file mô hình `.keras` từ nguồn không tin cậy | `run_webcam.py` (`load_fer_model`, `_load_model_without_quantization_config`) | 🟠 Trung bình | File mô hình bị chỉnh sửa (ví dụ có lớp `Lambda`) có thể chạy mã tuỳ ý khi nạp | Chỉ dùng `best_fer_model.keras` trong repo hoặc tự huấn luyện; không bao giờ bật `safe_mode=False` |
| 2 | Streamlit mở webcam của máy chủ | `app.py` (`open_camera_once`) + `streamlit run` | 🟠 Trung bình | Nếu chạy trên mạng LAN, người khác mở giao diện và bấm *Bật camera* là bật webcam trên máy của bạn | Chạy với `--server.address 127.0.0.1`; tắt ứng dụng khi không dùng |
| 3 | Đường dẫn tuyệt đối viết cứng (`C:\…`) | `train_fer.py` (`RAW_TRAIN_DIR`, `RAW_TEST_DIR`) | 🟡 Thấp | Chạy trên máy khác sẽ lỗi, hoặc ghi/ghi đè file vào thư mục ngoài ý muốn nếu thư mục đó tồn tại | Đổi sang đường dẫn tương đối theo thư mục dự án (`pathlib.Path(__file__).parent`) hoặc tham số dòng lệnh |
| 4 | Thư viện không ghim phiên bản | `requirements.txt` | 🟡 Thấp | Cài vào thời điểm khác có thể kéo bản mới không tương thích hoặc bản đã bị lỗi bảo mật | Tạo môi trường ảo (`python -m venv .venv`), cài rồi `pip freeze > requirements.lock`; kiểm tra bằng `pip-audit` |

### ✅ Checklist trước khi chạy

- [ ] Chạy giao diện ở `127.0.0.1`.
- [ ] Không nạp mô hình `.keras` tải từ nguồn lạ.

---
*Đồ án Thị giác máy tính – Đề tài 13 · Python, TensorFlow/Keras, OpenCV, Streamlit.*
