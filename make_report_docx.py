from pathlib import Path
import csv

from docx import Document
from docx.enum.table import WD_CELL_VERTICAL_ALIGNMENT, WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Inches, Pt, RGBColor


ROOT = Path(__file__).resolve().parent
EVAL = ROOT / "evaluation_results"
OUT = ROOT / "Bao_cao_luu_do_nhan_dien_cam_xuc_chuan_tieng_viet.docx"


def set_font(run, size=12, bold=False, color=None, italic=False):
    run.font.name = "Times New Roman"
    run._element.rPr.rFonts.set(qn("w:eastAsia"), "Times New Roman")
    run.font.size = Pt(size)
    run.bold = bold
    run.italic = italic
    if color:
        run.font.color.rgb = RGBColor(*color)


def shade(cell, fill):
    tc_pr = cell._tc.get_or_add_tcPr()
    shd = tc_pr.find(qn("w:shd"))
    if shd is None:
        shd = OxmlElement("w:shd")
        tc_pr.append(shd)
    shd.set(qn("w:fill"), fill)


def cell_text(cell, text, bold=False, fill=None, align=WD_ALIGN_PARAGRAPH.CENTER):
    cell.text = ""
    cell.vertical_alignment = WD_CELL_VERTICAL_ALIGNMENT.CENTER
    paragraph = cell.paragraphs[0]
    paragraph.alignment = align
    paragraph.paragraph_format.space_after = Pt(0)
    run = paragraph.add_run(str(text))
    set_font(run, size=11, bold=bold)
    if fill:
        shade(cell, fill)


def add_heading(doc, text, level=1):
    paragraph = doc.add_heading("", level=level)
    paragraph.alignment = WD_ALIGN_PARAGRAPH.LEFT
    paragraph.paragraph_format.space_before = Pt(10)
    paragraph.paragraph_format.space_after = Pt(4)
    run = paragraph.add_run(text)
    set_font(run, size=14 if level == 1 else 13, bold=True, color=(31, 78, 121))
    return paragraph


def add_paragraph(doc, text, align=WD_ALIGN_PARAGRAPH.JUSTIFY, bold=False):
    paragraph = doc.add_paragraph()
    paragraph.alignment = align
    paragraph.paragraph_format.line_spacing = 1.15
    paragraph.paragraph_format.space_after = Pt(4)
    run = paragraph.add_run(text)
    set_font(run, size=12, bold=bold)
    return paragraph


def add_bullet(doc, text):
    paragraph = doc.add_paragraph(style="List Bullet")
    paragraph.paragraph_format.space_after = Pt(2)
    run = paragraph.add_run(text)
    set_font(run, size=12)


def add_number(doc, text):
    paragraph = doc.add_paragraph(style="List Number")
    paragraph.paragraph_format.space_after = Pt(2)
    run = paragraph.add_run(text)
    set_font(run, size=12)


def read_csv_summary():
    with (EVAL / "data_split_summary.csv").open(encoding="utf-8") as file:
        rows = list(csv.DictReader(file))
    return {row["class"]: row for row in rows}


def read_test_summary():
    metrics = {}
    with (EVAL / "test_summary.txt").open(encoding="utf-8") as file:
        for line in file:
            if ":" in line:
                key, value = line.strip().split(":", 1)
                metrics[key.strip()] = value.strip()
    return metrics


def format_int(value):
    return f"{int(value):,}".replace(",", ".")


def main():
    summary = read_csv_summary()
    metrics = read_test_summary()
    total = summary["TOTAL"]
    accuracy = float(metrics["Test accuracy"]) * 100
    loss = float(metrics["Test loss"])

    doc = Document()
    section = doc.sections[0]
    section.top_margin = Inches(0.7)
    section.bottom_margin = Inches(0.7)
    section.left_margin = Inches(0.8)
    section.right_margin = Inches(0.8)

    for style_name in ["Normal", "List Bullet", "List Number"]:
        style = doc.styles[style_name]
        style.font.name = "Times New Roman"
        style._element.rPr.rFonts.set(qn("w:eastAsia"), "Times New Roman")
        style.font.size = Pt(12)

    title = doc.add_paragraph()
    title.alignment = WD_ALIGN_PARAGRAPH.CENTER
    title.paragraph_format.space_after = Pt(12)
    title_run = title.add_run(
        "BÁO CÁO LƯU ĐỒ HOẠT ĐỘNG DỰ ÁN\n"
        "NHẬN DIỆN CẢM XÚC GƯƠNG MẶT QUA CAMERA"
    )
    set_font(title_run, size=16, bold=True)

    add_paragraph(
        doc,
        "Dự án sử dụng dữ liệu FER-2013, tiền xử lý ảnh khuôn mặt bằng OpenCV, "
        "sau đó đưa ảnh đã chuẩn hóa vào mô hình CNN để phân loại 7 cảm xúc: "
        "angry, disgust, fear, happy, sad, surprise, neutral.",
    )

    add_heading(doc, "1. Tổng quan dữ liệu")
    add_paragraph(doc, f"Tổng số ảnh sau khi gộp dữ liệu train/test gốc và chia lại: {format_int(total['total'])} ảnh.")
    add_paragraph(doc, "Tỉ lệ chia trong code train_fer.py: TRAIN_RATIO = 70%, VAL_RATIO = 15%, TEST_RATIO = 15%.")
    add_paragraph(
        doc,
        f"Số lượng thực tế sau chia: train = {format_int(total['train'])} ảnh, "
        f"validation = {format_int(total['val'])} ảnh, test = {format_int(total['test'])} ảnh.",
    )

    table = doc.add_table(rows=1, cols=5)
    table.alignment = WD_TABLE_ALIGNMENT.CENTER
    table.style = "Table Grid"
    for index, header in enumerate(["Lớp cảm xúc", "Train", "Validation", "Test", "Tổng"]):
        cell_text(table.rows[0].cells[index], header, bold=True, fill="D9EAF7")
    for cls in ["angry", "disgust", "fear", "happy", "sad", "surprise", "neutral", "TOTAL"]:
        cells = table.add_row().cells
        row = summary[cls]
        values = [cls, row["train"], row["val"], row["test"], row["total"]]
        for index, value in enumerate(values):
            cell_text(cells[index], value, bold=(cls == "TOTAL"), fill=("E2F0D9" if cls == "TOTAL" else None))

    add_heading(doc, "2. Lưu đồ hoạt động tổng quát")
    flow_steps = [
        "Thu thập dữ liệu FER-2013",
        "Gộp thư mục train/test gốc",
        "Chia lại dữ liệu: 70% train - 15% validation - 15% test",
        "Tiền xử lý ảnh: grayscale, phát hiện mặt, padding, crop, resize 48x48, CLAHE, chuẩn hóa [0,1]",
        "Tăng cường dữ liệu train: xoay, dịch, zoom, lật ngang",
        "Đưa ảnh vào mô hình CNN",
        "Huấn luyện bằng Adam và categorical crossentropy",
        "Lưu checkpoint tốt nhất: best_fer_model.keras",
        "Đánh giá trên tập test",
        "Nhận diện thời gian thực qua camera laptop trong Streamlit",
    ]
    flow_table = doc.add_table(rows=len(flow_steps), cols=1)
    flow_table.alignment = WD_TABLE_ALIGNMENT.CENTER
    flow_table.style = "Table Grid"
    for index, step in enumerate(flow_steps):
        text = f"{index + 1}. {step}" if index == len(flow_steps) - 1 else f"{index + 1}. {step}\n↓"
        fill = "F8CBAD" if index == 0 else ("D9EAD3" if index == len(flow_steps) - 1 else None)
        cell_text(flow_table.rows[index].cells[0], text, bold=index in [0, len(flow_steps) - 1], fill=fill)

    add_heading(doc, "3. Pipeline tiền xử lý ảnh")
    preprocessing_steps = [
        ("Ảnh đầu vào", "Ảnh từ dataset hoặc frame BGR từ webcam."),
        ("Chuyển grayscale", "Frame màu từ webcam được chuyển sang ảnh xám bằng cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)."),
        ("Phát hiện khuôn mặt", "Dùng Haar Cascade: haarcascade_frontalface_default.xml với detectMultiScale(scaleFactor=1.1, minNeighbors=5, minSize=(30,30))."),
        ("Padding bounding box", "Mở rộng vùng mặt thêm FACE_PADDING_RATIO = 0.20 để không cắt sát trán, cằm hoặc mép mặt."),
        ("Crop ROI khuôn mặt", "Cắt vùng khuôn mặt bằng gray[y0:y1, x0:x1] theo bounding box đã padding."),
        ("Resize", "Đưa ROI về 48x48, đúng kích thước FER-2013 và input CNN."),
        ("CLAHE", "Cân bằng histogram thích nghi bằng cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8,8)) để giảm ảnh hưởng ánh sáng."),
        ("Chuẩn hóa", "Đổi sang float32 và chia 255.0 để pixel nằm trong khoảng [0,1]."),
        ("Định dạng tensor", "Thêm channel và batch dimension: (48,48,1) -> (1,48,48,1)."),
    ]
    pre_table = doc.add_table(rows=1, cols=2)
    pre_table.alignment = WD_TABLE_ALIGNMENT.CENTER
    pre_table.style = "Table Grid"
    cell_text(pre_table.rows[0].cells[0], "Bước", bold=True, fill="D9EAF7")
    cell_text(pre_table.rows[0].cells[1], "Mô tả", bold=True, fill="D9EAF7")
    for name, description in preprocessing_steps:
        cells = pre_table.add_row().cells
        cell_text(cells[0], name, bold=True)
        cell_text(cells[1], description, align=WD_ALIGN_PARAGRAPH.JUSTIFY)

    add_heading(doc, "4. Thuật toán và kiến trúc CNN")
    add_paragraph(
        doc,
        "Thuật toán nhận diện cảm xúc là Convolutional Neural Network (CNN). "
        "Haar Cascade chỉ dùng để phát hiện vùng khuôn mặt; CNN là mô hình chính phân loại cảm xúc.",
    )
    cnn_items = [
        "Input: ảnh xám kích thước 48 x 48 x 1.",
        "Khối 1: Conv2D(32) + BatchNormalization + Conv2D(32) + BatchNormalization + MaxPooling2D + Dropout(0.25).",
        "Khối 2: Conv2D(64) + BatchNormalization + Conv2D(64) + BatchNormalization + MaxPooling2D + Dropout(0.25).",
        "Khối 3: Conv2D(128) + BatchNormalization + Conv2D(128) + BatchNormalization + MaxPooling2D + Dropout(0.30).",
        "Khối 4: Conv2D(256) + BatchNormalization + MaxPooling2D + Dropout(0.30).",
        "Phân loại: GlobalAveragePooling2D + Dense(256, relu) + BatchNormalization + Dropout(0.50) + Dense(7, softmax).",
        "Bộ tối ưu: Adam, learning_rate = 1e-3; hàm mất mát: categorical_crossentropy; metric: accuracy.",
        "Callback: EarlyStopping, ReduceLROnPlateau và ModelCheckpoint để lưu best_fer_model.keras.",
    ]
    for item in cnn_items:
        add_bullet(doc, item)

    add_heading(doc, "5. Kết quả đánh giá")
    add_paragraph(doc, f"Checkpoint tốt nhất: {metrics.get('Best checkpoint', 'best_fer_model.keras')}")
    add_paragraph(doc, f"Test loss: {loss:.6f}")
    add_paragraph(doc, f"Test accuracy: {accuracy:.2f}%")
    add_paragraph(doc, f"Lớp có recall thấp nhất: {metrics.get('Lowest recall', '')}.")
    add_paragraph(doc, f"Lớp có F1-score thấp nhất: {metrics.get('Lowest F1-score', '')}.")
    add_paragraph(doc, f"Cặp nhầm lẫn nhiều nhất: {metrics.get('Most confused pair (actual -> predicted)', '')}.")

    history = EVAL / "training_history.png"
    if history.exists():
        add_heading(doc, "6. Biểu đồ huấn luyện")
        doc.add_picture(str(history), width=Inches(5.8))

    matrix = EVAL / "confusion_matrix.png"
    if matrix.exists():
        add_heading(doc, "7. Ma trận nhầm lẫn")
        doc.add_picture(str(matrix), width=Inches(5.2))

    add_heading(doc, "8. Luồng chạy thực tế trên Streamlit")
    streamlit_steps = [
        "Streamlit load best_fer_model.keras một lần bằng cache_resource.",
        "Mở camera laptop bằng cv2.VideoCapture(camera_index), mặc định camera_index = 0.",
        "Đọc từng frame từ camera.",
        "Áp dụng đúng pipeline tiền xử lý như lúc train: grayscale -> detect face -> padding/crop -> resize -> CLAHE -> normalize.",
        "CNN dự đoán xác suất của 7 cảm xúc.",
        "Làm mượt dự đoán bằng moving average trong EmotionSmoother.",
        "Vẽ bounding box, nhãn cảm xúc, confidence, FPS và hiển thị trực tiếp trên giao diện Streamlit.",
    ]
    for item in streamlit_steps:
        add_number(doc, item)

    add_paragraph(
        doc,
        "Kết luận: Dự án kết hợp Haar Cascade để định vị khuôn mặt, pipeline tiền xử lý ảnh nhất quán giữa train và webcam, "
        "và CNN để phân loại 7 cảm xúc. Kết quả test accuracy hiện tại là 62.82% trên 5.390 ảnh test.",
    )

    note = doc.add_paragraph()
    note.alignment = WD_ALIGN_PARAGRAPH.CENTER
    run = note.add_run("Báo cáo được tạo từ mã nguồn và kết quả đánh giá hiện có trong thư mục evaluation_results của dự án.")
    set_font(run, size=11, italic=True, color=(89, 89, 89))

    doc.save(OUT)
    print(OUT)


if __name__ == "__main__":
    main()
