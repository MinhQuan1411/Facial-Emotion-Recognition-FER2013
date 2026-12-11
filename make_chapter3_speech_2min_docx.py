from pathlib import Path

from docx import Document
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml.ns import qn
from docx.shared import Inches, Pt, RGBColor


ROOT = Path(__file__).resolve().parent
OUT = ROOT / "Bai_noi_thuyet_trinh_Chuong_3_2_phut.docx"


def set_font(run, size=12, bold=False, color=None):
    run.font.name = "Times New Roman"
    run._element.rPr.rFonts.set(qn("w:eastAsia"), "Times New Roman")
    run.font.size = Pt(size)
    run.bold = bold
    if color is not None:
        run.font.color.rgb = RGBColor(*color)


def add_title(doc, text):
    paragraph = doc.add_paragraph()
    paragraph.alignment = WD_ALIGN_PARAGRAPH.CENTER
    paragraph.paragraph_format.space_after = Pt(10)
    run = paragraph.add_run(text)
    set_font(run, size=16, bold=True)


def add_para(doc, text):
    paragraph = doc.add_paragraph()
    paragraph.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
    paragraph.paragraph_format.line_spacing = 1.15
    paragraph.paragraph_format.space_after = Pt(6)
    run = paragraph.add_run(text)
    set_font(run, size=12)


def main():
    doc = Document()
    section = doc.sections[0]
    section.top_margin = Inches(0.75)
    section.bottom_margin = Inches(0.75)
    section.left_margin = Inches(0.85)
    section.right_margin = Inches(0.85)

    style = doc.styles["Normal"]
    style.font.name = "Times New Roman"
    style._element.rPr.rFonts.set(qn("w:eastAsia"), "Times New Roman")
    style.font.size = Pt(12)

    add_title(doc, "BÀI NÓI THUYẾT TRÌNH CHƯƠNG 3 - BẢN 2 PHÚT")

    add_para(
        doc,
        "Chương 3 trình bày quá trình xây dựng và huấn luyện mô hình phân loại cảm xúc khuôn mặt. "
        "Quy trình tổng thể của hệ thống gồm các bước: sử dụng dữ liệu FER2013, chia dữ liệu, tiền xử lý ảnh, đưa vào mô hình CNN, huấn luyện, lưu mô hình tốt nhất và đánh giá kết quả.",
    )

    add_para(
        doc,
        "Bộ dữ liệu FER2013 gồm ảnh khuôn mặt dạng grayscale kích thước 48 x 48, với 7 lớp cảm xúc: Angry, Disgust, Fear, Happy, Sad, Surprise và Neutral. "
        "Trong đề tài, dữ liệu được chia thành 70% train, 15% validation và 15% test. Cách chia này giúp mô hình có dữ liệu để học, có tập validation để theo dõi trong quá trình huấn luyện và có tập test để đánh giá cuối cùng.",
    )

    add_para(
        doc,
        "Pipeline tiền xử lý gồm: phát hiện khuôn mặt bằng Haar Cascade, mở rộng bounding box bằng padding 20%, crop vùng khuôn mặt, chuyển ảnh sang grayscale nếu cần, resize về 48 x 48, áp dụng CLAHE để tăng tương phản và chuẩn hóa pixel về khoảng [0,1]. "
        "Điểm quan trọng là cùng một quy trình tiền xử lý được dùng cho cả lúc train và lúc chạy webcam, giúp dữ liệu đầu vào luôn nhất quán.",
    )

    add_para(
        doc,
        "Mô hình được sử dụng là CNN. Kiến trúc gồm nhiều khối Conv2D để học đặc trưng khuôn mặt, Batch Normalization để ổn định quá trình học, MaxPooling để giảm kích thước đặc trưng và Dropout để hạn chế overfitting. "
        "Phần cuối của mạng dùng Global Average Pooling, Dense và Softmax để phân loại ảnh thành 7 cảm xúc.",
    )

    add_para(
        doc,
        "Trong quá trình huấn luyện, mô hình sử dụng hàm mất mát Categorical Cross-Entropy và bộ tối ưu Adam. "
        "Các callback như EarlyStopping, ReduceLROnPlateau và ModelCheckpoint được dùng để kiểm soát overfitting, điều chỉnh learning rate và lưu mô hình tốt nhất với tên best_fer_model.keras.",
    )

    add_para(
        doc,
        "Sau khi huấn luyện, mô hình được dùng để nhận diện cảm xúc trên ảnh tĩnh và webcam. Với webcam, mỗi frame được phát hiện mặt, tiền xử lý giống lúc train, đưa vào CNN và xuất ra cảm xúc có xác suất cao nhất. "
        "Hệ thống cũng theo dõi các chỉ số như FPS, latency, confidence và độ ổn định nhãn.",
    )

    add_para(
        doc,
        "Tóm lại, Chương 3 đã xây dựng được một pipeline hoàn chỉnh từ dữ liệu FER2013 đến mô hình CNN và triển khai nhận diện thực tế. "
        "Điểm chính của chương là đảm bảo dữ liệu được xử lý nhất quán, mô hình được huấn luyện có kiểm soát và kết quả có thể dùng cho nhận diện cảm xúc qua camera.",
    )

    doc.save(OUT)
    print(OUT)


if __name__ == "__main__":
    main()
