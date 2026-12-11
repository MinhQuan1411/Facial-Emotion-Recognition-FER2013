from pathlib import Path

from docx import Document
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml.ns import qn
from docx.shared import Inches, Pt, RGBColor


ROOT = Path(__file__).resolve().parent
OUT = ROOT / "Bai_noi_thuyet_trinh_Chuong_3.docx"


def set_font(run, size=12, bold=False, italic=False, color=None):
    run.font.name = "Times New Roman"
    run._element.rPr.rFonts.set(qn("w:eastAsia"), "Times New Roman")
    run.font.size = Pt(size)
    run.bold = bold
    run.italic = italic
    if color is not None:
        run.font.color.rgb = RGBColor(*color)


def add_title(doc, text):
    paragraph = doc.add_paragraph()
    paragraph.alignment = WD_ALIGN_PARAGRAPH.CENTER
    paragraph.paragraph_format.space_after = Pt(12)
    run = paragraph.add_run(text)
    set_font(run, size=16, bold=True)


def add_heading(doc, text):
    paragraph = doc.add_paragraph()
    paragraph.paragraph_format.space_before = Pt(10)
    paragraph.paragraph_format.space_after = Pt(4)
    run = paragraph.add_run(text)
    set_font(run, size=14, bold=True, color=(31, 78, 121))


def add_para(doc, text, bold=False, italic=False):
    paragraph = doc.add_paragraph()
    paragraph.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
    paragraph.paragraph_format.line_spacing = 1.15
    paragraph.paragraph_format.space_after = Pt(5)
    run = paragraph.add_run(text)
    set_font(run, size=12, bold=bold, italic=italic)


def add_note(doc, text):
    paragraph = doc.add_paragraph()
    paragraph.alignment = WD_ALIGN_PARAGRAPH.LEFT
    paragraph.paragraph_format.space_after = Pt(4)
    run = paragraph.add_run(text)
    set_font(run, size=11, italic=True, color=(89, 89, 89))


def main():
    doc = Document()
    section = doc.sections[0]
    section.top_margin = Inches(0.7)
    section.bottom_margin = Inches(0.7)
    section.left_margin = Inches(0.85)
    section.right_margin = Inches(0.85)

    for style_name in ["Normal", "List Bullet", "List Number"]:
        style = doc.styles[style_name]
        style.font.name = "Times New Roman"
        style._element.rPr.rFonts.set(qn("w:eastAsia"), "Times New Roman")
        style.font.size = Pt(12)

    add_title(
        doc,
        "BÀI NÓI THUYẾT TRÌNH\n"
        "CHƯƠNG 3: XÂY DỰNG VÀ HUẤN LUYỆN MÔ HÌNH PHÂN LOẠI CẢM XÚC KHUÔN MẶT",
    )

    add_note(doc, "Gợi ý sử dụng: Đây là bản lời thoại để đọc khi thuyết trình. Có thể nói chậm, ngắt theo từng mục và chỉ vào hình/bảng tương ứng trong slide hoặc báo cáo.")

    add_heading(doc, "1. Mở đầu chương 3")
    add_para(
        doc,
        "Kính thưa thầy cô và các bạn, ở Chương 3 em trình bày quá trình xây dựng và huấn luyện mô hình phân loại cảm xúc khuôn mặt. "
        "Nếu Chương 2 là phần cơ sở lý thuyết, thì Chương 3 là phần triển khai cụ thể trong dự án: từ dữ liệu FER2013, qua tiền xử lý, đưa vào mô hình CNN, huấn luyện, lưu mô hình tốt nhất và cuối cùng dùng mô hình đó để nhận diện cảm xúc trên ảnh hoặc webcam.",
    )
    add_para(
        doc,
        "Quy trình tổng thể của hệ thống có thể hiểu ngắn gọn như sau: dữ liệu FER2013 được chia thành tập train, validation và test; ảnh được tiền xử lý về đúng định dạng; sau đó ảnh được đưa vào CNN để học đặc trưng và phân loại thành 7 cảm xúc. "
        "Sau khi huấn luyện xong, mô hình tốt nhất được lưu lại dưới tên best_fer_model.keras để dùng cho bước đánh giá và nhận diện thời gian thực.",
    )

    add_heading(doc, "2. Quy trình tổng thể xây dựng hệ thống")
    add_para(
        doc,
        "Trong dự án này, hệ thống được xây dựng theo hai luồng chính. Luồng thứ nhất là luồng huấn luyện, bắt đầu từ bộ dữ liệu FER2013, sau đó chia dữ liệu, tiền xử lý ảnh, đưa vào CNN, huấn luyện và lưu mô hình tốt nhất. "
        "Luồng thứ hai là luồng suy luận, tức là khi người dùng đưa ảnh hoặc bật webcam, hệ thống sẽ phát hiện khuôn mặt, cắt vùng mặt, tiền xử lý giống lúc train, đưa vào CNN và xuất ra cảm xúc dự đoán bằng Softmax.",
    )
    add_para(
        doc,
        "Điểm quan trọng ở đây là nguyên tắc nhất quán giữa train và inference. Nghĩa là ảnh khi huấn luyện và ảnh khi chạy thực tế phải được xử lý giống nhau. "
        "Vì vậy, dự án tách riêng file fer_preprocessing.py để dùng chung các bước như phát hiện mặt, padding, crop, CLAHE, resize và chuẩn hóa. Cách làm này giúp tránh tình trạng model học một kiểu dữ liệu nhưng khi chạy webcam lại nhận một kiểu dữ liệu khác.",
    )

    add_heading(doc, "3. Tổ chức các file chính trong chương trình")
    add_para(
        doc,
        "Về mặt mã nguồn, hệ thống được tổ chức thành các file chính. File main.py đóng vai trò điều khiển trung tâm, cho phép người dùng chọn train, chạy webcam, chạy ảnh tĩnh hoặc kiểm thử độ ổn định. "
        "File fer_preprocessing.py chứa toàn bộ pipeline tiền xử lý dùng chung. File train_fer.py phụ trách chia dữ liệu, augmentation, class weight, xây dựng CNN, huấn luyện và đánh giá. "
        "File run_webcam.py dùng để nạp mô hình đã train và nhận diện cảm xúc trên ảnh hoặc webcam.",
    )
    add_para(
        doc,
        "Ngoài ra, trong phiên bản nâng cấp, app.py được bổ sung để hiển thị camera trực tiếp trên giao diện Streamlit. Nhờ vậy, người dùng có thể bật camera laptop và xem kết quả nhận diện cảm xúc ngay trong ứng dụng web.",
    )

    add_heading(doc, "4. Chuẩn bị và tổ chức dữ liệu FER2013")
    add_para(
        doc,
        "Bộ dữ liệu chính được sử dụng là FER2013. Đây là bộ dữ liệu ảnh khuôn mặt dạng grayscale, kích thước 48 x 48 pixel. "
        "Dữ liệu gồm 7 lớp cảm xúc: Angry, Disgust, Fear, Happy, Sad, Surprise và Neutral.",
    )
    add_para(
        doc,
        "Trong code, dữ liệu gốc được gộp lại và chia lại thành ba tập: 70% cho train, 15% cho validation và 15% cho test. "
        "Cụ thể, tổng cộng có 35.887 ảnh, trong đó 25.117 ảnh dùng để huấn luyện, 5.380 ảnh dùng để validation và 5.390 ảnh dùng để test. "
        "Việc tách riêng validation và test giúp đánh giá mô hình khách quan hơn, tránh chỉ nhìn vào kết quả học trên tập train.",
    )

    add_heading(doc, "5. Quy trình tiền xử lý dữ liệu")
    add_para(
        doc,
        "Tiền xử lý là bước rất quan trọng vì dữ liệu đầu vào cần được đưa về đúng định dạng mà CNN có thể học được. "
        "Trong dự án này, pipeline tiền xử lý gồm các bước: phát hiện khuôn mặt bằng Haar Cascade, mở rộng bounding box bằng padding 20%, crop vùng khuôn mặt ROI, chuyển ảnh sang grayscale nếu ảnh đầu vào là ảnh màu, resize về 48 x 48, áp dụng CLAHE và chuẩn hóa pixel về khoảng [0,1].",
    )
    add_para(
        doc,
        "Haar Cascade được dùng để xác định vị trí khuôn mặt trong ảnh. Sau khi có vùng mặt, hệ thống không cắt sát ngay mà mở rộng thêm 20% để giữ lại vùng trán, cằm và viền khuôn mặt. "
        "Điều này giúp model có thêm ngữ cảnh biểu cảm, đặc biệt là vùng mắt, lông mày và miệng.",
    )
    add_para(
        doc,
        "Sau đó, ảnh được resize về 48 x 48 để khớp với kích thước gốc của FER2013 và input của CNN. "
        "CLAHE được dùng để tăng tương phản cục bộ, giúp ảnh khuôn mặt rõ hơn trong điều kiện ánh sáng khác nhau. Cuối cùng, pixel được chuẩn hóa từ miền 0 đến 255 về miền 0 đến 1 để quá trình học ổn định hơn.",
    )
    add_para(
        doc,
        "Trong lúc train, dự án còn sử dụng Data Augmentation như xoay nhẹ, dịch ảnh, zoom và lật ngang. Mục đích là tạo thêm biến thể dữ liệu, giúp model bớt phụ thuộc vào một tư thế hoặc một điều kiện ảnh cố định. "
        "Ngoài ra, Class Weight cũng được dùng vì dữ liệu FER2013 bị mất cân bằng, ví dụ lớp Happy có nhiều ảnh hơn rất nhiều so với lớp Disgust.",
    )

    add_heading(doc, "6. Xây dựng kiến trúc CNN")
    add_para(
        doc,
        "Mô hình chính của đề tài là CNN, tức mạng nơ-ron tích chập. CNN phù hợp với bài toán ảnh vì nó có khả năng tự học các đặc trưng thị giác như cạnh, vùng mắt, miệng, lông mày, nếp nhăn và cấu trúc khuôn mặt. "
        "Đầu vào của mô hình là ảnh xám kích thước 48 x 48 x 1.",
    )
    add_para(
        doc,
        "Kiến trúc CNN trong dự án gồm bốn khối trích xuất đặc trưng. Số filter tăng dần từ 32, 64, 128 đến 256. "
        "Trong mỗi khối có Conv2D để học đặc trưng, ReLU để tạo phi tuyến, Batch Normalization để ổn định quá trình học, MaxPooling để giảm kích thước đặc trưng và Dropout để hạn chế overfitting.",
    )
    add_para(
        doc,
        "Sau các khối tích chập, mô hình dùng Global Average Pooling rồi đến Dense 256 neuron, Batch Normalization, Dropout và cuối cùng là Dense 7 neuron với Softmax. "
        "Softmax trả về xác suất cho 7 cảm xúc, và cảm xúc có xác suất cao nhất sẽ được chọn làm kết quả dự đoán.",
    )

    add_heading(doc, "7. Thiết lập và thực hiện huấn luyện mô hình")
    add_para(
        doc,
        "Trong quá trình huấn luyện, mô hình dùng hàm mất mát Categorical Cross-Entropy vì đây là bài toán phân loại nhiều lớp. "
        "Bộ tối ưu được sử dụng là Adam, giúp cập nhật trọng số của mạng trong quá trình học. Metric chính trong lúc train là accuracy.",
    )
    add_para(
        doc,
        "Để kiểm soát quá trình huấn luyện, dự án sử dụng các callback gồm EarlyStopping, ReduceLROnPlateau và ModelCheckpoint. "
        "EarlyStopping giúp dừng huấn luyện khi validation loss không còn cải thiện, tránh học quá lâu dẫn đến overfitting. ReduceLROnPlateau tự động giảm learning rate khi model học chậm lại. ModelCheckpoint lưu lại mô hình tốt nhất dựa trên validation accuracy.",
    )
    add_para(
        doc,
        "Sau khi huấn luyện, mô hình tốt nhất được lưu thành best_fer_model.keras. Đây là file model được sử dụng cho bước đánh giá trên tập test và cho chức năng nhận diện cảm xúc qua ảnh hoặc webcam.",
    )

    add_heading(doc, "8. Module nhận diện trên ảnh và webcam")
    add_para(
        doc,
        "Sau khi có mô hình đã huấn luyện, hệ thống có thể nhận diện cảm xúc trên ảnh tĩnh hoặc webcam. Với webcam, mỗi frame được đọc từ camera, chuyển sang ảnh xám, phát hiện khuôn mặt, crop vùng mặt, tiền xử lý giống lúc train, sau đó đưa vào CNN để dự đoán.",
    )
    add_para(
        doc,
        "Để kết quả hiển thị ổn định hơn, hệ thống sử dụng Moving Average để làm mượt xác suất dự đoán qua nhiều frame liên tiếp. "
        "Ngoài ra còn có ngưỡng confidence, nếu độ tin cậy thấp thì kết quả có thể được xem là uncertain. Hệ thống cũng ghi nhận các thông số như FPS, latency, confidence trung bình và số lần nhãn bị thay đổi.",
    )

    add_heading(doc, "9. Quy trình đánh giá và kiểm thử")
    add_para(
        doc,
        "Sau khi train, mô hình được đánh giá bằng nhiều chỉ số như accuracy, precision, recall, f1-score và confusion matrix. "
        "Accuracy cho biết độ đúng tổng thể, precision cho biết khi model đoán một cảm xúc thì độ tin cậy ra sao, recall cho biết model có bỏ sót cảm xúc đó nhiều không, còn f1-score là chỉ số cân bằng giữa precision và recall.",
    )
    add_para(
        doc,
        "Confusion matrix giúp phân tích model hay nhầm lớp nào với lớp nào. Trong bài toán cảm xúc khuôn mặt, điều này rất quan trọng vì một số cảm xúc có biểu hiện khá gần nhau, ví dụ Sad có thể bị nhầm với Neutral hoặc Fear có thể bị nhầm với Angry.",
    )
    add_para(
        doc,
        "Ngoài đánh giá trên tập test, hệ thống còn có các kịch bản kiểm thử webcam như normal, low light, face left, face right, near, far và partial occlusion. "
        "Các kịch bản này giúp khảo sát độ ổn định của hệ thống khi chạy trong điều kiện thực tế.",
    )

    add_heading(doc, "10. Kết luận phần trình bày chương 3")
    add_para(
        doc,
        "Tóm lại, Chương 3 đã trình bày toàn bộ quá trình xây dựng mô hình phân loại cảm xúc khuôn mặt, từ tổ chức dữ liệu FER2013, xây dựng pipeline tiền xử lý, thiết kế CNN, huấn luyện, lưu mô hình tốt nhất, đến triển khai nhận diện trên ảnh và webcam.",
    )
    add_para(
        doc,
        "Điểm quan trọng nhất của chương này là hệ thống đảm bảo tính nhất quán giữa huấn luyện và suy luận. Cùng một pipeline tiền xử lý được dùng cho cả dữ liệu train và dữ liệu webcam thực tế. "
        "Nhờ đó, mô hình CNN có thể nhận đầu vào đúng định dạng đã học và đưa ra dự đoán cảm xúc một cách ổn định hơn.",
    )
    add_para(
        doc,
        "Em xin kết thúc phần trình bày Chương 3 tại đây. Ở chương tiếp theo, em sẽ trình bày kết quả thực nghiệm, bao gồm độ chính xác, các chỉ số đánh giá theo từng lớp và phân tích những trường hợp model còn nhầm lẫn.",
    )

    add_heading(doc, "11. Bản nói rút gọn khi thiếu thời gian")
    add_para(
        doc,
        "Nếu thời gian trình bày ngắn, em có thể nói tóm tắt như sau:",
        bold=True,
    )
    add_para(
        doc,
        "Chương 3 trình bày quá trình xây dựng và huấn luyện mô hình nhận diện cảm xúc khuôn mặt. Dữ liệu sử dụng là FER2013 gồm 7 cảm xúc, ảnh xám 48 x 48. "
        "Dữ liệu được chia thành 70% train, 15% validation và 15% test. Ảnh đầu vào được phát hiện mặt bằng Haar Cascade, padding 20%, crop ROI, resize 48 x 48, áp dụng CLAHE và chuẩn hóa pixel về [0,1]. "
        "Mô hình sử dụng CNN với các khối Conv2D, Batch Normalization, MaxPooling và Dropout; cuối mạng là Dense và Softmax để phân loại 7 cảm xúc. "
        "Quá trình train dùng Adam, Categorical Cross-Entropy và các callback như EarlyStopping, ReduceLROnPlateau, ModelCheckpoint để lưu best_fer_model.keras. "
        "Sau khi train, model được dùng để nhận diện cảm xúc trên ảnh và webcam, đồng thời được đánh giá bằng accuracy, precision, recall, f1-score và confusion matrix.",
    )

    doc.save(OUT)
    print(OUT)


if __name__ == "__main__":
    main()
