from pathlib import Path
from docx import Document
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml.ns import qn
from docx.shared import Inches, Pt

path = Path('Bai_noi_thuyet_trinh_Chuong_3_2_phut.docx')
doc = Document()
section = doc.sections[0]
section.top_margin = Inches(0.75)
section.bottom_margin = Inches(0.75)
section.left_margin = Inches(0.85)
section.right_margin = Inches(0.85)

style = doc.styles['Normal']
style.font.name = 'Times New Roman'
style._element.rPr.rFonts.set(qn('w:eastAsia'), 'Times New Roman')
style.font.size = Pt(12)

def set_font(run, size=12, bold=False):
    run.font.name = 'Times New Roman'
    run._element.rPr.rFonts.set(qn('w:eastAsia'), 'Times New Roman')
    run.font.size = Pt(size)
    run.bold = bold

def add_title(text):
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.space_after = Pt(10)
    r = p.add_run(text)
    set_font(r, 16, True)

def add_para(text):
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
    p.paragraph_format.line_spacing = 1.15
    p.paragraph_format.space_after = Pt(6)
    r = p.add_run(text)
    set_font(r, 12)

add_title('BÀI NÓI THUYẾT TRÌNH CHƯƠNG 3 - BẢN KHOẢNG 3 PHÚT')

paragraphs = [
    'Chương 3 trình bày quá trình xây dựng và huấn luyện mô hình phân loại cảm xúc khuôn mặt. Quy trình tổng thể của hệ thống gồm các bước: sử dụng dữ liệu FER2013, chia dữ liệu, tiền xử lý ảnh, đưa vào mô hình CNN, huấn luyện, lưu mô hình tốt nhất và đánh giá kết quả. Sau khi huấn luyện, mô hình được triển khai để nhận diện cảm xúc trên ảnh tĩnh và camera laptop.',

    'Bộ dữ liệu FER2013 gồm ảnh khuôn mặt dạng grayscale kích thước 48 x 48, với 7 lớp cảm xúc: Angry, Disgust, Fear, Happy, Sad, Surprise và Neutral. Trong đề tài, dữ liệu được chia thành 70% train, 15% validation và 15% test. Train set dùng để mô hình học, validation set dùng để theo dõi quá trình huấn luyện và chọn mô hình tốt nhất, còn test set dùng để đánh giá cuối cùng sau khi huấn luyện xong.',

    'Pipeline tiền xử lý gồm: phát hiện khuôn mặt bằng Haar Cascade, mở rộng bounding box bằng padding 20%, crop vùng khuôn mặt, chuyển ảnh sang grayscale nếu cần, resize về 48 x 48, áp dụng CLAHE để tăng tương phản và chuẩn hóa pixel về khoảng [0,1]. Điểm quan trọng là cùng một quy trình tiền xử lý được dùng cho cả lúc train và lúc chạy webcam, giúp dữ liệu đầu vào luôn nhất quán với những gì mô hình đã học.',

    'Mô hình chính được sử dụng là CNN, tức mạng nơ-ron tích chập. CNN phù hợp với bài toán ảnh vì nó có khả năng tự học đặc trưng từ khuôn mặt mà không cần trích xuất thủ công như HOG, SIFT hay LBP. Đầu vào của CNN trong dự án là ảnh xám kích thước 48 x 48 x 1. Khi ảnh đi vào mạng, các lớp Conv2D sẽ dùng nhiều bộ lọc nhỏ để quét qua ảnh và học các đặc trưng như cạnh, vùng mắt, miệng, lông mày, nếp nhăn và hình dạng biểu cảm.',

    'Trong model của em, CNN gồm nhiều block với số filter tăng dần 32, 64, 128 và 256. Ở các tầng đầu, mạng thường học các đặc trưng đơn giản như cạnh sáng tối hoặc đường nét. Khi đi sâu hơn, mạng kết hợp các đặc trưng nhỏ đó thành đặc trưng phức tạp hơn, ví dụ mắt mở to, miệng cười, lông mày nhíu hoặc khuôn mặt buồn. Đây chính là lý do CNN phù hợp với nhận diện cảm xúc gương mặt.',

    'Bên trong mỗi block, Conv2D có nhiệm vụ học đặc trưng, ReLU giúp mô hình học được quan hệ phi tuyến, Batch Normalization giúp quá trình học ổn định hơn, MaxPooling giảm kích thước bản đồ đặc trưng và giữ lại thông tin nổi bật, còn Dropout giúp hạn chế overfitting bằng cách tắt ngẫu nhiên một phần neuron trong lúc train. Nhờ vậy, mô hình không chỉ học thuộc tập train mà có khả năng tổng quát tốt hơn trên ảnh mới.',

    'Sau các block tích chập, mô hình dùng Global Average Pooling để gom các bản đồ đặc trưng thành một vector gọn hơn. Tiếp theo, lớp Dense kết hợp các đặc trưng đã học để phục vụ phân loại. Lớp cuối cùng là Dense 7 neuron với hàm Softmax, tạo ra xác suất cho 7 cảm xúc. Cảm xúc nào có xác suất cao nhất sẽ được chọn làm kết quả dự đoán, ví dụ Happy, Sad hoặc Neutral.',

    'Trong quá trình huấn luyện, mô hình sử dụng hàm mất mát Categorical Cross-Entropy và bộ tối ưu Adam. Các callback như EarlyStopping, ReduceLROnPlateau và ModelCheckpoint được dùng để kiểm soát overfitting, điều chỉnh learning rate khi mô hình học chậm lại và lưu mô hình tốt nhất với tên best_fer_model.keras. Ngoài ra, Data Augmentation và Class Weight cũng được sử dụng để tăng khả năng tổng quát và giảm ảnh hưởng của mất cân bằng dữ liệu.',

    'Sau khi huấn luyện, mô hình được dùng để nhận diện cảm xúc trên ảnh tĩnh và webcam. Với webcam, mỗi frame được lấy từ camera, phát hiện mặt, tiền xử lý giống lúc train, đưa vào CNN và xuất ra cảm xúc có xác suất cao nhất. Hệ thống cũng theo dõi các chỉ số như FPS, latency, confidence và độ ổn định nhãn để đánh giá khả năng chạy thực tế.',

    'Tóm lại, Chương 3 đã xây dựng được một pipeline hoàn chỉnh từ dữ liệu FER2013 đến mô hình CNN và triển khai nhận diện cảm xúc qua camera. Trong đó, CNN đóng vai trò trung tâm: tự học đặc trưng khuôn mặt qua các lớp tích chập, tổng hợp đặc trưng bằng Dense và phân loại 7 cảm xúc bằng Softmax. Điểm chính của chương là đảm bảo dữ liệu được xử lý nhất quán, mô hình được huấn luyện có kiểm soát và có thể sử dụng cho nhận diện cảm xúc thời gian thực.'
]

for text in paragraphs:
    add_para(text)

doc.save(path)
print(path.resolve())
