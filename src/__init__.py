"""
Gói mã nguồn chính cho dự án phân loại nấm (Mushroom Classification).
Bao gồm các module:
- config: Cấu hình và hằng số toàn hệ thống
- data_loader: Quét và kiểm tra dữ liệu ảnh gốc
- preprocessing: Tiền xử lý và chuẩn hóa kích thước ảnh
- feature_extraction: Trích xuất đặc trưng HOG, Color HSV, LBP
- dataset_export: Xuất metadata và feature matrix sang CSV
- train: Huấn luyện các mô hình Machine Learning truyền thống
- evaluate: Đánh giá chi tiết các chỉ số hiệu năng
- predict: Suy luận và dự đoán nhãn cho ảnh mới
- visualization: Trực quan hóa dữ liệu và biểu đồ thực nghiệm
"""

