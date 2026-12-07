"""
Cấu hình đường dẫn, nhãn và siêu tham số cho dự án phân loại nấm.
"""

from pathlib import Path

# ==============================================================================
# 1. CẤU HÌNH ĐƯỜNG DẪN THƯ MỤC DỰ ÁN
# ==============================================================================
BASE_DIR = Path(__file__).resolve().parent.parent

# Thư mục dữ liệu
DATASET_DIR = BASE_DIR / "dataset"
RAW_DATA_DIR = DATASET_DIR / "raw"
PROCESSED_DATA_DIR = DATASET_DIR / "processed"

# Đường dẫn các file dữ liệu CSV xuất ra
METADATA_PATH = PROCESSED_DATA_DIR / "metadata.csv"
FEATURES_PATH = PROCESSED_DATA_DIR / "image_features.csv"
STATISTICS_PATH = PROCESSED_DATA_DIR / "dataset_statistics.csv"

# Thư mục mô hình, báo cáo và đầu ra đồ thị
MODELS_DIR = BASE_DIR / "models"
REPORTS_DIR = BASE_DIR / "reports"
OUTPUTS_DIR = BASE_DIR / "outputs"
CONFUSION_MATRICES_DIR = OUTPUTS_DIR / "confusion_matrices"

# Báo cáo đánh giá và so sánh mô hình
EVALUATION_RESULTS_PATH = REPORTS_DIR / "evaluation_results.csv"
CLASSIFICATION_REPORT_PATH = REPORTS_DIR / "classification_report.csv"
CONFUSION_MATRIX_PATH = REPORTS_DIR / "confusion_matrix.csv"
MODEL_COMPARISON_PATH = REPORTS_DIR / "model_comparison.csv"
EXPERIMENT_SUMMARY_PATH = REPORTS_DIR / "experiment_summary.txt"

# Đảm bảo các thư mục luôn tồn tại
for directory in [
    DATASET_DIR,
    RAW_DATA_DIR,
    PROCESSED_DATA_DIR,
    MODELS_DIR,
    REPORTS_DIR,
    OUTPUTS_DIR,
    CONFUSION_MATRICES_DIR,
]:
    directory.mkdir(parents=True, exist_ok=True)


# ==============================================================================
# 2. QUY ƯỚC MÃ HÓA NHÃN & PHÂN CHIA DỮ LIỆU
# ==============================================================================
# Quy ước mã hóa nhãn bắt buộc: edible = 0, poisonous = 1
LABEL_EDIBLE = "edible"
LABEL_POISONOUS = "poisonous"

LABEL_TO_INT = {
    LABEL_EDIBLE: 0,
    LABEL_POISONOUS: 1,
}

# Alias tiện ích
LABEL_MAP = LABEL_TO_INT

INT_TO_LABEL = {
    0: LABEL_EDIBLE,
    1: LABEL_POISONOUS,
}

CLASS_NAMES = [LABEL_EDIBLE, LABEL_POISONOUS]

# Các tập dữ liệu chuẩn
SPLIT_TRAIN = "train"
SPLIT_VAL = "val"
SPLIT_TEST = "test"
VALID_SPLITS = [SPLIT_TRAIN, SPLIT_VAL, SPLIT_TEST]


# ==============================================================================
# 3. CẤU HÌNH TIỀN XỬ LÝ HÌNH ẢNH
# ==============================================================================
# Chuẩn hóa kích thước ảnh về 128x128 pixel
IMAGE_WIDTH = 128
IMAGE_HEIGHT = 128
IMAGE_SIZE = (IMAGE_WIDTH, IMAGE_HEIGHT)

# Định dạng ảnh hợp lệ
VALID_IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


# ==============================================================================
# 4. CẤU HÌNH TRÍCH XUẤT ĐẶC TRƯNG (FEATURE EXTRACTION)
# ==============================================================================
# 4.1. HOG (Histogram of Oriented Gradients)
# Áp dụng cho ảnh grayscale 128x128
HOG_CONFIG = {
    "orientations": 9,           # 9 hướng gradient (0 - 180 độ)
    "pixels_per_cell": (16, 16), # Kích thước cell: 16x16 pixel (8x8 cells trên ảnh 128x128)
    "cells_per_block": (2, 2),   # Kích thước block: 2x2 cells
    "block_norm": "L2-Hys",      # Chuẩn hóa khối L2-Hys chống nhạy cảm ánh sáng
}

# 4.2. Color Histogram (Không gian màu HSV)
# Tính histogram cho 3 kênh H, S, V và nối lại
COLOR_HIST_CONFIG = {
    "h_bins": 32,                # Số bin kênh Hue (Sắc độ màu)
    "s_bins": 16,                # Số bin kênh Saturation (Độ bão hòa màu)
    "v_bins": 16,                # Số bin kênh Value (Độ sáng)
}

# 4.3. LBP (Local Binary Patterns)
# Trích xuất kết cấu bề mặt (Texture) trên ảnh grayscale
LBP_CONFIG = {
    "radius": 2,                 # Bán kính lân cận R = 2
    "n_points": 16,              # Số điểm lấy mẫu P = 16
    "method": "uniform",         # Mẫu đồng nhất 'uniform' (tạo 18 bin đặc trưng)
}


# ==============================================================================
# 5. CẤU HÌNH HUẤN LUYỆN & TÁI LẬP THỰC NGHIỆM
# ==============================================================================
RANDOM_STATE = 42
SEED = RANDOM_STATE

# Tên các mô hình
MODEL_LOGISTIC_REGRESSION = "logistic_regression"
MODEL_DECISION_TREE = "decision_tree"
MODEL_RANDOM_FOREST = "random_forest"
MODEL_SVM = "svm"
BEST_MODEL_NAME = "best_model"

# Lưu trữ file mô hình
MODEL_FILENAMES = {
    MODEL_LOGISTIC_REGRESSION: MODELS_DIR / "logistic_regression.pkl",
    MODEL_DECISION_TREE: MODELS_DIR / "decision_tree.pkl",
    MODEL_RANDOM_FOREST: MODELS_DIR / "random_forest.pkl",
    MODEL_SVM: MODELS_DIR / "svm.pkl",
    BEST_MODEL_NAME: MODELS_DIR / "best_model.pkl",
}

