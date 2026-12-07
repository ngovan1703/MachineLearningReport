"""
Module trích xuất đặc trưng hình ảnh:
- HOG (Histogram of Oriented Gradients): Đặc trưng hình học và cạnh.
- HSV Color Histogram: Phân bố màu sắc.
- LBP (Local Binary Patterns): Kết cấu bề mặt (texture).
"""

import sys
from pathlib import Path
from typing import Dict, List, Tuple

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

import cv2
import numpy as np
from skimage.feature import hog, local_binary_pattern

from src.config import COLOR_HIST_CONFIG, HOG_CONFIG, LBP_CONFIG
from src.preprocessing import preprocess_image


def extract_hog_features(gray_image: np.ndarray) -> np.ndarray:
    """
    Trích xuất đặc trưng HOG từ ảnh xám 128x128.
    Ý nghĩa tham số:
    - orientations: Số khoảng chia hướng góc gradient (0 đến 180 độ).
    - pixels_per_cell: Kích thước vùng cục bộ để tính histogram gradient.
    - cells_per_block: Số cell gom thành một khối để chuẩn hóa cục bộ (chống biến thiên độ sáng).
    - block_norm: Phương pháp chuẩn hóa khối ('L2-Hys').

    Trả về:
        np.ndarray: Vector đặc trưng 1D (kích thước 1.764 chiều).
    """
    hog_vector = hog(
        gray_image,
        orientations=HOG_CONFIG["orientations"],
        pixels_per_cell=HOG_CONFIG["pixels_per_cell"],
        cells_per_block=HOG_CONFIG["cells_per_block"],
        block_norm=HOG_CONFIG["block_norm"],
        transform_sqrt=True,
        feature_vector=True,
    )
    return hog_vector.astype(np.float32)


def extract_color_histogram(hsv_image: np.ndarray) -> np.ndarray:
    """
    Trích xuất phân bố màu sắc từ không gian màu HSV.
    Kênh H (Hue - Sắc độ màu): Phản ánh bản chất màu (đỏ, vàng, nâu, trắng...).
    Kênh S (Saturation - Độ bão hòa): Phản ánh độ đậm đặc của màu sắc.
    Kênh V (Value - Cường độ sáng): Phản ánh độ sáng của bề mặt.

    Tính histogram cho từng kênh và chuẩn hóa L1 để tổng bằng 1.0.

    Trả về:
        np.ndarray: Vector đặc trưng 1D (kích thước 64 chiều: 32 + 16 + 16).
    """
    hist_h = cv2.calcHist([hsv_image], [0], None, [COLOR_HIST_CONFIG["h_bins"]], [0, 180]).flatten()
    hist_s = cv2.calcHist([hsv_image], [1], None, [COLOR_HIST_CONFIG["s_bins"]], [0, 256]).flatten()
    hist_v = cv2.calcHist([hsv_image], [2], None, [COLOR_HIST_CONFIG["v_bins"]], [0, 256]).flatten()

    # Chuẩn hóa L1 từng kênh nhằm bất biến theo kích thước vùng màu
    hist_h = hist_h / (np.sum(hist_h) + 1e-7)
    hist_s = hist_s / (np.sum(hist_s) + 1e-7)
    hist_v = hist_v / (np.sum(hist_v) + 1e-7)

    color_vector = np.concatenate([hist_h, hist_s, hist_v])
    return color_vector.astype(np.float32)


def extract_lbp_features(gray_image: np.ndarray) -> np.ndarray:
    """
    Trích xuất đặc trưng kết cấu bề mặt LBP (Local Binary Patterns).
    Nguyên lý: So sánh độ sáng của pixel trung tâm với P điểm lân cận trên vòng tròn bán kính R.
    Sử dụng phương pháp 'uniform' giúp giảm số chiều và bất biến với phép quay cục bộ.

    Số bin của mẫu đồng nhất: P + 2 (với P=16 -> 18 bins).

    Trả về:
        np.ndarray: Vector đặc trưng 1D (kích thước 18 chiều).
    """
    n_points = LBP_CONFIG["n_points"]
    radius = LBP_CONFIG["radius"]
    method = LBP_CONFIG["method"]

    lbp_map = local_binary_pattern(gray_image, P=n_points, R=radius, method=method)

    # Số lượng bins cho 'uniform' LBP là n_points + 2
    n_bins = n_points + 2
    hist, _ = np.histogram(lbp_map.ravel(), bins=n_bins, range=(0, n_bins))

    # Chuẩn hóa L1
    lbp_vector = hist.astype(np.float32) / (np.sum(hist) + 1e-7)
    return lbp_vector.astype(np.float32)


def get_feature_dimensions() -> Dict[str, int]:
    """
    Trả về số chiều chính xác của từng nhóm đặc trưng và tổng số chiều.
    """
    # HOG: ( (128/16 - 2 + 1) * (128/16 - 2 + 1) ) * (2 * 2 * 9) = 49 * 36 = 1764
    hog_dim = (
        ((128 // HOG_CONFIG["pixels_per_cell"][0] - HOG_CONFIG["cells_per_block"][0] + 1)
         * (128 // HOG_CONFIG["pixels_per_cell"][1] - HOG_CONFIG["cells_per_block"][1] + 1))
        * (HOG_CONFIG["cells_per_block"][0] * HOG_CONFIG["cells_per_block"][1] * HOG_CONFIG["orientations"])
    )
    color_dim = COLOR_HIST_CONFIG["h_bins"] + COLOR_HIST_CONFIG["s_bins"] + COLOR_HIST_CONFIG["v_bins"]
    lbp_dim = LBP_CONFIG["n_points"] + 2
    total_dim = hog_dim + color_dim + lbp_dim

    return {
        "hog_dim": hog_dim,
        "color_dim": color_dim,
        "lbp_dim": lbp_dim,
        "total_dim": total_dim,
    }


def get_feature_column_names() -> List[str]:
    """
    Sinh danh sách tên các cột đặc trưng độc lập theo đúng quy chuẩn đề tài:
    - hog_0, hog_1, ..., hog_1763
    - color_hsv_0, color_hsv_1, ..., color_hsv_63
    - lbp_0, lbp_1, ..., lbp_17
    """
    dims = get_feature_dimensions()
    cols = []
    cols.extend([f"hog_{i}" for i in range(dims["hog_dim"])])
    cols.extend([f"color_hsv_{i}" for i in range(dims["color_dim"])])
    cols.extend([f"lbp_{i}" for i in range(dims["lbp_dim"])])
    return cols


def extract_all_features(image_input) -> np.ndarray:
    """
    Quy trình trích xuất kết hợp đặc trưng từ ảnh đầu vào:
    1. Tiền xử lý ảnh (chuẩn hóa 128x128, đổi màu Gray và HSV).
    2. Trích xuất vector HOG, HSV Color Histogram, LBP.
    3. Ghép nối (concatenation) thành vector 1D duy nhất.

    Trả về:
        np.ndarray: Vector đặc trưng 1D có kích thước 1.846 chiều.
    """
    preprocessed = preprocess_image(image_input)
    gray = preprocessed["gray"]
    hsv = preprocessed["hsv"]

    feat_hog = extract_hog_features(gray)
    feat_color = extract_color_histogram(hsv)
    feat_lbp = extract_lbp_features(gray)

    combined_features = np.concatenate([feat_hog, feat_color, feat_lbp])
    return combined_features


# Alias tiện ích
extract_color_histogram_hsv = extract_color_histogram


if __name__ == "__main__":
    from src.config import RAW_DATA_DIR

    dims = get_feature_dimensions()
    print("=== Cấu trúc không gian đặc trưng ===")
    print(f"- Số chiều HOG: {dims['hog_dim']}")
    print(f"- Số chiều HSV Color Histogram: {dims['color_dim']}")
    print(f"- Số chiều LBP: {dims['lbp_dim']}")
    print(f"- Tổng số chiều vector kết hợp: {dims['total_dim']}")

    sample_files = list((RAW_DATA_DIR / "train" / "edible").glob("*.jpg"))
    if sample_files:
        test_file = sample_files[0]
        print(f"\nTrích xuất thử nghiệm từ ảnh: {test_file.name}")
        features = extract_all_features(test_file)
        print(f"- Kích thước vector trích xuất: {features.shape}")
        print(f"- Kiểu dữ liệu: {features.dtype}")
        print(f"- Kiểm tra giá trị thiếu (NaN): {np.isnan(features).sum()}")
        print(f"- Giá trị min / max: {features.min():.4f} / {features.max():.4f}")
        print("Trích xuất đặc trưng thành công 100%!")

