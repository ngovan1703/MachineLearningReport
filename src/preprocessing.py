"""
Module tiền xử lý hình ảnh: đọc ảnh, resize về 128x128 và chuyển đổi hệ màu (RGB, HSV, Gray).
"""

import sys
from pathlib import Path
from typing import Optional, Tuple, Union

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

import cv2
import numpy as np

from src.config import IMAGE_HEIGHT, IMAGE_SIZE, IMAGE_WIDTH


def load_image(image_input: Union[str, Path, bytes, bytearray]) -> Optional[np.ndarray]:
    """
    Đọc hình ảnh từ đường dẫn file hoặc mảng byte.
    Đầu ra là ma trận ảnh định dạng BGR (OpenCV chuẩn) hoặc None nếu lỗi.
    """
    try:
        if isinstance(image_input, (bytes, bytearray)):
            image_array = np.frombuffer(image_input, dtype=np.uint8)
            img = cv2.imdecode(image_array, cv2.IMREAD_COLOR)
            return img
        
        path_str = str(image_input)
        if not Path(path_str).exists():
            return None
        
        img = cv2.imread(path_str, cv2.IMREAD_COLOR)
        return img
    except Exception:
        return None


def resize_image(image: np.ndarray, target_size: Tuple[int, int] = IMAGE_SIZE) -> np.ndarray:
    """
    Chuẩn hóa kích thước ảnh về target_size (width, height) = (128, 128).
    Sử dụng cv2.INTER_AREA cho việc thu nhỏ để bảo toàn chi tiết pixel tốt nhất.
    """
    if image is None or image.size == 0:
        raise ValueError("Hình ảnh đầu vào không hợp lệ hoặc rỗng.")
    
    width, height = target_size
    resized = cv2.resize(image, (width, height), interpolation=cv2.INTER_AREA)
    return resized


def convert_color_spaces(image_bgr: np.ndarray) -> dict:
    """
    Chuyển đổi hình ảnh BGR sang các không gian màu phục vụ các thuật toán trích xuất:
    - 'gray': Ảnh xám (phục vụ HOG và LBP)
    - 'hsv': Không gian màu HSV (phục vụ Color Histogram)
    - 'rgb': Không gian màu RGB (phục vụ hiển thị trên Matplotlib / Streamlit)

    Trả về:
        dict: Chứa các biểu diễn ảnh tương ứng.
    """
    if image_bgr is None or image_bgr.size == 0:
        raise ValueError("Hình ảnh đầu vào không hợp lệ.")

    # Đảm bảo ảnh có 3 kênh màu trước khi chuyển đổi
    if len(image_bgr.shape) == 2:
        image_bgr = cv2.cvtColor(image_bgr, cv2.COLOR_GRAY2BGR)

    gray = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY)
    hsv = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2HSV)
    rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)

    return {
        "bgr": image_bgr,
        "gray": gray,
        "hsv": hsv,
        "rgb": rgb,
    }


def preprocess_image(image_input: Union[str, Path, bytes, np.ndarray]) -> dict:
    """
    Hàm quy trình tiền xử lý ảnh hoàn chỉnh:
    1. Đọc và nạp ảnh nếu là đường dẫn/byte.
    2. Resize về kích thước chuẩn 128x128.
    3. Trả về các không gian màu cần thiết cho trích xuất đặc trưng.
    """
    if isinstance(image_input, np.ndarray):
        img_bgr = image_input
    else:
        img_bgr = load_image(image_input)
        if img_bgr is None:
            raise ValueError(f"Không thể mở và giải mã hình ảnh từ: {image_input}")

    resized_bgr = resize_image(img_bgr, IMAGE_SIZE)
    color_dict = convert_color_spaces(resized_bgr)
    return color_dict


if __name__ == "__main__":
    # Test thử nghiệm tiền xử lý trên 1 ảnh mẫu của tập train
    from src.config import RAW_DATA_DIR
    sample_path = RAW_DATA_DIR / "train" / "edible"
    sample_files = list(sample_path.glob("*.jpg"))
    if sample_files:
        test_file = sample_files[0]
        print(f"Tiền xử lý thử nghiệm ảnh: {test_file.name}")
        processed = preprocess_image(test_file)
        print(f"- Kích thước ảnh BGR: {processed['bgr'].shape}")
        print(f"- Kích thước ảnh Xám (Gray): {processed['gray'].shape}")
        print(f"- Kích thước ảnh HSV: {processed['hsv'].shape}")
        print("Tiền xử lý hoàn tất thành công!")

