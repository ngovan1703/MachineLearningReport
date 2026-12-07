"""
Module suy luận và dự đoán ảnh mới (Inference / Prediction).
Tiền xử lý ảnh tải lên, trích xuất đặc trưng và dự đoán nhãn bằng best_model.pkl.
"""

import sys
from pathlib import Path
from typing import Dict, Optional, Union

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

import joblib
import numpy as np

from src.config import (
    BEST_MODEL_NAME,
    INT_TO_LABEL,
    LABEL_EDIBLE,
    LABEL_POISONOUS,
    MODEL_FILENAMES,
)
from src.feature_extraction import extract_all_features

# Biến cache giữ mô hình trong bộ nhớ để phục vụ dự đoán tốc độ cao
_LOADED_MODEL = None


def get_prediction_model():
    """
    Nạp và cache mô hình tối ưu best_model.pkl.
    """
    global _LOADED_MODEL
    if _LOADED_MODEL is None:
        model_path = MODEL_FILENAMES[BEST_MODEL_NAME]
        if not model_path.exists():
            raise FileNotFoundError(f"Không tìm thấy mô hình {model_path}. Hãy chạy train.py trước!")
        _LOADED_MODEL = joblib.load(model_path)
    return _LOADED_MODEL


def predict_mushroom_image(image_input: Union[str, Path, bytes, np.ndarray]) -> Dict:
    """
    Dự đoán loài nấm ăn được (edible) hoặc nấm độc (poisonous) từ hình ảnh đầu vào.

    Tham số:
        image_input: Đường dẫn ảnh (str/Path), dữ liệu nhị phân (bytes) hoặc mảng numpy BGR.

    Trả về:
        Dict chứa:
        - label: 'edible' hoặc 'poisonous'
        - label_encoded: 0 hoặc 1
        - probability: Xác suất dự đoán của mô hình
        - probabilities_all: Xác suất chi tiết cho từng lớp {'edible': p0, 'poisonous': p1}
        - model_name: Tên mô hình đang dự đoán
        - safety_warning: Cảnh báo an toàn thực phẩm
    """
    model = get_prediction_model()

    # 1. Trích xuất vector đặc trưng 1.846 chiều bằng cùng cấu hình huấn luyện
    features = extract_all_features(image_input)
    features_2d = features.reshape(1, -1)

    # 2. Thực hiện dự đoán nhãn
    pred_class_encoded = int(model.predict(features_2d)[0])
    pred_label = INT_TO_LABEL.get(pred_class_encoded, "unknown")

    # 3. Tính toán xác suất nếu mô hình hỗ trợ predict_proba
    prob_dict = {}
    confidence = 1.0
    if hasattr(model, "predict_proba"):
        probs = model.predict_proba(features_2d)[0]
        prob_dict = {
            LABEL_EDIBLE: float(probs[0]),
            LABEL_POISONOUS: float(probs[1]),
        }
        confidence = float(probs[pred_class_encoded])

    safety_warning = (
        "Lưu ý: Mô hình chỉ phục vụ mục đích học tập môn Machine Learning, không dùng để kiểm tra ăn uống thực tế."
    )

    return {
        "label": pred_label,
        "label_encoded": pred_class_encoded,
        "confidence": confidence,
        "probabilities": prob_dict,
        "model_name": type(model).__name__,
        "safety_warning": safety_warning,
    }


if __name__ == "__main__":
    from src.config import RAW_DATA_DIR

    # Thử nghiệm dự đoán 1 ảnh nấm độc trong tập test
    test_poison_files = list((RAW_DATA_DIR / "test" / "poisonous").glob("*.jpg"))
    if test_poison_files:
        sample_img = test_poison_files[0]
        print(f"=== Thử nghiệm dự đoán ảnh: {sample_img.name} ===")
        res = predict_mushroom_image(sample_img)
        print(f"- Nhãn dự đoán:     {res['label'].upper()} (mã: {res['label_encoded']})")
        print(f"- Độ tin cậy:       {res['confidence']*100:.2f}%")
        print(f"- Phân bố xác suất: {res['probabilities']}")
        print(f"- Cảnh báo:         {res['safety_warning']}")

