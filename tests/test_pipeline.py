"""
Unit tests cho quy trình tiền xử lý, trích xuất đặc trưng và suy luận phân loại nấm.
Chạy kiểm thử bằng:
    python -m unittest discover -s tests -v
"""

import sys
import unittest
from pathlib import Path

import cv2
import numpy as np

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from src.config import BEST_MODEL_NAME, IMAGE_SIZE, MODEL_FILENAMES
from src.feature_extraction import (
    extract_all_features,
    get_feature_column_names,
    get_feature_dimensions,
)
from src.predict import predict_mushroom_image
from src.preprocessing import preprocess_image


def _make_synthetic_bgr_image(width: int = 160, height: int = 120) -> np.ndarray:
    """Tạo ảnh BGR tổng hợp để kiểm thử độc lập, không phụ thuộc dataset/raw."""
    rng = np.random.default_rng(42)
    return rng.integers(0, 256, size=(height, width, 3), dtype=np.uint8)


class TestPreprocessingAndFeatures(unittest.TestCase):
    def test_feature_dimensions_and_columns(self):
        dims = get_feature_dimensions()
        cols = get_feature_column_names()

        self.assertEqual(dims["hog_dim"], 1764)
        self.assertEqual(dims["color_dim"], 64)
        self.assertEqual(dims["lbp_dim"], 18)
        self.assertEqual(dims["total_dim"], 1846)
        self.assertEqual(len(cols), dims["total_dim"])
        self.assertEqual(len(set(cols)), len(cols))

    def test_preprocess_image_from_array_and_bytes(self):
        img = _make_synthetic_bgr_image()
        res_arr = preprocess_image(img)

        self.assertEqual(res_arr["bgr"].shape, (IMAGE_SIZE[1], IMAGE_SIZE[0], 3))
        self.assertEqual(res_arr["gray"].shape, (IMAGE_SIZE[1], IMAGE_SIZE[0]))
        self.assertEqual(res_arr["hsv"].shape, (IMAGE_SIZE[1], IMAGE_SIZE[0], 3))

        ok, encoded = cv2.imencode(".png", img)
        self.assertTrue(ok)
        res_bytes = preprocess_image(encoded.tobytes())
        self.assertEqual(res_bytes["gray"].shape, (IMAGE_SIZE[1], IMAGE_SIZE[0]))

    def test_preprocess_invalid_bytes_raises(self):
        with self.assertRaises(ValueError):
            preprocess_image(b"not-a-valid-image")

    def test_extract_all_features_shape_and_values(self):
        img = _make_synthetic_bgr_image()
        features = extract_all_features(img)

        self.assertEqual(features.shape, (1846,))
        self.assertEqual(features.dtype, np.float32)
        self.assertFalse(np.isnan(features).any())
        self.assertFalse(np.isinf(features).any())


class TestPrediction(unittest.TestCase):
    @unittest.skipUnless(
        MODEL_FILENAMES[BEST_MODEL_NAME].exists(),
        "Bỏ qua kiểm thử suy luận vì chưa có models/best_model.pkl",
    )
    def test_predict_mushroom_image_output_contract(self):
        img = _make_synthetic_bgr_image()
        ok, encoded = cv2.imencode(".jpg", img)
        self.assertTrue(ok)

        result = predict_mushroom_image(encoded.tobytes())

        self.assertIn(result["label"], {"edible", "poisonous"})
        self.assertIn(result["label_encoded"], {0, 1})
        self.assertGreaterEqual(result["confidence"], 0.0)
        self.assertLessEqual(result["confidence"], 1.0)
        self.assertAlmostEqual(
            result["probabilities"]["edible"] + result["probabilities"]["poisonous"],
            1.0,
            places=5,
        )


if __name__ == "__main__":
    unittest.main()
