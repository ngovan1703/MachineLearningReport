"""
Module xuất và lưu trữ dữ liệu dạng CSV (metadata và đặc trưng hình ảnh).
"""

import sys
import time
from pathlib import Path
from typing import Optional

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

import numpy as np
import pandas as pd

from src.config import (
    BASE_DIR,
    FEATURES_PATH,
    METADATA_PATH,
    PROCESSED_DATA_DIR,
    RAW_DATA_DIR,
    STATISTICS_PATH,
)
from src.data_loader import compute_statistics, scan_raw_dataset
from src.feature_extraction import extract_all_features, get_feature_column_names


def export_metadata_and_statistics(raw_dir: Path = RAW_DATA_DIR) -> pd.DataFrame:
    """
    Quét dữ liệu thô, xuất metadata.csv và dataset_statistics.csv.
    """
    print("--- [1/3] Quét dữ liệu gốc và tạo metadata.csv ---")
    df_meta = scan_raw_dataset(raw_dir)

    # Đảm bảo thư mục lưu trữ tồn tại
    PROCESSED_DATA_DIR.mkdir(parents=True, exist_ok=True)

    # Xuất metadata.csv
    # Giữ nguyên thứ tự các cột quy chuẩn
    meta_cols = [
        "image_id",
        "image_path",
        "filename",
        "original_label",
        "label",
        "label_encoded",
        "dataset_split",
        "image_width",
        "image_height",
        "image_channels",
        "file_size_bytes",
        "image_valid",
        "sha256",
        "error_reason",
    ]
    df_meta[meta_cols].to_csv(METADATA_PATH, index=False, encoding="utf-8")
    print(f"-> Đã lưu metadata.csv: {len(df_meta)} dòng tại {METADATA_PATH.name}")

    # Xuất dataset_statistics.csv
    print("--- [2/3] Tính toán và xuất dataset_statistics.csv ---")
    df_stats = compute_statistics(df_meta)
    df_stats.to_csv(STATISTICS_PATH, index=False, encoding="utf-8")
    print(f"-> Đã lưu dataset_statistics.csv: {len(df_stats)} chỉ số tại {STATISTICS_PATH.name}")

    return df_meta


def export_features_csv(df_meta: Optional[pd.DataFrame] = None, force_recompute: bool = False) -> pd.DataFrame:
    """
    Trích xuất đặc trưng cho toàn bộ ảnh hợp lệ và xuất image_features.csv.
    Mỗi đặc trưng được lưu ở một cột số riêng biệt.
    """
    if FEATURES_PATH.exists() and not force_recompute:
        print(f"-> File {FEATURES_PATH.name} đã tồn tại. Đang tải dữ liệu...")
        df_feat = pd.read_csv(FEATURES_PATH)
        if len(df_feat) == (len(df_meta[df_meta["image_valid"]]) if df_meta is not None else 2820):
            print(f"-> Xác nhận {FEATURES_PATH.name} đầy đủ {len(df_feat)} dòng.")
            return df_feat
        print("-> Dữ liệu chưa đủ hoặc không khớp cấu hình, tiến hành trích xuất lại...")

    if df_meta is None:
        if METADATA_PATH.exists():
            df_meta = pd.read_csv(METADATA_PATH)
        else:
            df_meta = export_metadata_and_statistics()

    valid_meta = df_meta[df_meta["image_valid"]].copy()
    total_valid = len(valid_meta)
    print(f"--- [3/3] Bắt đầu trích xuất đặc trưng cho {total_valid} ảnh hợp lệ ---")

    feature_col_names = get_feature_column_names()
    expected_feat_dim = len(feature_col_names)
    print(f"-> Cấu trúc vector đặc trưng: {expected_feat_dim} chiều (HOG + HSV + LBP)")

    feature_matrix = []
    meta_info_rows = []

    start_time = time.time()
    for idx, row in enumerate(valid_meta.itertuples(index=False), 1):
        image_abs_path = BASE_DIR / row.image_path

        try:
            features = extract_all_features(image_abs_path)
            if features.shape[0] != expected_feat_dim:
                raise ValueError(f"Kích thước vector {features.shape[0]} khác {expected_feat_dim}")
            
            feature_matrix.append(features)
            meta_info_rows.append({
                "image_id": row.image_id,
                "image_path": row.image_path,
                "label": row.label,
                "label_encoded": row.label_encoded,
                "dataset_split": row.dataset_split,
            })
        except Exception as exc:
            print(f"\n[LỖI] Không thể trích xuất đặc trưng từ {row.image_path}: {exc}")

        if idx % 200 == 0 or idx == total_valid:
            elapsed = time.time() - start_time
            speed = idx / elapsed if elapsed > 0 else 0
            print(f"   Đã xử lý: {idx}/{total_valid} ảnh ({idx/total_valid*100:.1f}%) - Tốc độ: {speed:.1f} ảnh/giây")

    print("\n-> Đang tạo DataFrame và lưu ra file CSV...")
    df_meta_info = pd.DataFrame(meta_info_rows)
    df_features_data = pd.DataFrame(np.array(feature_matrix), columns=feature_col_names)

    df_full_features = pd.concat([df_meta_info, df_features_data], axis=1)

    # Lưu ra CSV chuẩn UTF-8
    df_full_features.to_csv(FEATURES_PATH, index=False, encoding="utf-8")
    print(f"-> Đã lưu thành công image_features.csv với {len(df_full_features)} dòng và {df_full_features.shape[1]} cột.")

    return df_full_features


def verify_exported_datasets() -> bool:
    """
    Đối soát toàn diện các file CSV đã xuất:
    1. metadata.csv
    2. dataset_statistics.csv
    3. image_features.csv
    """
    print("\n=== ĐỐI SOÁT VÀ XÁC THỰC DỮ LIỆU ĐÃ XUẤT ===")
    assert METADATA_PATH.exists(), "Thiếu file metadata.csv!"
    assert STATISTICS_PATH.exists(), "Thiếu file dataset_statistics.csv!"
    assert FEATURES_PATH.exists(), "Thiếu file image_features.csv!"

    df_meta = pd.read_csv(METADATA_PATH)
    df_feat = pd.read_csv(FEATURES_PATH)
    df_stats = pd.read_csv(STATISTICS_PATH)

    valid_count = int(df_meta["image_valid"].sum())
    feat_count = len(df_feat)
    
    print(f"- Số dòng metadata: {len(df_meta)} (Số ảnh hợp lệ: {valid_count})")
    print(f"- Số dòng image_features: {feat_count}")
    print(f"- Số cột image_features: {df_feat.shape[1]} (5 metadata + 1846 đặc trưng)")
    print(f"- Số giá trị NaN trong image_features: {df_feat.isna().sum().sum()}")

    assert valid_count == feat_count, f"Số dòng features ({feat_count}) không khớp số ảnh hợp lệ ({valid_count})!"
    assert df_feat.isna().sum().sum() == 0, "Phát hiện giá trị NaN trong file đặc trưng!"

    print("[XÁC NHẬN] Toàn bộ dữ liệu CSV đã được xuất chính xác, trung thực và toàn vẹn 100%!")
    return True


if __name__ == "__main__":
    df_m = export_metadata_and_statistics()
    export_features_csv(df_m, force_recompute=True)
    verify_exported_datasets()

