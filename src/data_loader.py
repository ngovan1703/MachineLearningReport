"""
Module đọc và kiểm tra dữ liệu hình ảnh (Data Loader).
Quét thư mục dataset/raw và tạo bảng metadata cho các tập train, val, test.
"""

import hashlib
import os
import sys
from pathlib import Path
from typing import Dict, List, Tuple

# Thêm thư mục gốc vào sys.path để hỗ trợ chạy trực tiếp file module
ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

import cv2
import pandas as pd

from src.config import (
    BASE_DIR,
    INT_TO_LABEL,
    LABEL_EDIBLE,
    LABEL_POISONOUS,
    LABEL_TO_INT,
    RAW_DATA_DIR,
    SPLIT_TEST,
    SPLIT_TRAIN,
    SPLIT_VAL,
    VALID_IMAGE_EXTENSIONS,
)

# Ánh xạ tên thư mục sang nhãn chuẩn hiển thị trong báo cáo
SPLIT_DISPLAY_MAP = {
    SPLIT_TRAIN: "Training",
    SPLIT_VAL: "Validation",
    SPLIT_TEST: "Test",
}


def compute_file_sha256(file_path: Path) -> str:
    """
    Tính mã băm SHA-256 của file để phát hiện ảnh trùng lặp chính xác theo nội dung byte.
    """
    hasher = hashlib.sha256()
    with open(file_path, "rb") as f:
        while chunk := f.read(65536):
            hasher.update(chunk)
    return hasher.hexdigest()


def scan_raw_dataset(raw_dir: Path = RAW_DATA_DIR) -> pd.DataFrame:
    """
    Quét toàn bộ thư mục dataset/raw và kiểm tra từng tệp hình ảnh.

    Trả về:
        pd.DataFrame: Bảng metadata chứa thông tin chi tiết từng ảnh theo quy chuẩn:
        - image_id: Mã định danh duy nhất (img_0001, ...)
        - image_path: Đường dẫn tương đối từ thư mục dự án
        - filename: Tên file
        - original_label: Nhãn gốc từ thư mục
        - label: Nhãn chuẩn hóa (edible / poisonous)
        - label_encoded: 0 hoặc 1
        - dataset_split: Training, Validation, Test
        - image_width: Chiều rộng ảnh gốc
        - image_height: Chiều cao ảnh gốc
        - image_channels: Số kênh màu
        - file_size_bytes: Dung lượng file tính bằng bytes
        - image_valid: Trạng thái hợp lệ (True / False)
        - sha256: Mã băm phát hiện trùng lặp
        - error_reason: Lý do nếu ảnh không hợp lệ
    """
    if not raw_dir.exists():
        raise FileNotFoundError(f"Không tìm thấy thư mục dữ liệu gốc: {raw_dir}")

    records: List[Dict] = []
    image_idx = 1

    for split_dir_name in [SPLIT_TRAIN, SPLIT_VAL, SPLIT_TEST]:
        split_path = raw_dir / split_dir_name
        if not split_path.exists():
            continue

        split_display = SPLIT_DISPLAY_MAP.get(split_dir_name, split_dir_name.capitalize())

        for label_name in [LABEL_EDIBLE, LABEL_POISONOUS]:
            class_path = split_path / label_name
            if not class_path.exists():
                continue

            for file_path in sorted(class_path.iterdir()):
                if file_path.is_file() and file_path.suffix.lower() in VALID_IMAGE_EXTENSIONS:
                    file_size = file_path.stat().st_size
                    rel_path = str(file_path.relative_to(BASE_DIR)).replace("\\", "/")

                    # Khởi tạo thông tin
                    width, height, channels = 0, 0, 0
                    is_valid = False
                    error_reason = ""
                    sha256_hash = ""

                    try:
                        sha256_hash = compute_file_sha256(file_path)
                        # Đọc kiểm tra ảnh bằng OpenCV
                        img = cv2.imread(str(file_path))
                        if img is None:
                            is_valid = False
                            error_reason = "OpenCV không thể giải mã hình ảnh"
                        else:
                            is_valid = True
                            height, width = img.shape[:2]
                            channels = img.shape[2] if len(img.shape) > 2 else 1
                    except Exception as exc:
                        is_valid = False
                        error_reason = f"Lỗi đọc file: {str(exc)}"

                    record = {
                        "image_id": f"img_{image_idx:05d}",
                        "image_path": rel_path,
                        "filename": file_path.name,
                        "original_label": label_name,
                        "label": label_name,
                        "label_encoded": LABEL_TO_INT[label_name],
                        "dataset_split": split_display,
                        "image_width": width,
                        "image_height": height,
                        "image_channels": channels,
                        "file_size_bytes": file_size,
                        "image_valid": is_valid,
                        "sha256": sha256_hash,
                        "error_reason": error_reason,
                    }
                    records.append(record)
                    image_idx += 1

    df_metadata = pd.DataFrame(records)
    return df_metadata


def check_dataset_duplicates(df_metadata: pd.DataFrame) -> Tuple[pd.DataFrame, Dict]:
    """
    Kiểm tra tính trùng lặp của ảnh giữa các tập dữ liệu (Training, Validation, Test).

    Trả về:
        Tuple[pd.DataFrame, Dict]: Danh sách các ảnh trùng lặp và tóm tắt số lượng trùng lặp.
    """
    valid_df = df_metadata[df_metadata["image_valid"]].copy()

    # Nhóm theo mã băm sha256
    duplicate_groups = valid_df.groupby("sha256").filter(lambda g: len(g) > 1)

    # Lọc những ảnh xuất hiện ở nhiều split khác nhau (nguy cơ data leakage)
    cross_split_duplicates = []
    for sha, group in valid_df.groupby("sha256"):
        splits = group["dataset_split"].unique()
        if len(splits) > 1:
            cross_split_duplicates.append(group)

    cross_split_df = (
        pd.concat(cross_split_duplicates, ignore_index=True)
        if cross_split_duplicates
        else pd.DataFrame(columns=df_metadata.columns)
    )

    summary = {
        "total_images": len(df_metadata),
        "valid_images": int(df_metadata["image_valid"].sum()),
        "invalid_images": int((~df_metadata["image_valid"]).sum()),
        "total_duplicate_instances": len(duplicate_groups),
        "cross_split_duplicate_instances": len(cross_split_df),
    }

    return cross_split_df, summary


def compute_statistics(df_metadata: pd.DataFrame) -> pd.DataFrame:
    """
    Tính toán bảng thống kê chi tiết số lượng ảnh theo quy định của đề tài:
    - Tổng số ảnh thực tế
    - Tổng số ảnh hợp lệ và không hợp lệ
    - Số ảnh Training, Validation, Test
    - Số ảnh edible và poisonous trong từng tập
    """
    stats = []

    total_images = len(df_metadata)
    valid_images = int(df_metadata["image_valid"].sum())
    invalid_images = total_images - valid_images

    stats.append({"metric": "total_actual_images", "value": total_images, "description": "Tổng số ảnh thực tế"})
    stats.append({"metric": "valid_images", "value": valid_images, "description": "Số ảnh hợp lệ giải mã thành công"})
    stats.append({"metric": "invalid_images", "value": invalid_images, "description": "Số ảnh lỗi không giải mã được"})

    for split in ["Training", "Validation", "Test"]:
        split_df = df_metadata[df_metadata["dataset_split"] == split]
        stats.append({"metric": f"split_{split.lower()}_total", "value": len(split_df), "description": f"Tổng ảnh tập {split}"})
        for label in [LABEL_EDIBLE, LABEL_POISONOUS]:
            count = len(split_df[split_df["label"] == label])
            stats.append({
                "metric": f"split_{split.lower()}_{label}",
                "value": count,
                "description": f"Số ảnh {label} trong tập {split}",
            })

    total_edible = len(df_metadata[df_metadata["label"] == LABEL_EDIBLE])
    total_poisonous = len(df_metadata[df_metadata["label"] == LABEL_POISONOUS])
    stats.append({"metric": "total_edible", "value": total_edible, "description": "Tổng ảnh edible (ăn được)"})
    stats.append({"metric": "total_poisonous", "value": total_poisonous, "description": "Tổng ảnh poisonous (độc)"})

    return pd.DataFrame(stats)


# Aliases tiện ích hỗ trợ notebook và script
scan_dataset = scan_raw_dataset
get_dataset_summary = compute_statistics


if __name__ == "__main__":
    print("=== Đang quét và kiểm tra dữ liệu thực tế ===")
    meta_df = scan_raw_dataset()
    print(f"Tổng số ảnh quét được: {len(meta_df)}")

    cross_duplicates, summary = check_dataset_duplicates(meta_df)
    print("\n=== Kết quả kiểm tra dữ liệu ===")
    for k, v in summary.items():
        print(f"- {k}: {v}")

    if summary["cross_split_duplicate_instances"] > 0:
        print(f"\n[CẢNH BÁO] Phát hiện {len(cross_duplicates)} ảnh trùng lặp chéo giữa các tập!")
    else:
        print("\n[XÁC NHẬN] Không có ảnh trùng lặp chéo giữa Training, Validation và Test.")

    stats_df = compute_statistics(meta_df)
    print("\n=== Thống kê chi tiết dataset ===")
    print(stats_df.to_string(index=False))
