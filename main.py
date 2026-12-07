"""
File điều phối toàn bộ quy trình thực nghiệm (main.py).
Hỗ trợ chạy từng bước độc lập hoặc chạy toàn bộ thông qua tham số dòng lệnh:
    python main.py --step preprocess
    python main.py --step features
    python main.py --step train
    python main.py --step evaluate
    python main.py --step all
"""

import argparse
import sys
import time
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from src.config import FEATURES_PATH, METADATA_PATH, RAW_DATA_DIR, STATISTICS_PATH
from src.dataset_export import (
    export_features_csv,
    export_metadata_and_statistics,
    verify_exported_datasets,
)
from src.evaluate import run_comprehensive_evaluation
from src.train import run_training_experiment
from src.visualization import generate_all_visualizations


def step_preprocess():
    """
    Bước 1: Quét dataset thô, kiểm tra tính toàn vẹn và tạo metadata.csv, dataset_statistics.csv.
    """
    print("\n" + "="*80)
    print("BƯỚC 1: TIỀN XỬ LÝ & KHẢO SÁT DỮ LIỆU GỐC")
    print("="*80)
    if not RAW_DATA_DIR.exists():
        raise FileNotFoundError(f"Thư mục dữ liệu {RAW_DATA_DIR} không tồn tại!")
    
    df_meta = export_metadata_and_statistics(RAW_DATA_DIR)
    print(f"-> Hoàn tất bước tiền xử lý cho {len(df_meta)} ảnh thực tế.")


def step_features(force: bool = False):
    """
    Bước 2: Trích xuất đặc trưng HOG + Color HSV + LBP và lưu image_features.csv.
    """
    print("\n" + "="*80)
    print("BƯỚC 2: TRÍCH XUẤT ĐẶC TRƯNG HÌNH ẢNH (HOG + HSV + LBP)")
    print("="*80)
    if not METADATA_PATH.exists():
        print("Chưa có metadata.csv. Đang tiến hành bước quét dữ liệu trước...")
        step_preprocess()

    df_feat = export_features_csv(force_recompute=force)
    verify_exported_datasets()
    print(f"-> Hoàn tất trích xuất đặc trưng ({df_feat.shape[1] - 5} chiều đặc trưng).")


def step_train():
    """
    Bước 3: Huấn luyện 4 thuật toán học máy, lựa chọn mô hình và lưu vào models/.
    """
    print("\n" + "="*80)
    print("BƯỚC 3: HUẤN LUYỆN 4 THUẬT TOÁN HỌC MÁY TRUYỀN THỐNG")
    print("="*80)
    if not FEATURES_PATH.exists():
        print("Chưa có file image_features.csv. Đang tiến hành trích xuất đặc trưng...")
        step_features()

    results = run_training_experiment()
    print(f"-> Hoàn tất huấn luyện. Mô hình tối ưu được chọn: {results['best_model_name']}")


def step_evaluate():
    """
    Bước 4: Đánh giá chi tiết các chỉ số trên Validation và Test, xuất báo cáo và biểu đồ.
    """
    print("\n" + "="*80)
    print("BƯỚC 4: ĐÁNH GIÁ MÔ HÌNH TOÀN DIỆN & TRỰC QUAN HÓA")
    print("="*80)
    eval_res = run_comprehensive_evaluation()
    generate_all_visualizations()
    print("-> Hoàn tất đánh giá và xuất báo cáo/biểu đồ thành công.")


def step_all(force_features: bool = False):
    """
    Chạy toàn bộ quy trình thực nghiệm từ đầu đến cuối theo đúng chuẩn.
    """
    start_total = time.time()
    print("\n" + "#"*80)
    print("# BẮT ĐẦU CHẠY TOÀN BỘ QUY TRÌNH THỰC NGHIỆM PHÂN LOẠI NẤM (PIPELINE ALL) #")
    print("#"*80)

    step_preprocess()
    step_features(force=force_features)
    step_train()
    step_evaluate()

    total_time = time.time() - start_total
    print("\n" + "#"*80)
    print(f"# TOÀN BỘ QUY TRÌNH THỰC NGHIỆM ĐÃ HOÀN TẤT XUẤT SẮC TRONG {total_time:.2f} GIÂY! #")
    print("# Để khởi chạy giao diện web demo: streamlit run app.py                 #")
    print("#"*80)


def main():
    parser = argparse.ArgumentParser(
        description="Chương trình điều phối thực nghiệm Machine Learning Phân loại nấm."
    )
    parser.add_argument(
        "--step",
        choices=["download", "preprocess", "features", "train", "evaluate", "all"],
        default="all",
        help="Chọn bước cần chạy: download | preprocess | features | train | evaluate | all (mặc định: all)",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Bắt buộc trích xuất lại đặc trưng ngay cả khi image_features.csv đã tồn tại.",
    )

    args = parser.parse_args()

    if args.step == "download":
        from download_dataset import download_and_setup_dataset
        download_and_setup_dataset()
    elif args.step == "preprocess":
        step_preprocess()
    elif args.step == "features":
        step_features(force=args.force)
    elif args.step == "train":
        step_train()
    elif args.step == "evaluate":
        step_evaluate()
    elif args.step == "all":
        step_all(force_features=args.force)


if __name__ == "__main__":
    main()

