"""
Script tự động tải bộ dữ liệu Edible & Poisonous Mushroom Classification từ Kaggle (download_dataset.py).
Sử dụng thư viện chính thức kagglehub:
- Không bắt buộc phải đăng nhập API key đối với dataset public.
- Tự động tải về và sao chép đúng cấu trúc vào dataset/raw/ (train, val, test).
"""

import shutil
import sys
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from src.config import RAW_DATA_DIR


def download_and_setup_dataset():
    """
    Tải bộ dữ liệu từ Kaggle và thiết lập vào dataset/raw/.
    """
    print("=" * 75)
    print("BẮT ĐẦU TỰ ĐỘNG TẢI DATASET TỪ KAGGLE BẰNG KAGGLEHUB")
    print("=" * 75)

    try:
        import kagglehub
    except ImportError:
        print("[LỖI] Chưa cài đặt kagglehub. Hãy chạy: pip install kagglehub")
        return False

    dataset_identifier = "benedictusjason/edible-and-poisonous-mushroom-classification"
    print(f"-> Đang kết nối và tải dataset: '{dataset_identifier}'...")
    
    try:
        download_path_str = kagglehub.dataset_download(dataset_identifier)
        download_path = Path(download_path_str)
        print(f"-> Tải thành công về bộ nhớ đệm: {download_path}")
    except Exception as exc:
        print(f"[LỖI] Không thể tải dữ liệu từ Kaggle: {exc}")
        return False

    # Tìm thư mục splitted_dataset bên trong dữ liệu tải về
    splitted_dir = None
    if (download_path / "splitted_dataset").exists():
        splitted_dir = download_path / "splitted_dataset"
    else:
        # Tìm đệ quy nếu nằm trong các thư mục con versions/
        for p in download_path.rglob("splitted_dataset"):
            if p.is_dir():
                splitted_dir = p
                break

    if splitted_dir is None:
        print("[LỖI] Không tìm thấy thư mục 'splitted_dataset' trong dữ liệu đã tải!")
        return False

    print(f"-> Đã phát hiện dữ liệu nguồn tại: {splitted_dir}")
    print(f"-> Đang sao chép các tập (train, val, test) vào '{RAW_DATA_DIR}'...")

    RAW_DATA_DIR.mkdir(parents=True, exist_ok=True)

    for split in ["train", "val", "test"]:
        src_split = splitted_dir / split
        dst_split = RAW_DATA_DIR / split
        if src_split.exists():
            if dst_split.exists():
                shutil.rmtree(dst_split)
            shutil.copytree(src_split, dst_split)
            print(f"   + Đã đồng bộ tập: {split}")

    # Kiểm tra số lượng ảnh sau khi thiết lập
    valid_exts = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
    total_downloaded = len([f for f in RAW_DATA_DIR.rglob("*") if f.is_file() and f.suffix.lower() in valid_exts])
    print(f"\n[XÁC NHẬN] Đã thiết lập thành công {total_downloaded} ảnh vào '{RAW_DATA_DIR}'!")
    print("Bây giờ bạn có thể chạy: python main.py --step all")
    print("Hoặc khởi chạy ứng dụng: streamlit run app.py")
    return True


if __name__ == "__main__":
    download_and_setup_dataset()

