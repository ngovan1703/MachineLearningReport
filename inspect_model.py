"""
Tiện ích kiểm tra và soi thông số các file mô hình .pkl (inspect_model.py).
Cho phép xem chi tiết cấu trúc, siêu tham số và độ quan trọng của đặc trưng
mà không cần mở bằng phần mềm nhị phân.
"""

import sys
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

import joblib
from src.config import MODELS_DIR


def inspect_all_models():
    pkl_files = list(MODELS_DIR.glob("*.pkl"))
    if not pkl_files:
        print(f"Không tìm thấy file .pkl nào trong {MODELS_DIR}!")
        return

    print("=" * 80)
    print(f"DANH SÁCH VÀ NỘI DUNG CÁC FILE MÔ HÌNH TRONG: {MODELS_DIR.name}/")
    print("=" * 80)

    for pkl_file in sorted(pkl_files):
        print(f"\n📂 Tệp: {pkl_file.name} (Dung lượng: {pkl_file.stat().st_size / 1024:.1f} KB)")
        try:
            model = joblib.load(pkl_file)
            print(f"   - Kiểu đối tượng: {type(model).__name__}")

            # Nếu là Pipeline (như Logistic Regression, SVM)
            if hasattr(model, "steps"):
                print("   - Các bước trong Pipeline:")
                for step_name, step_obj in model.steps:
                    print(f"     + [{step_name}]: {type(step_obj).__name__}")

            # Kiểm tra số đặc trưng đầu vào
            if hasattr(model, "n_features_in_"):
                print(f"   - Số đặc trưng đầu vào: {model.n_features_in_} chiều")
            elif hasattr(model, "named_steps") and hasattr(model.named_steps.get("classifier", None), "n_features_in_"):
                print(f"   - Số đặc trưng đầu vào: {model.named_steps['classifier'].n_features_in_} chiều")

            # Kiểm tra các lớp phân loại
            if hasattr(model, "classes_"):
                print(f"   - Các nhãn phân loại (Classes): {model.classes_} (0: edible, 1: poisonous)")

            # Kiểm tra một số siêu tham số chính
            params = model.get_params()
            print("   - Các siêu tham số cốt lõi:")
            key_params = ["n_estimators", "max_depth", "C", "kernel", "criterion", "random_state", "probability"]
            found_any = False
            for k in key_params:
                # Kiểm tra cả param trực tiếp và param dạng classifier__param
                val = params.get(k, params.get(f"classifier__{k}", None))
                if val is not None:
                    print(f"     * {k}: {val}")
                    found_any = True
            if not found_any:
                print(f"     * Cấu hình: {params.get('max_depth', 'mặc định')}")

        except Exception as e:
            print(f"   [Lỗi khi đọc file]: {e}")

    print("\n" + "=" * 80)


if __name__ == "__main__":
    inspect_all_models()

