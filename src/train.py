"""
Module huấn luyện 4 mô hình Machine Learning:
Logistic Regression, Decision Tree, Random Forest, SVM.
Lựa chọn mô hình tốt nhất trên tập Validation và lưu vào thư mục models/.
"""

import sys
import time
from pathlib import Path
from typing import Dict, List, Tuple

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier

from src.config import (
    BEST_MODEL_NAME,
    FEATURES_PATH,
    MODEL_COMPARISON_PATH,
    MODEL_DECISION_TREE,
    MODEL_FILENAMES,
    MODEL_LOGISTIC_REGRESSION,
    MODEL_RANDOM_FOREST,
    MODEL_SVM,
    MODELS_DIR,
    RANDOM_STATE,
    REPORTS_DIR,
)
from src.feature_extraction import get_feature_column_names


def load_feature_splits() -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, List[str]]:
    """
    Nạp dữ liệu từ image_features.csv và phân chia thành các tập Training, Validation, Test.
    Loại bỏ hoàn toàn các cột metadata (image_id, image_path, dataset_split, label) khỏi ma trận đặc trưng.
    """
    if not FEATURES_PATH.exists():
        raise FileNotFoundError(f"Không tìm thấy file đặc trưng tại {FEATURES_PATH}. Hãy chạy bước trích xuất trước!")

    df = pd.read_csv(FEATURES_PATH)
    feature_cols = get_feature_column_names()

    # Kiểm tra tính toàn vẹn của danh sách cột đặc trưng
    missing_cols = set(feature_cols) - set(df.columns)
    if missing_cols:
        raise ValueError(f"Thiếu {len(missing_cols)} cột đặc trưng trong file CSV!")

    # Tách dữ liệu theo từng tập
    train_mask = df["dataset_split"] == "Training"
    val_mask = df["dataset_split"] == "Validation"
    test_mask = df["dataset_split"] == "Test"

    X_train = df.loc[train_mask, feature_cols].to_numpy(dtype=np.float32)
    y_train = df.loc[train_mask, "label_encoded"].to_numpy(dtype=np.int32)

    X_val = df.loc[val_mask, feature_cols].to_numpy(dtype=np.float32)
    y_val = df.loc[val_mask, "label_encoded"].to_numpy(dtype=np.int32)

    X_test = df.loc[test_mask, feature_cols].to_numpy(dtype=np.float32)
    y_test = df.loc[test_mask, "label_encoded"].to_numpy(dtype=np.int32)

    return X_train, y_train, X_val, y_val, X_test, y_test, feature_cols


def evaluate_on_val(model, X_val: np.ndarray, y_val: np.ndarray) -> Dict[str, float]:
    """
    Tính các chỉ số hiệu năng trên tập Validation:
    - Accuracy
    - Precision, Recall, F1-Score (macro)
    - Poisonous Precision, Poisonous Recall, Poisonous F1-Score (lớp 1)
    """
    y_pred = model.predict(X_val)
    acc = accuracy_score(y_val, y_pred)
    prec_macro = precision_score(y_val, y_pred, average="macro", zero_division=0)
    rec_macro = recall_score(y_val, y_pred, average="macro", zero_division=0)
    f1_macro = f1_score(y_val, y_pred, average="macro", zero_division=0)

    # Đánh giá riêng lớp nấm độc poisonous (nhãn 1)
    prec_poison = precision_score(y_val, y_pred, pos_label=1, zero_division=0)
    rec_poison = recall_score(y_val, y_pred, pos_label=1, zero_division=0)
    f1_poison = f1_score(y_val, y_pred, pos_label=1, zero_division=0)

    return {
        "accuracy": float(acc),
        "precision_macro": float(prec_macro),
        "recall_macro": float(rec_macro),
        "f1_macro": float(f1_macro),
        "poisonous_precision": float(prec_poison),
        "poisonous_recall": float(rec_poison),
        "poisonous_f1": float(f1_poison),
    }


def train_and_tune_logistic_regression(X_train: np.ndarray, y_train: np.ndarray, X_val: np.ndarray, y_val: np.ndarray):
    """
    Huấn luyện và dò tìm siêu tham số C cho Logistic Regression sử dụng Pipeline với StandardScaler.
    """
    print("\n--- Huấn luyện Logistic Regression (Pipeline + StandardScaler) ---")
    best_score = -1.0
    best_pipe = None
    best_params = {}
    best_metrics = {}

    c_candidates = [0.01, 0.1, 1.0, 10.0]
    for C in c_candidates:
        pipe = Pipeline([
            ("scaler", StandardScaler()),
            ("classifier", LogisticRegression(C=C, max_iter=1000, random_state=RANDOM_STATE)),
        ])
        pipe.fit(X_train, y_train)
        metrics = evaluate_on_val(pipe, X_val, y_val)
        # Tiêu chí chọn: Poisonous Recall cao nhất kết hợp F1 macro
        val_score = metrics["poisonous_recall"] * 0.6 + metrics["f1_macro"] * 0.4
        print(f"  C={C:<5} -> Val Acc: {metrics['accuracy']:.4f} | Poisonous Recall: {metrics['poisonous_recall']:.4f} | F1: {metrics['f1_macro']:.4f}")
        if val_score > best_score:
            best_score = val_score
            best_pipe = pipe
            best_params = {"C": C, "max_iter": 1000}
            best_metrics = metrics

    return best_pipe, best_params, best_metrics


def train_and_tune_decision_tree(X_train: np.ndarray, y_train: np.ndarray, X_val: np.ndarray, y_val: np.ndarray):
    """
    Huấn luyện và điều chỉnh độ sâu để chống overfitting cho Decision Tree.
    """
    print("\n--- Huấn luyện Decision Tree ---")
    best_score = -1.0
    best_model = None
    best_params = {}
    best_metrics = {}

    depth_candidates = [5, 8, 12, 16]
    for max_depth in depth_candidates:
        dt = DecisionTreeClassifier(
            criterion="gini",
            max_depth=max_depth,
            min_samples_split=5,
            min_samples_leaf=2,
            random_state=RANDOM_STATE,
        )
        dt.fit(X_train, y_train)
        metrics = evaluate_on_val(dt, X_val, y_val)
        val_score = metrics["poisonous_recall"] * 0.6 + metrics["f1_macro"] * 0.4
        print(f"  max_depth={max_depth:<3} -> Val Acc: {metrics['accuracy']:.4f} | Poisonous Recall: {metrics['poisonous_recall']:.4f} | F1: {metrics['f1_macro']:.4f}")
        if val_score > best_score:
            best_score = val_score
            best_model = dt
            best_params = {"max_depth": max_depth, "min_samples_split": 5, "min_samples_leaf": 2}
            best_metrics = metrics

    return best_model, best_params, best_metrics


def train_and_tune_random_forest(X_train: np.ndarray, y_train: np.ndarray, X_val: np.ndarray, y_val: np.ndarray):
    """
    Huấn luyện Random Forest với Bootstrap Sampling và điều chỉnh số lượng cây n_estimators.
    """
    print("\n--- Huấn luyện Random Forest (Bagging Ensemble) ---")
    best_score = -1.0
    best_model = None
    best_params = {}
    best_metrics = {}

    n_estimators_candidates = [50, 100, 150]
    for n_est in n_estimators_candidates:
        rf = RandomForestClassifier(
            n_estimators=n_est,
            max_depth=16,
            min_samples_split=2,
            bootstrap=True,
            random_state=RANDOM_STATE,
            n_jobs=-1,
        )
        rf.fit(X_train, y_train)
        metrics = evaluate_on_val(rf, X_val, y_val)
        val_score = metrics["poisonous_recall"] * 0.6 + metrics["f1_macro"] * 0.4
        print(f"  n_estimators={n_est:<4} -> Val Acc: {metrics['accuracy']:.4f} | Poisonous Recall: {metrics['poisonous_recall']:.4f} | F1: {metrics['f1_macro']:.4f}")
        if val_score > best_score:
            best_score = val_score
            best_model = rf
            best_params = {"n_estimators": n_est, "max_depth": 16, "bootstrap": True}
            best_metrics = metrics

    return best_model, best_params, best_metrics


def train_and_tune_svm(X_train: np.ndarray, y_train: np.ndarray, X_val: np.ndarray, y_val: np.ndarray):
    """
    Huấn luyện Support Vector Machine (SVM) với kernel RBF trong Pipeline chứa StandardScaler.
    Bật probability=True để cung cấp xác suất dự đoán cho giao diện Streamlit.
    """
    print("\n--- Huấn luyện Support Vector Machine (RBF Kernel + StandardScaler Pipeline) ---")
    best_score = -1.0
    best_pipe = None
    best_params = {}
    best_metrics = {}

    c_candidates = [0.1, 1.0, 10.0]
    for C in c_candidates:
        pipe = Pipeline([
            ("scaler", StandardScaler()),
            ("classifier", SVC(kernel="rbf", C=C, gamma="scale", probability=True, random_state=RANDOM_STATE)),
        ])
        pipe.fit(X_train, y_train)
        metrics = evaluate_on_val(pipe, X_val, y_val)
        val_score = metrics["poisonous_recall"] * 0.6 + metrics["f1_macro"] * 0.4
        print(f"  C={C:<4} -> Val Acc: {metrics['accuracy']:.4f} | Poisonous Recall: {metrics['poisonous_recall']:.4f} | F1: {metrics['f1_macro']:.4f}")
        if val_score > best_score:
            best_score = val_score
            best_pipe = pipe
            best_params = {"C": C, "kernel": "rbf", "gamma": "scale", "probability": True}
            best_metrics = metrics

    return best_pipe, best_params, best_metrics


def run_training_experiment():
    """
    Tiến hành toàn bộ quy trình huấn luyện, lựa chọn mô hình và lưu trữ file:
    1. Huấn luyện 4 thuật toán trên tập Training.
    2. Đánh giá và chọn cấu hình trên tập Validation.
    3. Lưu 4 mô hình vào thư mục models/.
    4. Lựa chọn mô hình tốt nhất căn cứ vào kết quả Validation (ưu tiên Poisonous Recall).
    5. Huấn luyện lại cấu hình tốt nhất trên (Training + Validation) và lưu vào models/best_model.pkl.
    """
    print("=== BẮT ĐẦU QUY TRÌNH HUẤN LUYỆN 4 MÔ HÌNH MACHINE LEARNING ===")
    X_train, y_train, X_val, y_val, X_test, y_test, feature_cols = load_feature_splits()
    print(f"- Kích thước tập Training: {X_train.shape[0]} mẫu, {X_train.shape[1]} đặc trưng")
    print(f"- Kích thước tập Validation: {X_val.shape[0]} mẫu")
    print(f"- Kích thước tập Test: {X_test.shape[0]} mẫu")

    MODELS_DIR.mkdir(parents=True, exist_ok=True)

    models_dict = {}
    params_dict = {}
    val_metrics_dict = {}

    # 1. Logistic Regression
    lr_model, lr_params, lr_metrics = train_and_tune_logistic_regression(X_train, y_train, X_val, y_val)
    models_dict[MODEL_LOGISTIC_REGRESSION] = lr_model
    params_dict[MODEL_LOGISTIC_REGRESSION] = lr_params
    val_metrics_dict[MODEL_LOGISTIC_REGRESSION] = lr_metrics
    joblib.dump(lr_model, MODEL_FILENAMES[MODEL_LOGISTIC_REGRESSION])

    # 2. Decision Tree
    dt_model, dt_params, dt_metrics = train_and_tune_decision_tree(X_train, y_train, X_val, y_val)
    models_dict[MODEL_DECISION_TREE] = dt_model
    params_dict[MODEL_DECISION_TREE] = dt_params
    val_metrics_dict[MODEL_DECISION_TREE] = dt_metrics
    joblib.dump(dt_model, MODEL_FILENAMES[MODEL_DECISION_TREE])

    # 3. Random Forest
    rf_model, rf_params, rf_metrics = train_and_tune_random_forest(X_train, y_train, X_val, y_val)
    models_dict[MODEL_RANDOM_FOREST] = rf_model
    params_dict[MODEL_RANDOM_FOREST] = rf_params
    val_metrics_dict[MODEL_RANDOM_FOREST] = rf_metrics
    joblib.dump(rf_model, MODEL_FILENAMES[MODEL_RANDOM_FOREST])

    # 4. Support Vector Machine
    svm_model, svm_params, svm_metrics = train_and_tune_svm(X_train, y_train, X_val, y_val)
    models_dict[MODEL_SVM] = svm_model
    params_dict[MODEL_SVM] = svm_params
    val_metrics_dict[MODEL_SVM] = svm_metrics
    joblib.dump(svm_model, MODEL_FILENAMES[MODEL_SVM])

    # Bảng so sánh kết quả Validation của 4 mô hình
    print("\n" + "="*80)
    print("BẢNG ĐỐI CHIẾU KẾT QUẢ THỰC NGHIỆM TRÊN TẬP VALIDATION")
    print("="*80)
    summary_rows = []
    for model_name, metrics in val_metrics_dict.items():
        summary_rows.append({
            "Model": model_name,
            "Accuracy": metrics["accuracy"],
            "Precision (Macro)": metrics["precision_macro"],
            "Recall (Macro)": metrics["recall_macro"],
            "F1-Score (Macro)": metrics["f1_macro"],
            "Poisonous Recall": metrics["poisonous_recall"],
            "Poisonous Precision": metrics["poisonous_precision"],
            "Poisonous F1": metrics["poisonous_f1"],
        })
    df_val_comparison = pd.DataFrame(summary_rows)
    print(df_val_comparison.to_string(index=False))

    # Tự động xuất model_comparison.csv ngay tại bước huấn luyện
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    df_val_comparison.to_csv(MODEL_COMPARISON_PATH, index=False, encoding="utf-8")
    print(f"-> Đã lưu bảng so sánh mô hình tập Validation tại: {MODEL_COMPARISON_PATH.name}")

    # Lựa chọn mô hình tối ưu theo đúng nguyên tắc đề tài:
    # Căn cứ vào Poisonous Recall cao nhất, sau đó đến F1-Score và Accuracy
    sorted_models = sorted(
        val_metrics_dict.items(),
        key=lambda item: (item[1]["poisonous_recall"], item[1]["f1_macro"], item[1]["accuracy"]),
        reverse=True,
    )
    best_model_name, best_val_metrics = sorted_models[0]
    best_hyperparams = params_dict[best_model_name]

    print("\n" + "="*80)
    print(f"KẾT QUẢ LỰA CHỌN MÔ HÌNH: >> {best_model_name.upper()} <<")
    print(f"- Lý do: Đạt Poisonous Recall = {best_val_metrics['poisonous_recall']:.4f} và F1 = {best_val_metrics['f1_macro']:.4f} cao nhất trên Validation.")
    print(f"- Bộ siêu tham số tối ưu: {best_hyperparams}")
    print("="*80)

    # Huấn luyện mô hình tối ưu cuối cùng trên toàn bộ (Training + Validation)
    print(f"\n-> Đang huấn luyện lại mô hình {best_model_name} trên toàn bộ (Training + Validation)...")
    X_train_val = np.vstack([X_train, X_val])
    y_train_val = np.concatenate([y_train, y_val])

    if best_model_name == MODEL_LOGISTIC_REGRESSION:
        final_model = Pipeline([
            ("scaler", StandardScaler()),
            ("classifier", LogisticRegression(C=best_hyperparams["C"], max_iter=best_hyperparams["max_iter"], random_state=RANDOM_STATE)),
        ])
    elif best_model_name == MODEL_DECISION_TREE:
        final_model = DecisionTreeClassifier(
            criterion="gini",
            max_depth=best_hyperparams["max_depth"],
            min_samples_split=best_hyperparams["min_samples_split"],
            min_samples_leaf=best_hyperparams["min_samples_leaf"],
            random_state=RANDOM_STATE,
        )
    elif best_model_name == MODEL_RANDOM_FOREST:
        final_model = RandomForestClassifier(
            n_estimators=best_hyperparams["n_estimators"],
            max_depth=best_hyperparams["max_depth"],
            bootstrap=best_hyperparams["bootstrap"],
            random_state=RANDOM_STATE,
            n_jobs=-1,
        )
    elif best_model_name == MODEL_SVM:
        final_model = Pipeline([
            ("scaler", StandardScaler()),
            ("classifier", SVC(kernel=best_hyperparams["kernel"], C=best_hyperparams["C"], gamma=best_hyperparams["gamma"], probability=True, random_state=RANDOM_STATE)),
        ])
    else:
        raise ValueError(f"Không nhận diện được mô hình {best_model_name}")

    final_model.fit(X_train_val, y_train_val)
    best_model_path = MODEL_FILENAMES[BEST_MODEL_NAME]
    joblib.dump(final_model, best_model_path)
    print(f"-> Đã lưu mô hình tốt nhất tại: {best_model_path}")

    return {
        "best_model_name": best_model_name,
        "best_params": best_hyperparams,
        "val_metrics": val_metrics_dict,
        "models": models_dict,
        "df_val_comparison": df_val_comparison,
    }


if __name__ == "__main__":
    run_training_experiment()

