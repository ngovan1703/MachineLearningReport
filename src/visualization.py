"""
Module trực quan hóa dữ liệu và biểu đồ thực nghiệm (Matplotlib / Seaborn).
Vẽ biểu đồ phân bố dữ liệu, biểu đồ so sánh mô hình và ma trận nhầm lẫn vào outputs/.
"""

import sys
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

import cv2
import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from matplotlib.patches import Patch
from sklearn.metrics import auc, roc_curve

from src.config import (
    BEST_MODEL_NAME,
    CLASS_NAMES,
    CONFUSION_MATRICES_DIR,
    FEATURES_PATH,
    METADATA_PATH,
    MODEL_COMPARISON_PATH,
    MODEL_DECISION_TREE,
    MODEL_FILENAMES,
    MODEL_LOGISTIC_REGRESSION,
    MODEL_RANDOM_FOREST,
    MODEL_SVM,
    OUTPUTS_DIR,
    REPORTS_DIR,
)
from src.evaluate import run_comprehensive_evaluation
from src.feature_extraction import extract_all_features, extract_color_histogram, extract_hog_features, extract_lbp_features
from src.preprocessing import preprocess_image
from src.train import load_feature_splits

# Thiết lập phong cách hiển thị biểu đồ
sns.set_theme(style="whitegrid", palette="muted")
plt.rcParams["font.sans-serif"] = "DejaVu Sans"


def plot_dataset_distributions():
    """
    Vẽ 2 biểu đồ phân bố dữ liệu:
    1. outputs/class_distribution.png (Edible vs Poisonous)
    2. outputs/split_distribution.png (Training, Validation, Test)
    """
    if not METADATA_PATH.exists():
        print("Chưa có metadata.csv để vẽ biểu đồ phân bố.")
        return

    df_meta = pd.read_csv(METADATA_PATH)

    # 1. Biểu đồ phân bố hai lớp
    fig, ax = plt.subplots(figsize=(7, 5))
    class_counts = df_meta["label"].value_counts()
    colors = ["#2ecc71", "#e74c3c"]
    bars = ax.bar(class_counts.index, class_counts.values, color=colors, width=0.5, edgecolor="black")
    ax.set_title("Phân Bố Ảnh Nấm Theo Hai Lớp (Edible vs Poisonous)", fontsize=13, fontweight="bold", pad=12)
    ax.set_xlabel("Phân Loại", fontsize=11)
    ax.set_ylabel("Số Lượng Ảnh", fontsize=11)
    ax.set_ylim(0, max(class_counts.values) * 1.15)
    for bar in bars:
        h = bar.get_height()
        ax.text(bar.get_x() + bar.get_width() / 2, h + 25, f"{int(h)} ({h/len(df_meta)*100:.1f}%)", ha="center", va="bottom", fontsize=10, fontweight="bold")
    plt.tight_layout()
    fig.savefig(OUTPUTS_DIR / "class_distribution.png", dpi=300)
    plt.close(fig)

    # 2. Biểu đồ phân bố theo các tập Training, Validation, Test
    fig, ax = plt.subplots(figsize=(8, 5))
    split_order = ["Training", "Validation", "Test"]
    split_class_df = df_meta.groupby(["dataset_split", "label"]).size().unstack(fill_value=0).reindex(split_order)
    split_class_df.plot(kind="bar", stacked=False, ax=ax, color=["#2ecc71", "#e74c3c"], edgecolor="black")
    ax.set_title("Phân Bố Ảnh Nấm Theo Từng Tập Dữ Liệu", fontsize=13, fontweight="bold", pad=12)
    ax.set_xlabel("Tập Dữ Liệu", fontsize=11)
    ax.set_ylabel("Số Lượng Ảnh", fontsize=11)
    ax.legend(title="Lớp", labels=["Edible (0)", "Poisonous (1)"])
    plt.xticks(rotation=0)
    for p in ax.patches:
        h = p.get_height()
        if h > 0:
            ax.annotate(f"{int(h)}", (p.get_x() + p.get_width() / 2., h / 2), ha="center", va="center", fontsize=9, color="white", fontweight="bold")
    plt.tight_layout()
    fig.savefig(OUTPUTS_DIR / "split_distribution.png", dpi=300)
    plt.close(fig)
    print("-> Đã lưu class_distribution.png và split_distribution.png")


def _plot_comparison_pair(df_comp: pd.DataFrame, split_label: str, prefix: str = ""):
    """Vẽ cặp biểu đồ so sánh tổng hợp và Poisonous Recall cho một tập dữ liệu."""
    fig, ax = plt.subplots(figsize=(10, 6))
    metrics_to_plot = ["Accuracy", "Precision", "Recall", "F1-score", "Poisonous Recall"]
    melted = df_comp.melt(id_vars="Model", value_vars=metrics_to_plot, var_name="Metric", value_name="Score")

    sns.barplot(data=melted, x="Metric", y="Score", hue="Model", palette="tab10", edgecolor="black", ax=ax)
    ax.set_title(f"So Sánh Hiệu Năng 4 Mô Hình Trên Tập {split_label}", fontsize=13, fontweight="bold", pad=12)
    ax.set_ylabel("Điểm Đánh Giá (0.0 - 1.0)", fontsize=11)
    ax.set_ylim(0.6, 1.02)
    ax.legend(title="Thuật Toán", bbox_to_anchor=(1.02, 1), loc="upper left")
    plt.tight_layout()
    fig.savefig(OUTPUTS_DIR / f"{prefix}model_comparison.png", dpi=300)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(8, 5))
    bars = ax.bar(df_comp["Model"], df_comp["Poisonous Recall"], color="#e74c3c", width=0.5, edgecolor="black")
    ax.set_title(f"So Sánh Độ Nhạy Nhận Diện Nấm Độc ({split_label})", fontsize=13, fontweight="bold", pad=12)
    ax.set_xlabel("Mô Hình", fontsize=11)
    ax.set_ylabel("Recall Lớp Poisonous", fontsize=11)
    ax.set_ylim(0.7, 1.0)
    for bar in bars:
        h = bar.get_height()
        ax.text(bar.get_x() + bar.get_width() / 2, h + 0.005, f"{h:.4f}", ha="center", va="bottom", fontsize=10, fontweight="bold")
    plt.tight_layout()
    fig.savefig(OUTPUTS_DIR / f"{prefix}poisonous_recall_comparison.png", dpi=300)
    plt.close(fig)


def plot_model_comparisons():
    """
    Vẽ các biểu đồ đối sánh mô hình trên cả tập Validation và tập Test.
    """
    test_comp_path = REPORTS_DIR / "test_model_comparison.csv"
    if not MODEL_COMPARISON_PATH.exists() or not test_comp_path.exists():
        run_comprehensive_evaluation()

    _plot_comparison_pair(pd.read_csv(MODEL_COMPARISON_PATH), "Validation", prefix="")
    _plot_comparison_pair(pd.read_csv(test_comp_path), "Test", prefix="test_")
    print("-> Đã lưu biểu đồ so sánh mô hình cho Validation và Test trong outputs/")


def plot_confusion_matrix_heatmap():
    """
    Vẽ ma trận nhầm lẫn (Confusion Matrix) chi tiết của mô hình tốt nhất trên tập Test.
    Hiển thị rõ TN, FP, FN, TP theo đúng quy chuẩn y sinh học.
    """
    cm_path = CONFUSION_MATRICES_DIR / "test_confusion_matrix.csv"
    if not cm_path.exists():
        run_comprehensive_evaluation()

    cm_df = pd.read_csv(cm_path, index_col=0)
    cm_values = cm_df.values

    # Tính tỷ lệ phần trăm
    cm_perc = cm_values.astype(float) / cm_values.sum(axis=1)[:, np.newaxis]

    labels = [
        [f"TN\n{cm_values[0,0]}\n({cm_perc[0,0]*100:.1f}%)", f"FP\n{cm_values[0,1]}\n({cm_perc[0,1]*100:.1f}%)"],
        [f"FN\n{cm_values[1,0]}\n({cm_perc[1,0]*100:.1f}%)", f"TP\n{cm_values[1,1]}\n({cm_perc[1,1]*100:.1f}%)"],
    ]

    fig, ax = plt.subplots(figsize=(7, 6))
    sns.heatmap(
        cm_values,
        annot=np.array(labels),
        fmt="",
        cmap="Blues",
        cbar=True,
        xticklabels=["Edible (0)", "Poisonous (1)"],
        yticklabels=["Edible (0)", "Poisonous (1)"],
        linewidths=1.5,
        linecolor="black",
        ax=ax,
        annot_kws={"fontsize": 11, "fontweight": "bold"},
    )
    ax.set_title("Ma Trận Nhầm Lẫn (Confusion Matrix) - Mô Hình Cuối Cùng Trên Tập Test", fontsize=12, fontweight="bold", pad=12)
    ax.set_xlabel("Nhãn Dự Đoán (Predicted Label)", fontsize=11, fontweight="bold")
    ax.set_ylabel("Nhãn Thực Tế (Actual Label)", fontsize=11, fontweight="bold")
    plt.tight_layout()
    fig.savefig(OUTPUTS_DIR / "confusion_matrices" / "best_model_confusion_matrix.png", dpi=300)
    fig.savefig(OUTPUTS_DIR / "confusion_matrix.png", dpi=300)
    plt.close(fig)
    print("-> Đã lưu best_model_confusion_matrix.png tại outputs/confusion_matrices/")


def plot_all_models_confusion_matrices():
    """
    Vẽ lưới 2x2 Confusion Matrix trên tập Test cho cả 4 mô hình
    để đối chiếu trực quan số ca bỏ sót nấm độc (FN) và TP của Random Forest.
    """
    model_labels = [
        (MODEL_LOGISTIC_REGRESSION, "Logistic Regression"),
        (MODEL_DECISION_TREE, "Decision Tree"),
        (MODEL_RANDOM_FOREST, "Random Forest (Soft Voting)"),
        (MODEL_SVM, "SVM (RBF Kernel)"),
    ]

    sample_cm = CONFUSION_MATRICES_DIR / f"{MODEL_RANDOM_FOREST}_test_confusion_matrix.csv"
    if not sample_cm.exists():
        run_comprehensive_evaluation()

    fig, axes = plt.subplots(2, 2, figsize=(12, 10))
    for ax, (model_key, display_name) in zip(axes.flat, model_labels):
        cm_df = pd.read_csv(CONFUSION_MATRICES_DIR / f"{model_key}_test_confusion_matrix.csv", index_col=0)
        cm_values = cm_df.values
        cm_perc = cm_values.astype(float) / cm_values.sum(axis=1)[:, np.newaxis]

        labels = [
            [f"TN: {cm_values[0,0]}\n({cm_perc[0,0]*100:.1f}%)", f"FP: {cm_values[0,1]}\n({cm_perc[0,1]*100:.1f}%)"],
            [f"FN: {cm_values[1,0]}\n({cm_perc[1,0]*100:.1f}%)", f"TP: {cm_values[1,1]}\n({cm_perc[1,1]*100:.1f}%)"],
        ]

        sns.heatmap(
            cm_values,
            annot=np.array(labels),
            fmt="",
            cmap="Blues",
            cbar=False,
            xticklabels=["Edible (0)", "Poisonous (1)"],
            yticklabels=["Edible (0)", "Poisonous (1)"],
            linewidths=1.2,
            linecolor="black",
            ax=ax,
            annot_kws={"fontsize": 10, "fontweight": "bold"},
        )
        ax.set_title(f"{display_name}\n(FN = {cm_values[1,0]} | TP = {cm_values[1,1]})", fontsize=11, fontweight="bold")
        ax.set_xlabel("Predicted Label", fontsize=10)
        ax.set_ylabel("Actual Label", fontsize=10)

    fig.suptitle("Đối Chiếu Ma Trận Nhầm Lẫn Của 4 Mô Hình Trên Tập Test Độc Lập", fontsize=14, fontweight="bold", y=0.99)
    plt.tight_layout()
    fig.savefig(CONFUSION_MATRICES_DIR / "all_models_test_confusion_matrices.png", dpi=300)
    fig.savefig(OUTPUTS_DIR / "all_models_confusion_matrices.png", dpi=300)
    plt.close(fig)
    print("-> Đã lưu all_models_test_confusion_matrices.png tại outputs/confusion_matrices/")


def plot_overfitting_comparison():
    """
    Vẽ biểu đồ đối chiếu Train - Validation - Test cho 4 mô hình
    nhằm kiểm chứng trực quan hiện tượng Overfitting (Generalization Gap).
    """
    overfit_path = REPORTS_DIR / "train_val_test_comparison.csv"
    if not overfit_path.exists():
        run_comprehensive_evaluation()

    df_overfit = pd.read_csv(overfit_path)
    fig, axes = plt.subplots(1, 2, figsize=(14, 5.5))

    # 1. Accuracy: Train vs Val vs Test
    acc_melt = df_overfit.melt(
        id_vars="Model",
        value_vars=["Train Acc", "Val Acc", "Test Acc"],
        var_name="Split",
        value_name="Score",
    )
    sns.barplot(data=acc_melt, x="Model", y="Score", hue="Split", palette="Set2", edgecolor="black", ax=axes[0])
    axes[0].set_title("Kiểm Chứng Overfit: Accuracy (Train vs Val vs Test)", fontsize=12, fontweight="bold")
    axes[0].set_ylabel("Accuracy", fontsize=11)
    axes[0].set_ylim(0.75, 1.03)
    axes[0].tick_params(axis="x", rotation=15)
    axes[0].legend(title="Tập dữ liệu")

    # 2. Poisonous Recall: Train vs Val vs Test
    rec_melt = df_overfit.melt(
        id_vars="Model",
        value_vars=["Train Poisonous Recall", "Val Poisonous Recall", "Test Poisonous Recall"],
        var_name="Split",
        value_name="Score",
    )
    sns.barplot(data=rec_melt, x="Model", y="Score", hue="Split", palette="Set1", edgecolor="black", ax=axes[1])
    axes[1].set_title("Kiểm Chứng Overfit: Poisonous Recall (Train vs Val vs Test)", fontsize=12, fontweight="bold")
    axes[1].set_ylabel("Poisonous Recall", fontsize=11)
    axes[1].set_ylim(0.70, 1.03)
    axes[1].tick_params(axis="x", rotation=15)
    axes[1].legend(title="Tập dữ liệu")

    plt.tight_layout()
    fig.savefig(OUTPUTS_DIR / "train_val_test_comparison.png", dpi=300)
    plt.close(fig)
    print("-> Đã lưu train_val_test_comparison.png tại outputs/")


def plot_feature_visualization():
    """
    Trực quan hóa các nhóm đặc trưng HOG, HSV Color Histogram, LBP từ 1 ảnh nấm mẫu.
    Lưu thành outputs/feature_visualization.png.
    """
    from src.config import RAW_DATA_DIR
    sample_files = list((RAW_DATA_DIR / "train" / "poisonous").glob("*.jpg"))
    if not sample_files:
        sample_files = list((RAW_DATA_DIR / "train" / "edible").glob("*.jpg"))
    if not sample_files:
        return

    sample_path = sample_files[0]
    pre = preprocess_image(sample_path)
    rgb = pre["rgb"]
    gray = pre["gray"]
    hsv = pre["hsv"]

    feat_hog = extract_hog_features(gray)
    feat_color = extract_color_histogram(hsv)
    feat_lbp = extract_lbp_features(gray)

    fig, axs = plt.subplots(2, 2, figsize=(10, 8))

    # Ảnh gốc RGB 128x128
    axs[0, 0].imshow(rgb)
    axs[0, 0].set_title(f"Ảnh Gốc Chuẩn Hóa (128x128)\n{sample_path.name}", fontsize=11, fontweight="bold")
    axs[0, 0].axis("off")

    # Phổ HOG (1.764 chiều)
    axs[0, 1].plot(feat_hog[:200], color="#2980b9", lw=1)
    axs[0, 1].set_title("Đặc Trưng HOG (200 chiều đầu / 1.764 chiều)\n[Biên Cạnh & Cấu Trúc]", fontsize=11, fontweight="bold")
    axs[0, 1].set_xlabel("Chỉ số đặc trưng")
    axs[0, 1].set_ylabel("Độ lớn gradient")

    # Color Histogram HSV (64 chiều)
    axs[1, 0].bar(range(32), feat_color[:32], color="red", alpha=0.6, label="Hue (Sắc độ)")
    axs[1, 0].bar(range(32, 48), feat_color[32:48], color="green", alpha=0.6, label="Saturation (Độ bão hòa)")
    axs[1, 0].bar(range(48, 64), feat_color[48:64], color="blue", alpha=0.6, label="Value (Độ sáng)")
    axs[1, 0].set_title("Color Histogram HSV (64 chiều)\n[Phân Bố Màu Sắc]", fontsize=11, fontweight="bold")
    axs[1, 0].legend(fontsize=8)

    # LBP Histogram (18 chiều)
    axs[1, 1].bar(range(len(feat_lbp)), feat_lbp, color="#8e44ad", width=0.6, edgecolor="black")
    axs[1, 1].set_title("LBP Histogram (18 chiều)\n[Vi Kết Cấu Bề Mặt Mũ Nấm]", fontsize=11, fontweight="bold")
    axs[1, 1].set_xlabel("Mã mẫu đồng nhất (Uniform Patterns)")
    axs[1, 1].set_ylabel("Tần suất chuẩn hóa")

    plt.tight_layout()
    fig.savefig(OUTPUTS_DIR / "feature_visualization.png", dpi=300)
    plt.close(fig)
    print("-> Đã lưu feature_visualization.png tại outputs/")


def plot_roc_and_feature_importance():
    """
    Vẽ đường cong ROC-AUC trên tập Test và Top 12 đặc trưng quan trọng nhất của best_model.pkl.
    Lưu thành outputs/roc_and_feature_importance.png.
    """
    if not FEATURES_PATH.exists():
        print("Chưa có image_features.csv để vẽ ROC-AUC và Feature Importance.")
        return

    _, _, _, _, X_test, y_test, feature_cols = load_feature_splits()

    model_specs = [
        (BEST_MODEL_NAME, "Random Forest (best_model, Train+Val)", "#1b4f72", "-", 2.5),
        (MODEL_RANDOM_FOREST, "Random Forest (Train)", "#1e8449", "--", 2.0),
        (MODEL_SVM, "SVM (RBF)", "#c0392b", "-.", 2.0),
        (MODEL_LOGISTIC_REGRESSION, "Logistic Regression", "#2874a6", ":", 2.0),
        (MODEL_DECISION_TREE, "Decision Tree", "#d35400", "-.", 1.6),
    ]

    fig, axes = plt.subplots(1, 2, figsize=(15, 6))

    # (a) Đường cong ROC-AUC trên tập Test
    ax_roc = axes[0]
    best_model = None
    for model_key, label_name, color, linestyle, lw in model_specs:
        model_path = MODEL_FILENAMES[model_key]
        if not model_path.exists():
            continue
        model = joblib.load(model_path)
        if model_key == BEST_MODEL_NAME:
            best_model = model

        if hasattr(model, "predict_proba"):
            y_score = model.predict_proba(X_test)[:, 1]
        elif hasattr(model, "decision_function"):
            y_score = model.decision_function(X_test)
        else:
            continue

        fpr, tpr, _ = roc_curve(y_test, y_score)
        roc_auc = auc(fpr, tpr)
        ax_roc.plot(fpr, tpr, color=color, linestyle=linestyle, lw=lw, label=f"{label_name} (AUC = {roc_auc:.4f})")

    ax_roc.plot([0, 1], [0, 1], color="gray", linestyle="--", lw=1.2, label="Phân loại ngẫu nhiên (AUC = 0.5000)")
    ax_roc.set_title(f"(a) Đường cong ROC-AUC trên tập Test ({len(y_test)} ảnh)", fontsize=12, fontweight="bold", pad=10)
    ax_roc.set_xlabel("Tỷ lệ dương tính giả (False Positive Rate)", fontsize=11)
    ax_roc.set_ylabel("Tỷ lệ dương tính thật (True Positive Rate)", fontsize=11)
    ax_roc.set_xlim(-0.02, 1.02)
    ax_roc.set_ylim(-0.02, 1.02)
    ax_roc.legend(loc="lower right", fontsize=9)

    # (b) Top 12 đặc trưng quan trọng nhất của best_model.pkl
    ax_fi = axes[1]
    if best_model is not None and hasattr(best_model, "feature_importances_"):
        importances = best_model.feature_importances_
        top_idx = np.argsort(importances)[-12:][::-1]
        top_names = [feature_cols[i] for i in top_idx]
        top_vals = importances[top_idx]

        def _group_color(name: str) -> str:
            if name.startswith("hog_"):
                return "#2980b9"
            if name.startswith("color_hsv_"):
                return "#e67e22"
            return "#8e44ad"

        colors = [_group_color(n) for n in top_names]
        y_pos = np.arange(len(top_names))
        bars = ax_fi.barh(y_pos, top_vals[::-1], color=colors[::-1], edgecolor="black", height=0.7)
        ax_fi.set_yticks(y_pos)
        ax_fi.set_yticklabels(top_names[::-1], fontsize=10)
        ax_fi.set_xlabel("Độ quan trọng Gini (Feature Importance)", fontsize=11)
        ax_fi.set_title("(b) Top 12 đặc trưng quan trọng nhất (best_model.pkl)", fontsize=12, fontweight="bold", pad=10)
        ax_fi.set_xlim(0, max(top_vals) * 1.18)

        for bar in bars:
            w = bar.get_width()
            ax_fi.text(w + max(top_vals) * 0.015, bar.get_y() + bar.get_height() / 2, f"{w:.4f}", va="center", fontsize=9)

        hog_sum = sum(v for n, v in zip(feature_cols, importances) if n.startswith("hog_")) * 100
        hsv_sum = sum(v for n, v in zip(feature_cols, importances) if n.startswith("color_hsv_")) * 100
        lbp_sum = sum(v for n, v in zip(feature_cols, importances) if n.startswith("lbp_")) * 100
        legend_handles = [
            Patch(facecolor="#2980b9", edgecolor="black", label=f"HOG (1.764 chiều): {hog_sum:.2f}%"),
            Patch(facecolor="#e67e22", edgecolor="black", label=f"HSV (64 chiều): {hsv_sum:.2f}%"),
            Patch(facecolor="#8e44ad", edgecolor="black", label=f"LBP (18 chiều): {lbp_sum:.2f}%"),
        ]
        ax_fi.legend(handles=legend_handles, title="Tổng đóng góp theo nhóm (1.846 chiều)", loc="lower right", fontsize=9)
    else:
        ax_fi.text(0.5, 0.5, "Mô hình tối ưu không hỗ trợ feature_importances_", ha="center", va="center")
        ax_fi.axis("off")

    plt.tight_layout()
    fig.savefig(OUTPUTS_DIR / "roc_and_feature_importance.png", dpi=300)
    plt.close(fig)
    print("-> Đã lưu roc_and_feature_importance.png tại outputs/")


def generate_all_visualizations():
    """
    Tạo toàn bộ hệ thống đồ thị và biểu đồ cho dự án.
    """
    print("\n=== BẮT ĐẦU VẼ VÀ XUẤT CÁC BIỂU ĐỒ THỰC NGHIỆM ===")
    plot_dataset_distributions()
    plot_model_comparisons()
    plot_overfitting_comparison()
    plot_confusion_matrix_heatmap()
    plot_all_models_confusion_matrices()
    plot_feature_visualization()
    plot_roc_and_feature_importance()
    print("[HOÀN TẤT] Toàn bộ biểu đồ đã được lưu trong outputs/")


if __name__ == "__main__":
    generate_all_visualizations()

