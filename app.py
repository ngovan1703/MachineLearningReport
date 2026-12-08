import io
import sys
import zipfile
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

import numpy as np
import pandas as pd
import streamlit as st
from PIL import Image
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, precision_score, recall_score

from src.config import (
    OUTPUTS_DIR,
    PROCESSED_DATA_DIR,
    REPORTS_DIR,
    VALID_IMAGE_EXTENSIONS,
)
from src.feature_extraction import extract_all_features, get_feature_column_names, get_feature_dimensions
from src.predict import get_prediction_model, predict_mushroom_image


@st.cache_resource
def load_best_model():
    """Nạp và cache mô hình tối ưu từ src.predict."""
    return get_prediction_model()


def evaluate_zip_batch(zip_bytes: bytes) -> tuple[pd.DataFrame, dict | None]:
    model = load_best_model()
    rows = []
    with zipfile.ZipFile(io.BytesIO(zip_bytes)) as zf:
        img_entries = [
            name for name in zf.namelist()
            if not name.endswith("/") and Path(name).suffix.lower() in VALID_IMAGE_EXTENSIONS
        ]
        if not img_entries:
            raise ValueError("Không tìm thấy tệp ảnh hợp lệ nào trong file .zip!")

        progress = st.progress(0, text="Đang xử lý ảnh từ file .zip...")
        for idx, name in enumerate(img_entries, 1):
            parts = [p.lower() for p in Path(name).parts]
            true_label = None
            if "poisonous" in parts:
                true_label = "poisonous"
            elif "edible" in parts:
                true_label = "edible"

            try:
                feat = extract_all_features(zf.read(name)).reshape(1, -1)
                pred = int(model.predict(feat)[0])
                probs = model.predict_proba(feat)[0]
                pred_label = "poisonous" if pred == 1 else "edible"
                rows.append({
                    "file": name,
                    "true_label": true_label if true_label else "N/A",
                    "pred_label": pred_label,
                    "prob_edible": round(float(probs[0]), 4),
                    "prob_poisonous": round(float(probs[1]), 4),
                })
            except Exception as exc:
                rows.append({
                    "file": name,
                    "true_label": true_label if true_label else "N/A",
                    "pred_label": f"ERROR: {exc}",
                    "prob_edible": 0.0,
                    "prob_poisonous": 0.0,
                })
            progress.progress(idx / len(img_entries), text=f"Đã xử lý {idx}/{len(img_entries)} ảnh")

    df_res = pd.DataFrame(rows)
    labeled = df_res[df_res["true_label"].isin(["edible", "poisonous"]) & df_res["pred_label"].isin(["edible", "poisonous"])]
    metrics = None
    if len(labeled) > 0:
        y_true = (labeled["true_label"] == "poisonous").astype(int)
        y_pred = (labeled["pred_label"] == "poisonous").astype(int)
        cm = confusion_matrix(y_true, y_pred, labels=[0, 1])
        metrics = {
            "count": len(labeled),
            "accuracy": accuracy_score(y_true, y_pred),
            "precision_macro": precision_score(y_true, y_pred, average="macro", zero_division=0),
            "recall_macro": recall_score(y_true, y_pred, average="macro", zero_division=0),
            "f1_macro": f1_score(y_true, y_pred, average="macro", zero_division=0),
            "poisonous_recall": recall_score(y_true, y_pred, pos_label=1, zero_division=0),
            "cm": cm,
        }
    return df_res, metrics


# --- GIAO DIỆN STREAMLIT ---
st.set_page_config(page_title="Hệ thống phân loại nấm dựa trên hình ảnh", page_icon="🍄", layout="wide")

st.title("🍄 Hệ thống phân loại nấm dựa trên hình ảnh")
st.markdown(
    "Ứng dụng áp dụng **Học máy truyền thống** (HOG, HSV Color Histogram, LBP + Scikit-Learn) "
    "để phân loại nấm thành **Nấm ăn được (Edible)** hoặc **Nấm độc (Poisonous)**."
)

tab_single, tab_batch, tab_report = st.tabs([
    "🖼️ Dự đoán 1 ảnh",
    "📁 Kiểm thử hàng loạt (Nộp file .zip / .csv)",
    "📊 Kết quả Train / Val / Test & Biểu đồ",
])

# === TAB 1: DỰ ĐOÁN 1 ẢNH ===
with tab_single:
    st.warning(
        "⚠️ **LƯU Ý:** Kết quả dự đoán chỉ phục vụ mục đích học tập và nghiên cứu, "
        "không thay thế đánh giá của chuyên gia và không dùng để quyết định ăn nấm ngoài tự nhiên."
    )
    uploaded_file = st.file_uploader(
        "Chọn 1 tệp hình ảnh (JPG, JPEG, PNG, WEBP):",
        type=["jpg", "jpeg", "png", "webp"],
        key="single_uploader",
    )

    if uploaded_file is not None:
        col1, col2 = st.columns(2)
        with col1:
            st.markdown("**Ảnh vừa tải lên:**")
            st.image(Image.open(uploaded_file), width="stretch")
        with col2:
            st.markdown("**Thao tác phân loại:**")
            if st.button("🔍 Tiến hành phân loại", type="primary", width="stretch"):
                with st.spinner("Đang trích xuất đặc trưng (HOG, HSV, LBP) và dự đoán..."):
                    try:
                        result = predict_mushroom_image(uploaded_file.getvalue())
                        probs = result["probabilities"]
                        st.markdown("---")
                        if result["label"] == "edible":
                            st.success("### ✅ NẤM ĂN ĐƯỢC (EDIBLE)")
                        else:
                            st.error("### ☠️ NẤM ĐỘC (POISONOUS)")
                        st.write(f"**Độ tin cậy:** `{result['confidence'] * 100:.2f}%`")
                        st.progress(probs["edible"], text=f"Edible (Ăn được): {probs['edible']*100:.1f}%")
                        st.progress(probs["poisonous"], text=f"Poisonous (Nấm độc): {probs['poisonous']*100:.1f}%")
                        st.info(f"🤖 **Mô hình:** `{result['model_name']}`")
                    except Exception as e:
                        st.error(f"⚠️ Lỗi: {e}")

# === TAB 2: NỘP NGUYÊN FILE ĐỂ TEST HÀNG LOẠT ===
with tab_batch:
    st.subheader("📁 Nộp file `.zip` (chứa thư mục ảnh) hoặc `.csv` (ma trận đặc trưng) để test")
    st.markdown(
        "- **Nếu nộp `.zip`:** Nén thư mục ảnh (ví dụ nén thư mục `dataset/raw/test` có chứa `edible/` và `poisonous/`). "
        "Hệ thống sẽ tự trích xuất đặc trưng, dự đoán toàn bộ ảnh và tính **Accuracy, F1, Poisonous Recall, Confusion Matrix**.\n"
        "- **Nếu nộp `.csv`:** Nộp file đặc trưng (như `image_features.csv` gồm 1.846 cột `hog_*`, `color_hsv_*`, `lbp_*`)."
    )
    batch_file = st.file_uploader("Tải lên file `.zip` hoặc `.csv`:", type=["zip", "csv"], key="batch_uploader")

    if batch_file is not None and st.button("🚀 Chạy kiểm thử hàng loạt", type="primary"):
        try:
            if batch_file.name.lower().endswith(".zip"):
                df_res, metrics = evaluate_zip_batch(batch_file.getvalue())
                if metrics:
                    m1, m2, m3, m4 = st.columns(4)
                    m1.metric("Tổng số ảnh", metrics["count"])
                    m2.metric("Accuracy", f"{metrics['accuracy']*100:.2f}%")
                    m3.metric("Macro F1-Score", f"{metrics['f1_macro']:.4f}")
                    m4.metric("Poisonous Recall", f"{metrics['poisonous_recall']*100:.2f}%")
                    st.markdown("**Ma trận nhầm lẫn (Confusion Matrix):**")
                    cm_df = pd.DataFrame(
                        metrics["cm"],
                        index=["Thực tế Edible (0)", "Thực tế Poisonous (1)"],
                        columns=["Dự đoán Edible (0)", "Dự đoán Poisonous (1)"],
                    )
                    st.dataframe(cm_df, width="stretch")
                st.markdown("**Chi tiết kết quả từng ảnh:**")
                st.dataframe(df_res, width="stretch")
                st.download_button(
                    "⬇️ Tải kết quả dự đoán (.csv)",
                    df_res.to_csv(index=False).encode("utf-8"),
                    file_name="batch_predictions.csv",
                    mime="text/csv",
                )
            else:
                df_csv = pd.read_csv(batch_file)
                expected_cols = get_feature_column_names()
                missing_cols = [c for c in expected_cols if c not in df_csv.columns]
                if missing_cols:
                    st.error(
                        f"File CSV thiếu {len(missing_cols)} cột đặc trưng chuẩn "
                        f"(cần đủ {len(expected_cols)} cột hog_*, color_hsv_*, lbp_*)."
                    )
                else:
                    model = load_best_model()
                    X = df_csv[expected_cols].to_numpy(dtype=np.float32)
                    preds = model.predict(X)
                    df_out = pd.DataFrame({
                        "pred_encoded": preds,
                        "pred_label": ["poisonous" if p == 1 else "edible" for p in preds],
                    })
                    if "label_encoded" in df_csv.columns:
                        y_true = df_csv["label_encoded"].to_numpy(dtype=int)
                        c_acc, c_f1, c_rec = st.columns(3)
                        c_acc.metric("Accuracy trên file CSV", f"{accuracy_score(y_true, preds)*100:.2f}%")
                        c_f1.metric("Macro F1-Score", f"{f1_score(y_true, preds, average='macro', zero_division=0):.4f}")
                        c_rec.metric("Poisonous Recall", f"{recall_score(y_true, preds, pos_label=1, zero_division=0)*100:.2f}%")
                    st.dataframe(df_out.head(100), width="stretch")
        except Exception as e:
            st.error(f"⚠️ Lỗi xử lý file: {e}")

# === TAB 3: SHOW KẾT QUẢ TRAIN / VAL / TEST & BIỂU ĐỒ ===
with tab_report:
    st.subheader("1. Thống kê bộ dữ liệu (2.820 ảnh)")
    stats_path = PROCESSED_DATA_DIR / "dataset_statistics.csv"
    if stats_path.exists():
        st.dataframe(pd.read_csv(stats_path), width="stretch")
    c1, c2 = st.columns(2)
    if (OUTPUTS_DIR / "class_distribution.png").exists():
        c1.image(str(OUTPUTS_DIR / "class_distribution.png"), caption="Phân bố 2 lớp (Edible vs Poisonous)")
    if (OUTPUTS_DIR / "split_distribution.png").exists():
        c2.image(str(OUTPUTS_DIR / "split_distribution.png"), caption="Phân bố theo Train / Validation / Test")

    st.markdown("---")
    st.subheader("2. Kết quả tinh chỉnh & chọn mô hình trên tập Validation (282 ảnh)")
    val_path = REPORTS_DIR / "model_comparison.csv"
    if val_path.exists():
        st.dataframe(pd.read_csv(val_path), width="stretch")
    v1, v2 = st.columns(2)
    if (OUTPUTS_DIR / "model_comparison.png").exists():
        v1.image(str(OUTPUTS_DIR / "model_comparison.png"), caption="So sánh 4 mô hình trên Validation")
    if (OUTPUTS_DIR / "poisonous_recall_comparison.png").exists():
        v2.image(str(OUTPUTS_DIR / "poisonous_recall_comparison.png"), caption="Poisonous Recall trên Validation")

    st.markdown("---")
    st.subheader("3. Kết quả đánh giá độc lập trên tập Test (282 ảnh)")
    test_path = REPORTS_DIR / "test_model_comparison.csv"
    if test_path.exists():
        st.dataframe(pd.read_csv(test_path), width="stretch")
    t1, t2, t3 = st.columns(3)
    if (OUTPUTS_DIR / "test_model_comparison.png").exists():
        t1.image(str(OUTPUTS_DIR / "test_model_comparison.png"), caption="So sánh 4 mô hình trên Test")
    if (OUTPUTS_DIR / "test_poisonous_recall_comparison.png").exists():
        t2.image(str(OUTPUTS_DIR / "test_poisonous_recall_comparison.png"), caption="Poisonous Recall trên Test")
    if (OUTPUTS_DIR / "confusion_matrix.png").exists():
        t3.image(str(OUTPUTS_DIR / "confusion_matrix.png"), caption="Confusion Matrix (best_model.pkl)")

    st.markdown("---")
    st.subheader("4. Kiểm chứng Overfitting (Train - Validation - Test)")
    overfit_path = REPORTS_DIR / "train_val_test_comparison.csv"
    if overfit_path.exists():
        st.dataframe(pd.read_csv(overfit_path), width="stretch")
    if (OUTPUTS_DIR / "train_val_test_comparison.png").exists():
        st.image(str(OUTPUTS_DIR / "train_val_test_comparison.png"), caption="Đối chiếu Generalization Gap: Train vs Val vs Test")

    st.markdown("---")
    st.subheader("5. Đường cong ROC-AUC & Độ quan trọng đặc trưng (best_model.pkl)")
    if (OUTPUTS_DIR / "roc_and_feature_importance.png").exists():
        st.image(str(OUTPUTS_DIR / "roc_and_feature_importance.png"), caption="ROC-AUC trên Test & Top 12 đặc trưng quan trọng nhất")

    st.markdown("---")
    st.subheader("6. Thực nghiệm Stress-Test Dữ liệu Mất Cân Bằng (80:20 & 90:10)")
    imb_path = REPORTS_DIR / "imbalanced_experiment_results.csv"
    if imb_path.exists():
        st.dataframe(pd.read_csv(imb_path), width="stretch")
    if (OUTPUTS_DIR / "imbalanced_experiment.png").exists():
        st.image(str(OUTPUTS_DIR / "imbalanced_experiment.png"), caption="So sánh Poisonous Recall khi Train lệch lớp")

st.markdown("---")
st.caption("Đồ án môn học Machine Learning • Triển khai bằng Scikit-Learn và Streamlit")
