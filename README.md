# ĐỒ ÁN MACHINE LEARNING: PHÂN LOẠI NẤM ĂN ĐƯỢC VÀ NẤM ĐỘC

Dự án phân loại hình ảnh nấm nhị phân: **Nấm ăn được (`edible` = 0)** và **Nấm độc (`poisonous` = 1)** sử dụng các thuật toán Học máy truyền thống (Scikit-Learn) kết hợp trích xuất đặc trưng hình ảnh (HOG, HSV Color Histogram, LBP).

---

## 1. Mục tiêu đề tài

- Áp dụng các phương pháp Machine Learning truyền thống (Scikit-Learn) kết hợp trích xuất đặc trưng ảnh thủ công (Feature Extraction), không sử dụng Deep Learning.
- So sánh hiệu năng của 4 mô hình:
  - **Logistic Regression**
  - **Decision Tree**
  - **Random Forest**
  - **Support Vector Machine (SVM - RBF)**
- Lựa chọn mô hình tốt nhất dựa trên F1-Score và Recall lớp nấm độc (hạn chế tối đa việc đoán nhầm nấm độc thành nấm ăn được).
- Xây dựng giao diện Web tương tác với **Streamlit** để demo dự đoán ảnh mới.

---

## 2. Dữ liệu (Dataset)

- **Bộ dữ liệu:** [Edible and Poisonous Mushroom Classification (Kaggle)](https://www.kaggle.com/datasets/benedictusjason/edible-and-poisonous-mushroom-classification).
- **Tổng số lượng:** 2.820 ảnh.
  - **Train:** 2.256 ảnh (1.200 edible, 1.056 poisonous)
  - **Val:** 282 ảnh (150 edible, 132 poisonous)
  - **Test:** 282 ảnh (150 edible, 132 poisonous)
- **Nhãn phân loại:**
  - `0`: Nấm ăn được (`edible`)
  - `1`: Nấm độc (`poisonous`)

---

## 3. Cấu trúc thư mục

```text
MachineLearning/
├── dataset/
│   ├── raw/                       # Ảnh gốc (train, val, test) - tải qua download_dataset.py
│   └── processed/                 # Metadata và thống kê dữ liệu (CSV)
├── models/                        # File mô hình đã huấn luyện (.pkl)
├── notebooks/                     # Jupyter Notebook demo (mushroom_pipeline_dashboard.ipynb)
├── outputs/                       # Biểu đồ đánh giá và Confusion Matrix
├── reports/                       # Báo cáo kết quả đánh giá (CSV, TXT)
├── src/                           # Các module xử lý chính
│   ├── config.py                  # Cấu hình đường dẫn và tham số
│   ├── data_loader.py             # Đọc và kiểm tra dữ liệu ảnh
│   ├── preprocessing.py           # Tiền xử lý ảnh (resize 128x128, đổi hệ màu)
│   ├── feature_extraction.py      # Trích xuất đặc trưng HOG, Color HSV, LBP
│   ├── dataset_export.py          # Xuất dữ liệu đặc trưng ra file
│   ├── train.py                   # Huấn luyện và chọn mô hình
│   ├── evaluate.py                # Đánh giá mô hình trên tập Val và Test
│   ├── imbalanced_experiment.py   # Thực nghiệm đánh giá mất cân bằng dữ liệu
│   ├── visualization.py           # Vẽ biểu đồ trực quan hóa
│   └── predict.py                 # Hàm suy luận cho ảnh mới
├── tests/                         # Bộ kiểm thử tự động (unittest)
│   └── test_pipeline.py
├── app.py                         # [CHÍNH] Giao diện Web demo (Streamlit)
├── main.py                        # [CHÍNH] Pipeline huấn luyện và đánh giá (CLI)
├── download_dataset.py            # Script tải dataset từ Kaggle
├── inspect_model.py               # Tiện ích kiểm tra thông số mô hình (.pkl)
├── requirements.txt               # Các thư viện phụ thuộc
└── README.md                      # Hướng dẫn đồ án
```

---

## 4. Phương pháp trích xuất đặc trưng

Mỗi ảnh được chuẩn hóa về kích thước $128 \times 128$ và trích xuất thành vector 1.846 chiều:

1. **HOG (Histogram of Oriented Gradients):** 1.764 chiều – mô tả đường viền, góc cạnh và hình dạng mũ nấm.
2. **HSV Color Histogram:** 64 chiều (32 H + 16 S + 16 V) – mô tả phân bố màu sắc của nấm.
3. **LBP (Local Binary Patterns):** 18 chiều – mô tả hoa văn, kết cấu bề mặt mũ và thân nấm.

---

## 5. Kết quả thực nghiệm

### Đánh giá trên tập Test độc lập (282 ảnh)

| Mô hình | Accuracy | Precision (Macro) | Recall (Macro) | F1-Score (Macro) | Poisonous Recall |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Decision Tree** | 83.69% | 0.8407 | 0.8330 | 0.8348 | 77.27% |
| **SVM (RBF)** | 86.17% | 0.8700 | 0.8568 | 0.8593 | 78.03% |
| **Logistic Regression** | 89.72% | 0.9007 | 0.8942 | 0.8961 | 84.85% |
| 🏆 **Random Forest** | **91.49%** | **0.9182** | **0.9123** | **0.9140** | **87.12%** |

**Kết luận:** Mô hình **Random Forest** đạt hiệu quả cao nhất với Accuracy $91.49\%$ và F1-Score $0.9140$, đồng thời nhận diện chính xác nấm độc tốt nhất (Recall $87.12\%$). Mô hình này được chọn làm `best_model.pkl` để tích hợp vào ứng dụng.

---

## 6. Hướng dẫn chạy chương trình

### 6.1. Cài đặt thư viện
```bash
pip install -r requirements.txt
```

### 6.2. Tải dữ liệu từ Kaggle (nếu chưa có `dataset/raw/`)
```bash
python download_dataset.py
```
*(Hoặc: `python main.py --step download`)*

### 6.3. Chạy giao diện Web Demo (File chính để chạy demo)
```bash
streamlit run app.py
```
> Trình duyệt sẽ mở giao diện Web tại `http://localhost:8501`. Bạn có thể tải lên ảnh nấm bất kỳ để xem dự đoán nhãn và xác suất.

### 6.4. Chạy toàn bộ quy trình huấn luyện & đánh giá (Pipeline)
```bash
python main.py
```
*(Hoặc chạy từng bước: `python main.py --step preprocess`, `--step features`, `--step train`, `--step evaluate`)*

### 6.5. Chạy kiểm thử tự động (Unit Tests)
```bash
python -m unittest discover -s tests -v
```

### 6.6. Chạy Jupyter Notebook (Thuyết trình / Báo cáo)
Mở file `notebooks/mushroom_pipeline_dashboard.ipynb` trong VS Code hoặc khởi chạy Jupyter Notebook:
```bash
jupyter notebook
```

---

> *Lưu ý: Đồ án phục vụ mục đích nghiên cứu học tập môn Machine Learning, không sử dụng để thử nghiệm ăn nấm ngoài thực tế.*
