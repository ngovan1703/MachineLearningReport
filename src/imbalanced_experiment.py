"""
Thực nghiệm kiểm chứng khả năng xử lý dữ liệu mất cân bằng (Imbalanced Stress-Test).
Tạo tập Training mất cân bằng có kiểm soát (80:20 và 90:10 với lớp poisonous thiểu số)
từ dữ liệu hiện có, đối chiếu giữa mô hình mặc định, class_weight="balanced",
và điều chỉnh ngưỡng xác suất predict_proba (threshold tuning).
"""

import sys
from pathlib import Path
from typing import Dict, List, Tuple

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier

from src.config import OUTPUTS_DIR, RANDOM_STATE, REPORTS_DIR
from src.evaluate import calculate_metrics_dict
from src.train import load_feature_splits


def create_imbalanced_train_split(
    X_train: np.ndarray,
    y_train: np.ndarray,
    minority_ratio: float,
    seed: int = RANDOM_STATE,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Giữ nguyên toàn bộ lớp đa số edible (0) và lấy mẫu giảm bớt lớp poisonous (1)
    để đạt đúng tỷ lệ mất cân bằng mong muốn (ví dụ 0.20 cho 80:20, 0.10 cho 90:10).
    """
    rng = np.random.default_rng(seed)
    idx_edible = np.where(y_train == 0)[0]
    idx_poison = np.where(y_train == 1)[0]

    # n_poison / (n_edible + n_poison) = minority_ratio
    n_edible = len(idx_edible)
    n_poison_target = max(1, int(round(n_edible * minority_ratio / (1.0 - minority_ratio))))
    n_poison_target = min(n_poison_target, len(idx_poison))

    sampled_poison = rng.choice(idx_poison, size=n_poison_target, replace=False)
    combined_idx = np.concatenate([idx_edible, sampled_poison])
    rng.shuffle(combined_idx)
    return X_train[combined_idx], y_train[combined_idx]


def build_candidate_models(class_weight=None) -> Dict[str, object]:
    """Khởi tạo 4 mô hình với cấu hình mặc định hoặc class_weight='balanced'."""
    return {
        "logistic_regression": Pipeline([
            ("scaler", StandardScaler()),
            ("classifier", LogisticRegression(C=1.0, max_iter=1000, class_weight=class_weight, random_state=RANDOM_STATE)),
        ]),
        "decision_tree": DecisionTreeClassifier(
            criterion="gini",
            max_depth=12,
            min_samples_split=5,
            min_samples_leaf=2,
            class_weight=class_weight,
            random_state=RANDOM_STATE,
        ),
        "random_forest": RandomForestClassifier(
            n_estimators=150,
            max_depth=16,
            min_samples_split=2,
            bootstrap=True,
            class_weight=class_weight,
            random_state=RANDOM_STATE,
            n_jobs=-1,
        ),
        "svm": Pipeline([
            ("scaler", StandardScaler()),
            ("classifier", SVC(kernel="rbf", C=1.0, gamma="scale", probability=True, class_weight=class_weight, random_state=RANDOM_STATE)),
        ]),
    }


def _record_metrics(
    scenario: str,
    strategy: str,
    model_name: str,
    y_true: np.ndarray,
    y_pred: np.ndarray,
    y_prob_poison: np.ndarray,
) -> Dict:
    """Tính đầy đủ chỉ số đánh giá cho thực nghiệm mất cân bằng."""
    m = calculate_metrics_dict(y_true, y_pred)
    pr_auc = average_precision_score(y_true, y_prob_poison)
    return {
        "Scenario": scenario,
        "Strategy": strategy,
        "Model": model_name,
        "Accuracy": round(m["accuracy"], 4),
        "Macro F1": round(m["f1_macro"], 4),
        "Poisonous Recall": round(m["poisonous_recall"], 4),
        "Poisonous Precision": round(m["poisonous_precision"], 4),
        "Poisonous F1": round(m["poisonous_f1"], 4),
        "PR-AUC": round(float(pr_auc), 4),
        "FN": m["fn"],
        "FP": m["fp"],
    }


def plot_imbalanced_results(df_res: pd.DataFrame) -> None:
    """Vẽ biểu đồ minh họa sự suy giảm Poisonous Recall và hiệu quả khắc phục."""
    sns.set_theme(style="whitegrid")
    plt.rcParams["font.sans-serif"] = "DejaVu Sans"

    df_plot = df_res[df_res["Strategy"].isin(["default (threshold=0.50)", "class_weight=balanced (threshold=0.50)"])].copy()
    fig, axes = plt.subplots(1, 2, figsize=(14, 5.5), sharey=True)

    for ax, scenario in zip(axes, ["80:20 (Train Imbalanced)", "90:10 (Train Imbalanced)"]):
        sub = df_plot[df_plot["Scenario"] == scenario]
        sns.barplot(data=sub, x="Model", y="Poisonous Recall", hue="Strategy", palette="Set2", edgecolor="black", ax=ax)
        ax.set_title(f"Poisonous Recall Khi Train Lệch {scenario.split()[0]}", fontsize=12, fontweight="bold")
        ax.set_ylabel("Poisonous Recall", fontsize=11)
        ax.set_ylim(0.0, 1.05)
        ax.tick_params(axis="x", rotation=15)
        ax.legend(title="Chiến lược", fontsize=8)

    fig.suptitle("Kiểm Chứng Minh Bạch Mô Hình Trên Dữ Liệu Mất Cân Bằng", fontsize=14, fontweight="bold")
    plt.tight_layout()
    fig.savefig(OUTPUTS_DIR / "imbalanced_experiment.png", dpi=300)
    plt.close(fig)
    print("-> Đã lưu imbalanced_experiment.png tại outputs/")


def run_imbalanced_stress_test() -> pd.DataFrame:
    """Chạy thực nghiệm kiểm chứng dữ liệu mất cân bằng 80:20 và 90:10."""
    print("=== BẮT ĐẦU THỰC NGHIỆM KIỂM CHỨNG DỮ LIỆU MẤT CÂN BẰNG ===")
    X_train, y_train, _, _, X_test, y_test, _ = load_feature_splits()

    scenarios = [
        ("80:20 (Train Imbalanced)", 0.20),
        ("90:10 (Train Imbalanced)", 0.10),
    ]

    records: List[Dict] = []
    for scenario_name, minority_ratio in scenarios:
        X_imb, y_imb = create_imbalanced_train_split(X_train, y_train, minority_ratio)
        n_edible = int(np.sum(y_imb == 0))
        n_poison = int(np.sum(y_imb == 1))
        print(f"\n--- Kịch bản {scenario_name}: Edible={n_edible}, Poisonous={n_poison} ---")

        for strategy_label, cw in [
            ("default (threshold=0.50)", None),
            ("class_weight=balanced (threshold=0.50)", "balanced"),
        ]:
            models = build_candidate_models(class_weight=cw)
            for name, clf in models.items():
                clf.fit(X_imb, y_imb)
                probs = clf.predict_proba(X_test)[:, 1]
                preds = (probs >= 0.50).astype(int)
                rec = _record_metrics(scenario_name, strategy_label, name, y_test, preds, probs)
                records.append(rec)
                print(
                    f"  [{strategy_label:<36}] {name:<20} | "
                    f"Acc={rec['Accuracy']:.4f} | Poisonous Recall={rec['Poisonous Recall']:.4f} | "
                    f"PR-AUC={rec['PR-AUC']:.4f} | FN={rec['FN']}"
                )

                # Minh họa thêm Threshold Tuning (0.35) cho Random Forest balanced
                if name == "random_forest" and cw == "balanced":
                    preds_t35 = (probs >= 0.35).astype(int)
                    rec_t35 = _record_metrics(
                        scenario_name,
                        "class_weight=balanced (threshold=0.35)",
                        name,
                        y_test,
                        preds_t35,
                        probs,
                    )
                    records.append(rec_t35)
                    print(
                        f"  [{'class_weight=balanced (threshold=0.35)':<36}] {name:<20} | "
                        f"Acc={rec_t35['Accuracy']:.4f} | Poisonous Recall={rec_t35['Poisonous Recall']:.4f} | "
                        f"PR-AUC={rec_t35['PR-AUC']:.4f} | FN={rec_t35['FN']}"
                    )

    df_res = pd.DataFrame(records)
    out_csv = REPORTS_DIR / "imbalanced_experiment_results.csv"
    df_res.to_csv(out_csv, index=False, encoding="utf-8")
    print(f"\n-> Đã lưu kết quả thực nghiệm mất cân bằng tại {out_csv.name}")

    plot_imbalanced_results(df_res)
    return df_res


if __name__ == "__main__":
    run_imbalanced_stress_test()
