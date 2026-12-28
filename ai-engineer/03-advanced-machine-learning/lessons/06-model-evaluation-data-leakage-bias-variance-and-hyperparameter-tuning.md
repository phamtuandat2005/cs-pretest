# Bài 06. Đánh giá Mô hình, Giải phẫu Data Leakage, Đánh đổi Bias–Variance, Cross-Validation & Hệ thống Metrics

> **Một câu tóm tắt cốt lõi:** Huấn luyện một mô hình chạy ra con số chỉ mất vài dòng code, nhưng thiết kế quy trình thẩm định **miễn nhiễm với Rò rỉ Dữ liệu (*Data Leakage*)** và chọn đúng **Thước đo Đánh giá (*Evaluation Metric*)** phản ánh chi phí vận hành thực tế mới là ranh giới phân biệt một người chạy notebook nghiệp dư với một **Senior AI Engineer**.

- **Mục tiêu học tập (Learning Objectives):**
  - Thiết kế chiến lược chia **Train / Validation / Test** đúng bản chất dữ liệu (Random, Stratified, **Time-based Split** cho chuỗi thời gian và **Group Split** cho thực thể lặp lại), đồng thời nhận diện & chặn đứng 3 dạng **Data Leakage** kinh điển.
  - Tự chứng minh đẳng thức **Phân rã Độ chệch – Phương sai (*Bias–Variance Decomposition*)** $\mathbb{E}[(y - \hat{f}(\mathbf{x}))^2] = \operatorname{Bias}^2 + \operatorname{Var} + \sigma_\epsilon^2$ để chẩn đoán chính xác bệnh *Underfitting* vs *Overfitting*.
  - Cài đặt **Stratified $K$-Fold Cross-Validation** và giải thích vì sao **Random Search** tìm siêu tham số hiệu quả hơn **Grid Search** trên không gian nhiều chiều (Bergstra & Bengio, 2012).
  - Tự cài đặt từ đầu trọn bộ thước đo cho cả 4 bài toán: **Phân loại** (`Precision/Recall/F_beta`, **`ROC-AUC` vs `PR-AUC`**), **Hồi quy** (`MAE/RMSE/R^2/Huber`), **Xếp hạng** (`Recall@k`, `MRR`, `NDCG@k`) và **Phân cụm** (`Silhouette Score`).
- **Kiến thức tiên quyết (Prerequisites):** Toàn bộ [Bài 01 – Bài 05 của Module 03](../README.md) và [Module 02 – Bài 05 (Xác suất & Kỳ vọng)](../../02-mathematics-for-ml/lessons/05-probability-statistics-and-bayes-for-ai.md).
- **Thời lượng tự học ước tính:** ~95 phút.

---

## 1. Đặt vấn đề thực tế (Problem Statement)

Hãy tưởng tượng một thảm kịch kỹ thuật xảy ra hàng tuần tại các nhóm phát triển AI:
- Nhóm kỹ sư xây dựng mô hình dự đoán biến động giá cổ phiếu hoặc phát hiện bệnh từ ảnh chụp X-quang. Trên báo cáo Cross-Validation 5-Fold, mô hình đạt **`ROC-AUC = 0.96`** tuyệt đẹp.
- Ban giám đốc duyệt ngân sách triển khai lên môi trường thật. Chỉ sau 48 giờ chạy trực tiếp trên người dùng mới, mô hình đoán không khác gì **tung đồng xu (`0.52`)**!
- Khi mổ xẻ hậu kiểm (*post-mortem*), ba thủ phạm lộ diện: (1) Một bệnh nhân chụp 6 tấm X-quang cùng ngày bị chia ngẫu nhiên 4 tấm vào tập Train và 2 tấm vào tập Test — mô hình chỉ học nhận diện... khung xương riêng của bệnh nhân đó (*Group Leakage*)! (2) Các kỹ sư lọc top-20 đặc trưng tương quan mạnh nhất với nhãn $y$ trên **toàn bộ bảng dữ liệu trước khi chạy 5-Fold CV** (*Preprocessing/Feature Selection Leakage*)! (3) Bài toán có tỷ lệ dương tính chỉ `0.5%`, khiến `ROC-AUC = 0.94` che giấu sự thật rằng tại ngưỡng cảnh báo, `Precision` chỉ đạt `8%`!

Bài học khép lại Module 03 cung cấp cho bạn tấm khiên toán học và kỹ thuật để không bao giờ vấp phải thảm kịch này.

---

## 2. Giải phẫu Data Leakage & Chiến lược Chia Dữ liệu Chuẩn Kỹ thuật

### 2.1. Ba Vai trò Tách biệt Tuyệt đối của `Train`, `Validation` và `Test`
- **Tập `Train` (~70–80%):** Dùng để học trọng số mô hình $\boldsymbol{\theta}$ và học thống kê tiền xử lý (`median`, `IQR`, `PCA`).
- **Tập `Validation` (~10–15% hoặc các Fold kiểm định trong $K$-Fold CV):** Dùng để chọn kiến trúc, chọn ngưỡng cắt xác suất (*threshold*), dừng sớm (*early stopping*) và tinh chỉnh siêu tham số ($\lambda$, `max_depth`, `lr`). *(Lưu ý: Nếu bạn nhìn điểm Validation 200 lần để chọn mô hình tốt nhất, bản thân bạn đã vô tình "học vẹt" nhẹ lên tập Validation!)*.
- **Tập `Test` (~10–15% — Két sắt niêm phong):** **CHỈ MỞ ĐÚNG MỘT LẦN DUY NHẤT** ở bước nghiệm thu cuối cùng để ước lượng sai số tổng quát hóa khách quan.

### 2.2. Khi nào CẤM dùng `train_test_split` Ngẫu nhiên?
1. **Dữ liệu có yếu tố thời gian (*Time-Series / Giao dịch / Log*):** Bắt buộc chia theo trục thời gian (**Temporal Split**: Train = Tháng 1–9, Val = Tháng 10, Test = Tháng 11). Chia ngẫu nhiên làm rò rỉ xu hướng kinh tế vĩ mô của ngày mai về cho ngày hôm qua!
2. **Dữ liệu có nhiều bản ghi thuộc cùng một thực thể (*Grouped Data*: nhiều ảnh của cùng 1 bệnh nhân, nhiều đoạn văn của cùng 1 tài liệu):** Bắt buộc chia theo định danh nhóm (**Group Split / `GroupKFold`**) để mọi bản ghi của cùng một `user_id` chỉ nằm trọn bên Train hoặc trọn bên Test.
3. **Dữ liệu phân loại mất cân bằng lớp:** Dùng chia phân tầng (**Stratified Split / `StratifiedKFold`**) để giữ nguyên tỷ lệ lớp hiếm (ví dụ `1%` dương tính) đồng đều ở mọi tập.

```mermaid
flowchart TD
    Leak["3 Căn bệnh Data Leakage Phổ biến Nhất"] --> L1["1. Tiền xử lý / Chọn đặc trưng TRƯỚC khi chia Split<br/>(Thậm chí tạo ra >85% Accuracy ảo trên nhiễu ngẫu nhiên 100%!)"]
    Leak --> L2["2. Target Leakage (Đặc trưng chứa thông tin sinh ra SAU nhãn)<br/>Ví dụ: cột `ngay_thu_hoi_no` dùng để dự đoán `co_vo_no_khong`!"]
    Leak --> L3["3. Group / Temporal Leakage<br/>Cùng một bệnh nhân hoặc bản ghi tương lai lọt sang cả Train & Test"]
```

---

## 3. Nền tảng Toán học: Phân rã Bias–Variance, Random Search & Công thức Metrics

### 3.1. Chứng minh Đẳng thức Phân rã Độ chệch – Phương sai (*Bias–Variance Trade-off*)
Giả sử quy luật thật của thế giới là $y = f(\mathbf{x}) + \epsilon$ với nhiễu đo lường không thể khử $\mathbb{E}[\epsilon] = 0, \operatorname{Var}(\epsilon) = \sigma_\epsilon^2$. Từ một tập huấn luyện ngẫu nhiên $\mathcal{D}$, thuật toán sinh ra hàm dự đoán $\hat{f}_{\mathcal{D}}(\mathbf{x})$. Đặt dự đoán trung bình của thuật toán qua mọi tập $\mathcal{D}$ khả dĩ là $\bar{f}(\mathbf{x}) = \mathbb{E}_{\mathcal{D}}[\hat{f}_{\mathcal{D}}(\mathbf{x})]$.
Cộng và trừ $\bar{f}(\mathbf{x})$ bên trong sai số bình phương kỳ vọng tại điểm kiểm tra $\mathbf{x}$ (chú ý các tích chéo triệt tiêu về $0$ vì $\epsilon$ độc lập với $\mathcal{D}$ và $\mathbb{E}_{\mathcal{D}}[\hat{f}_{\mathcal{D}}(\mathbf{x}) - \bar{f}(\mathbf{x})] = 0$):

$$\begin{aligned}
\mathbb{E}_{\mathcal{D}, \epsilon}\Big[\big(y - \hat{f}_{\mathcal{D}}(\mathbf{x})\big)^2\Big] &= \mathbb{E}_{\mathcal{D}, \epsilon}\Big[\big((f(\mathbf{x}) - \bar{f}(\mathbf{x})) - (\hat{f}_{\mathcal{D}}(\mathbf{x}) - \bar{f}(\mathbf{x})) + \epsilon\big)^2\Big] \\
&= \underbrace{\big(\bar{f}(\mathbf{x}) - f(\mathbf{x})\big)^2}_{\mathbf{\operatorname{Bias}^2}\text{ (Học chưa tới / Underfitting)}} + \underbrace{\mathbb{E}_{\mathcal{D}}\Big[\big(\hat{f}_{\mathcal{D}}(\mathbf{x}) - \bar{f}(\mathbf{x})\big)^2\Big]}_{\mathbf{\operatorname{Variance}}\text{ (Học vẹt nhiễu / Overfitting)}} + \underbrace{\sigma_\epsilon^2}_{\text{Nhiễu nền tối thiểu}}
\end{aligned}$$

- **Chẩn đoán thực hành:**
  - `Train Error` cao **và** `Val Error` cũng cao xấp xỉ nhau $\implies$ **High Bias (Underfitting)** $\rightarrow$ Tăng công suất mô hình (thêm đặc trưng, tăng độ sâu/số cây Boosting, giảm phạt $\lambda$).
  - `Train Error` rất thấp nhưng `Val Error` vọt cao cách biệt $\implies$ **High Variance (Overfitting)** $\rightarrow$ Thu thập thêm dữ liệu, tăng chính quy hóa $\lambda$, giảm độ sâu cây, dùng Bagging/Dropout hoặc dừng sớm!

### 3.2. Tại sao Random Search Thắng Grid Search khi Tinh chỉnh Siêu tham số?
Giả sử bạn có ngân sách chạy thử $25$ cấu hình cho 2 siêu tham số: `learning_rate` (rất quan trọng, quyết định 90% hiệu năng) và `min_impurity` (hầu như không ảnh hưởng).
- **Grid Search ($5 \times 5 = 25$ lần chạy):** Lặp lại 5 lần trên mỗi dòng lưới, nên thực chất **chỉ thử được đúng $5$ giá trị khác nhau** của biến quan trọng `learning_rate` (lãng phí 20 lần chạy chỉ để lặp lại các tổ hợp của biến phụ!).
- **Random Search ($25$ điểm lấy mẫu độc lập — đặc biệt lấy mẫu đều trên thang Loga `10 ** uniform(-4, -1)` cho `lr`/`lambda`!):** Chiếu lên trục `learning_rate`, bạn khám phá được **trọn vẹn $25$ giá trị phân biệt khác nhau** (gấp 5 lần mật độ tìm kiếm của Grid Search ở cùng ngân sách tính toán!).

### 3.3. Bản đồ Lựa chọn Thước đo Đánh giá (*Metric Selection Guide*)

| Nhóm bài toán | Các thước đo cốt lõi & Công thức | Quy tắc chọn theo bài toán kinh doanh thực tế |
|---|---|---|
| **Phân loại (*Classification*)** | `Precision` $= \frac{TP}{TP + FP}$; `Recall` $= \frac{TP}{TP + FN}$; $F_\beta = (1+\beta^2)\frac{P \cdot R}{\beta^2 P + R}$; **`ROC-AUC`** (TPR theo FPR) vs **`PR-AUC`** (Precision theo Recall) | - Lớp cân bằng: `ROC-AUC`, `Accuracy`, `F1`.<br/>- **Lớp hiếm mất cân bằng nặng** (gian lận 0.5%, ung thư): **Bắt buộc dùng `PR-AUC`**! Vì $TN$ khổng lồ làm mẫu số của $\text{FPR} = \frac{FP}{FP + TN}$ cực nhỏ khiến `ROC-AUC` trông ảo tưởng `0.95` dù $FP \gg TP$!<br/>- Bỏ lọt ca bệnh/tấn công nguy hiểm hơn báo nhầm ($FN$ đắt): tối ưu **$F_2$ ($\beta = 2$ ưu tiên Recall)**. Chặn nhầm email sếp nguy hiểm ($FP$ đắt): tối ưu **$F_{0.5}$ ($\beta = 0.5$ ưu tiên Precision)**. |
| **Hồi quy (*Regression*)** | `RMSE` $= \sqrt{\frac{1}{N}\sum e_i^2}$; `MAE` $= \frac{1}{N}\sum \lvert e_i \rvert$; $R^2 = 1 - \frac{\sum (y_i - \hat{y}_i)^2}{\sum (y_i - \bar{y})^2}$; **Huber Loss** (bậc hai khi $\lvert e \rvert \le \delta$, tuyến tính khi $\lvert e \rvert > \delta$) | - Phạt nặng các sai lệch lớn đột biến: `RMSE`.<br/>- Dữ liệu chứa nhiều điểm ngoại lai lỗi nhập liệu, cần ước lượng trung vị bền vững: `MAE` hoặc huấn luyện bằng **Huber Loss**. |
| **Xếp hạng (*Ranking / RAG*)** | `Recall@k`, `MRR` $= \frac{1}{\text{rank}_1}$, **`NDCG@k`** $= \frac{\text{DCG}@k}{\text{IDCG}@k}$ với $\text{DCG}@k = \sum_{r=1}^k \frac{2^{\text{rel}_r} - 1}{\log_2(r + 1)}$ | Tìm kiếm Web, Hệ gợi ý (*RecSys*) và bước Truy xuất tài liệu của **RAG** (Module 09) — nơi kết quả liên quan nằm ở vị trí top-1 có giá trị cao hơn hẳn vị trí thứ 10! |
| **Phân cụm (*Clustering*)** | **Silhouette** $s(i) = \frac{b(i) - a(i)}{\max(a(i), b(i))} \in [-1, +1]$ ($a(i)$: khoảng cách TB nội cụm; $b(i)$: khoảng cách TB tới cụm gần kế tiếp) | Đánh giá chất lượng phân cụm khi không có nhãn thật ($s \to +1$: cụm cô đặc và tách xa nhau rõ nét; $s \approx 0$: chồng lấn; $s < 0$: gán nhầm cụm). |

---

## 4. Triển khai Từ Đầu: Thí nghiệm Vạch trần Data Leakage + Bộ Thước đo Toàn diện

Hãy đọc kỹ thí nghiệm số 1 trong đoạn code dưới đây: chúng ta sinh ra dữ liệu $X$ và nhãn nhị phân $y$ **ngẫu nhiên độc lập 100% (tung đồng xu vô nghĩa — không một mô hình nào trên đời có thể đoán đúng quá ~50%)**. Thế nhưng chỉ vì một lỗi nhỏ là **chọn đặc trưng trên toàn bảng trước khi chia $K$-Fold**, quy trình sai đã bịa ra **độ chính xác ảo `>85%`**!

```python
from __future__ import annotations
import math
import numpy as np


def stratified_kfold_indices(
    y: np.ndarray, n_splits: int = 5, seed: int = 42
) -> list[tuple[np.ndarray, np.ndarray]]:
    """Tự cài đặt chia Stratified K-Fold bảo toàn tỷ lệ từng lớp trong mọi Fold."""
    rng = np.random.default_rng(seed)
    classes = np.unique(y)
    fold_buckets: list[list[int]] = [[] for _ in range(n_splits)]

    for c in classes:
        c_idx = np.where(y == c)[0]
        rng.shuffle(c_idx)
        for i, sample_idx in enumerate(c_idx):
            fold_buckets[i % n_splits].append(int(sample_idx))

    all_idx = np.arange(len(y))
    splits: list[tuple[np.ndarray, np.ndarray]] = []
    for k in range(n_splits):
        val_idx = np.array(sorted(fold_buckets[k]), dtype=np.int64)
        train_mask = np.ones(len(y), dtype=bool)
        train_mask[val_idx] = False
        splits.append((all_idx[train_mask], val_idx))
    return splits


def demonstrate_feature_selection_leakage() -> tuple[float, float]:
    """Chứng minh thực nghiệm: Chọn top-k cột tương quan TRƯỚC K-Fold tạo ra >85% Accuracy ảo trên NHIỄU THUẦN TÚY!"""
    rng = np.random.default_rng(2026)
    # 120 mẫu nhưng có tới 5.000 cột nhiễu Gaussian hoàn toàn độc lập với nhãn tung đồng xu y!
    X_pure_noise = rng.normal(0.0, 1.0, size=(120, 5000))
    y_coin_flip = rng.integers(0, 2, size=120)
    yc = y_coin_flip - np.mean(y_coin_flip)

    def simple_centroid_clf(X_tr: np.ndarray, y_tr: np.ndarray, X_va: np.ndarray) -> np.ndarray:
        mu1 = np.mean(X_tr[y_tr == 1], axis=0)
        mu0 = np.mean(X_tr[y_tr == 0], axis=0)
        # Phân loại tuyến tính theo tâm gần hơn: (mu1 - mu0)^T x >= 0.5*(||mu1||^2 - ||mu0||^2)
        scores = X_va @ (mu1 - mu0) - 0.5 * (float(np.sum(mu1 ** 2)) - float(np.sum(mu0 ** 2)))
        return (scores >= 0.0).astype(np.int64)

    splits = stratified_kfold_indices(y_coin_flip, n_splits=5, seed=7)

    # CÁCH SAI (CÓ DATA LEAKAGE): Chọn top-25 cột tương quan cao nhất trên TOÀN BỘ X trước khi vào vòng lặp CV!
    corrs_all = np.abs(X_pure_noise.T @ yc)
    leaked_top25 = np.argsort(corrs_all)[-25:]
    leaked_accs = [
        float(np.mean(simple_centroid_clf(X_pure_noise[tr][:, leaked_top25], y_coin_flip[tr], X_pure_noise[va][:, leaked_top25]) == y_coin_flip[va]))
        for tr, va in splits
    ]

    # CÁCH ĐÚNG (CHỐNG LEAKAGE): Chỉ được chọn top-25 cột dựa trên RIÊNG X[tr] bên trong từng Fold!
    clean_accs: list[float] = []
    for tr, va in splits:
        yc_tr = y_coin_flip[tr] - np.mean(y_coin_flip[tr])
        fold_top25 = np.argsort(np.abs(X_pure_noise[tr].T @ yc_tr))[-25:]
        preds = simple_centroid_clf(X_pure_noise[tr][:, fold_top25], y_coin_flip[tr], X_pure_noise[va][:, fold_top25])
        clean_accs.append(float(np.mean(preds == y_coin_flip[va])))

    return float(np.mean(leaked_accs)), float(np.mean(clean_accs))


def roc_auc_and_pr_auc_from_scratch(y_true: np.ndarray, y_scores: np.ndarray) -> tuple[float, float]:
    """Tính diện tích ROC-AUC và Average Precision (PR-AUC) chính xác từ đầu bằng quét ngưỡng giảm dần."""
    order = np.argsort(-y_scores, kind="mergesort")
    y_sorted = y_true[order].astype(np.float64)
    total_pos = float(np.sum(y_sorted))
    total_neg = float(len(y_sorted) - total_pos)
    if total_pos == 0.0 or total_neg == 0.0:
        raise ValueError("Cần ít nhất 1 mẫu dương và 1 mẫu âm để tính AUC")

    tp = np.cumsum(y_sorted)
    fp = np.cumsum(1.0 - y_sorted)
    tpr = np.concatenate([[0.0], tp / total_pos])
    fpr = np.concatenate([[0.0], fp / total_neg])
    # Tích phân hình thang cho ROC-AUC
    roc_auc = float(np.sum(0.5 * (tpr[1:] + tpr[:-1]) * (fpr[1:] - fpr[:-1])))

    precisions = tp / (tp + fp)
    recalls = tp / total_pos
    prev_recalls = np.concatenate([[0.0], recalls[:-1]])
    # Average Precision = sum (R_k - R_{k-1}) * P_k
    pr_auc = float(np.sum((recalls - prev_recalls) * precisions))
    return roc_auc, pr_auc


def ndcg_at_k_from_scratch(relevances: list[float], k: int) -> float:
    """Tính Normalized Discounted Cumulative Gain (NDCG@k) cho bài toán Xếp hạng / RAG."""
    def dcg(rels: list[float]) -> float:
        return sum((2.0 ** r - 1.0) / math.log2(idx + 2.0) for idx, r in enumerate(rels[:k]))

    actual = dcg(relevances)
    ideal = dcg(sorted(relevances, reverse=True))
    return 0.0 if ideal == 0.0 else actual / ideal


def silhouette_score_from_scratch(X: np.ndarray, labels: np.ndarray) -> float:
    """Tính hệ số Silhouette trung bình s in [-1, 1] đánh giá chất lượng phân cụm không giám sát."""
    n = len(X)
    dists = np.sqrt(np.maximum(
        np.sum(X ** 2, axis=1, keepdims=True) + np.sum(X ** 2, axis=1)[None, :] - 2.0 * (X @ X.T),
        0.0,
    ))
    unique_clusters = np.unique(labels)
    if len(unique_clusters) < 2:
        raise ValueError("Cần ít nhất 2 cụm để tính Silhouette Score")

    scores = np.zeros(n, dtype=np.float64)
    for i in range(n):
        own = labels == labels[i]
        own_count = int(np.sum(own))
        if own_count <= 1:
            scores[i] = 0.0
            continue
        a_i = float(np.sum(dists[i, own])) / (own_count - 1)
        b_i = min(
            float(np.mean(dists[i, labels == c]))
            for c in unique_clusters
            if c != labels[i]
        )
        scores[i] = (b_i - a_i) / max(a_i, b_i, 1e-15)
    return float(np.mean(scores))


def run_evaluation_experiments() -> dict[str, float]:
    # 1. Kiểm chứng Data Leakage tạo độ chính xác ảo > 85% trên nhiễu thuần túy vs ~50% khi làm đúng!
    fake_leaked_acc, honest_clean_acc = demonstrate_feature_selection_leakage()
    assert fake_leaked_acc > 0.85 and 0.35 <= honest_clean_acc <= 0.65

    # 2. Kiểm chứng sự tương phản ROC-AUC vs PR-AUC trên dữ liệu mất cân bằng cực nặng (10 dương / 1.000 âm = 1%)
    # Giả sử mô hình xếp top-60 cảnh báo chứa 8 ca dương thật nhưng lẫn tới 52 ca báo động giả!
    rng = np.random.default_rng(11)
    y_imb = np.array([1] * 10 + [0] * 1000)
    scores_imb = np.concatenate([
        rng.uniform(0.75, 0.95, size=8),     # 8 ca dương điểm cao
        rng.uniform(0.45, 0.65, size=2),     # 2 ca dương khó ở vùng trung bình
        rng.uniform(0.78, 0.96, size=52),    # 52 ca âm bị báo nhầm điểm rất cao!
        rng.uniform(0.01, 0.60, size=948),   # 948 ca âm còn lại điểm thấp
    ])
    roc_auc, pr_auc = roc_auc_and_pr_auc_from_scratch(y_imb, scores_imb)
    # ROC-AUC trông vẫn cực cao (>0.92) che giấu lỗi, trong khi PR-AUC bóc trần ngay chất lượng yếu (<0.15)!
    assert roc_auc > 0.92 and pr_auc < 0.15

    # 3. Kiểm chứng NDCG@3 và Silhouette Score
    assert math.isclose(ndcg_at_k_from_scratch([3.0, 2.0, 1.0], k=3), 1.0, rel_tol=1e-12)
    assert ndcg_at_k_from_scratch([0.0, 1.0, 3.0], k=3) < 0.65

    clusters_X = np.vstack([rng.normal(-4.0, 0.4, (30, 2)), rng.normal(4.0, 0.4, (30, 2))])
    clusters_y = np.array([0] * 30 + [1] * 30)
    sil = silhouette_score_from_scratch(clusters_X, clusters_y)
    assert sil > 0.85

    return {
        "leaked_cv_acc_on_pure_noise": round(fake_leaked_acc, 3),
        "honest_cv_acc_on_pure_noise": round(honest_clean_acc, 3),
        "imbalanced_roc_auc_illusion": round(roc_auc, 3),
        "imbalanced_pr_auc_reality": round(pr_auc, 3),
        "well_separated_silhouette": round(sil, 3),
    }


if __name__ == "__main__":
    report = run_evaluation_experiments()
    print("Lesson 06 Leakage & Metrics verification:", report)
```

---

## 5. Các lỗi thường gặp (Common Mistakes)

1. **Dùng ngưỡng mặc định `threshold = 0.5` của `.predict(X)` cho mọi bài toán phân loại:** Ngưỡng `0.5` chỉ tối ưu khi chi phí báo nhầm ($FP$) bằng đúng chi phí bỏ lọt ($FN$) và xác suất đã hiệu chuẩn tốt. Trong y tế hoặc gian lận, bạn phải quét đường cong Precision–Recall trên tập **Validation** để chọn ngưỡng tối ưu hóa hàm lợi nhuận/chi phí kinh doanh $\text{Cost}(\tau) = c_{FP}\text{FP}(\tau) + c_{FN}\text{FN}(\tau)$!
2. **Tăng mẫu thiểu số bằng SMOTE / Oversampling TRƯỚC KHI chia `Train / Val`:** Các bản sao tổng hợp nội suy từ cùng một mẫu hiếm rơi sang cả Train và Val, khiến điểm Val tăng vọt giả tạo 100%! Mọi phép Oversampling chỉ được thực hiện **bên trong nhánh Train của từng Fold**.
3. **Tinh chỉnh siêu tham số trực tiếp trên tập `Test` rồi báo cáo con số tốt nhất đó làm hiệu năng cuối cùng:** Đó là hành vi rò rỉ siêu tham số (*Test-set Overfitting*); mọi quyết định chọn mô hình phải chốt xong trên tập `Validation` / Nested CV trước khi chạm vào tập `Test`.

---

## 6. Bài tập thực hành & Tổng kết Module 03

- Hoàn thành toàn bộ bài tập tự luận, tìm lỗi rò rỉ dữ liệu và lập trình Starter Code có Automated Tests tại **[exercises/module-03-exercises.md](../exercises/module-03-exercises.md)** trước khi đối chiếu với **[solutions/module-03-solutions.md](../solutions/module-03-solutions.md)**.
- Bạn đã nắm trọn quy trình Kỹ thuật Dữ liệu, SQL, 10 thuật toán Machine Learning nền tảng và Thẩm định mô hình! Tiếp theo, tại **[Module 04 – Nền tảng Học Sâu (Deep Learning Foundations)](../../04-deep-learning/README.md)**, chúng ta sẽ ghép các bộ phân loại tuyến tính thành mạng nơ-ron nhiều tầng và tự xây dựng một mini-framework Lan truyền ngược (*Backpropagation*) từ con số 0 bằng NumPy!

---

## 7. Tài liệu tham khảo (References)

Xem danh mục nguồn chính thức tại [references.md](../references.md) (*Scikit-learn Common Pitfalls and Recommended Practices*; bài báo *Random Search for Hyper-Parameter Optimization* của Bergstra & Bengio, JMLR 2012; *The Elements of Statistical Learning* Chương 7 — Model Assessment and Selection).

---
⬅️ [Bài 05 – Học Không Giám sát: K-Means++, DBSCAN & PCA](05-unsupervised-learning-kmeans-and-pca-from-scratch.md) · 📝 [Làm Bài tập Thực hành Module 03](../exercises/module-03-exercises.md)
