# Bài 01. Kỹ thuật Dữ liệu: Làm sạch, Biến đổi Đặc trưng, SQL/PostgreSQL và Batch Data Pipeline

> **Một câu tóm tắt cốt lõi:** Trong công nghiệp AI, chất lượng dữ liệu đặt trần tuyệt đối cho chất lượng mô hình (*Garbage In, Garbage Out*); một AI Engineer giỏi dành phần lớn trí lực để truy vấn đúng ngữ nghĩa thời gian bằng **SQL**, làm sạch dữ liệu khuyết/ngoại lai và đóng gói pipeline biến đổi đặc trưng **không rò rỉ thông tin từ tập kiểm tra**.

- **Mục tiêu học tập (Learning Objectives):**
  - Phân biệt dữ liệu có cấu trúc (*Structured*) và phi cấu trúc (*Unstructured*), cùng 3 cơ chế khuyết dữ liệu thống kê (**MCAR, MAR, MNAR**) để chọn chiến lược điền khuyết (*imputation*) không gây chệch.
  - Tính tay và so sánh 3 phương pháp chuẩn hóa thang đo (**Min-Max, Z-Score Standardization, Robust Median/IQR**) cùng 2 kỹ thuật mã hóa biến phân loại (**One-Hot Encoding** và **Smoothed Target Encoding**).
  - Viết thành thạo các câu truy vấn **SQL trích xuất đặc trưng AI** (`JOIN`, `GROUP BY / HAVING`, **Window Functions** `AVG(...) OVER (PARTITION BY ... ORDER BY ...)` chống nhìn trộm tương lai!) trên cơ sở dữ liệu quan hệ (`sqlite3` chạy trực tiếp + đối chiếu chuẩn **PostgreSQL**).
  - Tự xây dựng từ đầu một **Batch Data Validation & Feature Pipeline** tuân thủ nghiêm ngặt giao thức hai pha `fit(X_train)` $\rightarrow$ `transform(X_test)`.
- **Kiến thức tiên quyết (Prerequisites):** [Module 01 – Chương 00b & Chương 04 (Dict/JSONL, NumPy & Pandas)](../../01-python-for-ai/README.md), [Module 02 – Bài 05 (Kỳ vọng, Phương sai & Trung vị)](../../02-mathematics-for-ml/lessons/05-probability-statistics-and-bayes-for-ai.md).
- **Thời lượng tự học ước tính:** ~95 phút.

---

## 1. Đặt vấn đề thực tế (Problem Statement)

Trong các cuộc thi học thuật, người học thường được trao sẵn một ma trận số sạch tinh `X.npy` không một ô trống. Trong doanh nghiệp thực tế, dữ liệu không bao giờ tồn tại sẵn như vậy:
- Dữ liệu gốc nằm rải rác trong các bảng cơ sở dữ liệu quan hệ (**PostgreSQL**): bảng `users`, bảng giao dịch `transactions`, bảng sự kiện `events`.
- Cột `income` (thu nhập) có `18%` dòng bị bỏ trống (`NULL`) — nhưng không phải bỏ trống ngẫu nhiên: những khách hàng thu nhập rất cao thường từ chối khai báo! Nếu bạn nhắm mắt xóa hết dòng `NULL` hoặc điền bằng trung bình cộng cả cột, mô hình sẽ bị chệch nặng.
- Một vài dòng lỗi cảm biến ghi nhận `age = -5` hoặc `transaction_amount = 999999999`, kéo vọt trung bình và độ lệch chuẩn làm bẹp dúm toàn bộ $99.9\%$ dữ liệu bình thường khi chuẩn hóa.
- Nguy hiểm nhất: một câu SQL `GROUP BY user_id` tính *"tổng chi tiêu cả năm"* để dự đoán giao dịch ở *tháng 3* đã vô tình **lấy dữ liệu tương lai của tháng 4–12 nhét ngược về quá khứ** (*Temporal Data Leakage*)!

Bài học đầu tiên của Module 03 trang bị cho bạn tư duy và công cụ kỹ thuật dữ liệu chuẩn mực để biến dữ liệu thô thành ma trận đặc trưng đáng tin cậy.

---

## 2. Trực giác & Mô hình tư duy (Intuition)

1. **Dữ liệu có cấu trúc vs phi cấu trúc:**
   - **Có cấu trúc (*Structured / Tabular*):** Tổ chức thành bảng hàng–cột có lược đồ kiểu dữ liệu chặt chẽ (*schema*: số thực, ngày giờ, mã danh mục) lưu trong PostgreSQL / Parquet. Mỗi cột tự thân đã mang một ý nghĩa nghiệp vụ rõ ràng (tuổi, số dư, tần suất mua).
   - **Phi cấu trúc (*Unstructured*):** Văn bản tự do, ảnh pixel, âm thanh sóng — nơi một pixel đơn lẻ ở tọa độ `(12, 45)` không có ý nghĩa độc lập, đòi hỏi mạng Deep Learning (Module 06–09) tự học biểu diễn đặc trưng (*representation learning*).
2. **Quy tắc vàng `fit` vs `transform` (Bức tường lửa chống nhìn trộm đề thi):**
   Hãy coi tập `Test` là đề thi thật sẽ xuất hiện vào tháng sau khi mô hình đã lên production. Lúc đang ôn thi trên tập `Train`, bạn chỉ được phép tính trung bình $\mu_{\text{train}}$, độ lệch chuẩn $\sigma_{\text{train}}$ và danh sách từ điển danh mục từ **riêng tập `Train`** (`pipeline.fit(X_train)`). Khi đề thi mới đến (`transform(X_test)`), bạn bắt buộc phải áp lại đúng cây thước $\mu_{\text{train}}, \sigma_{\text{train}}$ đã đóng băng đó — tuyệt đối không được tính lại trung bình trên tập `Test`!

```mermaid
flowchart LR
    DB[("Cơ sở dữ liệu Quan hệ<br/>(PostgreSQL / SQLite)")] -->|"1. Truy vấn SQL theo mốc thời gian<br/>(Window Function không nhìn tương lai)"| Raw["Lô bản ghi thô<br/>(Batch Records)"]
    Raw -->|"2. Data Validation Gate<br/>(Kiểm tra miền giá trị, kiểu, tỷ lệ NULL)"| Split["3. Chia Train / Val / Test<br/>TRƯỚC KHI học thống kê!"]
    Split -->|"Tập Train"| Fit["pipeline.fit_transform(Train)<br/>Học & lưu median, IQR, vocab"]
    Split -->|"Tập Val / Test"| Trans["pipeline.transform(Val / Test)<br/>Áp dụng tham số đã đóng băng từ Train"]
```

---

## 3. Lý thuyết Hệ thống: Làm sạch, Chuẩn hóa, Mã hóa & SQL cho AI

### 3.1. Ba Cơ chế Khuyết Dữ liệu (*Missing Data Mechanisms* — Rubin, 1976)
- **MCAR (*Missing Completely at Random*):** Việc ô dữ liệu bị trống hoàn toàn độc lập với mọi biến (ví dụ: gói tin mạng rớt ngẫu nhiên `1%`). Điền bằng trung vị (*median*) ít gây chệch.
- **MAR (*Missing at Random*):** Xác suất bị trống phụ thuộc vào các cột **đã quan sát được** khác (ví dụ: người trẻ ít điền khảo sát điện thoại bàn hơn người lớn tuổi, nhưng ta có cột `age`). Nên điền khuyết theo nhóm hoặc mô hình hồi quy có điều kiện.
- **MNAR (*Missing Not at Random*):** Bản thân giá trị bị giấu chính là nguyên nhân khiến nó bị giấu (ví dụ: người nợ xấu cố tình không điền lịch sử tín dụng!). **Giải pháp bắt buộc cho AI Engineer:** Bên cạnh việc điền giá trị thay thế (như trung vị), **phải tạo thêm một cột cờ nhị phân `is_missing ∈ {0, 1}`** vì chính sự vắng mặt đó là một tín hiệu dự báo cực mạnh!

### 3.2. Ba Phương pháp Chuẩn hóa Thang đo (*Feature Scaling*)
Như đã chứng minh ở [Module 02 – Bài 06](../../02-mathematics-for-ml/lessons/06-optimization-and-gradient-descent-from-scratch.md), các thuật toán dựa trên khoảng cách (KNN, K-Means, SVM RBF) và Gradient Descent (Linear/Logistic, Neural Nets) bị méo nặng nếu các cột lệch thang đo ($\kappa \gg 1$). *(Ngược lại: Cây quyết định, Random Forest, XGBoost cắt ngưỡng từng cột độc lập nên **bất biến với phép biến đổi đơn điệu thang đo**!)*.

| Phương pháp | Công thức Toán học | Khi nào dùng & Điểm yếu |
|---|---|---|
| **Min-Max Normalization** | $x' = \dfrac{x - x_{\min}}{x_{\max} - x_{\min}} \in [0, 1]$ (trên tập Train) | Phù hợp dữ liệu bị chặn cứng (như cường độ ảnh pixel `[0, 255]`). **Rất dễ vỡ bởi 1 điểm ngoại lai (*outlier*)**! |
| **Z-Score Standardization** | $x' = \dfrac{x - \mu}{\sigma}$ ($\mu_{\text{train}}=0, \sigma_{\text{train}}=1$) | Mặc định tiêu chuẩn cho Hồi quy tuyến tính/Logistic, PCA, SVM và đầu vào mạng nơ-ron. Vẫn nhạy vừa với ngoại lai cực đoan. |
| **Robust Scaling (Median / IQR)** | $x' = \dfrac{x - \operatorname{ median}(x)}{\operatorname{IQR}(x)}$, với $\operatorname{IQR} = Q_{75} - Q_{25}$ | **Kháng ngoại lai mạnh nhất** cho dữ liệu tài chính/thương mại điện tử có đuôi dài (*heavy-tailed*) vì trung vị và tứ phân vị không bị kéo lệch bởi top 1% điểm cực đoan! |

### 3.3. Mã hóa Biến Phân loại (*Categorical Encoding*)
Máy tính không thể lấy `"Hà_Nội" * 0.5 + "Đà_Nẵng" * 0.3`.
1. **One-Hot Encoding:** Biến cột có $K$ nhãn rời rạc không thứ tự thành vector nhị phân dài $K$ chỉ có đúng một số `1` (và dành xử lý an toàn toàn số `0` khi gặp nhãn lạ *unknown category* lúc chạy thực tế!). Nhược điểm: khi $K = 50.000$ mã bưu điện (*high cardinality*), ma trận phình rộng và thưa rỗng.
2. **Smoothed Target Encoding ($m$-estimate):** Thay mã danh mục $c$ bằng trung bình có làm trơn của nhãn mục tiêu $y$ (chỉ tính trên tập Train / Out-of-Fold), kéo các danh mục ít mẫu ($n_c$ nhỏ) về trung bình toàn cục $\bar{y}_{\text{prior}}$ để chống học vẹt:

$$\operatorname{TE}(c) = \frac{n_c \bar{y}_c + m \cdot \bar{y}_{\text{prior}}}{n_c + m} = \frac{\sum_{i \in c} y_i + m \cdot \bar{y}_{\text{prior}}}{n_c + m}$$

với $m > 0$ (ví dụ $m = 10$) là trọng số làm trơn (*smoothing strength*). Nếu một danh mục mới chỉ xuất hiện $n_c = 1$ lần với $y = 1$, thay vì gán xác suất cực đoan `1.00`, công thức kéo nó về gần $\bar{y}_{\text{prior}}$!

### 3.4. SQL & Cơ sở Dữ liệu Quan hệ (PostgreSQL / SQLite) cho Kỹ sư AI
Một bảng quan hệ lưu các bản ghi theo khóa chính (**Primary Key**) và liên kết sang bảng khác qua khóa ngoại (**Foreign Key**). Để xây dựng bảng đặc trưng huấn luyện (*Feature Table*), AI Engineer sử dụng 4 nhóm thao tác SQL cốt lõi:
1. **`LEFT JOIN` giữ nguyên tập mẫu gốc:** Khi nối bảng `loan_applications` (đơn vay cần dự đoán) với bảng `transactions` (lịch sử giao dịch), phải dùng **`LEFT JOIN`** (không dùng `INNER JOIN`!) để những người dùng mới chưa có giao dịch nào vẫn được giữ lại với giá trị `0 / NULL` thay vì bị xóa mất khỏi tập huấn luyện (gây chệch chọn mẫu *Survivorship Bias*!).
2. **`GROUP BY` + Hàm gộp có điều kiện (`COUNT`, `SUM`, `AVG`, `COALESCE`):** Tổng hợp nhiều sự kiện thành 1 dòng đặc trưng cho mỗi thực thể.
3. **Window Functions (`OVER (PARTITION BY user_id ORDER BY event_time ROWS BETWEEN ... PRECEDING)`):** Tính trung bình trượt / số lần giao dịch **chỉ tính tới thời điểm ngay trước sự kiện hiện tại (`1 PRECEDING`)**, ngăn chặn hoàn toàn rò rỉ dữ liệu tương lai!
4. **Đối chiếu đặc thù vận hành trên PostgreSQL thực tế:**
   - Luôn dùng kiểu **`TIMESTAMPTZ`** (có múi giờ UTC) thay vì `TIMESTAMP` trần, và dùng **`NUMERIC(18, 2)`** cho tiền tệ (không dùng `REAL` dấu phẩy động trong kế toán!).
   - Đánh chỉ mục kết hợp **`CREATE INDEX idx_tx_user_time ON transactions (user_id, tx_ts);`** để truy vấn cửa sổ theo người dùng và thời gian chạy trong $O(\log N)$ qua cây **B-Tree** thay vì quét tuần tự toàn bảng (*Seq Scan*)!

---

## 4. Ví dụ Tính tay Từng bước: Ngoại lai Phá vỡ Min-Max vs Robust Scaling & Target Encoding

**Ví dụ 1 (So sánh Chuẩn hóa khi có 1 điểm Ngoại lai):**
Cho 5 mẫu thu nhập (triệu đồng): $x = [10, 12, 14, 16, \mathbf{1000}]$ (điểm `1000` là ngoại lai).
- **Min-Max:** $x_{\min} = 10, x_{\max} = 1000 \implies$ 4 người bình thường bị ép dẹp vào `[0.000, 0.002, 0.004, 0.006]`, còn riêng ngoại lai chiếm `1.000`! Khoảng cách giữa các khách hàng bình thường gần như bị xóa sổ.
- **Robust Scaling:** Trung vị $\operatorname{median} = 14$. Tứ phân vị $Q_{25} = 12$, $Q_{75} = 16 \implies \operatorname{IQR} = 16 - 12 = 4$.
  Khi đó 4 điểm bình thường biến thành $\left[\frac{10-14}{4}, \frac{12-14}{4}, \frac{14-14}{4}, \frac{16-14}{4}\right] = \mathbf{[-1.0,\; -0.5,\; 0.0,\; +0.5]}$ — giữ khoảng cách đều đặn hoàn hảo, tách biệt rõ điểm ngoại lai $\frac{1000 - 14}{4} = +246.5$ (sau đó có thể kẹp ngưỡng *Winsorize / clip* về `[-5, 5]`)!

**Ví dụ 2 (Tính tay Smoothed Target Encoding):**
Tỷ lệ vỡ nợ trung bình toàn tập Train là $\bar{y}_{\text{prior}} = 0.10$, chọn hệ số làm trơn $m = 10$.
- Nhóm nghề `A` có $n_A = 90$ mẫu với $27$ ca vỡ nợ ($\sum y = 27$): $\operatorname{TE}(A) = \frac{27 + 10 \times 0.10}{90 + 10} = \frac{28}{100} = \mathbf{0.28}$ (đủ nhiều mẫu nên bám sát tỷ lệ thực $27/90 = 0.30$).
- Nhóm nghề hiếm `B` chỉ có $n_B = 1$ mẫu và tình cờ vỡ nợ ($\sum y = 1$): $\operatorname{TE}(B) = \frac{1 + 10 \times 0.10}{1 + 10} = \frac{2}{11} \approx \mathbf{0.1818}$ (được kéo an toàn về gần `0.10` thay vì kết luận cực đoan `1.00`!).

---

## 5. Triển khai Từ Đầu: Pipeline SQL (Chống Rò rỉ Thời gian) + Kiểm định & Biến đổi Đặc trưng

Đoạn mã dưới đây sử dụng `sqlite3` tích hợp sẵn của Python (cú pháp SQL chuẩn ANSI tương thích trực tiếp với **PostgreSQL**) kết hợp `NumPy` để xây dựng một đường ống dữ liệu đầu-cuối chạy thực tế:

```python
from __future__ import annotations
from dataclasses import dataclass
import math
import sqlite3
import numpy as np


def build_point_in_time_features_sql() -> list[tuple[int, int, float | None, int, float, int]]:
    """Dùng SQL Window Function trích xuất đặc trưng LỊCH SỬ TÍNH ĐẾN TRƯỚC thời điểm giao dịch hiện tại."""
    conn = sqlite3.connect(":memory:")
    cur = conn.cursor()
    cur.executescript(
        """
        CREATE TABLE users (
            user_id INTEGER PRIMARY KEY,
            city TEXT NOT NULL,
            declared_income REAL  -- Có thể NULL (MNAR: người thu nhập cao hoặc rủi ro từ chối khai!)
        );
        CREATE TABLE transactions (
            tx_id INTEGER PRIMARY KEY,
            user_id INTEGER NOT NULL,
            tx_epoch INTEGER NOT NULL,
            amount REAL NOT NULL,
            is_fraud INTEGER NOT NULL CHECK (is_fraud IN (0, 1)),
            FOREIGN KEY (user_id) REFERENCES users(user_id)
        );
        CREATE INDEX idx_tx_user_epoch ON transactions (user_id, tx_epoch);
        """
    )
    cur.executemany(
        "INSERT INTO users VALUES (?, ?, ?);",
        [(1, "HN", 15.0), (2, "HCM", None), (3, "DN", 12.0), (4, "HN", 1000.0)],
    )
    cur.executemany(
        "INSERT INTO transactions VALUES (?, ?, ?, ?, ?);",
        [
            (101, 1, 100, 2.0, 0),
            (102, 1, 200, 4.0, 0),
            (103, 1, 300, 50.0, 1),   # Giao dịch thứ 3 đột biến! Lịch sử trước đó chỉ là (2 + 4)/2 = 3.0!
            (104, 2, 150, 30.0, 1),   # Giao dịch đầu tiên của user 2 -> lịch sử trước đó phải = 0 giao dịch!
            (105, 3, 120, 3.0, 0),
            (106, 4, 180, 5.0, 0),
        ],
    )

    # Chú ý mệnh đề ROWS BETWEEN UNBOUNDED PRECEDING AND 1 PRECEDING:
    # CHỈ gộp các giao dịch QUÁ KHỨ của cùng user_id, tuyệt đối không gộp dòng hiện tại hay tương lai!
    query = """
    SELECT
        t.tx_id,
        t.user_id,
        u.declared_income,
        COUNT(t.amount) OVER (
            PARTITION BY t.user_id
            ORDER BY t.tx_epoch
            ROWS BETWEEN UNBOUNDED PRECEDING AND 1 PRECEDING
        ) AS prior_tx_count,
        COALESCE(
            AVG(t.amount) OVER (
                PARTITION BY t.user_id
                ORDER BY t.tx_epoch
                ROWS BETWEEN UNBOUNDED PRECEDING AND 1 PRECEDING
            ),
            0.0
        ) AS prior_avg_amount,
        t.is_fraud
    FROM transactions AS t
    LEFT JOIN users AS u ON t.user_id = u.user_id
    ORDER BY t.tx_id;
    """
    rows = cur.execute(query).fetchall()
    conn.close()
    return rows


@dataclass
class DataValidationReport:
    valid_mask: np.ndarray
    dropped_invalid_count: int
    missing_rates_by_col: list[float]


def validate_numeric_batch(
    X_raw: np.ndarray,
    lower_bounds: list[float | None],
    upper_bounds: list[float | None],
) -> DataValidationReport:
    """Cổng kiểm định dữ liệu theo lô: phát hiện NaN và loại bỏ dòng vi phạm ràng buộc vật lý (ví dụ tuổi < 0)."""
    n_rows, n_cols = X_raw.shape
    valid = np.ones(n_rows, dtype=bool)
    missing_rates: list[float] = []

    for j in range(n_cols):
        col = X_raw[:, j]
        is_nan = np.isnan(col)
        missing_rates.append(float(np.mean(is_nan)))
        lo, hi = lower_bounds[j], upper_bounds[j]
        if lo is not None:
            valid &= is_nan | (col >= lo)
        if hi is not None:
            valid &= is_nan | (col <= hi)

    return DataValidationReport(
        valid_mask=valid,
        dropped_invalid_count=int(n_rows - np.sum(valid)),
        missing_rates_by_col=missing_rates,
    )


class TabularFeaturePipelineFromScratch:
    """Pipeline tự cài đặt: Điền khuyết Median + Cờ MNAR `is_missing` + Robust Scaling + Smoothed Target Encoding.

    Tuân thủ nghiêm ngặt quy tắc: chỉ học tham số thống kê trong `fit(X_num_train, cats_train, y_train)`!
    """

    def __init__(self, smoothing_m: float = 10.0, clip_value: float = 10.0) -> None:
        self.smoothing_m = smoothing_m
        self.clip_value = clip_value
        self.medians_: np.ndarray | None = None
        self.iqrs_: np.ndarray | None = None
        self.prior_mean_: float = 0.0
        self.cat_encoding_: dict[str, float] = {}

    def fit(self, X_num: np.ndarray, cats: list[str], y: np.ndarray) -> TabularFeaturePipelineFromScratch:
        n_rows, n_cols = X_num.shape
        if len(cats) != n_rows or len(y) != n_rows:
            raise ValueError("Số dòng của X_num, cats và y phải bằng nhau")

        medians = np.zeros(n_cols, dtype=np.float64)
        iqrs = np.ones(n_cols, dtype=np.float64)
        for j in range(n_cols):
            observed = X_num[~np.isnan(X_num[:, j]), j]
            if observed.size == 0:
                raise ValueError(f"Cột số thứ {j} rỗng 100% trên tập Train")
            med = float(np.median(observed))
            q75, q25 = np.percentile(observed, [75.0, 25.0])
            iqr = float(q75 - q25)
            medians[j] = med
            iqrs[j] = iqr if iqr > 1e-12 else 1.0

        self.medians_ = medians
        self.iqrs_ = iqrs
        self.prior_mean_ = float(np.mean(y))

        counts: dict[str, int] = {}
        sums: dict[str, float] = {}
        for cat, target in zip(cats, y):
            counts[cat] = counts.get(cat, 0) + 1
            sums[cat] = sums.get(cat, 0.0) + float(target)

        self.cat_encoding_ = {
            c: (sums[c] + self.smoothing_m * self.prior_mean_) / (counts[c] + self.smoothing_m)
            for c in counts
        }
        return self

    def transform(self, X_num: np.ndarray, cats: list[str]) -> np.ndarray:
        if self.medians_ is None or self.iqrs_ is None:
            raise RuntimeError("Phải gọi fit() trên tập Train trước khi gọi transform()!")
        is_missing = np.isnan(X_num).astype(np.float64)
        X_filled = np.where(np.isnan(X_num), self.medians_, X_num)
        X_scaled = np.clip((X_filled - self.medians_) / self.iqrs_, -self.clip_value, self.clip_value)

        # Danh mục mới chưa từng gặp ở tập Train an toàn rơi về prior_mean_!
        cat_col = np.array(
            [[self.cat_encoding_.get(c, self.prior_mean_)] for c in cats],
            dtype=np.float64,
        )
        return np.hstack([X_scaled, is_missing, cat_col])


if __name__ == "__main__":
    # 1. Kiểm chứng SQL Window Function chống nhìn trộm tương lai
    sql_rows = build_point_in_time_features_sql()
    # Giao dịch 103 (tx thứ 3 của user 1) phải thấy đúng 2 giao dịch quá khứ có trung bình (2.0 + 4.0)/2 = 3.0!
    tx_103 = [r for r in sql_rows if r[0] == 103][0]
    assert tx_103[3] == 2 and math.isclose(tx_103[4], 3.0, rel_tol=1e-12)
    # Giao dịch 104 (đầu tiên của user 2) phải thấy prior_tx_count = 0, prior_avg_amount = 0.0!
    tx_104 = [r for r in sql_rows if r[0] == 104][0]
    assert tx_104[3] == 0 and tx_104[4] == 0.0

    # 2. Kiểm chứng Validation Gate lọc dòng lỗi âm vật lý (age = -5) nhưng giữ lại NaN để điền khuyết
    raw_batch = np.array([[25.0, 10.0], [-5.0, 12.0], [30.0, np.nan], [35.0, 14.0], [40.0, 16.0], [45.0, 1000.0]])
    rep = validate_numeric_batch(raw_batch, lower_bounds=[0.0, 0.0], upper_bounds=[120.0, None])
    assert rep.dropped_invalid_count == 1  # Loại đúng dòng age = -5.0

    clean_X = raw_batch[rep.valid_mask]
    cats_train = ["A", "A", "A", "A", "B"]
    y_train = np.array([0.0, 0.0, 0.0, 1.0, 1.0])

    pipe = TabularFeaturePipelineFromScratch(smoothing_m=10.0).fit(clean_X, cats_train, y_train)
    X_train_feat = pipe.transform(clean_X, cats_train)
    # Với danh mục hoàn toàn mới "UNKNOWN_CITY" trên tập Test, pipeline không sập mà trả về prior_mean_
    X_test_feat = pipe.transform(np.array([[28.0, np.nan]]), ["UNKNOWN_CITY"])
    assert X_train_feat.shape == (5, 5) and X_test_feat.shape == (1, 5)
    assert X_test_feat[0, 3] == 1.0  # Cờ is_missing cột thu nhập bật = 1.0!
    assert math.isclose(float(X_test_feat[0, 4]), pipe.prior_mean_, rel_tol=1e-12)
    print("Lesson 01 SQL & Feature Pipeline verification passed! Train shape:", X_train_feat.shape)
```

---

## 6. Triển khai Thực tế với Thư viện (`scikit-learn` `Pipeline` & `ColumnTransformer`)

Trong dự án thực tế sử dụng `scikit-learn`, toàn bộ kiến trúc `fit` / `transform` tách theo loại cột mà ta vừa tự viết được chuẩn hóa trong `ColumnTransformer` + `Pipeline` (đảm bảo khi đưa vào Cross-Validation ở Bài 06, mỗi fold tự động `fit` lại riêng trên phần train của fold đó):

```python
# Mã đối chiếu thư viện chuẩn scikit-learn (chưa chạy runtime trên môi trường cục bộ thiếu gói scikit-learn):
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, RobustScaler

numeric_pipe = Pipeline([
    ("imputer", SimpleImputer(strategy="median", add_indicator=True)),  # Điền median + tự thêm cột cờ is_missing!
    ("scaler", RobustScaler()),
])
categorical_pipe = Pipeline([
    ("imputer", SimpleImputer(strategy="most_frequent")),
    ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
])

full_clf = Pipeline([
    ("preprocess", ColumnTransformer([
        ("num", numeric_pipe, ["age", "declared_income", "prior_avg_amount"]),
        ("cat", categorical_pipe, ["city"]),
    ])),
    ("model", LogisticRegression(max_iter=1000)),
])
```

---

## 7. Các lỗi thường gặp (Common Mistakes)

| Triệu chứng lỗi | Nguyên nhân gốc rễ | Cách khắc phục đúng |
|---|---|---|
| Mô hình đạt `AUC = 0.99` khi backtest lịch sử nhưng rớt xuống `0.58` ngay ngày đầu chạy thật | Câu SQL dùng `AVG(amount) GROUP BY user_id` tính trung bình trên **cả tương lai** của khách hàng (*Point-in-Time Leakage*) | Bắt buộc dùng **Window Function** giới hạn `ROWS BETWEEN UNBOUNDED PRECEDING AND 1 PRECEDING` (hoặc `WHERE event_ts < prediction_ts`). |
| Gọi `scaler.fit_transform(X_all)` rồi mới `train_test_split(X_all)` | Thống kê `median/mean/std` của tập Test đã rò rỉ vào tập Train | Luôn chia `Train / Val / Test` **trước**, sau đó chỉ `fit_transform` trên `Train` và `transform` trên `Val / Test`. |
| API dự đoán trên production bị crash `ValueError: Found unknown categories` | Người dùng mới nhập một tỉnh/thành hoặc mã thiết bị chưa từng xuất hiện lúc train | Luôn xử lý fallback cho danh mục lạ (`handle_unknown="ignore"` trong One-Hot hoặc rơi về `prior_mean_` trong Target Encoding). |

---

## 8. Bài tập thực hành & Tự kiểm tra kiến thức

- Làm **Bài 3.1** và **Bài 3.7** tại [exercises/module-03-exercises.md](../exercises/module-03-exercises.md).
- **Câu hỏi tự kiểm tra:**
  1. Tại sao khi nối bảng `loan_applications` với bảng phụ `past_defaults` để tạo đặc trưng, dùng `INNER JOIN` lại tạo ra sai lệch nghiêm trọng (*Survivorship / Selection Bias*) so với `LEFT JOIN`?
  2. Nếu bạn dùng **Target Encoding** trên tập Train mà tính trung bình nhãn $y_i$ của danh mục $c$ bao gồm cả chính dòng $i$ đang xét (đặc biệt với cột có hàng nghìn mã định danh gần như duy nhất), hiện tượng gì sẽ xảy ra khi huấn luyện cây quyết định phía sau? *(Gợi ý: tìm hiểu khái niệm Out-of-Fold Target Encoding)*.

---

## 9. Tài liệu tham khảo (References)

Xem danh mục nguồn chính thức tại [references.md](../references.md) (Tài liệu *PostgreSQL Window Functions*, *Scikit-learn Preprocessing & Common Pitfalls*).

---
⬅️ [Mục lục Module 03](../README.md) · ➡️ [Bài 02 – Hồi quy Tuyến tính, Hồi quy Logistic & Regularization từ Đầu](02-linear-and-logistic-regression-with-regularization-from-scratch.md)
