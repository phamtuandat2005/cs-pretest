# Lời giải Chi tiết & Phân tích Phương án Nhiễu — Module 03: Kỹ thuật Dữ liệu & Classical ML

> **Lưu ý sư phạm:** Toàn bộ lời giải toán học/SQL dưới đây được trình bày từng bước rõ ràng, và khối mã **Reference Solutions** ở Bài 3.8 đã được thực thi kiểm chứng thực tế (`RC=0`) trên Python 3.13 + SQLite + NumPy.

⬅️ [Quay lại Đề bài Tập (`exercises/`)](../exercises/module-03-exercises.md) · 🏠 [Mục lục Module 03](../README.md)

---

## Phần A — Lời giải SQL, Tính tay & Suy dẫn Toán học

### Lời giải Bài 3.1 (SQL Point-in-Time Feature Engineering & Robust Scaling)
1. **Phân tích 2 lỗi của câu SQL gốc:**
   - **Lỗi 1 — Rò rỉ thời gian tương lai & nhãn hiện tại (*Temporal + Target Leakage*):** Điều kiện nối `ON o.customer_id = o2.customer_id` không hề giới hạn `o2.order_ts < o.order_ts`! Hệ quả là khi dự đoán cho đơn hàng số 1 của khách, câu SQL đã lấy luôn nhãn `is_returned` của **chính đơn số 1 đó và cả các đơn tương lai** để tính trung bình!
   - **Lỗi 2 — Khách hàng mua đơn đầu tiên:** Với đơn đầu tiên chưa có lịch sử trước đó, tập cửa sổ quá khứ rỗng trả về `NULL`, cần bọc `COALESCE(..., 0.0)` để không làm gãy mô hình tuyến tính phía sau.
   - **Câu SQL chuẩn bằng Window Function:**
     ```sql
     SELECT
         order_id,
         COALESCE(
             AVG(CAST(is_returned AS REAL)) OVER (
                 PARTITION BY customer_id
                 ORDER BY order_ts
                 ROWS BETWEEN UNBOUNDED PRECEDING AND 1 PRECEDING
             ),
             0.0
         ) AS prior_return_rate
     FROM orders
     ORDER BY order_id;
     ```
2. **Tính tay Robust Scaling cho `[20, 24, 28, 32, 500]`:**
   - Trung vị $\operatorname{median} = 28$; khoảng tứ phân vị $\operatorname{IQR} = Q_{75} - Q_{25} = 32 - 24 = 8$.
   - Vector sau chuẩn hóa: $\left[\frac{20-28}{8}, \frac{24-28}{8}, \frac{28-28}{8}, \frac{32-28}{8}, \frac{500-28}{8}\right] = \mathbf{[-1.0,\; -0.5,\; 0.0,\; +0.5,\; +59.0]}$. Bốn điểm bình thường giữ nguyên tỉ lệ đều đặn `0.5` đơn vị bất chấp ngoại lai `500`!

### Lời giải Bài 3.2 (Nghiệm Ridge $L_2$ vs Lasso $L_1$)
Với $\rho = 0.40$ và $\lambda = 0.50$:
1. **Ridge ($L_2$):** Đạo hàm $(w - \rho) + \lambda w = 0 \implies w^*_{\text{Ridge}} = \frac{\rho}{1 + \lambda} = \frac{0.40}{1 + 0.50} = \mathbf{\frac{4}{15} \approx 0.2667}$ *(chỉ bị co nhỏ chứ không bằng $0$)*.
2. **Lasso ($L_1$):** Vì $\lvert \rho \rvert = 0.40 \le \lambda = 0.50$, toán tử Soft-Thresholding $S(0.40, 0.50)$ trả về **$w^*_{\text{Lasso}} = \mathbf{0.0}$**! Khi tín hiệu tương quan yếu hơn ngưỡng phạt $\lambda$, hình học góc nhọn của chuẩn $L_1$ loại bỏ hoàn toàn đặc trưng đó khỏi mô hình.

### Lời giải Bài 3.3 (Độ rộng Lề SVM & Subgradient Hinge Loss)
Cho $\mathbf{w} = [3, -4]^\top, b = 1$:
1. Chuẩn $\lVert \mathbf{w} \rVert_2 = \sqrt{3^2 + (-4)^2} = 5 \implies$ Độ rộng hành lang lề hình học $\gamma = \frac{2}{5} = \mathbf{0.4}$.
2. Tại $\mathbf{x} = [1, 1]^\top, y = +1$:
   - Lề hàm số (*functional margin*): $y(\mathbf{w}^\top \mathbf{x} + b) = (+1)\big(3(1) - 4(1) + 1\big) = 0 < 1$ (điểm này nằm ngay trên mặt phẳng phân cách giữa hành lang, tức **vi phạm biên lề an toàn $+1$**!).
   - Giá trị Hinge Loss: $\ell_{\text{hinge}} = \max(0, 1 - 0) = \mathbf{1.0}$.
   - Vì $1 - y(\mathbf{w}^\top \mathbf{x} + b) = 1 > 0$, điểm này **là một Support Vector lấn lề**, có đạo hàm $\nabla_{\mathbf{w}} \ell_{\text{hinge}} = -y\mathbf{x} = \mathbf{[-1, -1]^\top}$.

### Lời giải Bài 3.4 (Trọng số Lá & Độ lợi Cắt nhánh Bậc hai của XGBoost)
Với $\lambda = 1.0, \gamma = 0.2$:
- Nhánh trái $I_L$: $G_L = -0.8 + (-0.6) = -1.4$, $H_L = 0.2 + 0.2 = 0.4 \implies w_L^* = -\frac{G_L}{H_L + \lambda} = -\frac{-1.4}{0.4 + 1.0} = \mathbf{+1.0}$.
- Nhánh phải $I_R$: $G_R = 0.5 + 0.7 = +1.2$, $H_R = 0.25 + 0.25 = 0.5 \implies w_R^* = -\frac{1.2}{0.5 + 1.0} = \mathbf{-0.8}$.
- Nút cha gộp chung: $G = G_L + G_R = -0.2$, $H = H_L + H_R = 0.9$.
- Độ lợi cắt nhánh:
  $$\operatorname{Gain}_{\text{XGB}} = \frac{1}{2}\left[\frac{(-1.4)^2}{1.4} + \frac{(1.2)^2}{1.5} - \frac{(-0.2)^2}{1.9}\right] - 0.2 = \frac{1}{2}\big[1.40 + 0.96 - 0.02105\big] - 0.2 \approx 1.1695 - 0.2 = \mathbf{+0.9695 > 0}$$
  Vì $\operatorname{Gain}_{\text{XGB}} > 0$, nhát cắt này mang lại độ giảm sai số vượt xa chi phí phạt độ phức tạp $\gamma = 0.2$, nên **được giữ lại**!

### Lời giải Bài 3.5 (Chọn Số Thành phần Chính PCA)
Với $N = 501 \implies N - 1 = 500$ và $\boldsymbol{\sigma} = [20, 10, 4, 2, 0]$:
1. Bình phương giá trị kỳ dị $\boldsymbol{\sigma}^2 = [400, 100, 16, 4, 0]$ (tổng $= 520$). Các trị riêng ma trận hiệp phương sai $\lambda_i = \frac{\sigma_i^2}{500}$ lần lượt là **`[0.80, 0.20, 0.032, 0.008, 0.0]`**.
2. Tỉ lệ phương sai tích lũy:
   - Với $k = 1$: $\frac{400}{520} \approx 76.92\%$ ($< 95\%$).
   - Với $k = 2$: $\frac{400 + 100}{520} = \frac{500}{520} \approx \mathbf{96.15\%} \ge 95\%$. Vậy chỉ cần giữ tối thiểu **$k = 2$ thành phần chính**!

### Lời giải Bài 3.6 (Ma trận Nhầm lẫn, $F_2$ & Chi phí Kinh doanh)
1. Trong $1.000$ giao dịch ($20$ Dương thật, $980$ Âm thật), cảnh báo $40$ ca bắt đúng $16$ ca:
   - `TP = 16`, `FP = 40 - 16 = 24`, `FN = 20 - 16 = 4`, `TN = 980 - 24 = 956`.
   - `Accuracy` $= \frac{16 + 956}{1000} = \mathbf{97.2\%}$ *(con số gây hiểu nhầm vì không làm gì cả cũng đạt `98.0%` Accuracy!)*.
   - `Precision` $= \frac{16}{40} = \mathbf{0.40}$ ($40\%$); `Recall` $= \frac{16}{20} = \mathbf{0.80}$ ($80\%$).
   - `F1` $= \frac{2 \times 0.4 \times 0.8}{0.4 + 0.8} = \mathbf{\frac{8}{15} \approx 0.5333}$.
   - **`F2` ($\beta = 2$, $\beta^2 = 4$):** $F_2 = \frac{(1 + 4)\times 0.4 \times 0.8}{4 \times 0.4 + 0.8} = \frac{1.6}{2.4} = \mathbf{\frac{2}{3} \approx 0.6667}$ (cao hơn $F_1$ vì mô hình đạt Recall $80\%$ tốt trên bài toán coi trọng việc không bỏ lọt gian lận!).
2. **So sánh chi phí vận hành thực tế:**
   - Không dùng mô hình ($FN = 20, FP = 0$): Thiệt hại $20 \times 5.000.000 = \mathbf{100.000.000\text{ VNĐ}}$.
   - Dùng mô hình ($FN = 4, FP = 24$): Thiệt hại $4 \times 5.000.000 + 24 \times 100.000 = 20.000.000 + 2.400.000 = \mathbf{22.400.000\text{ VNĐ}}$ $\implies$ **Tiết kiệm ròng `77.600.000 VNĐ` (`77.6%` chi phí)** dù `Accuracy` (`97.2%`) nhìn thấp hơn baseline đoán mò (`98.0%`)! Đây là minh chứng kinh điển vì sao AI Engineer không bao giờ chọn mô hình bằng `Accuracy` trên dữ liệu bất đối xứng chi phí!

---

## Phần B — Săn lỗi Data Leakage & Mã nguồn Reference Solutions

### Lời giải Bài 3.7 (3 Lỗi Data Leakage trong `leaky_workflow`)
1. **Lỗi 1 (`X_all.mean` / `X_all.std` trước khi chia):** Thống kê trung bình và độ lệch chuẩn của tập Test đã trộn lẫn vào quá trình chuẩn hóa tập Train (*Preprocessing Leakage*).
2. **Lỗi 2 (`np.linalg.svd(X_norm)` trước khi chia):** Các hướng phương sai chính `Vt[:10]` được học từ cả cấu trúc dữ liệu tương lai của tập Test (*Subspace Leakage*).
3. **Lỗi 3 (`np.random.permutation` bỏ qua `patient_ids`):** Cùng một bệnh nhân có 5 lần khám sẽ bị xé lẻ ~4 lần vào Train và ~1 lần vào Test (*Group Leakage*), khiến mô hình ghi nhớ đặc điểm cá nhân của bệnh nhân thay vì học triệu chứng bệnh tổng quát cho bệnh nhân mới. **Cách sửa:** Chia `GroupShuffleSplit` / `GroupKFold` theo `patient_ids` **ngay ở dòng đầu tiên**, sau đó mới `fit` Z-Score và PCA chỉ trên `X_train`!

### Lời giải Bài 3.8 — Reference Solutions (Đã chạy kiểm chứng `RC=0`)

```python
from __future__ import annotations
import math
import sqlite3
import numpy as np


def sql_customer_prior_return_rate(
    orders: list[tuple[int, int, int, float, int]]
) -> list[tuple[int, float]]:
    conn = sqlite3.connect(":memory:")
    cur = conn.cursor()
    cur.execute(
        """
        CREATE TABLE orders (
            order_id INTEGER PRIMARY KEY,
            customer_id INTEGER NOT NULL,
            order_ts INTEGER NOT NULL,
            amount REAL NOT NULL,
            is_returned INTEGER NOT NULL
        );
        """
    )
    cur.executemany("INSERT INTO orders VALUES (?, ?, ?, ?, ?);", orders)
    rows = cur.execute(
        """
        SELECT
            order_id,
            COALESCE(
                AVG(CAST(is_returned AS REAL)) OVER (
                    PARTITION BY customer_id
                    ORDER BY order_ts
                    ROWS BETWEEN UNBOUNDED PRECEDING AND 1 PRECEDING
                ),
                0.0
            ) AS prior_return_rate
        FROM orders
        ORDER BY order_id;
        """
    ).fetchall()
    conn.close()
    return [(int(oid), float(rate)) for oid, rate in rows]


def fit_transform_zscore_no_leakage(
    X_train: np.ndarray, X_test: np.ndarray, eps: float = 1e-12
) -> tuple[np.ndarray, np.ndarray]:
    tr = np.asarray(X_train, dtype=np.float64)
    te = np.asarray(X_test, dtype=np.float64)
    mean_tr = np.mean(tr, axis=0)
    std_tr = np.std(tr, axis=0, ddof=0)
    safe_scale = np.where(std_tr > eps, std_tr, 1.0)
    return (tr - mean_tr) / safe_scale, (te - mean_tr) / safe_scale


def gini_split_gain(y_parent: np.ndarray, left_mask: np.ndarray) -> float:
    y = np.asarray(y_parent, dtype=np.int64)
    mask = np.asarray(left_mask, dtype=bool)
    n = len(y)
    n_l = int(np.sum(mask))
    n_r = n - n_l
    if n == 0 or n_l == 0 or n_r == 0:
        return 0.0

    def gini(labels: np.ndarray) -> float:
        counts = np.bincount(labels)
        probs = counts / len(labels)
        return float(1.0 - np.sum(probs ** 2))

    return gini(y) - ((n_l / n) * gini(y[mask]) + (n_r / n) * gini(y[~mask]))


def huber_loss_and_grad(y_pred: np.ndarray, y_true: np.ndarray, delta: float = 1.0) -> tuple[float, np.ndarray]:
    yp = np.asarray(y_pred, dtype=np.float64)
    yt = np.asarray(y_true, dtype=np.float64)
    err = yp - yt
    abs_err = np.abs(err)
    quad_mask = abs_err <= delta
    losses = np.where(quad_mask, 0.5 * (err ** 2), delta * (abs_err - 0.5 * delta))
    grads = np.where(quad_mask, err, delta * np.sign(err)) / len(yp)
    return float(np.mean(losses)), grads


def f_beta_score_from_scratch(y_true: np.ndarray, y_pred: np.ndarray, beta: float = 1.0) -> float:
    yt = np.asarray(y_true, dtype=np.int64) == 1
    yp = np.asarray(y_pred, dtype=np.int64) == 1
    tp = float(np.sum(yt & yp))
    fp = float(np.sum((~yt) & yp))
    fn = float(np.sum(yt & (~yp)))
    b2 = beta * beta
    denom = (1.0 + b2) * tp + b2 * fn + fp
    return 0.0 if denom == 0.0 else ((1.0 + b2) * tp) / denom


def run_automated_tests() -> None:
    sample_orders = [
        (1, 10, 100, 50.0, 1),
        (2, 10, 200, 30.0, 0),
        (3, 10, 300, 40.0, 1),
        (4, 20, 150, 80.0, 0),
    ]
    sql_res = sql_customer_prior_return_rate(sample_orders)
    assert [r[0] for r in sql_res] == [1, 2, 3, 4]
    assert np.allclose([r[1] for r in sql_res], [0.0, 1.0, 0.5, 0.0], atol=1e-12)

    X_tr = np.array([[0.0, 5.0], [2.0, 5.0], [4.0, 5.0]])
    X_te = np.array([[2.0, 9.0], [10.0, 5.0]])
    Z_tr, Z_te = fit_transform_zscore_no_leakage(X_tr, X_te)
    assert np.allclose(np.mean(Z_tr, axis=0), [0.0, 0.0], atol=1e-12)
    assert math.isclose(float(Z_te[0, 0]), 0.0, abs_tol=1e-12)
    assert math.isclose(float(Z_te[0, 1]), 4.0, abs_tol=1e-12)

    y_node = np.array([1, 0, 0, 0, 1, 1])
    mask_l = np.array([True, True, True, True, False, False])
    assert math.isclose(gini_split_gain(y_node, mask_l), 0.25, rel_tol=1e-12)
    assert gini_split_gain(y_node, np.ones(6, dtype=bool)) == 0.0

    yp = np.array([0.5, 10.0])
    yt = np.array([0.0, 0.0])
    h_loss, h_grad = huber_loss_and_grad(yp, yt, delta=1.0)
    assert math.isclose(h_loss, 4.8125, rel_tol=1e-12)
    assert np.allclose(h_grad, [0.25, 0.5], atol=1e-12)

    y_t = np.array([1] * 16 + [1] * 4 + [0] * 24 + [0] * 956)
    y_p = np.array([1] * 16 + [0] * 4 + [1] * 24 + [0] * 956)
    assert math.isclose(f_beta_score_from_scratch(y_t, y_p, beta=2.0), 2.0 / 3.0, rel_tol=1e-12)
    print("ALL MODULE 03 AUTOMATED TESTS PASSED!")


if __name__ == "__main__":
    run_automated_tests()
```

---

## Phần C — Phân tích Trắc nghiệm & Đáp án Phỏng vấn Thực chiến

### Giải thích Chi tiết Trắc nghiệm

- **Câu 1 — Đáp án đúng: C.**
  - *Tại sao C đúng:* Cây quyết định chỉ xét thứ tự lớn/nhỏ qua phép so sánh $x_j \le t$; khi nhân cột với $10^6 > 0$ (phép biến đổi đồng biến chặt), ngưỡng tối ưu tự động nhân theo $10^6 t$ và chia tập mẫu thành đúng hai nhánh trái/phải y hệt như cũ!
  - *Tại sao A, B, D sai:* **A** (KNN) bị cột nhân $10^6$ nuốt trọn bình phương khoảng cách Euclid; **B** (Ridge với $\lambda$ cố định) khi nhân cột với $10^6$ thì trọng số tương ứng thu nhỏ $10^6$ lần làm tiền phạt $\lambda w_j^2$ giảm đi $10^{12}$ lần, thay đổi nghiệm dự đoán; **D** (PCA) sẽ xoay trục `PC1` bám gần như 100% theo cột có phương sai lớn gấp $10^{12}$ lần.

- **Câu 2 — Đáp án đúng: B.**
  - *Tại sao B đúng:* Hạn chế ứng viên cắt ở mỗi nút xuống $m \approx \sqrt{d}$ giúp các cây không đồng loạt chọn cùng một đặc trưng mạnh ở đỉnh, làm giảm tương quan đôi một $\rho$ trong số hạng sàn $\rho\sigma^2$.
  - *Tại sao A, C, D sai:* **A** ngược chiều (tăng $\rho$ làm hại Random Forest); **C** sai vì cây quyết định là hàm bậc thang rời rạc không khả vi/không lồi; **D** sai vì ràng buộc ít cột hơn tại mỗi nút làm một cây đơn lẻ hơi yếu đi (tăng nhẹ bias/variance cá thể) để đổi lấy sự đa dạng lớn hơn cho cả quần thể rừng.

- **Câu 3 — Đáp án đúng: B.**
  - *Tại sao B đúng:* Theo Luật Số Lớn, trung bình của $B$ cây i.i.d. trong Random Forest hội tụ về kỳ vọng $\mathbb{E}_{\Theta}[T(\mathbf{x}; \Theta)]$ khi $B \to \infty$ (Leo Breiman, 2001 chứng minh sai số tổng quát hóa tiến tới giới hạn hữu hạn); trong khi GBDT cộng dồn hàm số khớp sâu dần vào nhiễu tập Train nếu không có dừng sớm (*early stopping*).
  - *Tại sao A, C, D sai:* **A** đánh đồng Bagging với Boosting; **C** nói ngược (Random Forest mới trồng song song độc lập được, còn GBDT cây sau phụ thuộc phần dư của cây trước nên phải nối tiếp!); **D** nói ngược (Random Forest dùng cây sâu, GBDT dùng cây nông `max_depth = 3..6`).

- **Câu 4 — Đáp án đúng: B.**
  - *Tại sao B đúng:* Số âm thật $TN = 99.000$ quá lớn đè bẹp mẫu số của $\text{FPR} = \frac{900}{99.900} \approx 0.9\%$, khiến đường ROC sát góc trái trên dù `Precision` chỉ đạt `9.09%`. `PR-AUC` không hề sử dụng $TN$ nên phản ánh trung thực gánh nặng báo động giả.
  - *Tại sao A, C, D sai:* **A** sai vì công thức đúng toán học nhưng chọn sai thước đo cho bài toán; **C** sai vì `Recall` thực tế đạt `90/100 = 90%`; **D** sai nghiêm trọng vì `Accuracy` ở đây đạt `99.09%` (cao giả tạo hơn cả `ROC-AUC`!).

### Gợi ý Trả lời Câu hỏi Phỏng vấn AI Engineer

1. **GBDT (XGBoost/LightGBM) vs Deep Learning trên Dữ liệu Bảng 80K dòng:**
   - **Chọn GBDT làm mô hình chủ lực** (kèm một baseline Logistic Regression có `RobustScaler` để kiểm tra pipeline) vì 4 lý do khoa học đã được xác lập (Grinsztajn et al., *Why do tree-based models still outperform deep learning on typical tabular data?*, NeurIPS 2022):
     1. *Hình học đặc trưng:* Dữ liệu bảng có các trục không đồng nhất và ranh giới quyết định dạng ngưỡng không trơn — nhát cắt thẳng góc trục của cây bắt trúng ngay, trong khi MLP/Transformer có thiên kiến trơn và bất biến xoay nên rất dễ bị nhiễu bởi các cột không liên quan.
     2. *Xử lý khuyết & ngoại lai:* XGBoost/LightGBM học trực tiếp hướng rẽ mặc định cho `15% NULL` (bắt được cả tín hiệu MNAR!) và bất biến với ngoại lai thu nhập.
     3. *Chi phí vận hành:* Huấn luyện 80K dòng trên CPU mất vài giây, suy luận `< 1 ms/lô` không cần GPU đắt tiền, hỗ trợ giải thích đóng góp từng biến qua **TreeSHAP** cho kiểm toán ngân hàng.
     4. *Ngoại lệ KHÔNG dùng GBDT:* Khi dữ liệu là phi cấu trúc (văn bản dài, ảnh, âm thanh), khi cần học biểu diễn nhúng liên tục để nối chuỗi end-to-end với mạng đa phương thức, hoặc khi bài toán đòi hỏi **ngoại suy xu hướng tuyến tính vượt ra ngoài miền giá trị lịch sử** (*extrapolation*).
2. **Chẩn đoán `PR-AUC = 0.995` từ cột `days_since_account_closed`:**
   - **Nghi ngờ số 1 — Target Leakage kinh điển!** Cột `days_since_account_closed` (số ngày kể từ lúc đóng tài khoản) **chỉ có giá trị dương sau khi khách hàng ĐÃ đóng tài khoản rời bỏ dịch vụ** (còn khách đang hoạt động là `NULL`)! Khi xuất snapshot từ Data Warehouse không có bản ghi lịch sử theo thời điểm (*point-in-time snapshot*), ngay cả chia theo ngày tạo tài khoản cũng vẫn dính cột trạng thái cập nhật ghi đè từ tương lai!
   - **Cách xác minh:** Kiểm tra tỷ lệ `NOT NULL` của cột đó theo hai nhóm `churn = 1` vs `churn = 0` và kiểm tra lược đồ cập nhật `updated_at` của bảng gốc so với mốc thời gian chốt dự đoán (*prediction cutoff timestamp*).
