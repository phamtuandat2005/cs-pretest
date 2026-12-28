# Bài tập Thực hành — Module 03: Kỹ thuật Dữ liệu, SQL, Machine Learning Cổ điển & Đánh giá Mô hình

> **Hướng dẫn làm bài:** Bộ bài tập bao phủ toàn bộ 6 bài học của Module 03 gồm: **(Phần A)** Truy vấn SQL, Tính tay thuật toán & Suy dẫn toán học, **(Phần B)** Săn lỗi Data Leakage & Tự lập trình trên khung **Starter Code có Automated Tests**, và **(Phần C)** Trắc nghiệm phân tích phương án nhiễu & Câu hỏi phỏng vấn thực chiến.

⬅️ [Mục lục Module 03](../README.md) · ✅ [Lời giải Chi tiết (`solutions/`)](../solutions/module-03-solutions.md) · 📚 [Tài liệu tham khảo](../references.md)

---

## Phần A — Truy vấn SQL, Tính tay Thuật toán & Suy dẫn Toán học

- **Bài 3.1 (SQL Point-in-Time Feature Engineering & Robust Scaling — Bài 01):**
  1. Cho bảng `orders(order_id, customer_id, order_ts, total_amount, is_returned)`. Một đồng nghiệp viết câu SQL tạo đặc trưng tỷ lệ trả hàng lịch sử của khách hàng như sau:
     ```sql
     SELECT o.order_id, AVG(o2.is_returned) AS cust_return_rate
     FROM orders o JOIN orders o2 ON o.customer_id = o2.customer_id
     GROUP BY o.order_id;
     ```
     Hãy chỉ ra **2 lỗi nghiêm trọng** (về rò rỉ thời gian tương lai và trường hợp khách hàng mua đơn đầu tiên), sau đó viết lại câu truy vấn SQL chuẩn bằng **Window Function** `OVER (PARTITION BY ... ORDER BY ... ROWS BETWEEN ...)`.
  2. Tính tay giá trị sau chuẩn hóa **Robust Scaling** ($x' = \frac{x - \text{median}}{\text{IQR}}$) cho mảng 5 điểm `[20, 24, 28, 32, 500]` (với $Q_{25} = 24, Q_{75} = 32$).

- **Bài 3.2 (So sánh Nghiệm Ridge $L_2$ vs Lasso $L_1$ — Bài 02):**
  Cho bài toán 1 biến đã chuẩn hóa ($\frac{1}{N}\sum x_i^2 = 1$, trung bình bằng $0$) với tương quan phần dư $\rho = \frac{1}{N}\sum x_i y_i = 0.40$ và hệ số phạt $\lambda = 0.50$.
  1. Tính trọng số tối ưu $w^*_{\text{Ridge}}$ của hàm mục tiêu $\frac{1}{2}(w - \rho)^2 + \frac{\lambda}{2}w^2$.
  2. Tính trọng số tối ưu $w^*_{\text{Lasso}}$ của hàm mục tiêu $\frac{1}{2}(w - \rho)^2 + \lambda \lvert w \rvert$ bằng toán tử Soft-Thresholding và giải thích sự khác biệt.

- **Bài 3.3 (Độ rộng Lề SVM & Đạo hàm Dưới vi phân Hinge Loss — Bài 03):**
  Cho siêu phẳng SVM 2 chiều $3x_1 - 4x_2 + 1 = 0$ ($\mathbf{w} = [3, -4]^\top, b = 1$):
  1. Tính độ rộng hành lang lề hình học $\gamma = \frac{2}{\lVert \mathbf{w} \rVert_2}$.
  2. Với mẫu huấn luyện $\mathbf{x} = [1, 1]^\top$ có nhãn $y = +1$, tính giá trị hàm mất mát bản lề $\ell_{\text{hinge}} = \max(0, 1 - y(\mathbf{w}^\top \mathbf{x} + b))$ và đạo hàm $\nabla_{\mathbf{w}} \ell_{\text{hinge}}$ tại điểm này. Điểm này có phải là một Support Vector vi phạm lề không?

- **Bài 3.4 (Tính tay Trọng số Lá & Độ lợi Cắt nhánh Bậc hai của XGBoost — Bài 04):**
  Tại một nút của cây XGBoost (hệ số chính quy hóa $\lambda = 1.0$, chi phí mở thêm lá $\gamma = 0.2$), có $4$ mẫu dữ liệu với đạo hàm bậc nhất $g_i$ và bậc hai $h_i$ lần lượt là:
  - Hai mẫu bên trái $I_L$: $(g_1 = -0.8, h_1 = 0.2)$ và $(g_2 = -0.6, h_2 = 0.2)$.
  - Hai mẫu bên phải $I_R$: $(g_3 = +0.5, h_3 = 0.25)$ và $(g_4 = +0.7, h_4 = 0.25)$.
  Hãy tính trọng số tối ưu của lá trái $w_L^*$, lá phải $w_R^*$ và độ lợi cắt nhánh $\operatorname{Gain}_{\text{XGB}}$. Nhát cắt này có được giữ lại không?

- **Bài 3.5 ( Chọn Số Thành phần Chính PCA — Bài 05):**
  Phân rã Thin SVD trên ma trận dữ liệu đã trừ tâm $\tilde{X} \in \mathbb{R}^{501 \times 5}$ thu được 5 giá trị kỳ dị là $\boldsymbol{\sigma} = [20, 10, 4, 2, 0]$.
  1. Tính các trị riêng $\lambda_1, \dots, \lambda_5$ của ma trận hiệp phương sai mẫu $\Sigma = \frac{1}{N-1}\tilde{X}^\top \tilde{X}$.
  2. Cần giữ lại tối thiểu bao nhiêu thành phần chính $k$ để bảo toàn ít nhất **`95%`** tổng phương sai dữ liệu?

- **Bài 3.6 (Ma trận Nhầm lẫn, $F_\beta$ & Chi phí Nghiệp vụ — Bài 06):**
  Trên tập kiểm tra $1.000$ giao dịch thẻ tín dụng (gồm $20$ gian lận thật và $980$ hợp lệ), mô hình cảnh báo $40$ giao dịch, trong đó bắt đúng $16$ ca gian lận thật.
  1. Lập ma trận nhầm lẫn (`TP, FP, FN, TN`), tính `Accuracy`, `Precision`, `Recall`, `F1` và **`F2` ($\beta = 2$)**.
  2. Nếu mỗi giao dịch gian lận bỏ lọt ($FN$) gây thiệt hại `5.000.000 VNĐ`, còn mỗi cảnh báo nhầm ($FP$) tốn `100.000 VNĐ` chi phí gọi điện xác minh, tổng chi phí thiệt hại của mô hình ở ngưỡng này là bao nhiêu so với việc không dùng mô hình (duyệt cho qua 100%)?

---

## Phần B — Săn lỗi Pipeline & Lập trình từ Starter Code (Kèm Automated Tests)

### Bài 3.7 — Chẩn đoán 3 Lỗi Rò rỉ Dữ liệu (Data Leakage) trong Code Thực tế

Đoạn mã huấn luyện dưới đây phạm **3 lỗi Data Leakage nghiêm trọng**. Hãy chỉ ra chính xác từng dòng lỗi và giải thích hậu quả:

```python
# ĐOẠN MÃ CHỨA 3 LỖI DATA LEAKAGE CẦN PHÁT HIỆN:
def leaky_workflow(X_all, y_all, patient_ids):
    # Bước 1: Chuẩn hóa Z-score toàn bộ bảng
    X_norm = (X_all - X_all.mean(axis=0)) / (X_all.std(axis=0) + 1e-8)

    # Bước 2: Giảm chiều PCA toàn bộ bảng xuống 10 chiều
    U, s, Vt = np.linalg.svd(X_norm, full_matrices=False)
    X_pca = X_norm @ Vt[:10].T

    # Bước 3: Chia ngẫu nhiên 80/20 không xét tới patient_ids (mỗi bệnh nhân có 5 lần khám!)
    idx = np.random.permutation(len(X_pca))
    split = int(0.8 * len(X_pca))
    return X_pca[idx[:split]], y_all[idx[:split]], X_pca[idx[split:]], y_all[idx[split:]]
```

### Bài 3.8 — Lập trình từ Starter Code (Kèm Bộ Kiểm thử Tự động)

Sao chép khung mã dưới đây, hoàn thiện 5 hàm trong phần `STARTER CODE` (không chỉnh sửa `run_automated_tests`) và chạy kiểm chứng:

```python
from __future__ import annotations
import math
import sqlite3
import numpy as np


# ==================== STARTER CODE (HỌC VIÊN HOÀN THIỆN) ====================
def sql_customer_prior_return_rate(
    orders: list[tuple[int, int, int, float, int]]
) -> list[tuple[int, float]]:
    """Nạp `orders` (order_id, customer_id, order_ts, amount, is_returned) vào SQLite `:memory:`
    và dùng SQL Window Function trả về danh sách `(order_id, prior_return_rate)` sắp theo `order_id` tăng dần.

    - `prior_return_rate` CHỈ tính trung bình `is_returned` của các đơn CÙNG `customer_id` có `order_ts` TRƯỚC đơn hiện tại
      (`ROWS BETWEEN UNBOUNDED PRECEDING AND 1 PRECEDING`).
    - Nếu là đơn đầu tiên của khách hàng, dùng `COALESCE(..., 0.0)` trả về `0.0`.
    """
    raise NotImplementedError("Hãy tự cài đặt hàm sql_customer_prior_return_rate")


def fit_transform_zscore_no_leakage(
    X_train: np.ndarray, X_test: np.ndarray, eps: float = 1e-12
) -> tuple[np.ndarray, np.ndarray]:
    """Chuẩn hóa Z-Score học (mean, std ddof=0) CHỈ từ X_train, rồi áp dụng cho cả X_train và X_test.

    - Nếu cột nào trên X_train có std <= eps (cột hằng số), đặt mẫu số chia của cột đó = 1.0 để tránh chia 0.
    """
    raise NotImplementedError("Hãy tự cài đặt hàm fit_transform_zscore_no_leakage")


def gini_split_gain(y_parent: np.ndarray, left_mask: np.ndarray) -> float:
    """Tính độ lợi Gini Impurity: I_Gini(parent) - (n_L/n * I_Gini(left) + n_R/n * I_Gini(right)).

    - Nếu một trong hai nhánh rỗng (n_L == 0 hoặc n_R == 0), trả về 0.0.
    """
    raise NotImplementedError("Hãy tự cài đặt hàm gini_split_gain")


def huber_loss_and_grad(y_pred: np.ndarray, y_true: np.ndarray, delta: float = 1.0) -> tuple[float, np.ndarray]:
    """Tính trung bình Huber Loss bền vững với ngoại lai và gradient d(mean_loss)/d(y_pred).

    Với e_i = y_pred_i - y_true_i:
    - Nếu |e_i| <= delta: ell_i = 0.5 * e_i^2             (đạo hàm theo y_pred_i là e_i / N)
    - Nếu |e_i| >  delta: ell_i = delta * (|e_i| - 0.5*delta) (đạo hàm theo y_pred_i là delta * sign(e_i) / N)
    """
    raise NotImplementedError("Hãy tự cài đặt hàm huber_loss_and_grad")


def f_beta_score_from_scratch(y_true: np.ndarray, y_pred: np.ndarray, beta: float = 1.0) -> float:
    """Tính F_beta = (1 + beta^2) * TP / ((1 + beta^2) * TP + beta^2 * FN + FP). Trả về 0.0 nếu mẫu số = 0."""
    raise NotImplementedError("Hãy tự cài đặt hàm f_beta_score_from_scratch")


# ==================== AUTOMATED TESTS (KHÔNG CHỈNH SỬA) ====================
def run_automated_tests() -> None:
    # 1. Test SQL Point-in-Time Window Function
    sample_orders = [
        (1, 10, 100, 50.0, 1),  # Đơn 1 của khách 10 -> lịch sử trước đó = 0.0
        (2, 10, 200, 30.0, 0),  # Đơn 2 của khách 10 -> trước đó có [1] -> 1.0
        (3, 10, 300, 40.0, 1),  # Đơn 3 của khách 10 -> trước đó có [1, 0] -> 0.5
        (4, 20, 150, 80.0, 0),  # Đơn 1 của khách 20 -> 0.0
    ]
    sql_res = sql_customer_prior_return_rate(sample_orders)
    assert [r[0] for r in sql_res] == [1, 2, 3, 4]
    assert np.allclose([r[1] for r in sql_res], [0.0, 1.0, 0.5, 0.0], atol=1e-12)

    # 2. Test Z-score chống leakage + xử lý cột hằng số an toàn
    X_tr = np.array([[0.0, 5.0], [2.0, 5.0], [4.0, 5.0]])  # mean=[2, 5], std=[sqrt(8/3), 0]
    X_te = np.array([[2.0, 9.0], [10.0, 5.0]])
    Z_tr, Z_te = fit_transform_zscore_no_leakage(X_tr, X_te)
    assert np.allclose(np.mean(Z_tr, axis=0), [0.0, 0.0], atol=1e-12)
    assert math.isclose(float(Z_te[0, 0]), 0.0, abs_tol=1e-12)  # x_test=2 == mean_train -> 0.0!
    assert math.isclose(float(Z_te[0, 1]), 4.0, abs_tol=1e-12)  # std=0 -> chia 1.0 -> 9 - 5 = 4.0

    # 3. Test Gini Split Gain (khớp ví dụ tính tay Bài 04: 0.25)
    y_node = np.array([1, 0, 0, 0, 1, 1])
    mask_l = np.array([True, True, True, True, False, False])
    assert math.isclose(gini_split_gain(y_node, mask_l), 0.25, rel_tol=1e-12)
    assert gini_split_gain(y_node, np.ones(6, dtype=bool)) == 0.0

    # 4. Test Huber Loss & Gradient (kiểm tra cả vùng bậc hai lẫn vùng tuyến tính ngoại lai)
    yp = np.array([0.5, 10.0])
    yt = np.array([0.0, 0.0])
    h_loss, h_grad = huber_loss_and_grad(yp, yt, delta=1.0)
    # e=[0.5, 10.0] -> ell=[0.125, 9.5] -> mean=4.8125; grad=[0.5/2, 1.0/2]=[0.25, 0.5]
    assert math.isclose(h_loss, 4.8125, rel_tol=1e-12)
    assert np.allclose(h_grad, [0.25, 0.5], atol=1e-12)

    # 5. Test F_beta Score (khớp Bài 3.6: TP=16, FP=24, FN=4 -> P=0.4, R=0.8 -> F2 = 5*16/(80+16+24) = 80/120 = 2/3)
    y_t = np.array([1] * 16 + [1] * 4 + [0] * 24 + [0] * 956)
    y_p = np.array([1] * 16 + [0] * 4 + [1] * 24 + [0] * 956)
    assert math.isclose(f_beta_score_from_scratch(y_t, y_p, beta=2.0), 2.0 / 3.0, rel_tol=1e-12)
    print("ALL MODULE 03 AUTOMATED TESTS PASSED!")
```

---

## Phần C — Trắc nghiệm Phân tích & Câu hỏi Phỏng vấn AI Engineer

### Câu hỏi Trắc nghiệm (Giải thích rõ vì sao đáp án đúng và vì sao 3 phương án còn lại sai)

**Câu 1:** Thuật toán nào dưới đây **BẤT BIẾN (không thay đổi dự đoán)** khi ta nhân cột đặc trưng `thu_nhập` với `1.000.000` (đổi đơn vị từ triệu VNĐ sang VNĐ) mà không dùng bộ chuẩn hóa thang đo?
- **A.** K-Nearest Neighbors (KNN) dùng khoảng cách Euclid.
- **B.** Hồi quy Ridge ($L_2$) với hệ số phạt $\lambda = 1.0$ cố định.
- **C.** Cây quyết định CART và Random Forest.
- **D.** Phân tích Thành phần Chính (PCA).

**Câu 2:** Trong công thức phương sai của trung bình $B$ cây trong Random Forest $\operatorname{Var}(\bar{f}) = \rho \sigma^2 + \frac{1 - \rho}{B}\sigma^2$, thao tác chỉ cho phép mỗi nút cắt xét ngẫu nhiên một tập con $m \approx \sqrt{d}$ đặc trưng có mục đích toán học chính là gì?
- **A.** Làm tăng hệ số tương quan $\rho$ giữa các cây về sát $1.0$.
- **B.** Phá vỡ sự thống trị của một vài đặc trưng quá mạnh ở tầng gốc nhằm **làm giảm hệ số tương quan $\rho$ giữa các cây**, cho phép tổng phương sai giảm sâu hơn khi tăng số cây $B$.
- **C.** Biến hàm mất mát phi lồi của cây quyết định thành hàm lồi chặt toàn cục.
- **D.** Giúp một cây đơn lẻ đạt sai số huấn luyện thấp hơn cây xét đủ $d$ đặc trưng.

**Câu 3:** Khẳng định nào sau đây phản ánh **ĐÚNG** sự khác biệt giữa việc tăng số lượng cây `n_estimators` ($B$) trong **Random Forest** so với tăng `n_estimators` ($M$) trong **Gradient Boosting (GBDT)**?
- **A.** Cả hai thuật toán đều chắc chắn bị overfitting nặng hơn khi tăng số cây lên rất lớn.
- **B.** Trong Random Forest, các cây độc lập cùng phân phối nên tăng $B \to \infty$ chỉ làm hội tụ trung bình kỳ vọng chứ không tự gây overfitting thêm; ngược lại trong GBDT, các cây trồng nối tiếp khớp phần dư nên tăng $M$ quá lớn không có dừng sớm sẽ học vẹt cả nhiễu tập Train.
- **C.** GBDT có thể huấn luyện song song toàn bộ $M$ cây độc lập trên $M$ máy chủ mà không cần giao tiếp, còn Random Forest phải trồng tuần tự từng cây.
- **D.** GBDT yêu cầu dùng các cây rất sâu (`max_depth >= 20`), trong khi Random Forest yêu cầu dùng gốc cây 1 tầng (`max_depth = 1`).

**Câu 4:** Một bài toán phát hiện xâm nhập mạng có $100$ gói tin tấn công trên tổng số $100.000$ gói tin ($0.1\%$). Mô hình hiện tại bắt được $90$ gói tấn công nhưng báo động nhầm tới $900$ gói bình thường. Tại sao `ROC-AUC` vẫn cao trên `0.95` nhưng đội trực vận hành SOC lại phàn nàn hệ thống quá tệ?
- **A.** Vì `ROC-AUC` bị tính sai công thức tích phân.
- **B.** Vì trục hoành của ROC là $\text{FPR} = \frac{FP}{FP + TN} = \frac{900}{99.900} \approx 0.009$ (rất nhỏ do mẫu số $TN$ khổng lồ), che mờ sự thật là $\text{Precision} = \frac{90}{90 + 900} = 9.09\%$ (cứ 11 còi báo động thì có tới 10 còi báo giả!); bài toán này phải giám sát bằng **`PR-AUC`**.
- **C.** Vì `Recall` chỉ đạt `9%`.
- **D.** Vì dữ liệu mất cân bằng bắt buộc phải đánh giá bằng `Accuracy` thuần túy.

### Câu hỏi Phỏng vấn AI Engineer ("Tại sao?")

1. **Phỏng vấn Hệ thống ML Dữ liệu Bảng vs Deep Learning:** Khi phỏng vấn vị trí AI Engineer, người phỏng vấn đưa ra một bảng dữ liệu tín dụng PostgreSQL gồm $80.000$ dòng, $45$ cột hỗn hợp (tuổi, thu nhập có `15% NULL`, mã nghề nghiệp, lịch sử trễ hạn) và hỏi: *"Bạn sẽ chọn triển khai một mạng Deep Learning Transformer/MLP hay GBDT (XGBoost/LightGBM) làm giải pháp chính? Hãy bảo vệ lựa chọn của bạn trên 4 khía cạnh: bản chất hình học đặc trưng, xử lý dữ liệu khuyết/ngoại lai, chi phí huấn luyện/suy luận CPU, và những trường hợp ngoại lệ nào bạn KHÔNG được dùng GBDT?"*
2. **Phỏng vấn Chẩn đoán Thực nghiệm:** Một kỹ sư junior báo cáo rằng sau khi thêm một cột đặc trưng mới `days_since_account_closed` vào mô hình dự đoán khách hàng rời bỏ dịch vụ (*Churn Prediction*), điểm `PR-AUC` trên cả tập Validation lẫn tập Test chia theo thời gian đều tăng vọt từ `0.42` lên `0.995`. Bạn nghi ngờ điều gì đầu tiên và kiểm tra bằng cách nào?
