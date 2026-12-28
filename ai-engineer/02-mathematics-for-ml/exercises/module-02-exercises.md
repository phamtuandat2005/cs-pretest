# Bài tập Thực hành — Module 02: Toán học cho Trí tuệ Nhân tạo từ Đầu

> **Hướng dẫn làm bài:** Bộ bài tập bao phủ trọn vẹn 6 bài học của Module 02 theo 3 phần: **(Phần A)** Tính tay từng bước & Suy dẫn toán học, **(Phần B)** Đọc hiểu chẩn đoán lỗi số học & Tự lập trình trên khung **Starter Code có Automated Tests**, và **(Phần C)** Trắc nghiệm phân tích & Câu hỏi phỏng vấn AI Engineer. Hãy tự giải và chạy `run_automated_tests()` đạt `ALL MODULE 02 AUTOMATED TESTS PASSED!` trước khi mở tệp lời giải!

⬅️ [Mục lục Module 02](../README.md) · ✅ [Lời giải Chi tiết (`solutions/`)](../solutions/module-02-solutions.md) · 📚 [Tài liệu tham khảo](../references.md)

---

## Phần A — Tính tay Từng bước & Suy dẫn Toán học (Bài 01 – Bài 06)

- **Bài 2.1 (Vector, Chuẩn, Cosine & Hình chiếu — Bài 01):**
  Cho hai vector đặc trưng văn bản $\mathbf{x} = [3, 4, 0]^\top$ và $\mathbf{y} = [6, 8, 10]^\top$:
  1. Tính tay các chuẩn $\lVert \mathbf{x} \rVert_1$, $\lVert \mathbf{x} \rVert_2$, $\lVert \mathbf{x} \rVert_\infty$ và khoảng cách Euclid $\lVert \mathbf{x} - \mathbf{y} \rVert_2$.
  2. Tính độ tương đồng $\cos(\mathbf{x}, \mathbf{y})$ và tìm vector hình chiếu vuông góc $\operatorname{proj}_{\mathbf{x}}(\mathbf{y})$ của $\mathbf{y}$ lên phương của $\mathbf{x}$. Kiểm tra rằng phần dư $\mathbf{r} = \mathbf{y} - \operatorname{proj}_{\mathbf{x}}(\mathbf{y})$ vuông góc với $\mathbf{x}$.

- **Bài 2.2 (Theo dõi `shape` Tensor 4D & Chi phí Kết hợp Nhân Ma trận — Bài 02):**
  1. Trong cơ chế Multi-Head Attention của Transformer, tensor truy vấn $Q$ có `shape = (B, H, T, D_k) = (4, 8, 128, 64)` và khóa chuyển vị $K^\top$ có `shape = (4, 8, 64, 128)` ở kiểu `float32` (`4 B/phần tử`). Khi nhân theo lô `scores = Q @ K_T`, tensor `scores` có `shape` là gì và chiếm bao nhiêu **MiB** bộ nhớ (chia cho $2^{20}$)?
  2. Cho $A \in \mathbb{R}^{2000 \times 4}$, $B \in \mathbb{R}^{4 \times 2000}$ và $\mathbf{v} \in \mathbb{R}^{2000 \times 1}$. Tính chính xác số phép nhân số thực của hai cách đặt ngoặc $(AB)\mathbf{v}$ và $A(B\mathbf{v})$, từ đó tìm tỉ số tăng tốc lý thuyết.

- **Bài 2.3 (Trị riêng $2 \times 2$ & Nén Hạng 1 Eckart–Young — Bài 03):**
  Cho ma trận đối xứng $S = \begin{bmatrix} 5 & 3 \\ 3 & 5 \end{bmatrix}$:
  1. Giải phương trình đặc trưng $\det(S - \lambda I) = 0$ để tìm hai trị riêng $\lambda_1 \ge \lambda_2$ và hai vector riêng đơn vị trực chuẩn $\mathbf{q}_1, \mathbf{q}_2$. Kiểm chứng $\lambda_1 + \lambda_2 = \operatorname{Tr}(S)$ và $\lambda_1 \lambda_2 = \det(S)$.
  2. Viết ma trận xấp xỉ hạng 1 tối ưu $S_1 = \lambda_1 \mathbf{q}_1 \mathbf{q}_1^\top$ và tính tỉ lệ năng lượng (chuẩn Frobenius bình phương) giữ lại được $\frac{\lVert S_1 \rVert_F^2}{\lVert S \rVert_F^2}$.

- **Bài 2.4 (Chứng minh Công thức Đạo hàm Kinh điển của Softmax + Cross-Entropy — Bài 04 & 05):**
  Cho logits $\mathbf{z} \in \mathbb{R}^C$, xác suất $\mathbf{p} = \operatorname{softmax}(\mathbf{z})$ và nhãn phân phối đích $\mathbf{y} \in \mathbb{R}^C$ (thỏa $\sum_{c=1}^C y_c = 1$, ví dụ one-hot hoặc *label smoothing*). Hàm mất mát là $\mathcal{L}(\mathbf{z}) = -\sum_{c=1}^{C} y_c \ln p_c$.
  Bằng quy tắc dây chuyền (hoặc khai triển trực tiếp $\mathcal{L}(\mathbf{z}) = -\sum_{c=1}^C y_c z_c + \left(\sum_{c=1}^C y_c\right)\ln\sum_{k=1}^C e^{z_k}$), hãy chứng minh công thức đẹp bậc nhất của Deep Learning:
  $$\nabla_{\mathbf{z}} \mathcal{L}(\mathbf{z}) = \mathbf{p} - \mathbf{y}$$

- **Bài 2.5 (Cập nhật Bayes Liên tiếp & Ước lượng MLE Phân phối Poisson — Bài 05):**
  1. Tiếp nối Ví dụ 1 ở Bài 05 ($P(F) = 0.01$, $P(+\mid F) = 0.99$, $P(+\mid \neg F) = 0.05$, ta đã biết sau cảnh báo thứ nhất hậu nghiệm là $P(F \mid +_1) = \frac{1}{6}$). Nếu hệ thống chạy thêm một bộ kiểm tra **độc lập thứ hai** có cùng độ nhạy `0.99` và tỷ lệ báo giả `0.05` và bộ thứ hai **cũng báo dương tính ($+_2$)**, hãy dùng hậu nghiệm lần 1 làm tiên nghiệm cho lần 2 để tính $P(F \mid +_1, +_2)$.
  2. Số lượng request gửi vào API server mỗi giây tuân theo phân phối **Poisson($\lambda$)**: $P(X = k \mid \lambda) = \frac{\lambda^k e^{-\lambda}}{k!}$ ($\lambda > 0$). Quan sát $N$ giây độc lập thu được mẫu $\{k_1, k_2, \dots, k_N\}$. Hãy viết hàm Log-Likelihood $\ln p(k_1, \dots, k_N \mid \lambda)$, giải phương trình đạo hàm theo $\lambda$ bằng $0$ để tìm nghiệm $\hat{\lambda}_{\text{MLE}}$.

- **Bài 2.6 (Giới hạn Tốc độ học & Quỹ đạo Tối ưu — Bài 06):**
  Cho hàm mất mát $f(w_1, w_2) = 2w_1^2 + 8w_2^2 - 4w_1 + 16w_2 + 15$:
  1. Tính vector Gradient $\nabla f(\mathbf{w})$, ma trận Hessian $H_f$, số điều kiện $\kappa(H_f)$ và tìm điểm cực tiểu toàn cục $\mathbf{w}^*$ bằng cách giải $\nabla f(\mathbf{w}^*) = \mathbf{0}$.
  2. Tìm ngưỡng trần tốc độ học $\eta_{\max}$ để Gradient Descent hội tụ trên hàm này, và tính tốc độ học cố định tối ưu $\eta^* = \frac{2}{\lambda_{\min} + \lambda_{\max}}$.

---

## Phần B — Đọc hiểu Tìm Lỗi Số học & Tự Cài đặt từ Starter Code

### Bài 2.7 — Chẩn đoán 3 Lỗi Ngầm Nguy hiểm trong Code Toán học AI

Mỗi hàm ngắn dưới đây đều chạy không báo lỗi cú pháp trên dữ liệu đồ chơi nhỏ nhưng chứa **một lỗi toán học hoặc số học nghiêm trọng** khi đưa vào hệ thống AI thực tế. Hãy chỉ rõ nguyên nhân và cách sửa cho từng hàm:

```python
import numpy as np

# Hàm lỗi 1: Tính Softmax + Cross-Entropy
def buggy_ce_loss(logits: np.ndarray, target_idx: int) -> float:
    probs = np.exp(logits) / np.sum(np.exp(logits))
    return float(-np.log(probs[target_idx]))

# Hàm lỗi 2: Giải hệ phương trình chuẩn (Normal Equations) tìm trọng số hồi quy
def buggy_ridge_solve(X: np.ndarray, y: np.ndarray, lam: float = 1e-3) -> np.ndarray:
    A = X.T @ X + lam * np.eye(X.shape[1])
    return np.linalg.inv(A) @ (X.T @ y)

# Hàm lỗi 3: Tính trung bình sai số bình phương giữa dự đoán (B,) và nhãn cột (B, 1)
def buggy_mse(y_pred_1d: np.ndarray, y_true_col: np.ndarray) -> float:
    diff = y_pred_1d - y_true_col
    return float(np.mean(diff ** 2))
```

### Bài 2.8 — Lập trình từ Starter Code (Kèm Automated Tests)

Sao chép toàn bộ khối mã dưới đây vào máy, tự cài đặt 5 hàm trong phần `STARTER CODE` (không sửa phần `AUTOMATED TESTS`) và chạy kiểm chứng:

```python
from __future__ import annotations
import math
from typing import Callable
import numpy as np


# ==================== STARTER CODE (HỌC VIÊN HOÀN THIỆN) ====================
def orthogonal_projection(y: np.ndarray, x: np.ndarray, eps: float = 1e-12) -> np.ndarray:
    """Trả về hình chiếu vuông góc proj_x(y) = ((x · y) / (x · x)) * x.

    - Ném ValueError nếu vector cơ sở `x` có chuẩn L2 <= eps.
    """
    raise NotImplementedError("Hãy tự cài đặt hàm orthogonal_projection")


def rank_k_svd_reconstruct(A: np.ndarray, k: int) -> tuple[np.ndarray, float]:
    """Dùng thin SVD tái tạo xấp xỉ hạng k tối ưu A_k và tỉ lệ năng lượng Frobenius giữ lại trong [0, 1].

    - Ném ValueError nếu k < 1 hoặc k > min(A.shape).
    """
    raise NotImplementedError("Hãy tự cài đặt hàm rank_k_svd_reconstruct")


def stable_cross_entropy_and_grad(
    logits: np.ndarray, target_indices: np.ndarray
) -> tuple[float, np.ndarray]:
    """Tính đồng thời (mean_ce_loss, grad_logits) cho lô logits (B, C) và nhãn chỉ số (B,).

    - Phải dùng thủ thuật Log-Sum-Exp để không tràn/hụt số khi logits = [1000, -1000].
    - `grad_logits` có shape (B, C), nhớ chia cho kích thước lô B vì loss là trung bình (mean) trên lô!
    """
    raise NotImplementedError("Hãy tự cài đặt hàm stable_cross_entropy_and_grad")


def numerical_gradient_check(
    func: Callable[[np.ndarray], float],
    analytic_grad: np.ndarray,
    x: np.ndarray,
    h: float = 1e-5,
) -> float:
    """Tính sai số tương đối ||g_analytic - g_num||_2 / max(||g_analytic||_2 + ||g_num||_2, 1e-12)
    bằng sai phân trung tâm O(h^2) ở kiểu float64.
    """
    raise NotImplementedError("Hãy tự cài đặt hàm numerical_gradient_check")


def momentum_gd_minimize(
    grad_fn: Callable[[np.ndarray], np.ndarray],
    w_init: np.ndarray,
    lr: float,
    beta: float = 0.9,
    steps: int = 200,
    max_grad_norm: float = 10.0,
) -> np.ndarray:
    """Chạy tối ưu Polyak Momentum v = beta*v + clip(g), w = w - lr*v trong `steps` bước và trả về w cuối."""
    raise NotImplementedError("Hãy tự cài đặt hàm momentum_gd_minimize")


# ==================== AUTOMATED TESTS (KHÔNG CHỈNH SỬA) ====================
def run_automated_tests() -> None:
    # 1. Test orthogonal_projection (khớp Bài 2.1)
    x = np.array([3.0, 4.0, 0.0])
    y = np.array([6.0, 8.0, 10.0])
    proj = orthogonal_projection(y, x)
    assert np.allclose(proj, np.array([6.0, 8.0, 0.0]), atol=1e-12)
    assert abs(float(np.dot(y - proj, x))) < 1e-11
    try:
        orthogonal_projection(y, np.zeros(3))
        raise AssertionError("Phải ném ValueError khi chiếu lên vector không")
    except ValueError:
        pass

    # 2. Test rank_k_svd_reconstruct
    S = np.array([[5.0, 3.0], [3.0, 5.0]])
    S1, ratio = rank_k_svd_reconstruct(S, k=1)
    assert np.allclose(S1, np.array([[4.0, 4.0], [4.0, 4.0]]), atol=1e-12)
    assert math.isclose(ratio, 64.0 / 68.0, rel_tol=1e-12)

    # 3. Test stable_cross_entropy_and_grad + kiểm chứng bằng chính numerical_gradient_check!
    logits = np.array([[1002.0, 1001.0, 1000.0], [-500.0, -498.0, -501.0]], dtype=np.float64)
    targets = np.array([0, 1], dtype=np.int64)
    loss, grad = stable_cross_entropy_and_grad(logits, targets)
    assert math.isfinite(loss) and np.all(np.isfinite(grad))
    assert grad.shape == logits.shape

    small_logits = np.array([[1.5, -0.5, 0.2], [-0.3, 2.1, 0.7]], dtype=np.float64)
    _, analytic_g = stable_cross_entropy_and_grad(small_logits, targets)
    rel_err = numerical_gradient_check(
        func=lambda flat_z: stable_cross_entropy_and_grad(flat_z.reshape(2, 3), targets)[0],
        analytic_grad=analytic_g.reshape(-1),
        x=small_logits.reshape(-1),
    )
    assert rel_err < 1e-9, f"Gradient check thất bại: rel_err={rel_err}"

    # 4. Test momentum_gd_minimize trên hàm Bài 2.6: f(w1, w2) = 2*w1^2 + 8*w2^2 - 4*w1 + 16*w2 + 15
    # Nghiệm giải tích: w* = [1.0, -1.0]
    w_star = momentum_gd_minimize(
        grad_fn=lambda w: np.array([4.0 * w[0] - 4.0, 16.0 * w[1] + 16.0]),
        w_init=np.array([10.0, -12.0]),
        lr=0.05,
        beta=0.8,
        steps=150,
    )
    assert np.allclose(w_star, np.array([1.0, -1.0]), atol=1e-6)
    print("ALL MODULE 02 AUTOMATED TESTS PASSED!")
```

---

## Phần C — Trắc nghiệm Phân tích & Câu hỏi Phỏng vấn AI Engineer

### Câu hỏi Trắc nghiệm (Giải thích rõ vì sao đáp án đúng và vì sao 3 phương án còn lại sai)

**Câu 1:** Trong cơ sở dữ liệu vector tìm kiếm ngữ nghĩa văn bản, tất cả các vector nhúng đều đã được chuẩn hóa chuẩn $L_2$ bằng $1$ ($\lVert \mathbf{u} \rVert_2 = \lVert \mathbf{v} \rVert_2 = 1$). Khẳng định nào sau đây **ĐÚNG** về mối quan hệ giữa khoảng cách Euclid bình phương $\lVert \mathbf{u} - \mathbf{v} \rVert_2^2$ và độ tương đồng Cosine $\cos(\mathbf{u}, \mathbf{v})$?
- **A.** Hai thước đo này độc lập nhau vì Euclid đo độ dài còn Cosine đo góc.
- **B.** $\lVert \mathbf{u} - \mathbf{v} \rVert_2^2 = 2 - 2\cos(\mathbf{u}, \mathbf{v})$, nên xếp hạng tăng dần theo khoảng cách Euclid cho thứ tự top-$k$ trùng khít với xếp hạng giảm dần theo Cosine Similarity.
- **C.** $\lVert \mathbf{u} - \mathbf{v} \rVert_2^2 = 1 - \cos^2(\mathbf{u}, \mathbf{v})$, nên hai vector ngược hướng ($\cos = -1$) có khoảng cách Euclid bằng $0$.
- **D.** Trên vector đơn vị, tích vô hướng $\mathbf{u}^\top \mathbf{v}$ luôn không âm.

**Câu 2:** Khi áp dụng phân rã SVD cho ma trận dữ liệu $X \in \mathbb{R}^{100000 \times 128}$ trong Python bằng NumPy, lời gọi nào vừa giữ đủ toàn bộ 128 thành phần kỳ dị khác không vừa tránh lỗi tràn hàng chục GB RAM?
- **A.** `np.linalg.eig(X)`
- **B.** `np.linalg.svd(X, full_matrices=True)`
- **C.** `np.linalg.svd(X, full_matrices=False)`
- **D.** `np.linalg.inv(X.T @ X)`

**Câu 3:** Tại điểm dừng $\mathbf{x}^*$ nơi $\nabla f(\mathbf{x}^*) = \mathbf{0}$, ma trận Hessian $H_f(\mathbf{x}^*)$ có 3 trị riêng là $\lambda_1 = 4.2$, $\lambda_2 = 0.8$ và $\lambda_3 = -1.5$. Kết luận nào sau đây chính xác?
- **A.** $\mathbf{x}^*$ là cực tiểu địa phương chặt vì tổng các trị riêng ($\operatorname{Tr}(H) = 3.5$) dương.
- **B.** $\mathbf{x}^*$ là điểm yên ngựa (*saddle point*) vì bề mặt cong lên theo hai phương riêng đầu và cong xuống theo phương riêng thứ ba.
- **C.** Ma trận $H_f(\mathbf{x}^*)$ không thể đối xứng vì có trị riêng âm.
- **D.** Gradient Descent xuất phát gần $\mathbf{x}^*$ chắc chắn hội tụ hút vào $\mathbf{x}^*$ từ mọi hướng.

**Câu 4:** Khi kiểm tra đạo hàm giải tích bằng công thức sai phân trung tâm $\frac{f(x+h) - f(x-h)}{2h}$ trên số thực `float64`, việc giảm $h$ từ $10^{-5}$ xuống $10^{-15}$ dẫn tới hiện tượng gì?
- **A.** Sai số giảm thêm $10^{20}$ lần nhờ sai số cắt cụt Taylor bậc $O(h^2)$.
- **B.** Chương trình luôn ném ngoại lệ `ZeroDivisionError` vì $2 \times 10^{-15}$ bằng `0.0` trong `float64`.
- **C.** Sai số tăng vọt hàng triệu lần do hiện tượng triệt tiêu chữ số có nghĩa (*subtractive cancellation*) khi trừ hai số dấu phẩy động gần như bằng nhau rồi chia cho $2h$ rất nhỏ.
- **D.** Sai số không thay đổi vì `float64` có độ chính xác vô hạn.

**Câu 5:** Cực tiểu hóa hàm mất mát Cross-Entropy $H(p, q_\theta) = -\sum_x p(x)\ln q_\theta(x)$ theo tham số $\theta$ của mô hình phân phối $q_\theta$ (với phân phối nhãn thật $p$ cố định) hoàn toàn tương đương với bài toán nào?
- **A.** Cực đại hóa Entropy $H(p)$ của dữ liệu gốc.
- **B.** Cực tiểu hóa Phân kỳ KL thuận $D_{\text{KL}}(p \parallel q_\theta)$.
- **C.** Cực tiểu hóa Phân kỳ KL nghịch $D_{\text{KL}}(q_\theta \parallel p)$.
- **D.** Cực tiểu hóa sai số bình phương trung bình assuming nhiễu Gaussian phương sai hằng số.

### Câu hỏi Phỏng vấn AI Engineer ("Tại sao?")

1. **Phỏng vấn Tinh chỉnh LLM (LoRA & Eckart–Young):** Trong kỹ thuật LoRA (*Low-Rank Adaptation*), người ta biểu diễn độ lệch trọng số $\Delta W \in \mathbb{R}^{4096 \times 4096}$ dưới dạng $\Delta W = B A$ với $B \in \mathbb{R}^{4096 \times 16}$ và $A \in \mathbb{R}^{16 \times 4096}$. Dựa trên Định lý Eckart–Young (Bài 03) và tính chất kết hợp phép nhân ma trận (Bài 02), hãy giải thích: (a) Điều kiện nào của phổ giá trị kỳ dị $\sigma_i(\Delta W)$ khiến xấp xỉ hạng 16 này hầu như không làm giảm chất lượng so với cập nhật toàn ma trận? (b) Khi suy luận (*inference*) cho 1 vector $\mathbf{x} \in \mathbb{R}^{4096}$ chưa gộp trọng số, nên tính $(BA)\mathbf{x}$ hay $B(A\mathbf{x})$ và chênh lệch FLOPs là bao nhiêu lần?
2. **Phỏng vấn Huấn luyện Mô hình Lớn:** Một đồng nghiệp thấy loss của mạng nơ-ron bị nổ thành `NaN` ở bước thứ 50 nên quyết định sửa bằng hai cách: (1) dùng `np.clip(grad, -1.0, 1.0)` kẹp từng phần tử, và (2) truyền xác suất `F.softmax(logits)` vào `-torch.log(...)`. Hãy giải thích từ góc độ hình học vector và số học IEEE 754 vì sao cả hai cách làm đó đều sai hoặc chưa triệt để, và nêu giải pháp chuẩn.
