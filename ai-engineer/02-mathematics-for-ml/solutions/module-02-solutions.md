# Lời giải Chi tiết & Phân tích Phương án Nhiễu — Module 02: Toán học cho AI

> **Lưu ý sư phạm:** Tệp này trình bày trọn vẹn từng bước biến đổi toán học, chẩn đoán lỗi bộ nhớ/số học, mã nguồn **Reference Solutions** đã chạy kiểm chứng qua `run_automated_tests()`, và phân tích lý do đúng/sai của từng lựa chọn trắc nghiệm.

⬅️ [Quay lại Đề bài Tập (`exercises/`)](../exercises/module-02-exercises.md) · 🏠 [Mục lục Module 02](../README.md)

---

## Phần A — Lời giải Tính tay & Suy dẫn Toán học

### Lời giải Bài 2.1 (Vector, Chuẩn, Cosine & Hình chiếu)
Cho $\mathbf{x} = [3, 4, 0]^\top$ và $\mathbf{y} = [6, 8, 10]^\top$:
1. **Tính các chuẩn và khoảng cách:**
   - $\lVert \mathbf{x} \rVert_1 = \lvert 3 \rvert + \lvert 4 \rvert + \lvert 0 \rvert = \mathbf{7}$.
   - $\lVert \mathbf{x} \rVert_2 = \sqrt{3^2 + 4^2 + 0^2} = \sqrt{25} = \mathbf{5}$.
   - $\lVert \mathbf{x} \rVert_\infty = \max(\lvert 3 \rvert, \lvert 4 \rvert, \lvert 0 \rvert) = \mathbf{4}$.
   - Hiệu $\mathbf{x} - \mathbf{y} = [-3, -4, -10]^\top \implies \lVert \mathbf{x} - \mathbf{y} \rVert_2 = \sqrt{(-3)^2 + (-4)^2 + (-10)^2} = \sqrt{9 + 16 + 100} = \sqrt{125} = \mathbf{5\sqrt{5} \approx 11.1803}$.
2. **Độ tương đồng Cosine & Hình chiếu vuông góc:**
   - Tích vô hướng $\mathbf{x}^\top \mathbf{y} = 3(6) + 4(8) + 0(10) = 18 + 32 + 0 = 50$.
   - Chuẩn $\lVert \mathbf{y} \rVert_2 = \sqrt{6^2 + 8^2 + 10^2} = \sqrt{200} = 10\sqrt{2}$.
   - $\cos(\mathbf{x}, \mathbf{y}) = \frac{50}{5 \times 10\sqrt{2}} = \frac{1}{\sqrt{2}} = \mathbf{\frac{\sqrt{2}}{2} \approx 0.7071}$ (góc đúng bằng $45^\circ$).
   - Hình chiếu: $\operatorname{proj}_{\mathbf{x}}(\mathbf{y}) = \frac{\mathbf{x}^\top \mathbf{y}}{\mathbf{x}^\top \mathbf{x}}\mathbf{x} = \frac{50}{25}[3, 4, 0]^\top = 2[3, 4, 0]^\top = \mathbf{[6, 8, 0]^\top}$.
   - Kiểm tra trực giao phần dư: $\mathbf{r} = \mathbf{y} - \operatorname{proj}_{\mathbf{x}}(\mathbf{y}) = [0, 0, 10]^\top \implies \mathbf{r}^\top \mathbf{x} = 0(3) + 0(4) + 10(0) = \mathbf{0}$ (vuông góc tuyệt đối!).

### Lời giải Bài 2.2 (Theo dõi `shape` Tensor 4D & Tính kết hợp Nhân Ma trận)
1. **Nhân Tensor theo lô `Q @ K_T`:**
   - Hai chiều lô đầu `(B, H) = (4, 8)` giữ nguyên; hai chiều cuối nhân ma trận `(128, 64) @ (64, 128) -> (128, 128)`.
   - Vậy `scores.shape = (4, 8, 128, 128)`.
   - Tổng số phần tử: $4 \times 8 \times 128 \times 128 = 524.288 = 2^{19}$ phần tử. Ở `float32` (`4 B`), dung lượng bộ nhớ là $2^{19} \times 4\text{ B} = 2^{21}\text{ B} = \frac{2^{21}}{2^{20}}\text{ MiB} = \mathbf{2.0\text{ MiB}}$. *(Lưu ý: nếu chiều dài chuỗi $T$ tăng từ $128$ lên $16.384$ — gấp $128$ lần — dung lượng ma trận Attention tăng gấp $128^2 = 16.384$ lần lên tới **`32 GiB`**!)*.
2. **So sánh số phép nhân $(AB)\mathbf{v}$ vs $A(B\mathbf{v})$:**
   - **Cách 1 — $(AB)\mathbf{v}$:** Tính $M = AB$ (`(2000, 4) @ (4, 2000) -> (2000, 2000)`) tốn $2000 \times 4 \times 2000 = 16.000.000$ phép nhân; nhân tiếp $M\mathbf{v}$ tốn $2000 \times 2000 \times 1 = 4.000.000$ phép nhân $\implies$ Tổng = **$20.000.000$ phép nhân**.
   - **Cách 2 — $A(B\mathbf{v})$:** Tính $\mathbf{z} = B\mathbf{v}$ (`(4, 2000) @ (2000, 1) -> (4, 1)`) tốn $4 \times 2000 \times 1 = 8.000$ phép nhân; nhân tiếp $A\mathbf{z}$ tốn $2000 \times 4 \times 1 = 8.000$ phép nhân $\implies$ Tổng = **$16.000$ phép nhân**.
   - **Tỉ số tăng tốc:** $\frac{20.000.000}{16.000} = \mathbf{1.250\text{ lần}}$ nhanh hơn và không cần cấp phát ma trận $2000 \times 2000$!

### Lời giải Bài 2.3 (Trị riêng $2 \times 2$ & Nén Hạng 1 Eckart–Young)
Cho $S = \begin{bmatrix} 5 & 3 \\ 3 & 5 \end{bmatrix}$:
1. $\det(S - \lambda I) = (5 - \lambda)^2 - 9 = (5 - \lambda - 3)(5 - \lambda + 3) = (2 - \lambda)(8 - \lambda) = 0 \implies \mathbf{\lambda_1 = 8,\; \lambda_2 = 2}$.
   - Kiểm tra: $\lambda_1 + \lambda_2 = 10 = \operatorname{Tr}(S) = 5 + 5$; $\lambda_1 \lambda_2 = 16 = \det(S) = 25 - 9$.
   - Với $\lambda_1 = 8$: $(S - 8I)\mathbf{v} = \begin{bmatrix} -3 & 3 \\ 3 & -3 \end{bmatrix}\mathbf{v} = \mathbf{0} \implies v_1 = v_2 \implies \mathbf{q}_1 = \left[\frac{1}{\sqrt{2}}, \frac{1}{\sqrt{2}}\right]^\top$.
   - Với $\lambda_2 = 2$: $(S - 2I)\mathbf{v} = \begin{bmatrix} 3 & 3 \\ 3 & 3 \end{bmatrix}\mathbf{v} = \mathbf{0} \implies v_2 = -v_1 \implies \mathbf{q}_2 = \left[\frac{1}{\sqrt{2}}, -\frac{1}{\sqrt{2}}\right]^\top$.
2. Vì $S$ đối xứng xác định dương ($\lambda_1, \lambda_2 > 0$), các giá trị kỳ dị trùng với trị riêng ($\sigma_1 = 8, \sigma_2 = 2$):
   $$S_1 = 8 \begin{bmatrix} 1/\sqrt{2} \\ 1/\sqrt{2} \end{bmatrix}\begin{bmatrix} 1/\sqrt{2} & 1/\sqrt{2} \end{bmatrix} = 8 \begin{bmatrix} 0.5 & 0.5 \\ 0.5 & 0.5 \end{bmatrix} = \begin{bmatrix} 4 & 4 \\ 4 & 4 \end{bmatrix}$$
   Tỉ lệ năng lượng giữ lại: $\frac{\sigma_1^2}{\sigma_1^2 + \sigma_2^2} = \frac{8^2}{8^2 + 2^2} = \frac{64}{68} = \mathbf{\frac{16}{17} \approx 94.12\%}$.

### Lời giải Bài 2.4 (Chứng minh $\nabla_{\mathbf{z}} \mathcal{L} = \mathbf{p} - \mathbf{y}$)
Thay $p_c = \frac{e^{z_c}}{\sum_{k=1}^C e^{z_k}}$ vào $\mathcal{L}(\mathbf{z}) = -\sum_{c=1}^{C} y_c \ln p_c$:

$$\mathcal{L}(\mathbf{z}) = -\sum_{c=1}^{C} y_c \left(z_c - \ln \sum_{k=1}^{C} e^{z_k}\right) = -\sum_{c=1}^{C} y_c z_c + \underbrace{\left(\sum_{c=1}^{C} y_c\right)}_{=1} \ln \sum_{k=1}^{C} e^{z_k} = -\sum_{c=1}^{C} y_c z_c + \ln \sum_{k=1}^{C} e^{z_k}$$

Lấy đạo hàm riêng theo tọa độ $z_j$ bất kỳ ($j \in \{1, \dots, C\}$):
- Đạo hàm của số hạng thứ nhất $-\sum_{c=1}^C y_c z_c$ theo $z_j$ bằng $-y_j$.
- Đạo hàm của số hạng thứ hai $\ln \left(\sum_{k=1}^C e^{z_k}\right)$ theo $z_j$ là $\frac{e^{z_j}}{\sum_{k=1}^C e^{z_k}} = p_j$.

Cộng hai số hạng lại: $\frac{\partial \mathcal{L}}{\partial z_j} = p_j - y_j \quad (\forall j = 1, \dots, C) \implies \mathbf{\nabla_{\mathbf{z}} \mathcal{L}(\mathbf{z}) = \mathbf{p} - \mathbf{y}}$ *(điều phải chứng minh!)* — công thức đạo hàm không chỉ đẹp gọn tuyệt đối mà còn loại bỏ mọi phép chia dễ mất ổn định!

### Lời giải Bài 2.5 (Cập nhật Bayes Liên tiếp & MLE Phân phối Poisson)
1. **Cập nhật Bayes lần 2:** Lấy hậu nghiệm lần 1 làm tiên nghiệm mới $\text{Prior}_2 = P(F \mid +_1) = \frac{1}{6}$ ($\implies P(\neg F \mid +_1) = \frac{5}{6}$). Với kiểm tra thứ hai độc lập có điều kiện:
   $$P(F \mid +_1, +_2) = \frac{0.99 \times \frac{1}{6}}{0.99 \times \frac{1}{6} + 0.05 \times \frac{5}{6}} = \frac{0.99}{0.99 + 0.25} = \frac{0.99}{1.24} = \mathbf{\frac{99}{124} \approx 79.84\%}$$
   *(Độ tin cậy nhảy vọt từ `16.67%` lên gần `80%` nhờ bước xác minh độc lập thứ hai — đây chính là cơ sở toán học của kiến trúc **Two-Stage Verification / Reranking** trong hệ thống AI thực tế!)*.
2. **Suy dẫn MLE cho Poisson($\lambda$):**
   $$\ell(\lambda) = \ln \prod_{i=1}^{N} \frac{\lambda^{k_i} e^{-\lambda}}{k_i!} = \sum_{i=1}^{N} \left(k_i \ln \lambda - \lambda - \ln(k_i!)\right) = \left(\sum_{i=1}^{N} k_i\right)\ln\lambda - N\lambda - \sum_{i=1}^{N}\ln(k_i!)$$
   Lấy đạo hàm theo $\lambda$ và cho bằng $0$:
   $$\frac{d\ell}{d\lambda} = \frac{\sum_{i=1}^{N} k_i}{\lambda} - N = 0 \implies \mathbf{\hat{\lambda}_{\text{MLE}} = \frac{1}{N}\sum_{i=1}^{N} k_i = \bar{k}}$$
   (Kiểm tra đạo hàm bậc hai: $\frac{d^2 \ell}{d\lambda^2} = -\frac{\sum k_i}{\lambda^2} < 0$ khi có ít nhất một $k_i > 0$, đảm bảo đây là điểm cực đại toàn cục duy nhất!).

### Lời giải Bài 2.6 (Giới hạn Tốc độ học & Tối ưu Hàm Bậc hai)
Cho $f(w_1, w_2) = 2w_1^2 + 8w_2^2 - 4w_1 + 16w_2 + 15$:
1. $\nabla f(\mathbf{w}) = \begin{bmatrix} 4w_1 - 4 \\ 16w_2 + 16 \end{bmatrix}$. Giải $\nabla f(\mathbf{w}^*) = \mathbf{0} \implies 4w_1^* = 4,\; 16w_2^* = -16 \implies \mathbf{\mathbf{w}^* = [1,\; -1]^\top}$.
   - Ma trận Hessian: $H_f = \begin{bmatrix} 4 & 0 \\ 0 & 16 \end{bmatrix}$ có hai trị riêng dương $\lambda_{\min} = 4, \lambda_{\max} = 16$ ($H_f$ xác định dương $\implies f$ lồi chặt) và số điều kiện $\kappa = \frac{16}{4} = \mathbf{4}$.
2. Ngưỡng hội tụ: $0 < \eta < \frac{2}{\lambda_{\max}} = \frac{2}{16} = \mathbf{0.125}$.
   - Tốc độ học cố định tối ưu: $\eta^* = \frac{2}{\lambda_{\min} + \lambda_{\max}} = \frac{2}{4 + 16} = \mathbf{0.10}$ (tại $\eta^* = 0.10$, hệ số co sai số mỗi bước chỉ là $\frac{4-1}{4+1} = 0.6$).

---

## Phần B — Chẩn đoán Lỗi & Mã nguồn Reference Solutions

### Lời giải Bài 2.7 (Chẩn đoán 3 Lỗi Số học & `shape`)
1. **`buggy_ce_loss`:** Gọi trực tiếp `np.exp(logits)` mà không trừ `np.max(logits)` gây tràn `inf / inf = nan` khi có logit $\ge 710$, và gọi tách rời `np.log(probs[target_idx])` gây hụt `probs = 0.0 -> -log(0) = inf` khi logit của lớp đúng nhỏ hơn đỉnh quá `745` đơn vị. **Cách sửa:** Dùng `Log-Sum-Exp`: `lse = m + np.log(np.sum(np.exp(logits - m)))`, trả về `float(lse - logits[target_idx])`.
2. **`buggy_ridge_solve`:** Gọi tường minh `np.linalg.inv(A) @ b` vừa tốn gấp ~2–3 lần phép tính so với phân rã Cholesky/LU vừa kém chính xác số học khi $\lambda$ rất nhỏ khiến $\kappa(A)$ lớn. **Cách sửa:** Dùng `np.linalg.solve(A, X.T @ y)` (hoặc `scipy.linalg.solve(A, X.T @ y, assume_a="pos")` khai thác tính đối xứng xác định dương!).
3. **`buggy_mse`:** Bẫy **Broadcasting ngầm** nguy hiểm bậc nhất của NumPy! Khi `y_pred_1d` có `shape = (B,)` còn `y_true_col` có `shape = (B, 1)`, phép trừ `(B,) - (B, 1)` **không báo lỗi** mà tự động mở rộng thành ma trận hiệu mọi cặp chéo `shape = (B, B)` ($y_{\text{pred}, j} - y_{\text{true}, i}$)! Vừa tốn $O(B^2)$ bộ nhớ vừa tính sai hoàn toàn giá trị MSE (trả ra xấp xỉ $2\operatorname{Var}(y)$ ngay cả khi dự đoán khớp 100% nhãn!). **Cách sửa:** Kiểm tra `assert y_pred.shape == y_true.shape` hoặc ép phẳng thống nhất `.reshape(-1)`.

### Lời giải Bài 2.8 — Reference Solutions (Đã chạy kiểm chứng `RC=0`)

```python
from __future__ import annotations
import math
from typing import Callable
import numpy as np


def orthogonal_projection(y: np.ndarray, x: np.ndarray, eps: float = 1e-12) -> np.ndarray:
    x_arr = np.asarray(x, dtype=np.float64)
    y_arr = np.asarray(y, dtype=np.float64)
    norm_sq = float(np.dot(x_arr, x_arr))
    if math.sqrt(norm_sq) <= eps:
        raise ValueError("Vector cơ sở x có chuẩn quá nhỏ (<= eps), không thể chiếu vuông góc")
    scale = float(np.dot(x_arr, y_arr)) / norm_sq
    return scale * x_arr


def rank_k_svd_reconstruct(A: np.ndarray, k: int) -> tuple[np.ndarray, float]:
    A_arr = np.asarray(A, dtype=np.float64)
    if A_arr.ndim != 2 or not (1 <= k <= min(A_arr.shape)):
        raise ValueError("k phải nằm trong [1, min(m, n)] của ma trận 2D A")
    U, s, Vt = np.linalg.svd(A_arr, full_matrices=False)
    A_k = (U[:, :k] * s[:k]) @ Vt[:k, :]
    total_energy = float(np.sum(s ** 2))
    retained_ratio = 1.0 if total_energy == 0.0 else float(np.sum(s[:k] ** 2)) / total_energy
    return A_k, retained_ratio


def stable_cross_entropy_and_grad(
    logits: np.ndarray, target_indices: np.ndarray
) -> tuple[float, np.ndarray]:
    z = np.asarray(logits, dtype=np.float64)
    B, C = z.shape
    m = np.max(z, axis=1, keepdims=True)
    shifted = z - m
    exp_shifted = np.exp(shifted)
    sum_exp = np.sum(exp_shifted, axis=1, keepdims=True)

    log_probs = shifted - np.log(sum_exp)
    loss = float(-np.mean(log_probs[np.arange(B), target_indices]))

    # Theo chứng minh ở Bài 2.4: dL_i / dz_i = p_i - y_i; vì lấy trung bình trên B mẫu nên chia B
    probs = exp_shifted / sum_exp
    grad = probs.copy()
    grad[np.arange(B), target_indices] -= 1.0
    grad /= float(B)
    return loss, grad


def numerical_gradient_check(
    func: Callable[[np.ndarray], float],
    analytic_grad: np.ndarray,
    x: np.ndarray,
    h: float = 1e-5,
) -> float:
    x_arr = np.asarray(x, dtype=np.float64)
    g_ana = np.asarray(analytic_grad, dtype=np.float64)
    g_num = np.zeros_like(x_arr)
    for i in range(x_arr.size):
        step = np.zeros_like(x_arr)
        step.flat[i] = h
        g_num.flat[i] = (func(x_arr + step) - func(x_arr - step)) / (2.0 * h)
    num_diff = float(np.linalg.norm(g_ana - g_num))
    denom = max(float(np.linalg.norm(g_ana) + np.linalg.norm(g_num)), 1e-12)
    return num_diff / denom


def momentum_gd_minimize(
    grad_fn: Callable[[np.ndarray], np.ndarray],
    w_init: np.ndarray,
    lr: float,
    beta: float = 0.9,
    steps: int = 200,
    max_grad_norm: float = 10.0,
) -> np.ndarray:
    w = np.array(w_init, dtype=np.float64, copy=True)
    v = np.zeros_like(w)
    for _ in range(steps):
        g = np.asarray(grad_fn(w), dtype=np.float64)
        g_norm = float(np.linalg.norm(g))
        if g_norm > max_grad_norm:
            g = g * (max_grad_norm / (g_norm + 1e-12))
        v = beta * v + g
        w = w - lr * v
    return w


def run_automated_tests() -> None:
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

    S = np.array([[5.0, 3.0], [3.0, 5.0]])
    S1, ratio = rank_k_svd_reconstruct(S, k=1)
    assert np.allclose(S1, np.array([[4.0, 4.0], [4.0, 4.0]]), atol=1e-12)
    assert math.isclose(ratio, 64.0 / 68.0, rel_tol=1e-12)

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

    w_star = momentum_gd_minimize(
        grad_fn=lambda w: np.array([4.0 * w[0] - 4.0, 16.0 * w[1] + 16.0]),
        w_init=np.array([10.0, -12.0]),
        lr=0.05,
        beta=0.8,
        steps=150,
    )
    assert np.allclose(w_star, np.array([1.0, -1.0]), atol=1e-6)
    print("ALL MODULE 02 AUTOMATED TESTS PASSED!")


if __name__ == "__main__":
    run_automated_tests()
```

---

## Phần C — Giải thích Chi tiết Trắc nghiệm & Đáp án Phỏng vấn

### Phân tích Trắc nghiệm (Tại sao đúng & Tại sao các phương án nhiễu sai)

- **Câu 1 — Đáp án đúng: B.**
  - *Tại sao B đúng:* Khai triển tích vô hướng $\lVert \mathbf{u} - \mathbf{v} \rVert_2^2 = (\mathbf{u} - \mathbf{v})^\top(\mathbf{u} - \mathbf{v}) = \lVert \mathbf{u} \rVert_2^2 + \lVert \mathbf{v} \rVert_2^2 - 2\mathbf{u}^\top \mathbf{v} = 1 + 1 - 2\cos(\mathbf{u}, \mathbf{v}) = 2 - 2\cos(\mathbf{u}, \mathbf{v})$. Hàm $g(c) = 2 - 2c$ nghịch biến tuyến tính chặt theo $c$, nên thứ tự xếp hạng tương đương 100%!
  - *Tại sao A, C, D sai:* **A** sai vì khi cố định chuẩn bằng $1$, độ dài dây cung hoàn toàn xác định bởi góc ở tâm; **C** sai vì hai vector đơn vị ngược hướng ($\mathbf{v} = -\mathbf{u}$) có khoảng cách Euclid bằng $\lVert 2\mathbf{u} \rVert_2 = 2$ ($\lVert \cdot \rVert^2 = 4$), không phải $0$; **D** sai vì tích vô hướng nằm trong $[-1, 1]$ (âm khi góc tù $> 90^\circ$).

- **Câu 2 — Đáp án đúng: C.**
  - *Tại sao C đúng:* `np.linalg.svd(X, full_matrices=False)` (*thin SVD*) chỉ cấp phát $U$ kích thước `100000 × 128` (`~97.6 MiB` ở `float64`), giữ nguyên vẹn 100% toàn bộ $\min(m, n) = 128$ giá trị kỳ dị!
  - *Tại sao A, B, D sai:* **A** sai vì `eig` chỉ nhận ma trận vuông (`LinAlgError` trên `100000 × 128`); **B** sai vì `full_matrices=True` cố cấp phát ma trận trực giao vuông $U$ kích thước `100000 × 100000` tốn **`~74.5 GiB RAM`** gây crash bộ nhớ; **D** sai vì nghịch đảo $X^\top X$ vừa không cho ra $U$ vừa làm bình phương số điều kiện $\kappa(X)^2$ (và sập nếu các cột phụ thuộc tuyến tính).

- **Câu 3 — Đáp án đúng: B.**
  - *Tại sao B đúng:* Hessian tại điểm dừng có cả trị riêng dương ($4.2, 0.8$) lẫn trị riêng âm ($-1.5$), tức là ma trận không xác định dấu (*indefinite*) $\implies$ điểm yên ngựa (*saddle point*).
  - *Tại sao A, C, D sai:* **A** sai vì vết dương không đảm bảo mọi trị riêng dương (chỉ cần 1 hướng âm là có đường trượt giảm hàm mục tiêu xuống thấp hơn $f(\mathbf{x}^*)$!); **C** sai vì theo Định lý Phổ, ma trận đối xứng thực có trị riêng **thực** (có thể dương, âm hoặc bằng $0$); **D** sai vì dọc theo phương riêng $\mathbf{q}_3$ ứng với $\lambda_3 = -1.5 < 0$, hệ số cập nhật GD là $1 - \eta(-1.5) = 1 + 1.5\eta > 1$, đẩy tham số **thoát ra xa** điểm yên ngựa!

- **Câu 4 — Đáp án đúng: C.**
  - *Tại sao C đúng:* Ở $h = 10^{-15}$ sát ngưỡng $\epsilon_{\text{mach}} \approx 2.22 \times 10^{-16}$ của `float64`, phép trừ $f(x+h) - f(x-h)$ làm triệt tiêu 15 chữ số đầu giống nhau (*subtractive cancellation*), để lại nhiễu làm tròn bị khuếch đại khi chia cho $2 \times 10^{-15}$.
  - *Tại sao A, B, D sai:* **A** bỏ qua sai số biểu diễn hữu hạn bit IEEE 754; **B** sai vì `2e-15` lớn hơn rất nhiều so với ngưỡng hụt số `~5e-324` của `float64` nên không hề bằng `0.0`; **D** sai vì `float64` chỉ có 53 bit phần định trị (không phải độ chính xác vô hạn).

- **Câu 5 — Đáp án đúng: B.**
  - *Tại sao B đúng:* $D_{\text{KL}}(p \parallel q_\theta) = \sum_x p(x)\ln\frac{p(x)}{q_\theta(x)} = -\sum_x p(x)\ln q_\theta(x) - \left(-\sum_x p(x)\ln p(x)\right) = H(p, q_\theta) - H(p)$. Vì $H(p)$ không phụ thuộc $\theta$, $\arg\min_\theta H(p, q_\theta) = \arg\min_\theta D_{\text{KL}}(p \parallel q_\theta)$.
  - *Tại sao A, C, D sai:* **A** sai vì $H(p)$ là hằng số cố định của dữ liệu; **C** sai vì phân kỳ KL bất đối xứng ($D_{\text{KL}}(q_\theta \parallel p)$ nhân trọng số theo $q_\theta(x)$ chứ không phải $p(x)$); **D** sai vì nhiễu Gaussian dẫn tới MSE chứ không phải Cross-Entropy.

### Gợi ý Trả lời Câu hỏi Phỏng vấn AI Engineer

1. **LoRA, Eckart–Young & Tính kết hợp Nhân Ma trận:**
   - **(a)** Theo Định lý Eckart–Young, sai số xấp xỉ hạng $r = 16$ là $\lVert \Delta W - \Delta W_{16} \rVert_F^2 = \sum_{i=17}^{4096} \sigma_i^2$. Nghiên cứu thực nghiệm (Aghajanyan et al., *Intrinsic Dimensionality*, ACL 2021; Hu et al., *LoRA*, ICLR 2022) chỉ ra rằng khi thích nghi LLM đã tiền huấn luyện sang một tác vụ cụ thể, phổ giá trị kỳ dị của $\Delta W$ giảm cực nhanh (năng lượng tập trung ở vài trục chính đầu tiên, phần đuôi $\sigma_{17\dots 4096} \approx 0$), nên hạng $r = 16$ đã bao phủ phần lớn thông tin cập nhật.
   - **(b)** Phải tính **$B(A\mathbf{x})$**! Nếu tính $(BA)\mathbf{x}$, nhân $B \cdot A$ tốn $4096 \times 16 \times 4096 \approx 2.68 \times 10^8$ phép nhân. Nếu tính $\mathbf{h} = A\mathbf{x}$ (`16 × 4096 @ 4096 × 1` tốn $65.536$ phép nhân) rồi $B\mathbf{h}$ (tốn thêm $65.536$ phép nhân), tổng cộng chỉ tốn $131.072$ phép nhân — **nhanh hơn đúng $2.048$ lần**! *(Và khi triển khai cố định một adapter, ta có thể cộng gộp trước $W_{\text{merged}} = W_0 + BA$ một lần duy nhất lúc khởi động để độ trễ suy luận phụ thêm bằng $0$!)*.
2. **Phân tích hai lỗi chữa cháy `NaN`:**
   - **Lỗi 1 (`np.clip(grad, -1, 1)` theo từng tọa độ):** Bóp méo hướng vector Gradient về phía các đường chéo góc phần tư $[ \pm 1, \pm 1, \dots ]^\top$, làm mất tính chất hướng giảm dốc nhất. Phải dùng **Global $L_2$ Norm Clipping** (`torch.nn.utils.clip_grad_norm_`) nhân toàn bộ vector với cùng hệ số vô hướng $\frac{c}{\lVert \mathbf{g} \rVert_2}$.
   - **Lỗi 2 (`-torch.log(F.softmax(logits))`):** Phép `softmax` làm mất thông tin các logit âm sâu thành số `0.0` (underflow ở `float16/bfloat16` xảy ra chỉ từ logit $\approx -15 \dots -90$!), kéo theo `log(0.0) = -inf` và đạo hàm `NaN`. Giải pháp chuẩn là truyền thẳng `logits` vào `F.cross_entropy(logits, targets)` (dùng nội bộ `Log-Sum-Exp`).
