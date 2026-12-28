# Lời giải Chi tiết & Phân tích Phương án Nhiễu — Module 04: Nền tảng Học Sâu

> **Lưu ý sư phạm:** Đáp án phần lập trình (Bài 4.6) đã được thực thi kiểm chứng thực tế (`RC=0`) trên Python 3.13 + NumPy 2.5.

⬅️ [Quay lại Đề bài Tập (`exercises/`)](../exercises/module-04-exercises.md) · 🏠 [Mục lục Module 04](../README.md)

---

## Phần A — Lời giải Tính tay & Suy dẫn Toán học

### Lời giải Bài 4.1 (Đếm Tham số & Bộ nhớ AdamW)
1. **Số tham số từng tầng:**
   - `Linear(784, 512)`: $784 \times 512 + 512 = 401.408 + 512 = \mathbf{401.920}$.
   - `LayerNorm(512)`: $512 (\gamma) + 512 (\beta) = \mathbf{1.024}$.
   - `Linear(512, 256)`: $512 \times 256 + 256 = 131.072 + 256 = \mathbf{131.328}$.
   - `Linear(256, 10)`: $256 \times 10 + 10 = 2.560 + 10 = \mathbf{2.570}$.
   - **Tổng cộng:** $401.920 + 1.024 + 131.328 + 2.570 = \mathbf{536.842}$ tham số.
2. **Bộ nhớ AdamW FP32 (`params + grads + m + v = 4 × 4 B = 16 B/tham số`):**
   $$536.842 \times 16\text{ B} = 8.589.472\text{ B} = \frac{8.589.472}{2^{20}}\text{ MiB} \approx \mathbf{8.19\text{ MiB}}$$

### Lời giải Bài 4.2 (Đạo hàm `SiLU` & `Label Smoothing`)
1. Áp dụng quy tắc đạo hàm tích $(u v)' = u' v + u v'$ với $u = z, v = \sigma(z)$:
   $$\operatorname{SiLU}'(z) = 1 \cdot \sigma(z) + z \cdot \sigma(z)(1 - \sigma(z)) = \sigma(z)\big(1 + z(1 - \sigma(z))\big)$$
   Tại $z = 0$: $\sigma(0) = 0.5 \implies \operatorname{SiLU}'(0) = \mathbf{0.5}$.
2. Với $C = 5, \epsilon = 0.15$, phân phối đều nền là $\frac{0.15}{5} = 0.03$, lớp đúng nhận thêm $1 - 0.15 = 0.85 \implies$ Vector nhãn làm trơn:
   $$\tilde{\mathbf{y}} = \mathbf{[0.03,\; 0.03,\; 0.88,\; 0.03,\; 0.03]}$$ *(tổng đúng bằng `1.00`)*.

### Lời giải Bài 4.3 (Backprop Dạng Ma trận $B = 2$)
- $Y = XW = \begin{bmatrix} 2(1)+(-1)(-1) & 2(2)+(-1)(0) \\ 0(1)+3(-1) & 0(2)+3(0) \end{bmatrix} = \mathbf{\begin{bmatrix} 3 & 4 \\ -3 & 0 \end{bmatrix}}$.
- $H = \text{ReLU}(Y) = \mathbf{\begin{bmatrix} 3 & 4 \\ 0 & 0 \end{bmatrix}}$ (mặt nạ `mask` là `[[1, 1], [0, 0]]` vì `-3 < 0` và `0` không `> 0`).
- $G_Y = G_H \odot \text{mask} = \mathbf{\begin{bmatrix} 1 & -2 \\ 0 & 0 \end{bmatrix}}$.
- $\frac{\partial \mathcal{L}}{\partial W} = X^\top G_Y = \begin{bmatrix} 2 & 0 \\ -1 & 3 \end{bmatrix}\begin{bmatrix} 1 & -2 \\ 0 & 0 \end{bmatrix} = \mathbf{\begin{bmatrix} 2 & -4 \\ -1 & 2 \end{bmatrix}}$.
- $\frac{\partial \mathcal{L}}{\partial \mathbf{b}} = \operatorname{sum}(G_Y, \text{axis}=0) = \mathbf{[1,\; -2]}$.
- $\frac{\partial \mathcal{L}}{\partial X} = G_Y W^\top = \begin{bmatrix} 1 & -2 \\ 0 & 0 \end{bmatrix}\begin{bmatrix} 1 & -1 \\ 2 & 0 \end{bmatrix} = \mathbf{\begin{bmatrix} -3 & -1 \\ 0 & 0 \end{bmatrix}}$.

### Lời giải Bài 4.4 (Khởi tạo He vs Xavier & Bước đầu AdamW)
1. Cho `Linear(1024, 256)` dùng `ReLU`:
   - **He/Kaiming:** $\sigma_{\text{He}} = \sqrt{\frac{2}{1024}} = \frac{\sqrt{2}}{32} \approx \mathbf{0.0442}$.
   - **Xavier/Glorot:** $\sigma_{\text{Xavier}} = \sqrt{\frac{2}{1024 + 256}} = \sqrt{\frac{2}{1280}} \approx \mathbf{0.0395}$ (nhỏ hơn He vì chưa bù hệ số $\frac{1}{2}$ do ReLU cắt bỏ miền âm).
2. **Bước $t = 1$ của AdamW** ($w_0 = 5.0, g_1 = -4.0, \eta = 0.01, \lambda = 0.1$):
   - Decoupled Weight Decay: $w_{\text{decayed}} = 5.0 \times (1 - 0.01 \times 0.1) = 5.0 \times 0.999 = \mathbf{4.995}$.
   - $m_1 = 0.1 \times (-4.0) = -0.4 \implies \hat{m}_1 = \frac{-0.4}{1 - 0.9} = -4.0$.
   - $v_1 = 0.001 \times (-4.0)^2 = 0.016 \implies \hat{v}_1 = \frac{0.016}{1 - 0.999} = 16.0 \implies \sqrt{\hat{v}_1} = 4.0$.
   - Bước cập nhật: $w_1 = 4.995 - 0.01 \times \frac{-4.0}{4.0} = 4.995 + 0.01 = \mathbf{5.005}$.

---

## Phần B — Chẩn đoán Lỗi & Reference Solutions

### Lời giải Bài 4.5
1. **Quên `model.eval()` với `batch_size = 1`:**
   - **BatchNorm:** Vẫn ở chế độ `train()` nên tính phương sai trên đúng `1` ảnh duy nhất ($\operatorname{Var} = 0$ hoặc cực nhiễu!), phá hỏng hoàn toàn phân phối kích hoạt đã học!
   - **Dropout(0.5):** Vẫn ngẫu nhiên tắt 50% nơ-ron mỗi lần người dùng gửi ảnh, khiến cùng 1 bức ảnh gọi 2 lần ra 2 nhãn khác nhau!
2. **Overfit được 8 mẫu nhưng thất bại ở 50.000 mẫu với gradient tầng đầu `1e-7`:** Dấu hiệu điển hình của **Vanishing Gradient** (ví dụ dùng Sigmoid/Tanh quá sâu không có `LayerNorm/BatchNorm` và không có `Residual Connection`), hoặc thiếu `Regularization`/lỗi tốc độ học làm rơi vào vùng bão hòa rộng.

### Lời giải Bài 4.6 — Reference Solutions (Đã chạy kiểm chứng `RC=0`)

```python
from __future__ import annotations
import math
import numpy as np


def linear_backward_scratch(
    x: np.ndarray, W: np.ndarray, grad_out: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    grad_x = grad_out @ W.T
    grad_W = x.T @ grad_out
    grad_b = np.sum(grad_out, axis=0)
    return grad_x, grad_W, grad_b


def layer_norm_forward(
    x: np.ndarray, gamma: np.ndarray, beta: np.ndarray, eps: float = 1e-5
) -> np.ndarray:
    mean = np.mean(x, axis=-1, keepdims=True)
    var = np.var(x, axis=-1, ddof=0, keepdims=True)
    x_hat = (x - mean) / np.sqrt(var + eps)
    return x_hat * gamma + beta


def bce_with_logits_stable(logits: np.ndarray, targets: np.ndarray) -> float:
    z = np.asarray(logits, dtype=np.float64)
    y = np.asarray(targets, dtype=np.float64)
    return float(np.mean(np.maximum(z, 0.0) - z * y + np.log1p(np.exp(-np.abs(z)))))


def estimate_adamw_training_bytes_mib(num_params: int, bytes_per_param: int = 4) -> float:
    total_bytes = num_params * 4 * bytes_per_param
    return total_bytes / float(2 ** 20)


def run_automated_tests() -> None:
    X = np.array([[2.0, -1.0], [0.0, 3.0]])
    W = np.array([[1.0, 2.0], [-1.0, 0.0]])
    G_Y = np.array([[1.0, 0.0], [3.0, 4.0]])
    G_Y_masked = G_Y * ((X @ W) > 0.0)
    dX, dW, db = linear_backward_scratch(X, W, G_Y_masked)
    assert np.allclose(dW, [[2.0, 0.0], [-1.0, 0.0]])
    assert np.allclose(db, [1.0, 0.0])
    assert np.allclose(dX, [[1.0, -1.0], [0.0, 0.0]])

    x_ln = np.array([[1.0, 2.0, 3.0, 4.0], [10.0, 10.0, 20.0, 20.0]])
    y_ln = layer_norm_forward(x_ln, np.ones(4), np.zeros(4), eps=1e-12)
    assert np.allclose(np.mean(y_ln, axis=-1), [0.0, 0.0], atol=1e-12)
    assert np.allclose(np.var(y_ln, axis=-1, ddof=0), [1.0, 1.0], atol=1e-9)

    assert abs(bce_with_logits_stable(np.array([1000.0, -1000.0]), np.array([1.0, 0.0]))) < 1e-12
    assert math.isclose(bce_with_logits_stable(np.array([0.0]), np.array([1.0])), math.log(2.0), rel_tol=1e-12)
    assert math.isclose(estimate_adamw_training_bytes_mib(2 ** 20, bytes_per_param=4), 16.0, rel_tol=1e-12)
    print("ALL MODULE 04 AUTOMATED TESTS PASSED!")


if __name__ == "__main__":
    run_automated_tests()
```

---

## Phần C — Giải thích Trắc nghiệm & Đáp án Phỏng vấn

- **Câu 1 — Đáp án đúng: B.** `BatchNorm` phụ thuộc thống kê dọc chiều `B` (bất ổn khi batch nhỏ hoặc nhiều padding); `LayerNorm/RMSNorm` tính trên trục cuối `D` của từng token độc lập. (**A** sai vì BatchNorm vẫn có $\gamma, \beta$; **C** sai vì LayerNorm có trung bình 0 nên có giá trị âm; **D** sai).
- **Câu 2 — Đáp án đúng: A.** $\mathbb{E}[v_1] = (1 - \beta_2)\mathbb{E}[g^2] = 0.001\,\mathbb{E}[g^2]$, nên thiếu chia $(1 - 0.999^1)$ làm mẫu số $\sqrt{v_1}$ nhỏ đi $\sqrt{1000}\approx 31.6$ lần so với thực tế! (**B, C, D** đều trái toán học).
- **Câu 3 — Đáp án đúng: C.** Để $\mathbb{E}[\alpha m_i h_i] = h_i$ với $P(m_i = 1) = 1 - p = 0.6$, phải chọn $\alpha = \frac{1}{0.6} \approx 1.6667$. (**A, B, D** làm lệch kỳ vọng kích hoạt).

### Đáp án Phỏng vấn
1. **AdamW vs Adam + $L_2$:** Trong Adam + $L_2$, lực kéo co trọng số $\lambda w$ bị trộn vào $g_t$ rồi chia cho $\sqrt{\hat{v}_t}$, khiến các trọng số có gradient lớn lại nhận hiệu lực regularization yếu hơn. AdamW tách hẳn bước $w \leftarrow (1 - \eta\lambda)w$, áp lực kéo tỷ lệ đều và độc lập với lịch sử độ lớn gradient, đồng thời giúp tinh chỉnh `lr` và `weight_decay` tách bạch hơn.
2. **Vì sao LLM `7B` không thể Full Fine-Tune bằng AdamW FP32 trên 1 GPU `24 GiB`?** Riêng 4 mảng tĩnh (`params` + `grads` + `m` + `v`) ở FP32 (`4 B/số` $\implies$ `16 B/tham số`) đã chiếm **$7 \times 10^9 \times 16\text{ B} = 112\text{ GB} \approx \mathbf{104.3\text{ GiB}}$** — gấp hơn **4.3 lần** toàn bộ `24 GiB VRAM` ngay cả trước khi nạp 1 byte dữ liệu hay activation! (Giải pháp: dùng **LoRA / QLoRA** ở Module 08 hoặc `8-bit AdamW` + `FSDP/ZeRO`!).
