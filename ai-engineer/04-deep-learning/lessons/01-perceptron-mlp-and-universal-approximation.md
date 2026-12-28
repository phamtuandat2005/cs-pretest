# Bài 01. Perceptron, Mạng Nơ-ron Đa tầng (MLP) và Định lý Xấp xỉ Phổ quát

> **Một câu tóm tắt cốt lõi:** Một nơ-ron đơn lẻ chỉ có thể vẽ một nhát cắt thẳng duy nhất; phép màu của Học sâu (*Deep Learning*) xuất hiện khi ta xếp chồng nhiều lớp tuyến tính **xen kẽ các hàm kích hoạt phi tuyến**, biến không gian đầu vào rối rắm thành không gian đặc trưng mới nơi các lớp dữ liệu tách bạch tuyến tính hoàn toàn!

- **Mục tiêu học tập (Learning Objectives):**
  - Hiểu nguồn gốc, thuật toán cập nhật và giới hạn bất khả thi tuyến tính (**bài toán XOR**) của **Perceptron (Rosenblatt, 1958)**.
  - Tự chứng minh bằng đại số tuyến tính vì sao **100 lớp tuyến tính chồng lên nhau không có hàm kích hoạt phi tuyến** vẫn suy biến về đúng **1 phép nhân ma trận duy nhất**.
  - Nắm vững kiến trúc **Multi-Layer Perceptron (MLP)**, quy tắc theo dõi kích thước tensor `(B, D_in) -> (B, H) -> (B, C)`, đếm chính xác số tham số (*parameter count*) và trực giác của **Định lý Xấp xỉ Phổ quát (*Universal Approximation Theorem*)**.
- **Kiến thức tiên quyết (Prerequisites):** [Module 02 – Bài 02 (Nhân ma trận & Broadcasting)](../../02-mathematics-for-ml/lessons/02-matrices-tensors-multiplication-and-memory-layout.md), [Module 03 – Bài 02 (Logistic Regression)](../../03-advanced-machine-learning/lessons/02-linear-and-logistic-regression-with-regularization-from-scratch.md).
- **Thời lượng tự học ước tính:** ~70 phút.

---

## 1. Đặt vấn đề thực tế (Problem Statement)

Ở Module 03, bạn đã thấy **Hồi quy Logistic** và **Linear SVM** chỉ vẽ được một siêu phẳng thẳng $\mathbf{w}^\top \mathbf{x} + b = 0$ trong không gian đặc trưng gốc $\mathbf{x}$. Muốn giải các bài toán phi tuyến như phân biệt hai vòng tròn đồng tâm hay nhận diện chữ số viết tay từ $784$ pixel, bạn phải **ngồi tự chế đặc trưng thủ công** ($x_1^2, x_2^2, x_1 x_2, \dots$) — cách làm này sụp đổ hoàn toàn trên ảnh màu $224 \times 224 \times 3$ (`150.528` chiều!) hay câu văn tiếng Việt.

Câu hỏi lịch sử: *Liệu ta có thể ghép nhiều nơ-ron đơn giản thành một mạng để máy **tự động học ra các đặc trưng trung gian hữu ích** mà không cần con người thiết kế tay từng công thức $x_1 x_2$?* Đó chính là bước nhảy vọt từ Machine Learning cổ điển sang **Deep Learning**.

---

## 2. Trực giác & Mô hình Tư duy: "Gấp Tờ Giấy" Không Gian

1. **Perceptron chỉ cắt thẳng:** Trên mặt phẳng 2D của phép toán logic **`XOR`**:
   - Hai điểm $(0, 0)$ và $(1, 1)$ mang nhãn `0`.
   - Hai điểm $(0, 1)$ và $(1, 0)$ mang nhãn `1`.
   Hãy thử cầm một cây thước thẳng: không tồn tại bất kỳ cách đặt thước nào tách nổi hai cặp đường chéo này! (Minsky & Papert, 1969 chứng minh rõ giới hạn này).
2. **Mạng MLP 2 tầng "biến dạng" không gian:** Hãy tưởng tượng **lớp ẩn (Hidden Layer)** vẽ ra **hai** đường thẳng phụ:
   - Nơ-ron ẩn 1 ($h_1$): phát hiện điều kiện *"$x_1 \text{ OR } x_2$"*.
   - Nơ-ron ẩn 2 ($h_2$): phát hiện điều kiện *"$x_1 \text{ AND } x_2$"*.
   Dưới hệ tọa độ mới $(h_1, h_2)$:
   - $(0, 0) \mapsto (0, 0)$ (nhãn `0`),
   - $(1, 1) \mapsto (1, 1)$ (nhãn `0`),
   - **Cả hai điểm nhãn `1`** $(0, 1)$ và $(1, 0)$ đều **gập chồng khít lên cùng một vị trí $(1, 0)$**!
   Lúc này tầng đầu ra chỉ cần đúng **1 nhát cắt thẳng** $h_1 - h_2 \ge 0.5$ là giải quyết trọn vẹn bài toán `XOR` với độ chính xác `100%`!

```mermaid
flowchart LR
    subgraph Input["Lớp Đầu vào (B, 2)"]
        X1["x_1"]
        X2["x_2"]
    end
    subgraph Hidden["Lớp Ẩn Phi tuyến (B, 2): H = ReLU(X W_1 + b_1)"]
        H1["h_1 = OR(x_1, x_2)<br/>= ReLU(x_1 + x_2)"]
        H2["h_2 = AND(x_1, x_2)<br/>= ReLU(x_1 + x_2 - 1)"]
    end
    subgraph Output["Lớp Đầu ra (B, 1): y_hat = step(h_1 - h_2 - 0.5)"]
        Y["XOR(x_1, x_2) = h_1 - h_2"]
    end
    X1 & X2 --> H1 & H2 --> Y
```

---

## 3. Nền tảng Toán học & Chứng minh Hai Sự thật Cốt lõi

### 3.1. Vì sao Chồng Nhiều Lớp Mà Thiếu Hàm Phi tuyến Là Vô ích?
Giả sử bạn xây một mạng "sâu" gồm 3 lớp tuyến tính thuần túy không có hàm kích hoạt $\phi(\cdot)$ ở giữa:
$$\mathbf{h}_1 = W_1 \mathbf{x} + \mathbf{b}_1, \qquad \mathbf{h}_2 = W_2 \mathbf{h}_1 + \mathbf{b}_2, \qquad \hat{\mathbf{y}} = W_3 \mathbf{h}_2 + \mathbf{b}_3$$
Thế ngược từ dưới lên:
$$\hat{\mathbf{y}} = W_3\big(W_2(W_1 \mathbf{x} + \mathbf{b}_1) + \mathbf{b}_2\big) + \mathbf{b}_3 = \underbrace{(W_3 W_2 W_1)}_{W_{\text{eff}}} \mathbf{x} + \underbrace{(W_3 W_2 \mathbf{b}_1 + W_3 \mathbf{b}_2 + \mathbf{b}_3)}_{\mathbf{b}_{\text{eff}}}$$
Mọi mạng 100 lớp tuyến tính **chỉ có đúng sức mạnh biểu diễn tương đương 1 lớp tuyến tính duy nhất**! Hàm kích hoạt phi tuyến $\phi(\cdot)$ (như `ReLU`, `GELU`, `Tanh`) chính là thứ phá vỡ phép gộp ma trận này, cho phép mạng bẻ cong không gian qua từng tầng.

### 3.2. Phương trình Lan truyền Xuôi Theo Lô (*Batched Forward Pass*) & Đếm Tham số
Cho một lô dữ liệu $X \in \mathbb{R}^{B \times D_{\text{in}}}$ ($B$ mẫu cùng lúc). Một mạng MLP $L$ tầng được định nghĩa tuần tự (quy ước $H^{(0)} = X$):

$$Z^{(\ell)} = H^{(\ell-1)} W^{(\ell)} + \mathbf{b}^{(\ell)}, \qquad H^{(\ell)} = \phi\big(Z^{(\ell)}\big) \quad (\ell = 1, \dots, L-1)$$

trong đó:
- $W^{(\ell)} \in \mathbb{R}^{D_{\ell-1} \times D_\ell}$ (**ma trận trọng số**), $\mathbf{b}^{(\ell)} \in \mathbb{R}^{D_\ell}$ (**vector độ chệch**, tự động broadcast thành `(B, D_l)`), $Z^{(\ell)}$ (**tiền kích hoạt — *pre-activation***), $H^{(\ell)}$ (**hậu kích hoạt — *activation***) đều có `shape = (B, D_l)`.
- **Tổng số tham số học được (*trainable parameters*) của lớp tuyến tính thứ $\ell$:**
  $$P_\ell = D_{\ell-1} \times D_\ell + D_\ell = (D_{\ell-1} + 1) D_\ell$$
  *(Ví dụ: lớp `784 -> 256` có `784 × 256 + 256 = 200.960` tham số `float32`, chiếm `~785 KiB` bộ nhớ trọng số tĩnh)*.

### 3.3. Chứng minh Định tính Tính Bất khả thi của XOR & Định lý Xấp xỉ Phổ quát
1. **Chứng minh 1 Perceptron không giải nổi XOR:** Giả sử tồn tại $w_1, w_2, b$ sao cho $y = \mathbf{1}[w_1 x_1 + w_2 x_2 + b \ge 0]$ khớp cả 4 điểm XOR:
   - $(0, 0) \to 0 \implies b < 0$.
   - $(0, 1) \to 1 \implies w_2 + b \ge 0$.
   - $(1, 0) \to 1 \implies w_1 + b \ge 0$.
   Cộng bất đẳng thức 2 và 3: $w_1 + w_2 + 2b \ge 0$. Kết hợp với $b < 0$ (tức $-b > 0$) suy ra **$w_1 + w_2 + b > 0$**, mâu thuẫn trực tiếp với yêu cầu điểm $(1, 1) \to 0$ đòi hỏi $w_1 + w_2 + b < 0$!
2. **Định lý Xấp xỉ Phổ quát (*Universal Approximation Theorem* — Cybenko 1989; Hornik 1991):** Một mạng MLP chỉ cần **1 lớp ẩn đủ rộng** (với hàm kích hoạt phi tuyến không đa thức như Sigmoid, Tanh, ReLU) có thể xấp xỉ **mọi hàm liên tục** $f: K \subset \mathbb{R}^d \to \mathbb{R}^m$ trên tập compact $K$ với sai số tùy ý $\epsilon > 0$.
   - *Lưu ý học thuật quan trọng:* Định lý này chỉ bảo chứng **tính tồn tại** (*existence*), **không** bảo đảm số nơ-ron hữu hạn thực tế (mạng 1 lớp rộng có thể cần $O(2^d)$ nơ-ron!) và **không** bảo đảm Gradient Descent sẽ tìm được bộ trọng số đó! Trong thực tế, **chiều sâu (Deep)** giúp biểu diễn hàm phân cấp hiệu quả hơn cấp số mũ so với mạng nông siêu rộng.

### 3.4. Ví dụ Tính tay MLP Giải XOR với Trọng số Cụ thể
Chọn lớp ẩn `ReLU(z) = max(0, z)` với $W_1 = \begin{bmatrix} 1 & 1 \\ 1 & 1 \end{bmatrix}, \mathbf{b}_1 = [0, -1]^\top$ và lớp ra $W_2 = \begin{bmatrix} 1 \\ -2 \end{bmatrix}, b_2 = 0$:

| Đầu vào $(x_1, x_2)$ | $z_1 = x_1 + x_2$ | $h_1 = \text{ReLU}(z_1)$ | $z_2 = x_1 + x_2 - 1$ | $h_2 = \text{ReLU}(z_2)$ | Đầu ra $\hat{y} = h_1 - 2 h_2$ | Nhãn `XOR` |
|---|---|---|---|---|---|---|
| `(0, 0)` | `0` | `0` | `-1` | `0` | `0 - 2(0) = 0` | **`0`** ✅ |
| `(0, 1)` | `1` | `1` | `0` | `0` | `1 - 2(0) = 1` | **`1`** ✅ |
| `(1, 0)` | `1` | `1` | `0` | `0` | `1 - 2(0) = 1` | **`1`** ✅ |
| `(1, 1)` | `2` | `2` | `1` | `1` | `2 - 2(1) = 0` | **`0`** ✅ |

---

## 4. Triển khai Từ Đầu: Perceptron Learning Algorithm & Batched MLP

```python
from __future__ import annotations
import numpy as np


def perceptron_fit_predict(X: np.ndarray, y_pm1: np.ndarray, max_epochs: int = 50) -> tuple[np.ndarray, float, int]:
    """Thuật toán Rosenblatt Perceptron (1958) trên nhãn {-1, +1}. Trả về (w, b, số_lỗi_epoch_cuối)."""
    n_samples, n_features = X.shape
    w = np.zeros(n_features, dtype=np.float64)
    b = 0.0
    errors = 0
    for _ in range(max_epochs):
        errors = 0
        for i in range(n_samples):
            if y_pm1[i] * (float(np.dot(w, X[i])) + b) <= 0.0:
                w += y_pm1[i] * X[i]
                b += y_pm1[i]
                errors += 1
        if errors == 0:
            break
    return w, b, errors


def mlp_forward_batched(
    X: np.ndarray,
    weights: list[np.ndarray],
    biases: list[np.ndarray],
    use_relu: bool = True,
) -> tuple[np.ndarray, int]:
    """Lan truyền xuôi MLP theo lô (B, D_in) -> (B, C). Trả về (logits, tổng_số_tham_số)."""
    h = np.asarray(X, dtype=np.float64)
    total_params = 0
    last_idx = len(weights) - 1

    for idx, (W, b) in enumerate(zip(weights, biases)):
        assert h.shape[1] == W.shape[0], f"Không khớp chiều lớp {idx}: {h.shape} vs {W.shape}"
        assert b.shape == (W.shape[1],)
        total_params += W.size + b.size
        z = h @ W + b
        if idx < last_idx and use_relu:
            h = np.maximum(0.0, z)
        else:
            h = z
    return h, total_params


if __name__ == "__main__":
    # 1. Cổng OR tách tuyến tính -> Perceptron hội tụ về 0 lỗi!
    X_logic = np.array([[0.0, 0.0], [0.0, 1.0], [1.0, 0.0], [1.0, 1.0]])
    y_or = np.array([-1.0, 1.0, 1.0, 1.0])
    _, _, err_or = perceptron_fit_predict(X_logic, y_or)
    assert err_or == 0

    # 2. Cổng XOR KHÔNG tách tuyến tính -> Perceptron không bao giờ về 0 lỗi dù chạy 100 epochs!
    y_xor_pm1 = np.array([-1.0, 1.0, 1.0, -1.0])
    _, _, err_xor = perceptron_fit_predict(X_logic, y_xor_pm1, max_epochs=100)
    assert err_xor > 0

    # 3. Kiểm chứng ví dụ tính tay MLP 2 -> 2 -> 1 giải XOR chính xác 100%!
    W1 = np.array([[1.0, 1.0], [1.0, 1.0]])
    b1 = np.array([0.0, -1.0])
    W2 = np.array([[1.0], [-2.0]])
    b2 = np.array([0.0])
    out_xor, n_params = mlp_forward_batched(X_logic, [W1, W2], [b1, b2], use_relu=True)
    assert np.allclose(out_xor.reshape(-1), [0.0, 1.0, 1.0, 0.0])
    assert n_params == 9  # (2*2 + 2) + (2*1 + 1) = 9 tham số

    # 4. Kiểm chứng 3 lớp tuyến tính không kích hoạt suy biến hoàn toàn về 1 ma trận W_eff duy nhất!
    rng = np.random.default_rng(1)
    X_rand = rng.normal(size=(16, 8))
    Ws = [rng.normal(size=(8, 12)), rng.normal(size=(12, 6)), rng.normal(size=(6, 4))]
    bs = [rng.normal(size=(12,)), rng.normal(size=(6,)), rng.normal(size=(4,))]
    out_linear_deep, _ = mlp_forward_batched(X_rand, Ws, bs, use_relu=False)
    W_eff = Ws[0] @ Ws[1] @ Ws[2]
    b_eff = (bs[0] @ Ws[1] @ Ws[2]) + (bs[1] @ Ws[2]) + bs[2]
    assert np.allclose(out_linear_deep, X_rand @ W_eff + b_eff, atol=1e-12)
    print("Lesson 01 Perceptron & MLP verification passed! Params(XOR)=", n_params, "Perceptron XOR errors=", err_xor)
```

---

## 5. Các lỗi thường gặp & Bài tập

1. **Nhầm thứ tự nhân `W @ x` (toán học vector cột) vs `X @ W` (code batched theo hàng):** Trong sách giáo trình toán, một mẫu $\mathbf{x}$ thường là vector cột `(D_in, 1)` nên viết $W\mathbf{x}$ với $W$ shape `(D_out, D_in)`. Trong NumPy / PyTorch, lô dữ liệu `X` xếp mỗi mẫu trên **1 hàng** `(B, D_in)`, nên code viết **`X @ W`** (`W` shape `(D_in, D_out)` — chú ý `nn.Linear(D_in, D_out)` trong PyTorch lại lưu `.weight` shape `(D_out, D_in)` và tự chuyển vị `X @ weight.T`!).
2. **Đặt hàm kích hoạt `ReLU` ngay cả ở lớp đầu ra cuối cùng của bài toán hồi quy / logits:** Nếu bọc `ReLU` lên `logits` trước `CrossEntropyLoss` hoặc đầu ra hồi quy có nhãn âm, bạn khóa cứng mọi giá trị âm về `0` khiến mạng không bao giờ học được phần âm!

- Làm **Bài 4.1** (đếm tham số & bộ nhớ VRAM MLP) tại [exercises/module-04-exercises.md](../exercises/module-04-exercises.md).

---
⬅️ [Mục lục Module 04](../README.md) · ➡️ [Bài 02 – Hàm Kích hoạt & Hàm Mất mát](02-activation-functions-and-loss-functions.md)
