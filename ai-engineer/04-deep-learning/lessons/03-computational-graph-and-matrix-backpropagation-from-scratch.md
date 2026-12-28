# Bài 03. Đồ thị Tính toán & Lan truyền ngược Dạng Ma trận từ Đầu (NumPy Mini-Framework)

> **Một câu tóm tắt cốt lõi:** Mọi framework Học sâu (PyTorch, JAX, TensorFlow) đều xây dựng trên một quy ước duy nhất: mỗi lớp (*Layer*) chỉ cần biết **làm đúng 2 việc cục bộ** — nhận đầu vào tính đầu ra (`forward`, lưu lại trạng thái cần thiết vào cache) và nhận đạo hàm từ trên chảy xuống $\frac{\partial \mathcal{L}}{\partial Y}$ để chia lại đạo hàm cho tham số $(\frac{\partial \mathcal{L}}{\partial W}, \frac{\partial \mathcal{L}}{\partial \mathbf{b}})$ và truyền ngược xuống tầng dưới $\frac{\partial \mathcal{L}}{\partial X}$ (`backward`).

- **Mục tiêu học tập (Learning Objectives):**
  - Hiểu cách mỗi nút trong **Đồ thị Tính toán (*Computational Graph*)** áp dụng quy tắc **Đạo hàm cục bộ $\times$ Đạo hàm thượng nguồn (*Upstream Gradient*)** và giải thích được vì sao phải **cộng dồn gradient** tại nút rẽ nhánh (*fan-out*).
  - Tự suy dẫn không cần nhớ vẹt 3 phương trình **Matrix Backprop** của lớp `Linear` ($Y = XW + \mathbf{b}$) chỉ bằng quy tắc khớp chiều **`shape matching`**!
  - Tự xây dựng từ con số 0 một **Mini Deep Learning Framework bằng thuần NumPy** (`Linear`, `ReLU`, `GELU`, `Sequential`, `SoftmaxCrossEntropyLoss`), kiểm chứng `gradient_check < 1e-8` và huấn luyện mạng giải thành công bài toán **Xoắn ốc 3 lớp phi tuyến (*3-Class Spiral*)** đạt `>95%` độ chính xác!
- **Kiến thức tiên quyết (Prerequisites):** [Bài 01 – MLP](01-perceptron-mlp-and-universal-approximation.md), [Bài 02 – Activations & Losses](02-activation-functions-and-loss-functions.md), [Module 02 – Bài 04 (Chain Rule & VJP)](../../02-mathematics-for-ml/lessons/04-calculus-partial-derivatives-chain-rule-jacobian-and-hessian.md).
- **Thời lượng tự học ước tính:** ~95 phút.

---

## 1. Đặt vấn đề thực tế (Problem Statement)

Ở Module 02 Bài 04, ta đã lan truyền ngược qua **1 nơ-ron vô hướng đơn lẻ**. Nhưng một mô hình Deep Learning thực tế xử lý theo lô $B = 64$ mẫu qua hàng chục ma trận trọng số `W_1 (784, 512)`, `W_2 (512, 256)`, `W_3 (256, 10)`.
- Làm sao viết mã `backward` ngắn gọn, chạy tốc độ cao bằng phép nhân ma trận BLAS mà **không sai một dấu chuyển vị `.T` nào**?
- Tại sao **bộ nhớ VRAM khi huấn luyện (*Training*) lại gấp 3–5 lần so với khi dự đoán (*Inference*)**? (Bởi mọi đối tượng `cache` mà `forward` phải giữ lại trong RAM để chờ `backward` dùng tới!).

---

## 2. Suy dẫn Ba Phương trình Backprop của Lớp `Linear` (`Y = X @ W + b`)

Cho đầu vào $X \in \mathbb{R}^{B \times D_{\text{in}}}$, trọng số $W \in \mathbb{R}^{D_{\text{in}} \times D_{\text{out}}}$, độ chệch $\mathbf{b} \in \mathbb{R}^{D_{\text{out}}}$ và đầu ra $Y = XW + \mathbf{1}_B \mathbf{b}^\top \in \mathbb{R}^{B \times D_{\text{out}}}$.
Giả sử từ tầng trên đã truyền xuống ma trận đạo hàm thượng nguồn $G_Y = \frac{\partial \mathcal{L}}{\partial Y} \in \mathbb{R}^{B \times D_{\text{out}}}$ (tức $(G_Y)_{ij} = \frac{\partial \mathcal{L}}{\partial Y_{ij}}$).

Áp dụng quy tắc dây chuyền cho từng phần tử rồi gom lại thành ma trận (luôn nhớ định lý vàng: **Gradient $\frac{\partial \mathcal{L}}{\partial A}$ luôn có cùng `shape` chính xác với chính tensor $A$!**):

1. **Đạo hàm theo trọng số $W$ (`shape = (D_in, D_out)`):**
   Vì $Y_{bj} = \sum_{i} X_{bi} W_{ij} + b_j$, chỉ có cột $j$ của $Y$ phụ thuộc $W_{ij}$:
   $$\frac{\partial \mathcal{L}}{\partial W_{ij}} = \sum_{b=1}^{B} \frac{\partial \mathcal{L}}{\partial Y_{bj}} X_{bi} = \big(X^\top G_Y\big)_{ij} \implies \mathbf{\frac{\partial \mathcal{L}}{\partial W} = X^\top G_Y}$$
   *Kiểm tra chiều:* `(D_in, B) @ (B, D_out) = (D_in, D_out) == W.shape` ✅!
2. **Đạo hàm theo đầu vào $X$ (`shape = (B, D_in)` — để đẩy tiếp xuống tầng dưới!):**
   $$\frac{\partial \mathcal{L}}{\partial X_{bi}} = \sum_{j=1}^{D_{\text{out}}} \frac{\partial \mathcal{L}}{\partial Y_{bj}} W_{ij} = \big(G_Y W^\top\big)_{bi} \implies \mathbf{\frac{\partial \mathcal{L}}{\partial X} = G_Y W^\top}$$
   *Kiểm tra chiều:* `(B, D_out) @ (D_out, D_in) = (B, D_in) == X.shape` ✅!
3. **Đạo hàm theo độ chệch $\mathbf{b}$ (`shape = (D_out,)` — đảo ngược phép Broadcasting!):**
   Vì $\mathbf{b}$ được cộng lặp lại (rẽ nhánh) vào cả $B$ hàng của lô, theo quy tắc rẽ nhánh đa biến ta **cộng dồn đạo hàm theo trục `axis=0` (trục batch)**:
   $$\frac{\partial \mathcal{L}}{\partial b_j} = \sum_{b=1}^{B} \frac{\partial \mathcal{L}}{\partial Y_{bj}} \implies \mathbf{\frac{\partial \mathcal{L}}{\partial \mathbf{b}} = \sum_{b=1}^{B} (G_Y)_{b, :} = \text{np.sum}(G_Y, \text{axis}=0)}$$
   *Kiểm tra chiều:* `(D_out,) == b.shape` ✅!

```mermaid
flowchart LR
    subgraph Fwd["Forward Pass (Lưu cache_X và cache_mask vào RAM/VRAM!)"]
        X["X (B, D_in)"] --> L1["Linear: Y = X @ W + b<br/>(Lưu X!)"]
        L1 --> A1["ReLU: H = max(0, Y)<br/>(Lưu mask Y > 0!)"]
        A1 --> CE["Softmax + CE Loss<br/>(Lưu probs p!)"]
    end
    subgraph Bwd["Backward Pass (Đọc ngược từ cache!)"]
        dL["G_Y = (p - y_oh) / B"] --> dA["dY = G_H * mask"]
        dA --> dW["dW = X.T @ dY<br/>db = sum(dY, axis=0)<br/>dX = dY @ W.T"]
    end
```

---

## 3. Ví dụ Tính tay Từng bước (Batch $B = 2$)

Cho lô 2 mẫu $X = \begin{bmatrix} 1 & 2 \\ 3 & 0 \end{bmatrix}$ `(2, 2)`, trọng số $W = \begin{bmatrix} 0.5 & -1.0 \\ 1.0 & 2.0 \end{bmatrix}$ `(2, 2)`, $\mathbf{b} = [0, 0]^\top$.
- **Forward:**
  $$Y = XW = \begin{bmatrix} 1(0.5)+2(1.0) & 1(-1)+2(2) \\ 3(0.5)+0(1.0) & 3(-1)+0(2) \end{bmatrix} = \begin{bmatrix} 2.5 & 3.0 \\ 1.5 & -3.0 \end{bmatrix}$$
  Đi qua `ReLU`: $H = \max(0, Y) = \begin{bmatrix} 2.5 & 3.0 \\ 1.5 & \mathbf{0.0} \end{bmatrix}$ *(chú ý mặt nạ `mask` tại vị trí `(1, 1)` bằng **`0`** vì `-3.0 < 0`!)*.
- **Backward (giả sử từ trên chảy xuống $G_H = \begin{bmatrix} 1 & 2 \\ -1 & 5 \end{bmatrix}$):**
  1. Đi qua `ReLU`: nhân từng phần tử với `mask` (`[[1,1],[1,0]]`): $G_Y = \begin{bmatrix} 1 & 2 \\ -1 & \mathbf{0} \end{bmatrix}$ *(số `5` bị cổng ReLU chặn chết thành `0`!)*.
  2. Tính `dW = X.T @ G_Y`:
     $$G_W = \begin{bmatrix} 1 & 3 \\ 2 & 0 \end{bmatrix}\begin{bmatrix} 1 & 2 \\ -1 & 0 \end{bmatrix} = \mathbf{\begin{bmatrix} -2 & 2 \\ 2 & 4 \end{bmatrix}}$$
  3. Tính `db = sum(G_Y, axis=0)`: $G_{\mathbf{b}} = [1 + (-1),\; 2 + 0] = \mathbf{[0,\; 2]}$.
  4. Tính `dX = G_Y @ W.T`:
     $$G_X = \begin{bmatrix} 1 & 2 \\ -1 & 0 \end{bmatrix}\begin{bmatrix} 0.5 & 1.0 \\ -1.0 & 2.0 \end{bmatrix} = \mathbf{\begin{bmatrix} -1.5 & 5.0 \\ -0.5 & -1.0 \end{bmatrix}}$$

---

## 4. Triển khai Từ Đầu: NumPy Mini Deep Learning Framework (Kiểm chứng `gradcheck` & Giải Xoắn ốc 3 Lớp!)

```python
from __future__ import annotations
import math
import numpy as np


class Layer:
    """Giao diện cơ sở của mọi tầng trong mạng nơ-ron."""

    def forward(self, x: np.ndarray) -> np.ndarray:
        raise NotImplementedError

    def backward(self, grad_out: np.ndarray) -> np.ndarray:
        raise NotImplementedError

    def params_and_grads(self) -> list[tuple[np.ndarray, np.ndarray]]:
        return []


class Linear(Layer):
    """Tầng tuyến tính Y = X @ W + b (mặc định khởi tạo He cho ReLU)."""

    def __init__(self, in_features: int, out_features: int, rng: np.random.Generator) -> None:
        scale = math.sqrt(2.0 / in_features)  # Khởi tạo He/Kaiming (sẽ chứng minh ở Bài 05!)
        self.W = rng.normal(0.0, scale, size=(in_features, out_features)).astype(np.float64)
        self.b = np.zeros(out_features, dtype=np.float64)
        self.dW = np.zeros_like(self.W)
        self.db = np.zeros_like(self.b)
        self._cache_x: np.ndarray | None = None

    def forward(self, x: np.ndarray) -> np.ndarray:
        self._cache_x = x
        return x @ self.W + self.b

    def backward(self, grad_out: np.ndarray) -> np.ndarray:
        assert self._cache_x is not None
        self.dW = self._cache_x.T @ grad_out
        self.db = np.sum(grad_out, axis=0)
        return grad_out @ self.W.T

    def params_and_grads(self) -> list[tuple[np.ndarray, np.ndarray]]:
        return [(self.W, self.dW), (self.b, self.db)]


class ReLU(Layer):
    def __init__(self) -> None:
        self._mask: np.ndarray | None = None

    def forward(self, x: np.ndarray) -> np.ndarray:
        self._mask = x > 0.0
        return np.where(self._mask, x, 0.0)

    def backward(self, grad_out: np.ndarray) -> np.ndarray:
        assert self._mask is not None
        return np.where(self._mask, grad_out, 0.0)


class SoftmaxCrossEntropy:
    """Gộp Softmax + Cross-Entropy ổn định số học với Log-Sum-Exp."""

    def __init__(self) -> None:
        self._probs: np.ndarray | None = None
        self._targets: np.ndarray | None = None

    def forward(self, logits: np.ndarray, targets: np.ndarray) -> float:
        m = np.max(logits, axis=1, keepdims=True)
        shifted = logits - m
        exp_s = np.exp(shifted)
        sum_exp = np.sum(exp_s, axis=1, keepdims=True)
        self._probs = exp_s / sum_exp
        self._targets = targets
        log_probs = shifted - np.log(sum_exp)
        return float(-np.mean(log_probs[np.arange(len(targets)), targets]))

    def backward(self) -> np.ndarray:
        assert self._probs is not None and self._targets is not None
        B = len(self._targets)
        grad = self._probs.copy()
        grad[np.arange(B), self._targets] -= 1.0
        return grad / float(B)


class Sequential:
    def __init__(self, layers: list[Layer]) -> None:
        self.layers = layers

    def forward(self, x: np.ndarray) -> np.ndarray:
        h = x
        for layer in self.layers:
            h = layer.forward(h)
        return h

    def backward(self, grad_loss: np.ndarray) -> np.ndarray:
        g = grad_loss
        for layer in reversed(self.layers):
            g = layer.backward(g)
        return g

    def params_and_grads(self) -> list[tuple[np.ndarray, np.ndarray]]:
        out: list[tuple[np.ndarray, np.ndarray]] = []
        for layer in self.layers:
            out.extend(layer.params_and_grads())
        return out


def make_spiral_dataset(points_per_class: int = 80, seed: int = 42) -> tuple[np.ndarray, np.ndarray]:
    """Sinh dữ liệu Xoắn ốc 3 lớp (phi tuyến cao — không bộ phân loại tuyến tính nào tách quá ~55%!)."""
    rng = np.random.default_rng(seed)
    n_classes = 3
    X = np.zeros((points_per_class * n_classes, 2), dtype=np.float64)
    y = np.zeros(points_per_class * n_classes, dtype=np.int64)
    for c in range(n_classes):
        idx = slice(c * points_per_class, (c + 1) * points_per_class)
        r = np.linspace(0.05, 1.0, points_per_class)
        theta = np.linspace(c * 4.0, (c + 1) * 4.0, points_per_class) + rng.normal(0.0, 0.2, points_per_class)
        X[idx] = np.column_stack([r * np.sin(theta), r * np.cos(theta)])
        y[idx] = c
    return X, y


def verify_framework_and_train() -> dict[str, float]:
    # 1. Kiểm chứng ví dụ tính tay Batch B = 2
    lin = Linear(2, 2, np.random.default_rng(0))
    lin.W = np.array([[0.5, -1.0], [1.0, 2.0]])
    lin.b = np.array([0.0, 0.0])
    relu = ReLU()
    X_h = np.array([[1.0, 2.0], [3.0, 0.0]])
    assert np.allclose(relu.forward(lin.forward(X_h)), [[2.5, 3.0], [1.5, 0.0]])
    dX = lin.backward(relu.backward(np.array([[1.0, 2.0], [-1.0, 5.0]])))
    assert np.allclose(lin.dW, [[-2.0, 2.0], [2.0, 4.0]])
    assert np.allclose(lin.db, [0.0, 2.0])
    assert np.allclose(dX, [[-1.5, 5.0], [-0.5, -1.0]])

    # 2. Gradient Check toàn mạng 2 -> 8 -> 3 so với sai phân trung tâm!
    rng = np.random.default_rng(10)
    tiny_net = Sequential([Linear(2, 8, rng), ReLU(), Linear(8, 3, rng)])
    criterion = SoftmaxCrossEntropy()
    X_gc = rng.normal(0.0, 1.0, size=(5, 2))
    y_gc = np.array([0, 2, 1, 0, 2])
    criterion.forward(tiny_net.forward(X_gc), y_gc)
    tiny_net.backward(criterion.backward())

    h = 1e-6
    max_rel_err = 0.0
    for param, ana_grad in tiny_net.params_and_grads():
        ana_copy = ana_grad.copy()
        num_grad = np.zeros_like(param)
        for i in range(param.size):
            old = param.flat[i]
            param.flat[i] = old + h
            lp = criterion.forward(tiny_net.forward(X_gc), y_gc)
            param.flat[i] = old - h
            lm = criterion.forward(tiny_net.forward(X_gc), y_gc)
            param.flat[i] = old
            num_grad.flat[i] = (lp - lm) / (2.0 * h)
        rel = float(np.linalg.norm(ana_copy - num_grad) / max(np.linalg.norm(ana_copy) + np.linalg.norm(num_grad), 1e-12))
        max_rel_err = max(max_rel_err, rel)
    assert max_rel_err < 1e-8, f"Backprop sai lệch: {max_rel_err}"

    # 3. Huấn luyện mạng MLP 2 -> 64 -> 64 -> 3 giải bài toán Xoắn ốc 3 lớp bằng thuần NumPy!
    X_sp, y_sp = make_spiral_dataset(points_per_class=80, seed=42)
    rng_t = np.random.default_rng(2026)
    net = Sequential([Linear(2, 64, rng_t), ReLU(), Linear(64, 64, rng_t), ReLU(), Linear(64, 3, rng_t)])
    loss_fn = SoftmaxCrossEntropy()
    velocities = [np.zeros_like(p) for p, _ in net.params_and_grads()]

    lr, beta, reg_lam = 0.35, 0.9, 1e-4
    for _ in range(320):
        logits = net.forward(X_sp)
        loss_fn.forward(logits, y_sp)
        net.backward(loss_fn.backward())
        for idx, (param, grad) in enumerate(net.params_and_grads()):
            # Chỉ phạt L2 lên ma trận trọng số 2D (W), không phạt bias 1D (b)!
            g_reg = grad + (reg_lam * param if param.ndim == 2 else 0.0)
            velocities[idx] = beta * velocities[idx] + g_reg
            param -= lr * velocities[idx]

    preds = np.argmax(net.forward(X_sp), axis=1)
    acc = float(np.mean(preds == y_sp))
    assert acc > 0.95, f"Kỳ vọng >95% trên bài toán Xoắn ốc 3 lớp, thực tế={acc}"
    return {"max_gradcheck_rel_err": float(f"{max_rel_err:.2e}"), "spiral_3class_acc": round(acc, 4)}


if __name__ == "__main__":
    print("Lesson 03 NumPy Mini-NN Framework verification:", verify_framework_and_train())
```

---

## 5. Các lỗi thường gặp (Common Mistakes)

1. **Ghi đè giá trị `x` in-place trước khi `backward` kịp đọc `_cache_x`:** Ví dụ viết `h += delta` hay `relu_in_place` không lưu mặt nạ gốc. Trong PyTorch, nếu sửa in-place một tensor cần cho gradient, Autograd sẽ lập tức báo lỗi `RuntimeError: one of the variables needed for gradient computation has been modified by an inplace operation`.
2. **Quên xóa / reset gradient cũ giữa hai bước huấn luyện:** Trong PyTorch (nơi các nút rẽ nhánh cộng dồn `grad += ...`), quên gọi `optimizer.zero_grad()` sẽ khiến đạo hàm của batch cũ cộng dồn vô hạn vào batch mới! *(Trong lớp `Linear` tối giản phía trên không hỗ trợ rẽ nhánh DAG nên dùng phép gán `self.dW = ...`; ở Module 05 ta sẽ xây Autograd Engine đầy đủ có cộng dồn `+=`!).*

- Làm **Bài 4.3** & **Bài 4.6** tại [exercises/module-04-exercises.md](../exercises/module-04-exercises.md).

---
⬅️ [Bài 02 – Hàm Kích hoạt & Hàm Mất mát](02-activation-functions-and-loss-functions.md) · ➡️ [Bài 04 – Bộ Tối ưu hóa: SGD, Momentum, RMSProp, Adam & AdamW](04-optimizers-sgd-momentum-rmsprop-adam-and-adamw.md)
