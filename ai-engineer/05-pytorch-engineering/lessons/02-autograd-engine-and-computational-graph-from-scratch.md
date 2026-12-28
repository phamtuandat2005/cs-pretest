# Bài 02. Giải phẫu Autograd & Tự Xây Động cơ Vi phân Tự động DAG từ Đầu

> **Một câu tóm tắt cốt lõi:** **`torch.autograd`** là một cỗ máy xây **đồ thị có hướng không chu trình (DAG — *Directed Acyclic Graph*) động** ngay trong lúc chạy `forward`: mỗi phép toán lưu lại con trỏ về các tensor cha cùng hàm đóng gói `grad_fn`; khi gọi `.backward()`, máy duyệt đồ thị theo **thứ tự tô-pô ngược (*Reverse Topological Order*)** và **cộng dồn (`+=`)** gradient về mọi lá tham số.

- **Mục tiêu học tập (Learning Objectives):**
  - Giải thích vì sao một đồ thị có **nhánh rẽ (*fan-out* / *Residual* / *Weight Sharing*)** bắt buộc phải **duyệt tô-pô** trước khi lan truyền ngược và **cộng dồn `grad +=`** thay vì gán đè `grad =`.
  - Tự xây dựng từ con số 0 một **Micro-Autograd Engine bằng NumPy** hỗ trợ `add`, `mul`, `matmul`, `relu`, `sum/mean` và **đảo ngược phép Broadcasting (`unbroadcast`)** — kiểm chứng sai số `< 1e-8` so với sai phân trung tâm trên một đồ thị có **cả Residual lẫn chia sẻ trọng số**.
  - Phân biệt rõ `.detach()`, `with torch.no_grad():`, `with torch.inference_mode():`, và lỗi rò rỉ bộ nhớ VRAM khi lưu nhầm `loss` thay vì `loss.item()`!
- **Kiến thức tiên quyết (Prerequisites):** [Bài 01 – Tensor & Strides](01-tensor-storage-strides-views-and-broadcasting.md), [Module 04 – Bài 03 (Matrix Backprop)](../../04-deep-learning/lessons/03-computational-graph-and-matrix-backpropagation-from-scratch.md).
- **Thời lượng tự học ước tính:** ~85 phút.

---

## 1. Đặt vấn đề thực tế: Khi Đồ thị Không Còn Là Đường Thẳng `Sequential`

Ở Module 04 Bài 03, lớp `Sequential` của chúng ta chỉ là một chuỗi thẳng $A \to B \to C$ nên mỗi tầng được gọi `backward` đúng 1 lần và dùng phép gán `self.dW = ...`. Nhưng mọi mô hình AI hiện đại đều là **DAG có nhánh rẽ phức tạp**:
- **Residual Connection:** $y = x + F(x)$ — biến `x` đi vào **cả 2 nhánh** nên phải nhận tổng đạo hàm $\frac{\partial L}{\partial x} = \frac{\partial L}{\partial y} + \frac{\partial L}{\partial F}\frac{\partial F}{\partial x}$!
- **Weight Tying (Chia sẻ trọng số trong LLM):** Ma trận `lm_head.weight` đầu ra dùng chung bộ nhớ với `token_embedding.weight` đầu vào!
- Nếu không sắp xếp **Thứ tự Tô-pô**, một nút trung gian có thể bị kích hoạt `backward` sớm khi mới nhận gradient từ 1 trong 2 nhánh con $\implies$ kết quả đạo hàm **sai hoàn toàn**!

```mermaid
flowchart LR
    X["x (leaf)"] -->|"Nhánh 1 (Skip)"| Add(("+"))
    X -->|"Nhánh 2 (F)"| F["z = x @ W"] --> R["ReLU(z)"] --> Add
    Add --> L["loss = sum(y * y)"]
    Note["Thứ tự Topological Backward:<br/>1. loss -> 2. Add -> 3. ReLU -> 4. MatMul -> 5. x (cộng dồn cả 2 nhánh!)"]
```

---

## 2. Triển khai Từ Đầu: Micro-Autograd Engine (Hỗ trợ DAG, Residual & Unbroadcast!)

```python
from __future__ import annotations
import numpy as np


def unbroadcast_grad(grad: np.ndarray, target_shape: tuple[int, ...]) -> np.ndarray:
    """Thu gọn gradient ngược lại chiều đã được NumPy broadcast (nguyên lý cốt lõi trong PyTorch Autograd)."""
    g = grad
    # 1. Cộng dồn các chiều phụ được thêm ở bên trái (vd: (B, D) -> (D,))
    while g.ndim > len(target_shape):
        g = np.sum(g, axis=0)
    # 2. Cộng dồn các chiều có kích thước gốc == 1 (vd: (B, D) -> (1, D))
    for axis, dim in enumerate(target_shape):
        if dim == 1 and g.shape[axis] != 1:
            g = np.sum(g, axis=axis, keepdims=True)
    assert g.shape == target_shape
    return g


class AutoTensor:
    """Tensor mini hỗ trợ xây DAG động và tự động tính đạo hàm Reverse-Mode (giống lõi PyTorch Autograd)."""

    def __init__(
        self,
        data: np.ndarray | list[float],
        requires_grad: bool = False,
        _parents: tuple[AutoTensor, ...] = (),
    ) -> None:
        self.data = np.asarray(data, dtype=np.float64)
        self.requires_grad = requires_grad
        self.grad: np.ndarray | None = None
        self._parents = _parents
        self._backward_fn = lambda: None

    def _acc_grad(self, incoming: np.ndarray) -> None:
        if not self.requires_grad:
            return
        reduced = unbroadcast_grad(incoming, self.data.shape)
        if self.grad is None:
            self.grad = reduced.copy()
        else:
            # BẮT BUỘC CỘNG DỒN (+=) cho các nút rẽ nhánh (Residual / Shared Weights)!
            self.grad += reduced

    def __add__(self, other: AutoTensor) -> AutoTensor:
        out = AutoTensor(self.data + other.data, self.requires_grad or other.requires_grad, (self, other))

        def _backward() -> None:
            assert out.grad is not None
            self._acc_grad(out.grad)
            other._acc_grad(out.grad)

        out._backward_fn = _backward
        return out

    def __mul__(self, other: AutoTensor) -> AutoTensor:
        out = AutoTensor(self.data * other.data, self.requires_grad or other.requires_grad, (self, other))

        def _backward() -> None:
            assert out.grad is not None
            self._acc_grad(out.grad * other.data)
            other._acc_grad(out.grad * self.data)

        out._backward_fn = _backward
        return out

    def __matmul__(self, other: AutoTensor) -> AutoTensor:
        out = AutoTensor(self.data @ other.data, self.requires_grad or other.requires_grad, (self, other))

        def _backward() -> None:
            assert out.grad is not None
            self._acc_grad(out.grad @ other.data.T)
            other._acc_grad(self.data.T @ out.grad)

        out._backward_fn = _backward
        return out

    def relu(self) -> AutoTensor:
        mask = self.data > 0.0
        out = AutoTensor(np.where(mask, self.data, 0.0), self.requires_grad, (self,))

        def _backward() -> None:
            assert out.grad is not None
            self._acc_grad(np.where(mask, out.grad, 0.0))

        out._backward_fn = _backward
        return out

    def sum_loss(self) -> AutoTensor:
        out = AutoTensor(np.array(np.sum(self.data)), self.requires_grad, (self,))

        def _backward() -> None:
            assert out.grad is not None
            self._acc_grad(np.broadcast_to(out.grad, self.data.shape))

        out._backward_fn = _backward
        return out

    def backward(self) -> None:
        """Duyệt đồ thị DFS xây Thứ tự Tô-pô rồi kích hoạt `_backward_fn` ngược từ gốc về lá."""
        topo: list[AutoTensor] = []
        visited: set[int] = set()

        def build_topo(node: AutoTensor) -> None:
            nid = id(node)
            if nid in visited:
                return
            visited.add(nid)
            for parent in node._parents:
                build_topo(parent)
            topo.append(node)

        build_topo(self)
        self.grad = np.ones_like(self.data, dtype=np.float64)
        for node in reversed(topo):
            node._backward_fn()


if __name__ == "__main__":
    # Thử nghiệm đồ thị có CẢ Residual (x đi 2 nhánh), Broadcasting (bias (3,) cộng vào (2, 3)) VÀ Weight Sharing (W dùng 2 lần)!
    rng = np.random.default_rng(123)
    X_val = rng.normal(size=(2, 3))
    W_val = rng.normal(size=(3, 3))
    b_val = rng.normal(size=(3,))

    def run_graph(xv: np.ndarray, wv: np.ndarray, bv: np.ndarray) -> tuple[AutoTensor, AutoTensor, AutoTensor, AutoTensor]:
        x = AutoTensor(xv, requires_grad=True)
        W = AutoTensor(wv, requires_grad=True)
        b = AutoTensor(bv, requires_grad=True)
        h1 = (x @ W + b).relu() + x    # Residual + broadcast bias!
        h2 = (h1 @ W + b).relu() + h1  # Chia sẻ lại ĐÚNG ma trận W và b lần thứ 2!
        loss = (h2 * h2).sum_loss()
        return x, W, b, loss

    x, W, b, loss = run_graph(X_val, W_val, b_val)
    loss.backward()

    # Kiểm chứng TỪNG đạo hàm (dL/dX, dL/dW, dL/db) khớp tuyệt đối với sai phân trung tâm!
    eps = 1e-6
    for name, arr, ana in [("X", X_val, x.grad), ("W", W_val, W.grad), ("b", b_val, b.grad)]:
        assert ana is not None
        num = np.zeros_like(arr)
        for i in range(arr.size):
            a_p = arr.copy(); a_p.flat[i] += eps
            a_m = arr.copy(); a_m.flat[i] -= eps
            if name == "X":
                lp, lm = run_graph(a_p, W_val, b_val)[3].data, run_graph(a_m, W_val, b_val)[3].data
            elif name == "W":
                lp, lm = run_graph(X_val, a_p, b_val)[3].data, run_graph(X_val, a_m, b_val)[3].data
            else:
                lp, lm = run_graph(X_val, W_val, a_p)[3].data, run_graph(X_val, W_val, a_m)[3].data
            num.flat[i] = float(lp - lm) / (2.0 * eps)
        assert np.allclose(ana, num, atol=1e-7), f"Autograd lệch ở {name}!"
    print("Lesson 02 Micro-Autograd DAG (Residual + Broadcast + Shared Weights) verified! Loss=", round(float(loss.data), 4))
```

---

## 3. Các Bẫy Thực chiến `torch.autograd` & Cách Phòng tránh

| Lỗi phổ biến trong PyTorch | Hậu quả bộ nhớ / logic | Cách sửa chuẩn |
|---|---|---|
| `total_loss += loss` trong vòng lặp epoch! | Biến `total_loss` giữ tham chiếu sống tới **toàn bộ đồ thị tính toán của hàng nghìn batch**, gây **Memory Leak nổ OOM**! | Luôn tách số vô hướng thuần Python: **`total_loss += loss.item()`** (hoặc `loss.detach()`). |
| Gọi `eval()` mà quên bọc `with torch.inference_mode():` | PyTorch vẫn cấp phát cache đồ thị kích hoạt vô ích, tốn gấp đôi VRAM và chạy chậm hơn ~20–40%. | Luôn kết hợp **`model.eval()`** (đổi hành vi Dropout/BatchNorm) + **`with torch.inference_mode():`** (tắt Autograd!). |
| Truyền `loss.backward()` khi quên `optimizer.zero_grad(set_to_none=True)` | Gradient cộng dồn sang batch tiếp theo làm nổ bước cập nhật. | Luôn gọi `optimizer.zero_grad(set_to_none=True)` (vừa nhanh vừa giải phóng hẳn buffer gradient!). |

---
⬅️ [Bài 01 – Tensor & Strides](01-tensor-storage-strides-views-and-broadcasting.md) · ➡️ [Bài 03 – `nn.Module`, `Dataset`, `DataLoader` & Dynamic Padding](03-nn-module-dataset-dataloader-and-batching.md)
