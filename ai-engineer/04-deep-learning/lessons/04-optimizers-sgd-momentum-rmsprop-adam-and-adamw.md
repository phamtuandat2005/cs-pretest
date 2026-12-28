# Bài 04. Bộ Tối ưu hóa: SGD, Momentum, RMSProp, Adam, AdamW & Lịch học (LR Schedule)

> **Một câu tóm tắt cốt lõi:** Trong mạng nơ-ron sâu hàng tỷ tham số, các tọa độ khác nhau có độ lớn gradient lệch nhau hàng nghìn lần; **AdamW** giải quyết bài toán này bằng cách **tự động chuẩn hóa bước nhảy riêng cho từng trọng số** theo lịch sử bậc nhất–bậc hai đồng thời **tách rời Weight Decay** khỏi phép chia phương sai thích nghi.

- **Mục tiêu học tập (Learning Objectives):**
  - Phân tích mạch lạc chuỗi tiến hóa: **SGD $\rightarrow$ Momentum $\rightarrow$ RMSProp $\rightarrow$ Adam $\rightarrow$ AdamW**.
  - Tự chứng minh vì sao **Adam bắt buộc cần hiệu chỉnh độ chệch (*Bias Correction*)** $\frac{1}{1 - \beta^t}$ ở các bước đầu tiên $t = 1, 2, \dots$.
  - Giải thích chính xác sự khác biệt toán học giữa **Adam + $L_2$ Regularization** và **AdamW (Decoupled Weight Decay — Loshchilov & Hutter, ICLR 2019)**.
  - Tính toán chính xác **ngân sách bộ nhớ trạng thái Optimizer** (tại sao AdamW cho LLM 7B ở `float32` tốn tới `~56 GiB` chỉ riêng 2 mảng `m, v`!) và tự cài đặt **Linear Warmup + Cosine Annealing LR Schedule**.
- **Kiến thức tiên quyết (Prerequisites):** [Bài 03 – Matrix Backprop](03-computational-graph-and-matrix-backpropagation-from-scratch.md), [Module 02 – Bài 06 (Gradient Descent & Momentum)](../../02-mathematics-for-ml/lessons/06-optimization-and-gradient-descent-from-scratch.md).
- **Thời lượng tự học ước tính:** ~85 phút.

---

## 1. Đặt vấn đề thực tế (Problem Statement)

Trên dữ liệu ngôn ngữ tự nhiên (LLM) hay bảng dữ liệu thưa:
- Từ phổ biến như `"the"` hay `"của"` nhận gradient liên tục mỗi batch, trong khi thuật ngữ chuyên ngành hiếm như `"eigendecomposition"` chỉ xuất hiện 1 lần trong 10.000 batch.
- Nếu dùng một tốc độ học cố định `lr` cho **SGD** toàn cục: `lr` đủ lớn để nhúc nhích embedding của từ hiếm sẽ làm nổ tung embedding của từ phổ biến; ngược lại `lr` an toàn cho từ phổ biến sẽ khiến từ hiếm đứng yên gần như mãi mãi!
- Bên cạnh đó, khi mới khởi tạo ngẫu nhiên (`t = 1..500`), độ cong mặt phẳng mất mát còn rất hỗn loạn — bật ngay `lr_max` tối đa sẽ làm bùng nổ variance của ước lượng bậc hai trong Adam!

---

## 2. Cơ chế Toán học & Tiến hóa từ RMSProp $\to$ Adam $\to$ AdamW

### 2.1. RMSProp (Thích nghi độ lớn bước theo từng tọa độ)
Duy trì trung bình trượt hàm mũ (**EMA — Exponential Moving Average**) của **bình phương gradient** $v_t$:
$$v_t = \beta_2 v_{t-1} + (1 - \beta_2) g_t^2, \qquad \theta_{t+1} = \theta_t - \eta \frac{g_t}{\sqrt{v_t} + \epsilon}$$
Các tham số thường xuyên nhận gradient lớn có $\sqrt{v_t}$ lớn $\implies$ bước nhảy hiệu dụng $\frac{\eta}{\sqrt{v_t}+\epsilon}$ tự động co nhỏ; các tham số thưa ít cập nhật có $\sqrt{v_t}$ nhỏ $\implies$ được phóng đại bước nhảy để bắt kịp!

### 2.2. Adam (*Adaptive Moment Estimation* — Kingma & Ba, ICLR 2015) & Chứng minh Hiệu chỉnh Chệch
Adam kết hợp **Momentum bậc nhất ($m_t$)** và **RMSProp bậc hai ($v_t$)**, mặc định $\beta_1 = 0.9, \beta_2 = 0.999, \epsilon = 10^{-8}$:

$$m_t = \beta_1 m_{t-1} + (1 - \beta_1) g_t, \qquad v_t = \beta_2 v_{t-1} + (1 - \beta_2) g_t^2$$

- **Vấn đề khởi tạo từ $m_0 = 0, v_0 = 0$:** Mở rộng đệ quy $v_t = (1 - \beta_2)\sum_{k=1}^{t} \beta_2^{t-k} g_k^2$. Giả sử các $g_k^2$ có cùng kỳ vọng $\mathbb{E}[g^2]$:
  $$\mathbb{E}[v_t] = \mathbb{E}[g^2] (1 - \beta_2) \sum_{k=1}^{t} \beta_2^{t-k} = \mathbb{E}[g^2] (1 - \beta_2) \frac{1 - \beta_2^t}{1 - \beta_2} = \mathbb{E}[g^2] \mathbf{(1 - \beta_2^t)}$$
  Tại bước đầu tiên **$t = 1$** với $\beta_2 = 0.999$: $1 - 0.999^1 = \mathbf{0.001}$! Nghĩa là $v_1$ bị **kéo chệch thấp xuống nhỏ hơn giá trị thực đúng 1.000 lần**, khiến phép chia $\frac{m_1}{\sqrt{v_1}}$ phóng đại bước đầu lên gấp $\frac{0.1}{\sqrt{0.001}} \approx 3.16$ lần không kiểm soát!
- **Hiệu chỉnh chệch (*Bias Correction*):** Chia đúng cho hệ số chệch vừa chứng minh để thu được ước lượng **không chệch**:
  $$\hat{m}_t = \frac{m_t}{1 - \beta_1^t}, \qquad \hat{v}_t = \frac{v_t}{1 - \beta_2^t}, \qquad \theta_t = \theta_{t-1} - \eta \frac{\hat{m}_t}{\sqrt{\hat{v}_t} + \epsilon}$$

### 2.3. Adam + $L_2$ vs AdamW (*Decoupled Weight Decay* — Loshchilov & Hutter, ICLR 2019)
- Trong **Adam + $L_2$ cổ điển**, ta cộng $\lambda \theta_{t-1}$ thẳng vào gradient: $g_t^{\text{reg}} = g_t + \lambda \theta_{t-1}$. Sau đó số hạng suy giảm trọng số $\lambda \theta_{t-1}$ **cũng bị chia cho $\sqrt{\hat{v}_t}$**! Hệ quả phi lý: những trọng số từng có gradient dữ liệu lớn ($\sqrt{\hat{v}_t}$ lớn) lại bị kéo suy giảm **yếu hơn** hẳn các trọng số ít nhận tín hiệu!
- **AdamW** tách rời bước suy giảm trọng số ra khỏi ước lượng moment thích nghi:

$$\theta_t = \underbrace{(1 - \eta \lambda) \theta_{t-1}}_{\text{Decoupled Weight Decay đồng đều!}} - \eta \frac{\hat{m}_t}{\sqrt{\hat{v}_t} + \epsilon}$$

*(Lưu ý thực hành quan trọng khi dùng AdamW: **KHÔNG áp Weight Decay lên vector `bias`, `LayerNorm/RMSNorm scale` và đôi khi `Embedding`** — chỉ áp cho các ma trận trọng số 2D `W`!).*

### 2.4. Ngân sách Bộ nhớ Trạng thái Optimizer & Lịch Học (Linear Warmup + Cosine Decay)
Giả sử mô hình có $P$ tham số (ví dụ $P = 7 \times 10^9$ cho LLM 7B):

| Optimizer | Số lượng biến trạng thái / tham số (ở FP32 = 4 B) | Tổng riêng Optimizer State cho 7B params | Ghi chú thực tế |
|---|---|---|---|
| **SGD thuần túy** | `0` biến (chỉ cần `param + grad`) | `0 GiB` | Rẻ nhất về RAM, nhưng hội tụ rất chậm với Transformer/LLM |
| **SGD + Momentum** | `1` (`v`) = `4 B/param` | **`~26.1 GiB`** | Phổ biến cho **CNN / ResNet** (tổng quát hóa rất tốt!) |
| **Adam / AdamW (FP32)** | `2` (`m, v`) = `8 B/param` | **`~52.2 GiB`** | Chuẩn mặc định cho **Transformer / LLM / ViT** (cần GPU lớn hoặc LoRA/8-bit AdamW!) |

- **Lịch học (*Learning Rate Schedule*):** Kết hợp **Linear Warmup** trong `T_warmup` bước đầu ($\eta_t = \eta_{\max} \cdot \frac{t}{T_{\text{warmup}}}$) để ổn định `m_t, v_t` ở vùng ngẫu nhiên, theo sau bởi **Cosine Annealing** giảm mượt về $\eta_{\min} \approx 0.1\,\eta_{\max}$:
  $$\eta_t = \eta_{\min} + \frac{1}{2}(\eta_{\max} - \eta_{\min})\left(1 + \cos\left(\pi \frac{t - T_{\text{warmup}}}{T_{\text{total}} - T_{\text{warmup}}}\right)\right)$$

---

## 3. Triển khai Từ Đầu: AdamW + Warmup Cosine Schedule & So sánh với Adam+$L_2$

```python
from __future__ import annotations
import math
import numpy as np


class AdamWScratch:
    """Bộ tối ưu AdamW từ đầu (Decoupled Weight Decay, tự động bỏ qua bias / tham số 1D!)."""

    def __init__(
        self,
        params: list[np.ndarray],
        lr: float = 1e-3,
        betas: tuple[float, float] = (0.9, 0.999),
        eps: float = 1e-8,
        weight_decay: float = 0.01,
    ) -> None:
        self.params = params
        self.lr = lr
        self.beta1, self.beta2 = betas
        self.eps = eps
        self.weight_decay = weight_decay
        self.m = [np.zeros_like(p, dtype=np.float64) for p in params]
        self.v = [np.zeros_like(p, dtype=np.float64) for p in params]
        self.t = 0

    def step(self, grads: list[np.ndarray]) -> None:
        self.t += 1
        bc1 = 1.0 - (self.beta1 ** self.t)
        bc2 = 1.0 - (self.beta2 ** self.t)
        for i, (p, g) in enumerate(zip(self.params, grads)):
            # 1. Decoupled Weight Decay: chỉ áp cho ma trận trọng số >= 2D (bỏ qua bias & norm gamma!)
            if self.weight_decay > 0.0 and p.ndim >= 2:
                p *= 1.0 - self.lr * self.weight_decay
            # 2. Cập nhật moment bậc 1 và bậc 2
            self.m[i] = self.beta1 * self.m[i] + (1.0 - self.beta1) * g
            self.v[i] = self.beta2 * self.v[i] + (1.0 - self.beta2) * (g ** 2)
            # 3. Hiệu chỉnh độ chệch (bias correction)
            m_hat = self.m[i] / bc1
            v_hat = self.v[i] / bc2
            # 4. Cập nhật tham số
            p -= self.lr * m_hat / (np.sqrt(v_hat) + self.eps)


def warmup_cosine_lr(
    step: int, total_steps: int, warmup_steps: int, lr_max: float, lr_min: float
) -> float:
    """Tính Learning Rate tại bước `step` theo lịch Linear Warmup + Cosine Annealing."""
    if step < warmup_steps:
        return lr_max * (step + 1) / max(warmup_steps, 1)
    if step >= total_steps:
        return lr_min
    progress = (step - warmup_steps) / max(total_steps - warmup_steps, 1)
    return lr_min + 0.5 * (lr_max - lr_min) * (1.0 + math.cos(math.pi * progress))


if __name__ == "__main__":
    # 1. Kiểm chứng ví dụ tính tay AdamW bước t = 1 (w = 10.0, g = 2.0, lr = 0.1, wd = 0.05)
    W = np.array([[10.0]], dtype=np.float64)
    opt = AdamWScratch([W], lr=0.1, betas=(0.9, 0.999), eps=1e-8, weight_decay=0.05)
    opt.step([np.array([[2.0]], dtype=np.float64)])
    # Bước decay: 10.0 * (1 - 0.1 * 0.05) = 9.95
    # m_hat = 2.0, v_hat = 4.0 -> sqrt(v_hat) = 2.0 -> bước Adam = 0.1 * (2.0 / 2.0) = 0.1
    # Kết quả chính xác = 9.95 - 0.1 = 9.85!
    assert math.isclose(float(W[0, 0]), 9.85, rel_tol=1e-7)

    # 2. So sánh AdamW hội tụ vượt trội trên hàm thung lũng lệch thang đo cực nặng kappa = 10.000!
    w_adam = np.array([[5.0, 5.0]], dtype=np.float64)
    w_sgd = np.array([[5.0, 5.0]], dtype=np.float64)
    scales = np.array([[1.0, 10000.0]], dtype=np.float64)
    opt_valley = AdamWScratch([w_adam], lr=0.25, weight_decay=0.0)
    for _ in range(150):
        opt_valley.step([scales * w_adam])
        w_sgd -= 0.00018 * (scales * w_sgd)  # SGD bị khóa chặt lr < 2 / 10000 = 0.0002!
    loss_adam = float(0.5 * np.sum(scales * (w_adam ** 2)))
    loss_sgd = float(0.5 * np.sum(scales * (w_sgd ** 2)))
    assert loss_adam < 0.5 and loss_sgd > 11.5  # SGD gần như đứng yên ở trục thoải w_0!

    # 3. Kiểm chứng lịch học Linear Warmup + Cosine Decay
    assert math.isclose(warmup_cosine_lr(0, 100, 10, 1e-3, 1e-4), 1e-4)
    assert math.isclose(warmup_cosine_lr(9, 100, 10, 1e-3, 1e-4), 1e-3)
    assert math.isclose(warmup_cosine_lr(100, 100, 10, 1e-3, 1e-4), 1e-4)
    print("Lesson 04 AdamW & Cosine Schedule verified! Loss(AdamW)=", round(loss_adam, 4), "vs Loss(SGD)=", round(loss_sgd, 2))
```

---

## 4. Bài tập & Tài liệu tham khảo

- Làm **Bài 4.4** & **Bài 4.6** (hoàn thiện `AdamW` step + Warmup Cosine trên Starter Code) tại [exercises/module-04-exercises.md](../exercises/module-04-exercises.md).
- Tham khảo bài báo gốc **Adam** (`arxiv.org/abs/1412.6980`) và **AdamW** (*Decoupled Weight Decay Regularization*, Loshchilov & Hutter, ICLR 2019) tại [references.md](../references.md).

---
⬅️ [Bài 03 – Matrix Backprop & NumPy Mini-NN](03-computational-graph-and-matrix-backpropagation-from-scratch.md) · ➡️ [Bài 05 – Khởi tạo Xavier/He, BatchNorm/LayerNorm/RMSNorm, Dropout & Residual](05-initialization-normalization-dropout-and-residual-connections.md)
