# Bài 02. Hàm Kích hoạt (Activation Functions) và Hàm Mất mát (Loss Functions)

> **Một câu tóm tắt cốt lõi:** Hàm kích hoạt quyết định **dòng chảy tín hiệu đạo hàm** có sống sót qua hàng chục tầng mạng hay bị triệt tiêu về `0` (**Vanishing Gradient** / **Dead ReLU**), trong khi hàm mất mát mã hóa chính xác **giả định xác suất và chi phí sai lầm** của bài toán.

- **Mục tiêu học tập (Learning Objectives):**
  - Nắm vững công thức, đạo hàm, ưu/nhược điểm và miền bão hòa của 6 hàm kích hoạt trụ cột: **Sigmoid, Tanh, ReLU, Leaky ReLU, GELU** và **SiLU / Swish** (chuẩn của GPT, BERT, LLaMA, Qwen).
  - Tính được giá trị đạo hàm cực đại $\sigma'(0) = 0.25$ để chứng minh vì sao mạng sâu 20 tầng dùng Sigmoid làm gradient co nhỏ còn **$0.25^{20} \approx 9 \times 10^{-13}$**!
  - Hiểu và cài đặt ổn định số học 4 hàm mất mát cốt lõi: **MSE**, **Huber**, **Binary Cross-Entropy (BCE from logits)** và **Cross-Entropy kèm Label Smoothing**.
- **Kiến thức tiên quyết (Prerequisites):** [Bài 01 – MLP](01-perceptron-mlp-and-universal-approximation.md), [Module 02 – Bài 05 (MLE, Cross-Entropy & Log-Sum-Exp)](../../02-mathematics-for-ml/lessons/05-probability-statistics-and-bayes-for-ai.md).
- **Thời lượng tự học ước tính:** ~75 phút.

---

## 1. Đặt vấn đề thực tế (Problem Statement)

Hai thất bại thầm lặng phổ biến nhất khi mới huấn luyện mạng nơ-ron sâu:
1. **Lớp đầu tiên không học được gì dù loss vẫn giảm nhẹ ở lớp cuối:** Trong một mạng 15 tầng dùng hàm `Sigmoid`, mỗi bước truyền ngược nhân liên tiếp đạo hàm $\sigma'(z) \le 0.25$ (và nếu $z = \pm 6$, $\sigma'(6) \approx 0.00246$!). Khi đi qua 15 tầng, tín hiệu sửa lỗi từ hàm mất mát teo tóp còn $10^{-10}$ — các lớp đầu đứng im như tượng đá (**Vanishing Gradient**).
2. **Nửa số nơ-ron trong mạng `ReLU` "chết lâm sàng" vĩnh viễn:** Khi dùng tốc độ học hơi lớn, một bước cập nhật mạnh đẩy `z = w^T x + b < 0` cho toàn bộ mẫu dữ liệu đi vào nơ-ron đó. Vì đạo hàm của `ReLU` ở miền âm bằng **`0.0` tuyệt đối**, trọng số của nơ-ron đó không bao giờ nhận được gradient nào nữa để hồi sinh (**Dying ReLU Problem**)!

---

## 2. Bảng So sánh Hệ thống 6 Hàm Kích hoạt Cốt lõi

| Hàm kích hoạt | Công thức $f(z)$ | Đạo hàm $f'(z)$ | Ưu điểm nổi bật | Nhược điểm & Phạm vi dùng thực tế |
|---|---|---|---|---|
| **Sigmoid** | $\sigma(z) = \dfrac{1}{1 + e^{-z}} \in (0, 1)$ | $\sigma(z)(1 - \sigma(z)) \in (0, \mathbf{0.25}]$ | Có ý nghĩa xác suất trực tiếp | **Bão hòa ở cả 2 đầu**, không đối xứng quanh `0` (*non-zero-centered* gây cập nhật dích dắc). Chỉ dùng ở **đầu ra nhị phân / cổng LSTM-GRU**. |
| **Tanh** | $\tanh(z) = \dfrac{e^z - e^{-z}}{e^z + e^{-z}} \in (-1, 1)$ | $1 - \tanh^2(z) \in (0, 1]$ | Đối xứng quanh `0`, đạo hàm đỉnh `1.0` (gấp 4× Sigmoid!) | Vẫn bão hòa triệt tiêu đạo hàm khi $\lvert z \rvert > 4$. Dùng trong RNN/LSTM/GRU. |
| **ReLU** | $\max(0, z)$ | $\mathbf{1}[z > 0]$ | Đạo hàm bằng **`1` ở miền dương** (không bão hòa!), siêu nhanh | Chết nơ-ron (**Dead ReLU**) khi $z \le 0$ trên toàn batch. Mặc định tốt cho **CNN/MLP cổ điển**. |
| **Leaky ReLU** | $\max(\alpha z, z)$ ($\alpha \approx 0.01..0.2$) | $1$ nếu $z > 0$, $\alpha$ nếu $z \le 0$ | Giữ đường thoát gradient nhỏ ở miền âm, triệt tiêu Dead ReLU | Thêm siêu tham số góc dốc $\alpha$. Phổ biến trong GAN / Vision. |
| **GELU** *(Gaussian Error Linear Unit)* | $z \cdot \Phi(z) \approx \frac{z}{2}\left[1 + \tanh\left(\sqrt{\frac{2}{\pi}}(z + 0.044715 z^3)\right)\right]$ | Trơn khả vi vô hạn (không gãy góc tại `0`) | Pha trộn mượt xác suất giữ lại $z$ (trọng số hóa bởi CDF chuẩn) | Tốn thêm phép tính siêu việt so với ReLU. Chuẩn mặc định của **BERT, GPT-2/3, ViT**. |
| **SiLU / Swish** | $z \cdot \sigma(z)$ | $\sigma(z) + z\sigma(z)(1 - \sigma(z))$ | Trơn, cho phép giá trị âm nhỏ không đơn điệu giúp gradient giàu thông tin | Chuẩn mặc định trong **SwiGLU của LLaMA, Mistral, Qwen** & EfficientNet! |

```mermaid
flowchart LR
    Z["Tiền kích hoạt z"] -->|"Mạng cổ điển / CNN cần tốc độ"| R["ReLU / Leaky ReLU"]
    Z -->|"Transformer / LLM / ViT"| G["GELU / SiLU (Swish)"]
    Z -->|"Tầng ra phân loại nhị phân"| S["Sigmoid (hoặc gộp BCEWithLogits!)"]
    Z -->|"Tầng ra đa lớp / dự đoán token"| SM["Softmax (hoặc gộp CrossEntropy từ logits!)"]
```

---

## 3. Hàm Mất mát Quan trọng & Kỹ thuật `Label Smoothing`

1. **`Binary Cross-Entropy with Logits` (Chống tràn số học!):**
   Không bao giờ tính `-y*log(sigmoid(z)) - (1-y)*log(1-sigmoid(z))` rời rạc! Thay $\sigma(z) = \frac{1}{1+e^{-z}}$ và rút gọn đại số để không bao giờ gặp `log(0)`:
   $$\mathcal{L}_{\text{BCE}}(z, y) = \max(z, 0) - z \cdot y + \ln\left(1 + e^{-\lvert z \rvert}\right)$$
   Kiểm tra ngay: khi $z = +1000, y = 1$, công thức trả về $1000 - 1000 + \ln(1 + e^{-1000}) = \mathbf{0.0}$ hữu hạn tuyệt đối! Đạo hàm theo logit $z$ vẫn cực gọn: $\frac{\partial \mathcal{L}_{\text{BCE}}}{\partial z} = \sigma(z) - y$.
2. **`Cross-Entropy` kèm Làm trơn Nhãn (*Label Smoothing* $\epsilon \in [0.05, 0.1]$):**
   Với nhãn one-hot cứng $[0, 1, 0]$, để đạt loss $= 0$, mô hình bị ép phải đẩy logit lớp đúng lên $+\infty$ — dẫn tới **tự tin thái quá (*overconfidence*)** và giảm khả năng tổng quát hóa! **Label Smoothing** (Szegedy et al., 2016) trộn nhãn cứng với phân phối đều trên $C$ lớp:
   $$\tilde{y}_c = (1 - \epsilon) y_c + \frac{\epsilon}{C}$$
   Ví dụ $C = 4, \epsilon = 0.1$, nhãn gốc `[0, 1, 0, 0]` biến thành **`[0.025, 0.925, 0.025, 0.025]`** — kìm hãm độ lệch logit ở mức hữu hạn và giúp hiệu chuẩn xác suất tốt hơn! *(Lưu ý thực nghiệm trên LLM: các nghiên cứu gần đây cho thấy Label Smoothing giúp cải thiện độ chính xác top-1 phân loại ảnh nhưng có thể làm tăng nhẹ Perplexity khi đánh giá ngôn ngữ nếu dùng không phù hợp).*

---

## 4. Triển khai Từ Đầu & Kiểm chứng Đạo hàm Sai phân Trung tâm

```python
from __future__ import annotations
import math
import numpy as np


def sigmoid(z: np.ndarray) -> np.ndarray:
    z_arr = np.asarray(z, dtype=np.float64)
    return np.where(z_arr >= 0.0, 1.0 / (1.0 + np.exp(-z_arr)), np.exp(z_arr) / (1.0 + np.exp(z_arr)))


def gelu_approx(z: np.ndarray) -> np.ndarray:
    """Xấp xỉ GELU chuẩn dùng tanh (Hendrycks & Gimpel, 2016 — giống PyTorch approximate='tanh')."""
    c = math.sqrt(2.0 / math.pi)
    return 0.5 * z * (1.0 + np.tanh(c * (z + 0.044715 * (z ** 3))))


def gelu_approx_grad(z: np.ndarray) -> np.ndarray:
    c = math.sqrt(2.0 / math.pi)
    u = c * (z + 0.044715 * (z ** 3))
    t = np.tanh(u)
    du_dz = c * (1.0 + 3.0 * 0.044715 * (z ** 2))
    return 0.5 * (1.0 + t) + 0.5 * z * (1.0 - t ** 2) * du_dz


def silu(z: np.ndarray) -> np.ndarray:
    return z * sigmoid(z)


def silu_grad(z: np.ndarray) -> np.ndarray:
    s = sigmoid(z)
    return s + z * s * (1.0 - s)


def bce_with_logits(logits: np.ndarray, targets: np.ndarray) -> tuple[float, np.ndarray]:
    """Binary Cross-Entropy ổn định tuyệt đối cho mọi logit (-1000..+1000) cùng đạo hàm dL/d(logits)."""
    z = np.asarray(logits, dtype=np.float64)
    y = np.asarray(targets, dtype=np.float64)
    losses = np.maximum(z, 0.0) - z * y + np.log1p(np.exp(-np.abs(z)))
    grad = (sigmoid(z) - y) / z.size
    return float(np.mean(losses)), grad


def cross_entropy_label_smoothing(
    logits: np.ndarray, target_indices: np.ndarray, smoothing: float = 0.0
) -> tuple[float, np.ndarray]:
    """Cross-Entropy đa lớp ổn định kèm Label Smoothing: y_tilde = (1 - eps) * y_onehot + eps / C."""
    z = np.asarray(logits, dtype=np.float64)
    B, C = z.shape
    m = np.max(z, axis=1, keepdims=True)
    shifted = z - m
    exp_s = np.exp(shifted)
    sum_exp = np.sum(exp_s, axis=1, keepdims=True)
    log_probs = shifted - np.log(sum_exp)
    probs = exp_s / sum_exp

    y_smooth = np.full((B, C), smoothing / C, dtype=np.float64)
    y_smooth[np.arange(B), target_indices] += (1.0 - smoothing)

    loss = float(-np.mean(np.sum(y_smooth * log_probs, axis=1)))
    grad = (probs - y_smooth) / float(B)
    return loss, grad


if __name__ == "__main__":
    # 1. Minh chứng toán học Vanishing Gradient của Sigmoid qua 20 tầng!
    sig_max_deriv = 0.25
    assert math.isclose(sig_max_deriv ** 20, 9.094947e-13, rel_tol=1e-4)

    # 2. Kiểm chứng đạo hàm GELU & SiLU khớp sai phân trung tâm < 1e-9
    z_test = np.array([-2.5, -0.7, 0.0, 0.8, 2.3], dtype=np.float64)
    h = 1e-6
    gelu_num = (gelu_approx(z_test + h) - gelu_approx(z_test - h)) / (2.0 * h)
    silu_num = (silu(z_test + h) - silu(z_test - h)) / (2.0 * h)
    assert np.allclose(gelu_approx_grad(z_test), gelu_num, atol=1e-9)
    assert np.allclose(silu_grad(z_test), silu_num, atol=1e-9)

    # 3. Kiểm chứng BCE ổn định với logit cực đoan ±1000
    bce_loss, bce_g = bce_with_logits(np.array([1000.0, -1000.0]), np.array([1.0, 0.0]))
    assert math.isfinite(bce_loss) and abs(bce_loss) < 1e-12 and np.allclose(bce_g, [0.0, 0.0], atol=1e-12)

    # 4. Kiểm chứng Label Smoothing gradient bằng sai phân số
    zl = np.array([[2.0, -0.5, 0.3, 1.1], [-1.0, 0.2, 2.5, -0.3]])
    tg = np.array([0, 2])
    _, g_ls = cross_entropy_label_smoothing(zl, tg, smoothing=0.1)
    g_num = np.zeros_like(zl)
    for i in range(zl.size):
        step = np.zeros_like(zl); step.flat[i] = h
        g_num.flat[i] = (
            cross_entropy_label_smoothing(zl + step, tg, 0.1)[0]
            - cross_entropy_label_smoothing(zl - step, tg, 0.1)[0]
        ) / (2.0 * h)
    assert np.allclose(g_ls, g_num, atol=1e-9)
    print("Lesson 02 Activations & Losses verification passed! Sigmoid^20 =", f"{sig_max_deriv**20:.2e}")
```

---

## 5. Bài tập & Tài liệu tham khảo

- Làm **Bài 4.2** (tính tay đạo hàm `SiLU`, `Label Smoothing` và `BCE`) tại [exercises/module-04-exercises.md](../exercises/module-04-exercises.md).
- Tham khảo *Deep Learning* (Chương 6.3) & *Stanford CS231n* tại [references.md](../references.md).

---
⬅️ [Bài 01 – Perceptron, MLP & Universal Approximation](01-perceptron-mlp-and-universal-approximation.md) · ➡️ [Bài 03 – Đồ thị Tính toán & Lan truyền ngược Dạng Ma trận từ Đầu](03-computational-graph-and-matrix-backpropagation-from-scratch.md)
