# Bài 03. Mô hình Chuỗi (`RNN`, `LSTM`, `GRU`), `Seq2Seq + Attention` & Tác vụ NLP

> **Một câu tóm tắt cốt lõi:** **`RNN`** xử lý chuỗi theo từng bước thời gian bằng trạng thái ẩn lặp lại nhưng bị nghẽn cổ chai tuần tự (**không song song hóa được trên GPU**) và mất trí nhớ dài hạn do đạo hàm nhân lặp $(W_{hh})^\top$; **`LSTM/GRU`** mở ra đường cao tốc bộ nhớ tế bào (*Cell State*), còn **Attention** giải phóng Seq2Seq khỏi nút cổ chai 1 vector duy nhất — đặt nền móng trực tiếp cho Transformer!

- **Mục tiêu học tập (Learning Objectives):**
  - Tự tính và giải thích cơ chế **Vanishing / Exploding Gradient qua thời gian (*BPTT*)** của RNN cơ bản.
  - Nắm vững kiến trúc **4 cổng của LSTM** (*Forget, Input, Cell candidate, Output*) và so sánh chi phí tham số với **GRU** (2 cổng: *Update, Reset*).
  - Hiểu cách mô hình hóa 3 tác vụ NLP kinh điển: **Text Classification**, **Named Entity Recognition (gán nhãn `BIO`: `B-PER, I-PER, O`)**, và **Semantic Similarity**.
- **Kiến thức tiên quyết (Prerequisites):** [Bài 02 – Word2Vec](02-word-embeddings-and-word2vec-skipgram-from-scratch.md), [Module 04 – Bài 02 & 05 (Tanh/Sigmoid/Residual)](../../04-deep-learning/README.md).
- **Thời lượng tự học ước tính:** ~75 phút.

---

## 1. Giải phẫu RNN $\to$ LSTM $\to$ Seq2Seq + Attention

1. **RNN chuẩn (`Vanilla RNN`):** $h_t = \tanh(W_{xh} x_t + W_{hh} h_{t-1} + b)$. Khi lan truyền ngược qua $T = 100$ token, đạo hàm $\frac{\partial h_{100}}{\partial h_1} = \prod_{k=2}^{100} \operatorname{diag}(1 - h_k^2) W_{hh}^\top$. Nếu trị riêng lớn nhất $\sigma_{\max}(W_{hh}) < 1$, gradient tắt ngúm về `0` (quên mất đầu câu!); nếu $> 1$, gradient phát nổ lên `inf` (cần cắt chuẩn `clip_grad_norm_`!).
2. **LSTM (Hochreiter & Schmidhuber, 1997):** Duy trì **băng chuyền trạng thái tế bào (*Cell State*)** $c_t$ đi thẳng với phép **cộng** thay vì nhân ma trận liên tục:
   $$f_t = \sigma(\dots),\quad i_t = \sigma(\dots),\quad g_t = \tanh(\dots),\quad o_t = \sigma(\dots)$$
   $$c_t = f_t \odot c_{t-1} + i_t \odot g_t, \qquad h_t = o_t \odot \tanh(c_t)$$
   Chú ý cổng quên $f_t \approx 1$: gradient $\frac{\partial c_t}{\partial c_{t-1}} = f_t$ đi xuyên hàng chục bước giống **Residual Connection** theo thời gian! *(GRU rút gọn chỉ còn 2 cổng `update z_t` và `reset r_t`, ít tham số hơn ~25%)*
3. **Nút cổ chai của Seq2Seq & Cú hích Attention (Bahdanau et al., 2015):** Dịch máy cổ điển ép cả một đoạn văn 200 từ qua **đúng 1 vector ẩn cuối cùng $h_{200}$** (*fixed-size bottleneck*). **Attention** cho phép Decoder tại mỗi bước dịch tự tính trọng số $\alpha_{t, s} = \operatorname{softmax}_s(\operatorname{score}(s_t, h_s))$ để **quay lại đọc trực tiếp đúng từ nguồn tương ứng**!
4. **Hạn chế lớn nhất của mọi RNN/LSTM/GRU:** Bước $h_t$ **phụ thuộc cứng vào $h_{t-1}$**, khiến không thể tính song song cả $T = 4.096$ token cùng lúc trên GPU! Đó chính là động cơ ra đời của **Self-Attention & Transformer** ở Bài 04!

---

## 2. Triển khai Từ Đầu: Bước Forward `LSTM Cell` + Kiểm chứng Bảo toàn Bộ nhớ qua 100 Bước

```python
from __future__ import annotations
import numpy as np


def sigmoid(x: np.ndarray) -> np.ndarray:
    return np.where(x >= 0.0, 1.0 / (1.0 + np.exp(-x)), np.exp(x) / (1.0 + np.exp(x)))


def lstm_step(
    x_t: np.ndarray,
    h_prev: np.ndarray,
    c_prev: np.ndarray,
    W_concat: np.ndarray,
    b_concat: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """1 bước thời gian LSTM chuẩn vector hóa: gộp 4 cổng [i, f, g, o] vào 1 phép nhân ma trận duy nhất!"""
    D = h_prev.shape[-1]
    combined = np.concatenate([x_t, h_prev], axis=-1)  # (B, D_x + D)
    gates = combined @ W_concat + b_concat            # (B, 4 * D)
    i_gate = sigmoid(gates[:, 0:D])
    f_gate = sigmoid(gates[:, D : 2 * D])
    g_cand = np.tanh(gates[:, 2 * D : 3 * D])
    o_gate = sigmoid(gates[:, 3 * D : 4 * D])
    c_next = f_gate * c_prev + i_gate * g_cand
    h_next = o_gate * np.tanh(c_next)
    return h_next, c_next


if __name__ == "__main__":
    # Kiểm chứng cơ chế Cell State Highway: khi forget gate bias = +5.0 -> nhớ tín hiệu xuyên 100 bước!
    B, Dx, D = 2, 4, 3
    W = np.zeros((Dx + D, 4 * D))
    b = np.zeros(4 * D)
    b[0:D] = -10.0        # Input gate đóng
    b[D : 2 * D] = +6.0   # Forget gate mở gần 1.0 (sigmoid(6) ≈ 0.9975)
    b[3 * D : 4 * D] = 5.0
    h = np.zeros((B, D))
    c = np.array([[1.0, -0.5, 0.8], [0.2, 0.9, -0.4]])
    c0 = c.copy()
    for _ in range(100):
        h, c = lstm_step(np.zeros((B, Dx)), h, c, W, b)
    # Sau 100 bước, 0.9975^100 ≈ 0.78 -> tín hiệu trí nhớ vẫn còn nguyên ~78%!
    retention = float(np.linalg.norm(c) / np.linalg.norm(c0))
    assert 0.70 < retention < 0.85
    print(f"Lesson 03 LSTM Cell State 100-step retention verified: {retention * 100:.2f}%")
```

---
⬅️ [Bài 02 – Word2Vec](02-word-embeddings-and-word2vec-skipgram-from-scratch.md) · ➡️ [Bài 04 – Transformer Từ Đầu (Phần 1): Q/K/V & Multi-Head Attention](04-transformer-self-attention-and-multi-head-attention-from-scratch.md)
