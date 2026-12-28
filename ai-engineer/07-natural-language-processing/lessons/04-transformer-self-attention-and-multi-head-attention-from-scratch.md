# Bài 04. Transformer Từ Đầu (Phần 1): `Query/Key/Value`, Scaled Dot-Product & Multi-Head Attention

> **Một câu tóm tắt cốt lõi:** **Self-Attention** cho phép mọi cặp token $(i, j)$ trong câu **trực tiếp "nhắn tin" cho nhau chỉ qua đúng `1` bước tính song song $O(1)$ độ dài đường truyền** (phá bỏ hoàn toàn nút cổ chai tuần tự $O(T)$ của RNN!) — với cái giá phải trả là bộ nhớ và chi phí tính toán bậc hai **$O(T^2)$** theo độ dài chuỗi $T$.

- **Mục tiêu học tập (Learning Objectives):**
  - Hiểu trực giác truy hồi thông tin của bộ ba **Query (`Q`), Key (`K`), Value (`V`)** và tính tay trọn vẹn một ma trận Attention $2 \times 2$!
  - **Chứng minh bằng xác suất** vì sao bắt buộc phải chia tích vô hướng $QK^\top$ cho **$\sqrt{d_k}$** trước khi đưa vào `Softmax` (tránh bão hòa gradient về `0` khi $d_k$ lớn!).
  - Theo dõi chính xác từng **`shape` tensor** trong **Multi-Head Attention (MHA)**: `(B, T, D) -> (B, H, T, d_k) -> (B, H, T, T) -> (B, T, D)`.
  - Tự cài đặt **`MultiHeadSelfAttention`** bằng thuần NumPy có hỗ trợ **Causal Mask** (kiểm chứng tương lai không bao giờ rò rỉ về quá khứ!).
- **Kiến thức tiên quyết (Prerequisites):** [Bài 03 – RNN/LSTM & Seq2Seq Attention](03-sequence-modeling-rnn-lstm-gru-and-seq2seq-attention.md), [Module 02 – Bài 02 & 05 (Nhân ma trận 4D, Phương sai & Log-Sum-Exp)](../../02-mathematics-for-ml/README.md).
- **Thời lượng tự học ước tính:** ~95 phút.

---

## 1. Trực giác `Q / K / V` (Từ điển Tra cứu Mềm — Soft Dictionary Lookup)

Hãy tưởng tượng bạn bước vào thư viện:
- **Query (`Q` — Câu hỏi tìm kiếm):** *"Tôi là đại từ `'nó'`, tôi đang tìm danh từ số ít chỉ đồ vật/động vật xuất hiện trước đó!"*
- **Key (`K` — Nhãn mục lục trên từng cuốn sách/token):** Mỗi token công bố đặc điểm mình có thể trả lời (*`'Con mèo'`: danh từ, động vật, số ít!*).
- **Value (`V` — Nội dung tri thức thực sự bên trong):** Thông tin ngữ nghĩa sẽ được gom trộn lại theo độ khớp!

$$\operatorname{Attention}(Q, K, V) = \operatorname{softmax}\!\left(\frac{Q K^\top}{\sqrt{d_k}} + M\right) V$$

trong đó **$M$ là Mặt nạ Nhân quả (*Causal Mask*)** cho mô hình sinh văn bản (**Decoder-only GPT/LLaMA**): `M[i, j] = 0` nếu $j \le i$ (được phép nhìn quá khứ & chính mình) và **`M[i, j] = -inf`** nếu $j > i$ (cấm nhìn trộm tương lai — sau `softmax`, $e^{-\infty} = \mathbf{0.0}$ tuyệt đối!).

---

## 2. Chứng minh Toán học: Tại sao Phải Chia cho $\sqrt{d_k}$?

Giả sử các tọa độ của vector $\mathbf{q} \in \mathbb{R}^{d_k}$ và $\mathbf{k} \in \mathbb{R}^{d_k}$ độc lập, kỳ vọng bằng `0` và phương sai bằng `1` ($\mathbb{E}[q_i] = \mathbb{E}[k_i] = 0, \operatorname{Var}(q_i) = \operatorname{Var}(k_i) = 1$).
Tính kỳ vọng và phương sai của tích vô hướng $s = \mathbf{q}^\top \mathbf{k} = \sum_{i=1}^{d_k} q_i k_i$:
- $\mathbb{E}[s] = \sum_{i=1}^{d_k} \mathbb{E}[q_i]\mathbb{E}[k_i] = 0$.
- $\operatorname{Var}(s) = \sum_{i=1}^{d_k} \operatorname{Var}(q_i k_i) = \sum_{i=1}^{d_k} 1 = \mathbf{d_k}$ ($\implies$ độ lệch chuẩn $= \sqrt{d_k}$!).

Khi $d_k = 64$ hoặc `128`, nếu không chia $\sqrt{d_k}$, các điểm số $QK^\top$ dễ văng lên $\pm 20 \dots \pm 30$. Đưa vector có đỉnh `25` vào `Softmax`, xác suất dồn `99.9999%` vào duy nhất 1 vị trí (**đỉnh nhọn bão hòa**), khiến đạo hàm Jacobian $p_i(\delta_{ij} - p_j) \approx \mathbf{0}$ — **Attention bị tê liệt gradient ngay từ bước đầu!** Chia cho $\sqrt{d_k}$ ép phương sai quay về đúng:
$$\operatorname{Var}\!\left(\frac{\mathbf{q}^\top \mathbf{k}}{\sqrt{d_k}}\right) = \frac{d_k}{d_k} = \mathbf{1}$$

---

## 3. Sơ đồ Theo dõi Chính xác `Tensor Shape` trong Multi-Head Attention (`B, T, D`)

Thay vì 1 đầu Attention duy nhất chỉ tập trung vào 1 kiểu quan hệ, **Multi-Head Attention** chia chiều `D` thành `H` đầu song song, mỗi đầu có chiều $d_k = D / H$ (ví dụ `D = 512, H = 8 => d_k = 64`) để đầu 1 bắt quan hệ ngữ pháp chủ–vị, đầu 2 bắt đại từ thay thế, đầu 3 bắt từ đứng liền trước!

```mermaid
flowchart LR
    X["Đầu vào X<br/>(B, T, D)"] -->|"Chiếu tuyến tính W_q, W_k, W_v"| QKV["Q, K, V<br/>(B, T, D)"]
    QKV -->|"Reshape (B, T, H, d_k)<br/>+ Transpose(1, 2)"| Split["Q_h, K_h, V_h<br/>(B, H, T, d_k)"]
    Split -->|"Q_h @ K_h^T / sqrt(d_k)<br/>+ Causal Mask + Softmax"| Attn["Trọng số A<br/>(B, H, T, T)"]
    Attn -->|"A @ V_h"| OutH["Ngữ cảnh theo đầu<br/>(B, H, T, d_k)"]
    OutH -->|"Transpose(1, 2)<br/>+ Reshape + Chiếu W_o"| Y["Đầu ra Y<br/>(B, T, D)"]
```

- **Chi phí tham số:** `W_q, W_k, W_v, W_o` mỗi ma trận kích thước `D × D` $\implies$ tổng **`4 D^2`** tham số (chưa tính bias; hầu hết LLM hiện đại như LLaMA bỏ bias trong QKV/O!).

---

## 4. Triển khai Từ Đầu bằng NumPy (`MultiHeadSelfAttention` + Kiểm chứng Nhân quả!)

```python
from __future__ import annotations
import math
import numpy as np


def stable_softmax(x: np.ndarray, axis: int = -1) -> np.ndarray:
    m = np.max(x, axis=axis, keepdims=True)
    e = np.exp(x - m)
    return e / np.sum(e, axis=axis, keepdims=True)


class MultiHeadSelfAttentionScratch:
    """Multi-Head Self-Attention tự cài từ đầu bằng NumPy (theo dõi chặt mọi chiều tensor!)."""

    def __init__(self, d_model: int, num_heads: int, rng: np.random.Generator) -> None:
        assert d_model % num_heads == 0, "d_model phải chia hết cho num_heads"
        self.d_model = d_model
        self.num_heads = num_heads
        self.d_k = d_model // num_heads

        scale = 1.0 / math.sqrt(d_model)
        self.W_q = rng.normal(0.0, scale, size=(d_model, d_model))
        self.W_k = rng.normal(0.0, scale, size=(d_model, d_model))
        self.W_v = rng.normal(0.0, scale, size=(d_model, d_model))
        self.W_o = rng.normal(0.0, scale, size=(d_model, d_model))

    def forward(self, x: np.ndarray, causal: bool = True) -> tuple[np.ndarray, np.ndarray]:
        # x: (B, T, D)
        B, T, D = x.shape
        assert D == self.d_model

        Q = (x @ self.W_q).reshape(B, T, self.num_heads, self.d_k).transpose(0, 2, 1, 3)  # (B, H, T, d_k)
        K = (x @ self.W_k).reshape(B, T, self.num_heads, self.d_k).transpose(0, 2, 1, 3)  # (B, H, T, d_k)
        V = (x @ self.W_v).reshape(B, T, self.num_heads, self.d_k).transpose(0, 2, 1, 3)  # (B, H, T, d_k)

        # (B, H, T, d_k) @ (B, H, d_k, T) -> (B, H, T, T)
        scores = (Q @ K.transpose(0, 1, 3, 2)) / math.sqrt(self.d_k)

        if causal:
            # Tam giác trên (k=1) là các vị trí tương lai j > i -> cộng -inf!
            upper_mask = np.triu(np.ones((T, T), dtype=bool), k=1)
            scores = np.where(upper_mask[None, None, :, :], -1e9, scores)

        attn_weights = stable_softmax(scores, axis=-1)              # (B, H, T, T)
        context = attn_weights @ V                                  # (B, H, T, d_k)
        merged = context.transpose(0, 2, 1, 3).reshape(B, T, D)     # (B, T, D)
        out = merged @ self.W_o                                     # (B, T, D)
        return out, attn_weights


if __name__ == "__main__":
    rng = np.random.default_rng(2026)
    mha = MultiHeadSelfAttentionScratch(d_model=16, num_heads=4, rng=rng)
    x = rng.normal(size=(2, 6, 16))
    y, weights = mha.forward(x, causal=True)
    assert y.shape == (2, 6, 16) and weights.shape == (2, 4, 6, 6)

    # 1. Tổng xác suất mỗi hàng bằng 1.0, và vùng tương lai (j > i) bằng đúng 0.0!
    assert np.allclose(np.sum(weights, axis=-1), 1.0, atol=1e-12)
    assert np.all(np.triu(weights, k=1) < 1e-12)

    # 2. Kiểm chứng bất biến nhân quả nghiêm ngặt: sửa mạnh token tương lai t=4, t=5
    # thì đầu ra tại t=0, 1, 2, 3 KHÔNG ĐƯỢC thay đổi dù chỉ 1e-15!
    x_mod = x.copy()
    x_mod[:, 4:, :] += 999.0
    y_mod, _ = mha.forward(x_mod, causal=True)
    assert np.allclose(y[:, :4, :], y_mod[:, :4, :], atol=1e-12)

    # 3. Kiểm chứng lý do chia sqrt(d_k): phương sai tích vô hướng giảm từ d_k = 128 về ~1.0!
    q_big = rng.normal(size=(10000, 128))
    k_big = rng.normal(size=(10000, 128))
    raw_dots = np.sum(q_big * k_big, axis=-1)
    assert 115.0 < float(np.var(raw_dots)) < 145.0
    assert 0.9 < float(np.var(raw_dots / math.sqrt(128.0))) < 1.15
    print("Lesson 04 Multi-Head Self-Attention verified! Raw var=", round(float(np.var(raw_dots)), 1), "-> Scaled var=", round(float(np.var(raw_dots / math.sqrt(128.0))), 3))
```

---
⬅️ [Bài 03 – RNN/LSTM/GRU & Attention](03-sequence-modeling-rnn-lstm-gru-and-seq2seq-attention.md) · ➡️ [Bài 05 – Positional Encoding, `RoPE`, `FFN/SwiGLU` & Toàn bộ Transformer](05-transformer-positional-encoding-rope-ffn-and-full-architecture.md)
