# Bài 05. Transformer Từ Đầu (Phần 2): Positional Encoding, `RoPE`, `FFN / SwiGLU` & 3 Kiến trúc

> **Một câu tóm tắt cốt lõi:** Self-Attention thuần túy hoàn toàn **"mù thứ tự"** (đảo chữ *"mèo cắn chó"* thành *"chó cắn mèo"* vẫn cho tập vector y hệt!); kết hợp thêm mã hóa vị trí (**Sinusoidal PE** hoặc **RoPE** xoay phức), **Pre-RMSNorm + Residual** và **FFN (`GELU`/`SwiGLU`)**, ta hoàn thiện **kiến trúc Transformer** — nền móng thống nhất của BERT, GPT, LLaMA, Claude, Gemini và ViT!

- **Mục tiêu học tập (Learning Objectives):**
  - Hiểu và tự cài đặt **Rotary Position Embedding (`RoPE` — Su et al., 2021)**, chứng minh vì sao tích vô hướng giữa `q_m` (xoay góc $m\theta$) và `k_n` (xoay góc $n\theta$) **chỉ phụ thuộc vào khoảng cách tương đối $(m - n)$**!
  - Lắp ráp trọn vẹn một **Decoder-Only Tiny Transformer Block (`Pre-RMSNorm -> MHA -> Residual -> Pre-RMSNorm -> FFN -> Residual`)** bằng thuần NumPy và đối chiếu mã chuẩn **`PyTorch 2.x`**.
  - Phân biệt rõ **Encoder-only (BERT)** vs **Decoder-only (GPT/LLaMA/Qwen)** vs **Encoder-Decoder (T5/BART)** để chọn đúng kiến trúc cho từng bài toán!
- **Kiến thức tiên quyết (Prerequisites):** [Bài 04 – Multi-Head Self-Attention](04-transformer-self-attention-and-multi-head-attention-from-scratch.md), [Module 04 – Bài 05 (RMSNorm & Residual)](../../04-deep-learning/lessons/05-initialization-normalization-dropout-and-residual-connections.md).
- **Thời lượng tự học ước tính:** ~90 phút.

---

## 1. Mã hóa Vị trí: Từ Sinusoidal PE (2017) đến `RoPE` (LLaMA / Qwen / DeepSeek)

- **Chứng minh tính mù thứ tự:** Nếu không có thông tin vị trí và tắt Causal Mask, hoán vị 2 hàng của đầu vào $X$ sẽ cho ra đúng 2 hàng đầu ra bị hoán vị tương ứng (*Permutation Equivariant*).
- **Sinusoidal PE (Vaswani et al., 2017):** Cộng trực tiếp vector sóng `sin/cos` tần số khác nhau vào embedding token đầu vào. Nhược điểm: khó ngoại suy mượt sang chuỗi dài hơn lúc train.
- **RoPE (*Rotary Position Embedding* — Su et al., 2021):** Không cộng vào embedding mà **xoay từng cặp tọa độ 2D** của **`Q` và `K`** (không xoay `V`!) theo góc $m \theta_i$ tương ứng vị trí $m$:
  $$R(m\theta_i) = \begin{bmatrix} \cos(m\theta_i) & -\sin(m\theta_i) \\ \sin(m\theta_i) & \cos(m\theta_i) \end{bmatrix}, \qquad \theta_i = \text{base}^{-2i / d_k}\; (\text{base} = 10000)$$
  Vì ma trận xoay trực giao thỏa $R(m\theta)^\top R(n\theta) = R\big((n - m)\theta\big)$, tích vô hướng Attention trở thành:
  $$\big(R(m\theta)\mathbf{q}\big)^\top \big(R(n\theta)\mathbf{k}\big) = \mathbf{q}^\top R\big((n - m)\theta\big)\mathbf{k}$$
  **Nội dung khớp phụ thuộc thuần túy vào khoảng cách tương đối $(n - m)$** — tuyệt đẹp về mặt toán học!

---

## 2. So sánh 3 Họ Kiến trúc Transformer

| Họ Kiến trúc | Mặt nạ Attention | Mục tiêu Tiền huấn luyện | Đại diện Tiêu biểu | Ứng dụng Mạnh nhất |
|---|---|---|---|---|
| **Encoder-only** | **Hai chiều (Full / Bidirectional)** | Masked Language Modeling (`MLM` — điền từ bị che) | **BERT, RoBERTa, BGE / E5 Embedding** | Phân loại, NER, **Embedding & Cross-Encoder Reranker cho RAG** (Module 09!) |
| **Decoder-only** | **Nhân quả (Causal Mask `j <= i`)** | Next-Token Prediction (Autoregressive CLM) | **GPT, Claude, Gemini, LLaMA, Qwen** | Sinh văn bản, suy luận, lập trình, chatbot, agent (**thống trị LLM hiện đại**) |
| **Encoder–Decoder** | Encoder 2 chiều + Cross-Attention + Decoder nhân quả | Span Corruption / Seq2Seq | **T5, BART, Whisper (Audio→Text)** | Dịch máy, tóm tắt văn bản dài, nhận dạng giọng nói |

- **Vì sao `Pre-LN` (`x + Attn(Norm(x))`) thắng `Post-LN` (`Norm(x + Attn(x))`)?** Ở `Pre-LN`, nhánh cộng tắt đi thẳng không bị kẹp qua `Norm`, giúp mạng sâu hàng trăm tầng hội tụ cực ổn định mà không nhạy cảm quá mức với warmup!

---

## 3. Triển khai Từ Đầu bằng NumPy: `RoPE` + Complete `TinyDecoderTransformer`

```python
from __future__ import annotations
import math
import numpy as np


def rms_norm(x: np.ndarray, gamma: np.ndarray, eps: float = 1e-6) -> np.ndarray:
    inv_rms = 1.0 / np.sqrt(np.mean(x ** 2, axis=-1, keepdims=True) + eps)
    return x * inv_rms * gamma


def apply_rope(x: np.ndarray, base: float = 10000.0) -> np.ndarray:
    """Áp dụng Rotary Position Embedding (RoPE) lên Q hoặc K có shape (B, H, T, d_k) với d_k chẵn."""
    B, H, T, d_k = x.shape
    assert d_k % 2 == 0, "d_k phải chẵn để ghép cặp xoay 2D"
    half = d_k // 2
    freqs = 1.0 / (base ** (np.arange(0, half, dtype=np.float64) * 2.0 / d_k))
    positions = np.arange(T, dtype=np.float64)
    angles = np.outer(positions, freqs)                # (T, d_k/2)
    cos_a = np.cos(angles)[None, None, :, :]           # (1, 1, T, d_k/2)
    sin_a = np.sin(angles)[None, None, :, :]

    x_even = x[..., 0::2]
    x_odd = x[..., 1::2]
    rot_even = x_even * cos_a - x_odd * sin_a
    rot_odd = x_even * sin_a + x_odd * cos_a
    out = np.empty_like(x)
    out[..., 0::2] = rot_even
    out[..., 1::2] = rot_odd
    return out


def silu(x: np.ndarray) -> np.ndarray:
    return x * np.where(x >= 0.0, 1.0 / (1.0 + np.exp(-x)), np.exp(x) / (1.0 + np.exp(x)))


class TinyTransformerLMScratch:
    """Transformer Decoder-Only hoàn chỉnh (Token Emb -> Pre-RMSNorm + Causal MHA w/ RoPE + SwiGLU FFN -> LM Head)."""

    def __init__(self, vocab_size: int, d_model: int, num_heads: int, d_ff: int, num_layers: int, seed: int = 42) -> None:
        self.vocab_size = vocab_size
        self.d_model = d_model
        self.num_heads = num_heads
        self.d_k = d_model // num_heads
        rng = np.random.default_rng(seed)
        s = 1.0 / math.sqrt(d_model)

        self.tok_emb = rng.normal(0.0, 0.02, size=(vocab_size, d_model))
        self.layers = []
        for _ in range(num_layers):
            self.layers.append({
                "norm1": np.ones(d_model),
                "Wq": rng.normal(0.0, s, (d_model, d_model)),
                "Wk": rng.normal(0.0, s, (d_model, d_model)),
                "Wv": rng.normal(0.0, s, (d_model, d_model)),
                "Wo": rng.normal(0.0, s, (d_model, d_model)),
                "norm2": np.ones(d_model),
                # SwiGLU FFN (giống LLaMA / Qwen): (silu(x W_gate) * (x W_up)) @ W_down
                "W_gate": rng.normal(0.0, s, (d_model, d_ff)),
                "W_up": rng.normal(0.0, s, (d_model, d_ff)),
                "W_down": rng.normal(0.0, 1.0 / math.sqrt(d_ff), (d_ff, d_model)),
            })
        self.norm_f = np.ones(d_model)
        # Weight Tying: dùng chung ma trận nhúng tok_emb.T cho đầu ra lm_head!

    def forward(self, input_ids: np.ndarray) -> np.ndarray:
        B, T = input_ids.shape
        x = self.tok_emb[input_ids]  # (B, T, D)
        causal_mask = np.triu(np.ones((T, T), dtype=bool), k=1)[None, None, :, :]

        for blk in self.layers:
            h = rms_norm(x, blk["norm1"])
            Q = apply_rope((h @ blk["Wq"]).reshape(B, T, self.num_heads, self.d_k).transpose(0, 2, 1, 3))
            K = apply_rope((h @ blk["Wk"]).reshape(B, T, self.num_heads, self.d_k).transpose(0, 2, 1, 3))
            V = (h @ blk["Wv"]).reshape(B, T, self.num_heads, self.d_k).transpose(0, 2, 1, 3)

            scores = (Q @ K.transpose(0, 1, 3, 2)) / math.sqrt(self.d_k)
            scores = np.where(causal_mask, -1e9, scores)
            m = np.max(scores, axis=-1, keepdims=True)
            ex = np.exp(scores - m)
            attn = ex / np.sum(ex, axis=-1, keepdims=True)
            ctx = (attn @ V).transpose(0, 2, 1, 3).reshape(B, T, self.d_model)
            x = x + (ctx @ blk["Wo"])  # Residual 1

            h2 = rms_norm(x, blk["norm2"])
            ffn = (silu(h2 @ blk["W_gate"]) * (h2 @ blk["W_up"])) @ blk["W_down"]
            x = x + ffn                # Residual 2

        logits = rms_norm(x, self.norm_f) @ self.tok_emb.T  # (B, T, vocab_size)
        return logits


if __name__ == "__main__":
    # 1. Kiểm chứng bất biến khoảng cách tương đối của RoPE: q(m=2)·k(n=5) == q(m=17)·k(n=20)!
    rng = np.random.default_rng(1)
    q_vec = rng.normal(size=(1, 1, 1, 8))
    k_vec = rng.normal(size=(1, 1, 1, 8))
    Q_seq = apply_rope(np.repeat(q_vec, 25, axis=2))
    K_seq = apply_rope(np.repeat(k_vec, 25, axis=2))
    dot_2_5 = float(np.dot(Q_seq[0, 0, 2], K_seq[0, 0, 5]))
    dot_17_20 = float(np.dot(Q_seq[0, 0, 17], K_seq[0, 0, 20]))
    assert math.isclose(dot_2_5, dot_17_20, rel_tol=1e-12)

    # 2. Chạy Tiny Decoder-Only Transformer (B=2, T=10 -> logits (2, 10, 64))
    model = TinyTransformerLMScratch(vocab_size=64, d_model=32, num_heads=4, d_ff=80, num_layers=2)
    tokens = np.array([[1, 5, 9, 12, 3, 7, 2, 4, 8, 6], [4, 2, 15, 0, 9, 3, 1, 8, 5, 2]])
    logits = model.forward(tokens)
    assert logits.shape == (2, 10, 64) and np.all(np.isfinite(logits))
    print("Lesson 05 RoPE & Tiny Transformer LM verified! Logits shape:", logits.shape)
```

---

## 4. Mã Đối chiếu PyTorch 2.x (Dùng `F.scaled_dot_product_attention` kích hoạt FlashAttention!) *(AST-checked, chưa chạy runtime cục bộ)*

```python
import torch
import torch.nn as nn
import torch.nn.functional as F


class PyTorchCausalBlock(nn.Module):
    def __init__(self, d_model: int, n_heads: int, d_ff: int) -> None:
        super().__init__()
        self.n_heads = n_heads
        self.d_k = d_model // n_heads
        self.norm1 = nn.RMSNorm(d_model)
        self.qkv = nn.Linear(d_model, 3 * d_model, bias=False)
        self.wo = nn.Linear(d_model, d_model, bias=False)
        self.norm2 = nn.RMSNorm(d_model)
        self.ffn = nn.Sequential(nn.Linear(d_model, d_ff, bias=False), nn.SiLU(), nn.Linear(d_ff, d_model, bias=False))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, T, D = x.shape
        q, k, v = self.qkv(self.norm1(x)).chunk(3, dim=-1)
        q = q.view(B, T, self.n_heads, self.d_k).transpose(1, 2)
        k = k.view(B, T, self.n_heads, self.d_k).transpose(1, 2)
        v = v.view(B, T, self.n_heads, self.d_k).transpose(1, 2)
        # Tự động kích hoạt FlashAttention / Memory-Efficient kernel trên GPU hỗ trợ!
        ctx = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        x = x + self.wo(ctx.transpose(1, 2).contiguous().view(B, T, D))
        return x + self.ffn(self.norm2(x))
```

---
⬅️ [Bài 04 – Self-Attention & Multi-Head Attention](04-transformer-self-attention-and-multi-head-attention-from-scratch.md) · 📝 [Làm Bài tập Module 07](../exercises/module-07-exercises.md)
