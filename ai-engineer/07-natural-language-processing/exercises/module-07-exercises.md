# Bài tập Thực hành — Module 07: NLP & Transformer From Scratch

⬅️ [Mục lục Module 07](../README.md) · ✅ [Lời giải Chi tiết (`solutions/`)](../solutions/module-07-solutions.md) · 📚 [Tài liệu tham khảo](../references.md)

---

## Phần A — Tính tay Attention, Shape, Tham số & Perplexity

- **Bài 7.1:** Một mô hình ngôn ngữ đạt `Cross-Entropy Loss` trung bình là `ln(16) ≈ 2.7726` trên tập kiểm tra. Tính **Perplexity (`PPL`)** của mô hình và giải thích ý nghĩa trực quan.
- **Bài 7.2:** Trong một khối Transformer Decoder-only có `d_model = 4096`, `num_heads = 32`, `B = 2`, `T = 512`:
  1. Tính `d_k` mỗi đầu Attention và `shape` của tensor trọng số Attention `scores` sau `Q @ K^T`.
  2. Tính số tham số của riêng 4 ma trận chiếu `W_q, W_k, W_v, W_o` (không bias).
- **Bài 7.3:** Giải thích bằng toán học vì sao nếu bỏ hệ số chia $\frac{1}{\sqrt{d_k}}$ trong Scaled Dot-Product Attention khi `d_k = 128`, gradient đi qua `Softmax` rất dễ bị tắt ngúm về `0`.

---

## Phần B — Lập trình từ Starter Code (Kèm Automated Tests)

```python
from __future__ import annotations
import math
import numpy as np


# ==================== STARTER CODE (HỌC VIÊN HOÀN THIỆN) ====================
def perplexity_from_ce_loss(mean_nll: float) -> float:
    """Tính PPL = exp(mean_nll)."""
    raise NotImplementedError("Hãy tự cài đặt perplexity_from_ce_loss")


def scaled_dot_product_attention(
    Q: np.ndarray, K: np.ndarray, V: np.ndarray, causal: bool = False
) -> tuple[np.ndarray, np.ndarray]:
    """Tính (output, attn_weights) cho Q, K, V shape (B, H, T, d_k)."""
    raise NotImplementedError("Hãy tự cài đặt scaled_dot_product_attention")


def count_mha_params_no_bias(d_model: int) -> int:
    """Tính tổng số tham số 4 ma trận chiếu W_q, W_k, W_v, W_o kích thước (d_model, d_model)."""
    raise NotImplementedError("Hãy tự cài đặt count_mha_params_no_bias")


# ==================== AUTOMATED TESTS (KHÔNG CHỈNH SỬA) ====================
def run_automated_tests() -> None:
    assert math.isclose(perplexity_from_ce_loss(math.log(16.0)), 16.0, rel_tol=1e-12)
    assert count_mha_params_no_bias(4096) == 67_108_864

    rng = np.random.default_rng(3)
    Q = rng.normal(size=(2, 3, 5, 8))
    K = rng.normal(size=(2, 3, 5, 8))
    V = rng.normal(size=(2, 3, 5, 8))
    out, attn = scaled_dot_product_attention(Q, K, V, causal=True)
    assert out.shape == (2, 3, 5, 8) and attn.shape == (2, 3, 5, 5)
    assert np.allclose(np.sum(attn, axis=-1), 1.0, atol=1e-12)
    assert np.all(np.triu(attn, k=1) < 1e-12)
    print("ALL MODULE 07 AUTOMATED TESTS PASSED!")
```

---

## Phần C — Trắc nghiệm Nhanh

**Câu 1:** Kiến trúc Transformer nào phù hợp nhất để làm mô hình **Embedding / Cross-Encoder Reranker** cho hệ thống tìm kiếm RAG?
- **A.** Decoder-only với Causal Mask.
- **B.** Encoder-only hai chiều (*bidirectional*, ví dụ BERT / BGE / E5) vì mỗi token nhìn được cả ngữ cảnh trái lẫn phải của câu!
- **C.** CNN 1D thuần túy không attention.
- **D.** N-gram 2-gram.

**Câu 2:** Đặc tính toán học nổi bật nhất của **RoPE (*Rotary Position Embedding*)** là gì?
- **A.** Ép mọi vector `Q` và `K` có tổng bằng `0`.
- **B.** Sau khi xoay `Q` ở vị trí $m$ và `K` ở vị trí $n$, tích vô hướng $\mathbf{q}_m^\top \mathbf{k}_n$ **chỉ phụ thuộc vào khoảng cách tương đối $(n - m)$**.
- **C.** Giảm độ phức tạp Attention từ $O(T^2)$ xuống $O(1)$.
- **D.** Thay thế hoàn toàn tầng `FFN / SwiGLU`.
