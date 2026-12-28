# Lời giải Chi tiết — Module 07: NLP & Transformer From Scratch

⬅️ [Quay lại Đề bài Tập (`exercises/`)](../exercises/module-07-exercises.md) · 🏠 [Mục lục Module 07](../README.md)

---

## Phần A — Đáp án Tính tay & Suy dẫn

- **Bài 7.1:** $\operatorname{PPL} = e^{\ln 16} = \mathbf{16.0}$ — tại mỗi vị trí tiếp theo, mô hình bối rối ngang với việc chọn ngẫu nhiên đều trong 16 từ.
- **Bài 7.2:**
  1. $d_k = 4096 / 32 = \mathbf{128}$. Tensor `scores` có `shape = (2, 32, 512, 512)`.
  2. Tổng tham số: $4 \times 4096^2 = 4 \times 16.777.216 = \mathbf{67.108.864}$ tham số.
- **Bài 7.3:** Với $q_i, k_i$ độc lập kỳ vọng `0`, phương sai `1`, thì $\operatorname{Var}(\mathbf{q}^\top \mathbf{k}) = d_k = 128$ ($\text{std} \approx 11.3$). Giá trị lớn đẩy `Softmax` vào vùng bão hòa (`~1.0` ở 1 ô, `~0.0` ở mọi ô khác), làm Jacobian $p_i(\delta_{ij} - p_j) \approx 0$ gây triệt tiêu gradient!

---

## Phần B — Reference Solutions (Đã chạy kiểm chứng `RC=0`)

```python
from __future__ import annotations
import math
import numpy as np


def perplexity_from_ce_loss(mean_nll: float) -> float:
    return math.exp(mean_nll)


def scaled_dot_product_attention(
    Q: np.ndarray, K: np.ndarray, V: np.ndarray, causal: bool = False
) -> tuple[np.ndarray, np.ndarray]:
    d_k = Q.shape[-1]
    T = Q.shape[-2]
    scores = (Q @ K.swapaxes(-1, -2)) / math.sqrt(d_k)
    if causal:
        mask = np.triu(np.ones((T, T), dtype=bool), k=1)
        scores = np.where(mask, -1e9, scores)
    m = np.max(scores, axis=-1, keepdims=True)
    e = np.exp(scores - m)
    attn = e / np.sum(e, axis=-1, keepdims=True)
    return attn @ V, attn


def count_mha_params_no_bias(d_model: int) -> int:
    return 4 * d_model * d_model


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


if __name__ == "__main__":
    run_automated_tests()
```

---

## Phần C — Đáp án Trắc nghiệm
- **Câu 1 — B.**
- **Câu 2 — B.**
