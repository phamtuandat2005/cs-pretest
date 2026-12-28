# Lời giải Chi tiết — Module 06: Computer Vision & Visual Generative AI

⬅️ [Quay lại Đề bài Tập (`exercises/`)](../exercises/module-06-exercises.md) · 🏠 [Mục lục Module 06](../README.md)

---

## Phần A — Đáp án Tính tay

- **Bài 6.1:** $H_{\text{out}} = W_{\text{out}} = \lfloor(112 + 2\cdot 1 - 3)/2\rfloor + 1 = 56 \implies$ `shape = (8, 128, 56, 56)`. Tổng tham số: $128 \times (64 \times 3 \times 3 + 1) = 128 \times 577 = \mathbf{73.856}$.
- **Bài 6.2:** Vùng giao là `[10, 10, 20, 20]` (diện tích `10 × 10 = 100`). Diện tích mỗi khung là `400`. Hợp = `400 + 400 - 100 = 700` $\implies \text{IoU} = \frac{100}{700} = \mathbf{\frac{1}{7} \approx 0.1429}$.
- **Bài 6.3:** $D_{\text{KL}} = \frac{1}{2}\big[(0^2 + 1 - 0 - 1) + (2^2 + 1 - 0 - 1)\big] = \frac{1}{2}(0 + 4) = \mathbf{2.0}$.

---

## Phần B — Reference Solutions (Đã chạy kiểm chứng `RC=0`)

```python
from __future__ import annotations
import math
import numpy as np


def conv2d_output_size(h_in: int, kernel_size: int, stride: int = 1, padding: int = 0) -> int:
    return (h_in + 2 * padding - kernel_size) // stride + 1


def vae_kl_divergence(mu: np.ndarray, log_var: np.ndarray) -> float:
    return float(np.mean(-0.5 * np.sum(1.0 + log_var - (mu ** 2) - np.exp(log_var), axis=-1)))


def dice_score_binary(pred_mask: np.ndarray, true_mask: np.ndarray, eps: float = 1e-6) -> float:
    p = np.asarray(pred_mask, dtype=np.float64).reshape(-1)
    y = np.asarray(true_mask, dtype=np.float64).reshape(-1)
    return float((2.0 * np.sum(p * y) + eps) / (np.sum(p) + np.sum(y) + eps))


def run_automated_tests() -> None:
    assert conv2d_output_size(112, 3, stride=2, padding=1) == 56
    assert conv2d_output_size(224, 7, stride=2, padding=3) == 112
    assert conv2d_output_size(28, 5, stride=1, padding=0) == 24
    assert math.isclose(vae_kl_divergence(np.array([[0.0, 2.0]]), np.array([[0.0, 0.0]])), 2.0, rel_tol=1e-12)
    assert math.isclose(vae_kl_divergence(np.zeros((3, 5)), np.zeros((3, 5))), 0.0, abs_tol=1e-12)
    p = np.array([[1, 1], [0, 0]], dtype=np.float64)
    y = np.array([[1, 0], [1, 0]], dtype=np.float64)
    assert math.isclose(dice_score_binary(p, y), 0.5, rel_tol=1e-5)
    print("ALL MODULE 06 AUTOMATED TESTS PASSED!")


if __name__ == "__main__":
    run_automated_tests()
```

---

## Phần C — Đáp án Trắc nghiệm
- **Câu 1 — B.** (Các phương án A, C, D không đúng mục đích của Reparameterization Trick).
- **Câu 2 — B.** (D là cơ chế của GAN, không phải DDPM).
