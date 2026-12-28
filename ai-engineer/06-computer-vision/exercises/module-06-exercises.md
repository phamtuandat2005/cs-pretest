# Bài tập Thực hành — Module 06: Computer Vision & Visual Generative AI

⬅️ [Mục lục Module 06](../README.md) · ✅ [Lời giải Chi tiết (`solutions/`)](../solutions/module-06-solutions.md) · 📚 [Tài liệu tham khảo](../references.md)

---

## Phần A — Tính tay Output Shape, Tham số, IoU & ELBO

- **Bài 6.1:** Một tầng `Conv2d(in_channels=64, out_channels=128, kernel_size=3, stride=2, padding=1)` nhận tensor `(B=8, C=64, H=112, W=112)`. Tính `shape` đầu ra và tổng số tham số (gồm `bias`).
- **Bài 6.2:** Cho 2 khung bao `A = [0, 0, 20, 20]` và `B = [10, 10, 30, 30]`. Tính tay giá trị `IoU(A, B)`.
- **Bài 6.3:** Với một vector tiềm ẩn **VAE** 2 chiều có $\boldsymbol{\mu} = [0.0, 2.0]^\top$ và $\log \boldsymbol{\sigma}^2 = [0.0, 0.0]^\top$, tính giá trị $D_{\text{KL}}(q(\mathbf{z}\mid\mathbf{x}) \parallel \mathcal{N}(\mathbf{0}, \mathbf{I}))$.

---

## Phần B — Lập trình từ Starter Code (Kèm Automated Tests)

```python
from __future__ import annotations
import math
import numpy as np


# ==================== STARTER CODE (HỌC VIÊN HOÀN THIỆN) ====================
def conv2d_output_size(h_in: int, kernel_size: int, stride: int = 1, padding: int = 0) -> int:
    """Tính H_out = floor((h_in + 2*padding - kernel_size) / stride) + 1."""
    raise NotImplementedError("Hãy tự cài đặt conv2d_output_size")


def vae_kl_divergence(mu: np.ndarray, log_var: np.ndarray) -> float:
    """Tính trung bình trên batch của -0.5 * sum(1 + log_var - mu^2 - exp(log_var), axis=-1)."""
    raise NotImplementedError("Hãy tự cài đặt vae_kl_divergence")


def dice_score_binary(pred_mask: np.ndarray, true_mask: np.ndarray, eps: float = 1e-6) -> float:
    """Tính hệ số Dice = (2 * sum(p*y) + eps) / (sum(p) + sum(y) + eps)."""
    raise NotImplementedError("Hãy tự cài đặt dice_score_binary")


# ==================== AUTOMATED TESTS (KHÔNG CHỈNH SỬA) ====================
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
```

---

## Phần C — Trắc nghiệm Nhanh

**Câu 1:** Tại sao **VAE** dùng **Reparameterization Trick** $\mathbf{z} = \boldsymbol{\mu} + \boldsymbol{\sigma} \odot \boldsymbol{\epsilon}$?
- **A.** Để giảm kích thước ảnh từ 224×224 xuống 14×14.
- **B.** Để tách biến ngẫu nhiên $\boldsymbol{\epsilon} \sim \mathcal{N}(\mathbf{0}, \mathbf{I})$ ra khỏi đường tính đạo hàm, cho phép lan truyền ngược (*backprop*) đi xuyên qua bước lấy mẫu về $\boldsymbol{\mu}$ và $\log \boldsymbol{\sigma}^2$.
- **C.** Để biến hàm mất mát thành hàm lồi.
- **D.** Để loại bỏ hoàn toàn số hạng KL.

**Câu 2:** Trong **DDPM**, mục tiêu huấn luyện chuẩn $\mathcal{L}_{\text{simple}}$ dạy mạng U-Net / DiT dự đoán đại lượng nào?
- **A.** Giá trị pixel trung bình của toàn bộ tập dữ liệu.
- **B.** Chính phần nhiễu Gaussian $\boldsymbol{\epsilon}$ đã được trộn vào ảnh sạch $\mathbf{x}_0$ ở bước thời gian $t$.
- **C.** Ma trận hiệp phương sai kích thước $D \times D$.
- **D.** Xác suất nhãn thật giả từ Discriminator.
