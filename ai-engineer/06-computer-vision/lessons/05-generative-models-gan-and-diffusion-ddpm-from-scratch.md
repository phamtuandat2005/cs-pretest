# Bài 05. Mô hình Sinh Thị giác (Phần 2): GAN & Diffusion Models (DDPM) từ Đầu

> **Một câu tóm tắt cốt lõi:** Trong khi **GAN** học qua cuộc đấu trí mong manh giữa "kẻ làm giả" ($G$) và "chuyên gia soi giả" ($D$) dễ mắc *mode collapse*, **Diffusion Model (DDPM)** biến bài toán sinh ảnh khó khăn thành chuỗi hàng trăm bước **khử nhiễu Gaussian nhỏ dễ học** — đạt độ sắc nét và đa dạng vượt trội làm nền tảng cho Stable Diffusion, Flux và Sora!

- **Mục tiêu học tập (Learning Objectives):**
  - Giải thích phương trình **Minimax của GAN** (Goodfellow et al., 2014), điểm cân bằng Nash ($D^*(x) = 0.5$) và 2 khó khăn huấn luyện kinh điển (*Mode Collapse* và *Non-convergence*).
  - Hiểu trọn vẹn quy trình xuôi–ngược của **DDPM (*Denoising Diffusion Probabilistic Models* — Ho et al., NeurIPS 2020)**: công thức nhảy cóc $\mathbf{x}_t = \sqrt{\bar{\alpha}_t}\mathbf{x}_0 + \sqrt{1 - \bar{\alpha}_t}\boldsymbol{\epsilon}$ và hàm mất mát dự đoán nhiễu $\mathcal{L}_{\text{simple}} = \mathbb{E}[\lVert \boldsymbol{\epsilon} - \boldsymbol{\epsilon}_\theta(\mathbf{x}_t, t) \rVert_2^2]$.
  - Tự cài đặt **Lịch nhiễu Linear/Cosine $\beta_t, \alpha_t, \bar{\alpha}_t$**, quá trình thêm nhiễu thuận và bước khử nhiễu ngược DDPM bằng NumPy.
- **Kiến thức tiên quyết (Prerequisites):** [Bài 04 – Autoencoder & VAE](04-generative-models-autoencoder-and-vae-from-scratch.md), [Module 02 – Bài 05 (Phân phối Gaussian)](../../02-mathematics-for-ml/lessons/05-probability-statistics-and-bayes-for-ai.md).
- **Thời lượng tự học ước tính:** ~80 phút.

---

## 1. GAN (*Generative Adversarial Networks*) — Cơ chế Đối kháng & Điểm yếu

**GAN** huấn luyện đồng thời 2 mạng ngược lợi ích nhau:
$$\min_G \max_D V(D, G) = \mathbb{E}_{\mathbf{x} \sim p_{\text{data}}}[\ln D(\mathbf{x})] + \mathbb{E}_{\mathbf{z} \sim p(\mathbf{z})}[\ln(1 - D(G(\mathbf{z})))]$$
- Tại điểm tối ưu khi cố định $G$, $D^*(\mathbf{x}) = \frac{p_{\text{data}}(\mathbf{x})}{p_{\text{data}}(\mathbf{x}) + p_g(\mathbf{x})}$, và mục tiêu tối ưu hóa tương đương tối thiểu hóa **Phân kỳ Jensen–Shannon ($D_{\text{JS}}$)**. Khi $p_g = p_{\text{data}}$, $D^*(\mathbf{x}) = \mathbf{0.5}$ (chuyên gia không phân biệt nổi thật/giả!).
- **2 vấn đề kinh điển:** (1) **Mode Collapse:** Generator tìm ra 1 tấm ảnh chữ số `"1"` duy nhất lừa được Discriminator rồi cứ lặp lại mỗi chữ số `"1"` đó mà bỏ quên `"0, 2..9"`; (2) Hai mạng cập nhật cạnh tranh nên loss dao động không đơn điệu như học có giám sát.

---

## 2. Diffusion Model (DDPM) — Phá vỡ & Tái tạo Ảnh Từng Bước Nhỏ

1. **Quá trình Thuận (*Forward Diffusion Process — Cố định, KHÔNG cần học!*):** Chọn lịch phương sai tăng dần $0 < \beta_1 < \dots < \beta_T < 1$ (vd $T = 1000$). Đặt $\alpha_t = 1 - \beta_t$ và tích tích lũy $\bar{\alpha}_t = \prod_{s=1}^{t} \alpha_s$. Nhờ tính chất cộng của nhiễu Gaussian độc lập, ta **nhảy thẳng từ ảnh gốc $\mathbf{x}_0$ tới bước $t$ bất kỳ trong $O(1)$** (không cần lặp qua $t$ bước!):
   $$\mathbf{x}_t = \sqrt{\bar{\alpha}_t}\,\mathbf{x}_0 + \sqrt{1 - \bar{\alpha}_t}\,\boldsymbol{\epsilon}, \qquad \boldsymbol{\epsilon} \sim \mathcal{N}(\mathbf{0}, \mathbf{I})$$
   Khi $t = T$, $\bar{\alpha}_T \approx 0 \implies \mathbf{x}_T \approx \mathcal{N}(\mathbf{0}, \mathbf{I})$ (nhiễu trắng thuần túy!).
2. **Huấn luyện Mạng Khử nhiễu ($\boldsymbol{\epsilon}_\theta(\mathbf{x}_t, t)$ — thường là U-Net hoặc DiT *Diffusion Transformer*):**
   Bốc ngẫu nhiên 1 bước $t \in \{1..T\}$ và nhiễu $\boldsymbol{\epsilon} \sim \mathcal{N}(\mathbf{0}, \mathbf{I})$, trộn ra $\mathbf{x}_t$, rồi dạy mạng **đoán lại chính xác phần nhiễu $\boldsymbol{\epsilon}$ vừa trộn vào**:
   $$\mathcal{L}_{\text{DDPM}}(\theta) = \mathbb{E}_{\mathbf{x}_0, t, \boldsymbol{\epsilon}}\Big[\big\lVert \boldsymbol{\epsilon} - \boldsymbol{\epsilon}_\theta(\mathbf{x}_t, t) \big\rVert_2^2\Big]$$
3. **Quá trình Ngược (*Reverse Sampling*):** Bắt đầu từ nhiễu trắng $\mathbf{x}_T \sim \mathcal{N}(\mathbf{0}, \mathbf{I})$, lặp lùi $t = T, T-1, \dots, 1$:
   $$\mathbf{x}_{t-1} = \frac{1}{\sqrt{\alpha_t}}\left(\mathbf{x}_t - \frac{\beta_t}{\sqrt{1 - \bar{\alpha}_t}}\boldsymbol{\epsilon}_\theta(\mathbf{x}_t, t)\right) + \sqrt{\beta_t}\,\mathbf{z}$$
   *(với $\mathbf{z} \sim \mathcal{N}(\mathbf{0}, \mathbf{I})$ khi $t > 1$, và $\mathbf{z} = \mathbf{0}$ ở bước cuối $t = 1$).*

```mermaid
flowchart LR
    X0["Ảnh sạch x_0"] -->|"Forward q(x_t | x_0):<br/>sqrt(alpha_bar_t)*x_0 + sqrt(1-alpha_bar_t)*eps"| XT["Nhiễu trắng x_T ~ N(0, I)"]
    XT -->|"Reverse p_theta: Lặp T -> 1<br/>Mạng U-Net / DiT dự đoán eps_theta(x_t, t)"| Gen["Ảnh mới sắc nét x_0_hat"]
```

---

## 3. Triển khai Từ Đầu: Lịch Nhiễu DDPM & Kiểm chứng Khôi phục Ngược

```python
from __future__ import annotations
import math
import numpy as np


def make_ddpm_linear_schedule(
    num_steps: int = 1000, beta_start: float = 1e-4, beta_end: float = 0.02
) -> dict[str, np.ndarray]:
    betas = np.linspace(beta_start, beta_end, num_steps, dtype=np.float64)
    alphas = 1.0 - betas
    alpha_bars = np.cumprod(alphas)
    return {"betas": betas, "alphas": alphas, "alpha_bars": alpha_bars}


def ddpm_forward_sample(
    x0: np.ndarray, t_idx: int, schedule: dict[str, np.ndarray], eps: np.ndarray
) -> np.ndarray:
    """Lấy mẫu nhảy cóc x_t = sqrt(alpha_bar_t) * x_0 + sqrt(1 - alpha_bar_t) * eps."""
    a_bar = float(schedule["alpha_bars"][t_idx])
    return math.sqrt(a_bar) * x0 + math.sqrt(1.0 - a_bar) * eps


def ddpm_estimate_x0_from_eps(
    xt: np.ndarray, t_idx: int, schedule: dict[str, np.ndarray], pred_eps: np.ndarray
) -> np.ndarray:
    """Từ x_t và nhiễu dự đoán eps_theta, suy ngược x_0_hat (dùng trong Classifier-Free Guidance / DDIM)."""
    a_bar = float(schedule["alpha_bars"][t_idx])
    return (xt - math.sqrt(1.0 - a_bar) * pred_eps) / math.sqrt(a_bar)


if __name__ == "__main__":
    sched = make_ddpm_linear_schedule(num_steps=1000)
    assert sched["alpha_bars"][0] > 0.999 and sched["alpha_bars"][-1] < 1e-4  # Cuối chuỗi gần như nhiễu trắng!

    rng = np.random.default_rng(42)
    x0 = np.array([[0.8, -0.5, 0.2, 1.0]])
    eps = rng.normal(size=x0.shape)

    # Kiểm chứng nhảy cóc bước t = 500 rồi khôi phục x0 chính xác tuyệt đối nếu mô hình đoán đúng nhiễu eps!
    xt = ddpm_forward_sample(x0, t_idx=500, schedule=sched, eps=eps)
    x0_recovered = ddpm_estimate_x0_from_eps(xt, t_idx=500, schedule=sched, pred_eps=eps)
    assert np.allclose(x0_recovered, x0, atol=1e-12)
    print("Lesson 05 DDPM schedule verified! alpha_bar[0]=", round(float(sched["alpha_bars"][0]), 5), "alpha_bar[999]=", f"{sched['alpha_bars'][-1]:.2e}")
```

### Đánh giá Chất lượng Mô hình Sinh Ảnh (`FID`) & So sánh 3 Họ Mô hình

| Họ Mô hình Sinh | Ưu điểm chính | Nhược điểm chính | Thước đo chất lượng chuẩn |
|---|---|---|---|
| **VAE** | Huấn luyện ổn định, có không gian ẩn có cấu trúc, mã hóa & giải mã 1 bước nhanh | Ảnh thường hơi mờ do MSE | `ELBO / Reconstruction MSE` + `FID` |
| **GAN** | Sinh ảnh **1 bước cực nhanh**, độ sắc nét cao | Khó huấn luyện, dễ **Mode Collapse**, không ước lượng được likelihood | **`FID` (*Fréchet Inception Distance*)** — càng thấp càng tốt! |
| **Diffusion (DDPM / Latent Diffusion)** | **Đa dạng & sắc nét hàng đầu**, kiểm soát điều kiện dễ dàng (*Classifier-Free Guidance*) | Sinh mẫu **chậm** (nhiều bước lặp; cải thiện bằng `DDIM`, *Consistency Models*, *Flow Matching*) | `FID`, `CLIP Score` (khớp văn bản–ảnh) |

---
⬅️ [Bài 04 – Autoencoder & VAE](04-generative-models-autoencoder-and-vae-from-scratch.md) · 📝 [Làm Bài tập Module 06](../exercises/module-06-exercises.md)
