# Bài 04. Mô hình Sinh Thị giác (Phần 1): Autoencoder & Variational Autoencoder (VAE)

> **Một câu tóm tắt cốt lõi:** Generative AI không chỉ là LLM! **Autoencoder** học nén và tái tạo dữ liệu qua cổ chai (*bottleneck*), còn **VAE (*Variational Autoencoder*)** ép không gian ẩn (*latent space*) tuân theo phân phối chuẩn $\mathcal{N}(\mathbf{0}, \mathbf{I})$ bằng **hàm ELBO** và **Reparameterization Trick**, biến nó thành một "bản đồ liên tục" cho phép lấy mẫu sinh ra ảnh mới hoàn toàn!

- **Mục tiêu học tập (Learning Objectives):**
  - Giải thích vì sao một **Autoencoder tất định** bị "lỗ thủng" trong không gian ẩn nên không phù hợp để sinh dữ liệu ngẫu nhiên.
  - Hiểu và viết được **ELBO Loss** ($\text{Reconstruction Loss} + \beta \cdot D_{\text{KL}}\big(\mathcal{N}(\boldsymbol{\mu}, \operatorname{diag}(\boldsymbol{\sigma}^2)) \parallel \mathcal{N}(\mathbf{0}, \mathbf{I})\big)$) cùng công thức dạng đóng của KL hai phân phối Gaussian.
  - Giải thích vì sao thao tác lấy mẫu trực tiếp $\mathbf{z} \sim \mathcal{N}(\boldsymbol{\mu}, \boldsymbol{\sigma}^2)$ **chặn đứng Backpropagation**, và chứng minh cách **Reparameterization Trick** $\mathbf{z} = \boldsymbol{\mu} + \boldsymbol{\sigma} \odot \boldsymbol{\epsilon}$ mở thông dòng đạo hàm!
- **Kiến thức tiên quyết (Prerequisites):** [Module 02 – Bài 05 (Gaussian & KL Divergence)](../../02-mathematics-for-ml/lessons/05-probability-statistics-and-bayes-for-ai.md), [Module 04 – Bài 03 (Backprop)](../../04-deep-learning/lessons/03-computational-graph-and-matrix-backpropagation-from-scratch.md).
- **Thời lượng tự học ước tính:** ~75 phút.

---

## 1. Từ Autoencoder Nén dữ liệu $\to$ VAE Sinh dữ liệu (và Trái tim của Stable Diffusion!)

- **Autoencoder (AE):** Gồm `Encoder` nén $\mathbf{x} \in \mathbb{R}^{D}$ xuống vector cổ chai $\mathbf{z} \in \mathbb{R}^{d}$ ($d \ll D$) và `Decoder` tái tạo $\hat{\mathbf{x}}$ tối thiểu hóa $\lVert \mathbf{x} - \hat{\mathbf{x}} \rVert_2^2$. **Điểm yếu khi sinh:** AE tự do giấu ảnh con chó ở `(z=50, -12)` và ảnh con mèo ở `(-80, +33)` với khoảng trống mênh mông vô nghĩa ở giữa — lấy mẫu ngẫu nhiên $\mathbf{z}$ ra ảnh rác!
- **Variational Autoencoder (VAE — Kingma & Welling, ICLR 2014):** Thay vì xuất 1 điểm cứng, `Encoder` xuất **hai vector** định nghĩa một phân phối Gaussian: trung bình $\boldsymbol{\mu}(\mathbf{x})$ và log-phương sai $\log \boldsymbol{\sigma}^2(\mathbf{x})$ (dự đoán $\log \sigma^2$ thay vì $\sigma$ giúp giá trị không bị chặn âm và ổn định số học!).

### Công thức Hàm Mất mát ELBO & Reparameterization Trick

$$\mathcal{L}_{\text{VAE}} = \underbrace{\lVert \mathbf{x} - \hat{\mathbf{x}} \rVert_2^2}_{\text{1. Tái tạo rõ nét (Likelihood)}} + \underbrace{\frac{1}{2}\sum_{j=1}^{d}\left(\mu_j^2 + \sigma_j^2 - \log \sigma_j^2 - 1\right)}_{\text{2. Phạt } D_{\text{KL}}(q(\mathbf{z}\mid\mathbf{x}) \parallel \mathcal{N}(\mathbf{0}, \mathbf{I}))}$$

- **Vai trò của số hạng KL:** Kiểm tra khi $\mu_j = 0$ và $\sigma_j^2 = 1$ ($\log \sigma_j^2 = 0$): KL $= \frac{1}{2}(0 + 1 - 0 - 1) = \mathbf{0}$! Bất kỳ sự lệch tâm hoặc co cụm thành nhọn ($\sigma_j \to 0$) nào đều bị phạt nặng, kéo toàn bộ dữ liệu phủ kín liên tục quanh gốc $\mathcal{N}(\mathbf{0}, \mathbf{I})$!
- **Reparameterization Trick (Biến ngẫu nhiên không nhận đạo hàm!):** Nếu gọi thẳng `z = rng.normal(mu, sigma)`, nút lấy mẫu ngẫu nhiên là hộp đen không khả vi theo `mu` và `sigma`. Ta **tách phần ngẫu nhiên ra ngoài** thành $\boldsymbol{\epsilon} \sim \mathcal{N}(\mathbf{0}, \mathbf{I})$ cố định độc lập:
  $$\mathbf{z} = \boldsymbol{\mu} + \exp\left(\tfrac{1}{2}\log \boldsymbol{\sigma}^2\right) \odot \boldsymbol{\epsilon} \implies \frac{\partial \mathbf{z}}{\partial \boldsymbol{\mu}} = \mathbf{1}, \qquad \frac{\partial \mathbf{z}}{\partial \boldsymbol{\sigma}} = \boldsymbol{\epsilon}$$
  Cả hai đạo hàm đều hoàn toàn tất định và thông suốt! *(Liên hệ thực tế: Các hệ thống **Stable Diffusion / Flux** nén ảnh `1024×1024×3` xuống không gian ẩn `128×128×4` bằng **VAE** trước khi chạy khuếch tán **Latent Diffusion** — tiết kiệm **48× bộ nhớ**!)*

```mermaid
flowchart LR
    X["Ảnh x"] --> Enc["Encoder"]
    Enc --> Mu["mu (B, d)"]
    Enc --> LogVar["log_var (B, d)"]
    Eps["Nhiễu ngoài eps ~ N(0, I)"] --> Z["z = mu + exp(0.5*log_var) * eps<br/>(Đạo hàm chảy mượt về mu, log_var!)"]
    Mu & LogVar --> Z
    Z --> Dec["Decoder"] --> Xhat["Ảnh tái tạo x_hat"]
```

---

## 2. Triển khai Từ Đầu: VAE Reparameterization & ELBO Loss kèm Kiểm chứng Gradient

```python
from __future__ import annotations
import math
import numpy as np


def vae_reparameterize_and_elbo(
    x: np.ndarray,
    x_recon: np.ndarray,
    mu: np.ndarray,
    log_var: np.ndarray,
    eps: np.ndarray,
    beta: float = 1.0,
) -> tuple[np.ndarray, float, float, float]:
    """Tính z = mu + std * eps, Reconstruction MSE, Gaussian KL dạng đóng và tổng ELBO loss."""
    std = np.exp(0.5 * log_var)
    z = mu + std * eps

    # Reconstruction loss (tổng trên chiều đặc trưng D, trung bình trên batch B)
    recon_loss = float(np.mean(np.sum((x - x_recon) ** 2, axis=-1)))
    # D_KL(N(mu, diag(var)) || N(0, I)) = -0.5 * sum(1 + log_var - mu^2 - exp(log_var))
    kl_per_sample = -0.5 * np.sum(1.0 + log_var - (mu ** 2) - np.exp(log_var), axis=-1)
    kl_loss = float(np.mean(kl_per_sample))
    total_loss = recon_loss + beta * kl_loss
    return z, total_loss, recon_loss, kl_loss


if __name__ == "__main__":
    # 1. Kiểm chứng KL = 0 đúng khi mu = 0, log_var = 0 (var = 1)
    zeros = np.zeros((4, 8))
    rng = np.random.default_rng(7)
    eps = rng.normal(size=(4, 8))
    z, total, recon, kl = vae_reparameterize_and_elbo(zeros, zeros, zeros, zeros, eps)
    assert math.isclose(kl, 0.0, abs_tol=1e-12) and math.isclose(total, 0.0, abs_tol=1e-12)

    # 2. Kiểm chứng khi mu lệch [1.0, 1.0], log_var = 0 -> KL = 0.5 * (1^2 + 1^2) = 1.0!
    mu_shift = np.ones((2, 2))
    _, _, _, kl_shift = vae_reparameterize_and_elbo(
        np.zeros((2, 2)), np.zeros((2, 2)), mu_shift, np.zeros((2, 2)), np.zeros((2, 2))
    )
    assert math.isclose(kl_shift, 1.0, rel_tol=1e-12)

    # 3. Kiểm chứng Reparameterization Trick bảo toàn đúng moment N(mu, exp(log_var))
    mu_t = np.full((5000, 1), 3.0)
    lv_t = np.full((5000, 1), math.log(4.0))  # std = 2.0
    z_samp, _, _, _ = vae_reparameterize_and_elbo(
        mu_t, mu_t, mu_t, lv_t, rng.normal(size=(5000, 1))
    )
    assert abs(float(np.mean(z_samp)) - 3.0) < 0.1 and abs(float(np.std(z_samp)) - 2.0) < 0.1
    print("Lesson 04 VAE ELBO & Reparameterization verified! Mean=", round(float(np.mean(z_samp)), 3), "Std=", round(float(np.std(z_samp)), 3))
```

- **Đánh giá hạn chế của VAE:** Do dùng mất mát MSE (ưu tiên trung bình cộng các khả năng có thể xảy ra), ảnh sinh ra bởi VAE đơn thuần thường hơi **mờ (*blurry*)** so với GAN và Diffusion — lý do dẫn tới Bài 05 ngay sau đây!

---
⬅️ [Bài 03 – Object Detection & Segmentation](03-object-detection-yolo-iou-nms-and-segmentation-unet.md) · ➡️ [Bài 05 – GAN & Diffusion Models (DDPM) từ Đầu](05-generative-models-gan-and-diffusion-ddpm-from-scratch.md)
