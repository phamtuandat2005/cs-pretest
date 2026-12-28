# Bài 05. Khởi tạo Trọng số (Xavier/He), Chuẩn hóa (BatchNorm/LayerNorm/RMSNorm), Dropout & Residual Connections

> **Một câu tóm tắt cốt lõi:** Bốn phát minh kỹ thuật trong bài học này chính là bộ "kỹ thuật ổn định cầu đường" cho phép nhân loại huấn luyện thành công các mạng nơ-ron sâu từ **10 tầng lên 100–1.000 tầng** mà tín hiệu thuận và đạo hàm ngược không bị phát nổ thành `NaN` hay tắt ngúm về `0.0`.

- **Mục tiêu học tập (Learning Objectives):**
  - Tự suy dẫn phương sai khởi tạo **Xavier / Glorot** ($\operatorname{Var}(W) = \frac{2}{n_{\text{in}} + n_{\text{out}}}$ cho `Tanh/Sigmoid`) và **He / Kaiming** ($\operatorname{Var}(W) = \frac{2}{n_{\text{in}}}$ cho `ReLU`).
  - Phân biệt chính xác trục chuẩn hóa (`batch` vs `feature`) và cơ chế `train()` vs `eval()` của **BatchNorm**, **LayerNorm** và **RMSNorm** (chuẩn của LLaMA/Mistral/Qwen).
  - Hiểu và tự cài đặt **Inverted Dropout** (chia cho `1 - p` ngay lúc train để lúc inference giữ nguyên 100% không cần nhân tỉ lệ!).
  - Chứng minh cơ chế **"Đường cao tốc đạo hàm" (*Gradient Highway*)** của **Residual Connection** ($y = x + F(x)$ — He et al., ResNet 2015).
- **Kiến thức tiên quyết (Prerequisites):** [Bài 02 – Hàm kích hoạt](02-activation-functions-and-loss-functions.md), [Bài 03 – Matrix Backprop](03-computational-graph-and-matrix-backpropagation-from-scratch.md), [Module 02 – Bài 05 (Phương sai)](../../02-mathematics-for-ml/lessons/05-probability-statistics-and-bayes-for-ai.md).
- **Thời lượng tự học ước tính:** ~90 phút.

---

## 1. Đặt vấn đề thực tế: Điều gì Xảy ra trong Mạng 30 Tầng "Trần"?

Giả sử bạn tạo một mạng MLP sâu 30 tầng (`Linear(512, 512) + ReLU`), khởi tạo trọng số ngẫu nhiên $\mathcal{N}(0, 1.0^2)$ ngây thơ:
- Sau mỗi lớp nhân 512 số, phương sai đầu ra tăng gấp ~`256` lần! Qua 30 tầng: `256^30` vượt trần `float32` (`3.4e38`) $\implies$ **tràn ngay thành `inf / NaN` từ bước đầu tiên!**
- Ngược lại, nếu sợ nổ mà khởi tạo quá nhỏ $\mathcal{N}(0, 0.01^2)$: phương sai co lại sau 30 tầng về `~10^-80` $\implies$ **mọi đầu ra và gradient chết thẳng về `0.0`**!
- Hơn nữa, ngay cả khi khởi tạo chuẩn ở bước 0, khi trọng số cập nhật trong lúc huấn luyện, phân phối kích hoạt giữa các tầng liên tục trôi dạt. Bốn giải pháp kinh điển dưới đây trị tận gốc vấn đề này.

---

## 2. Suy dẫn Toán học 4 Trụ cột Ổn định Mạng Sâu

### 2.1. Khởi tạo Trọng số Xavier/Glorot & He/Kaiming
Xét một nơ-ron tuyến tính $z = \sum_{i=1}^{n_{\text{in}}} w_i x_i$ (giả sử $x_i, w_i$ độc lập, kỳ vọng bằng `0`):
$$\operatorname{Var}(z) = \sum_{i=1}^{n_{\text{in}}} \operatorname{Var}(w_i)\operatorname{Var}(x_i) = n_{\text{in}} \cdot \operatorname{Var}(w) \cdot \operatorname{Var}(x)$$
- **Xavier / Glorot (2010 — cho `Tanh` / `Linear`):** Để giữ $\operatorname{Var}(z) = \operatorname{Var}(x)$ theo chiều xuôi, cần $\operatorname{Var}(w) = \frac{1}{n_{\text{in}}}$; theo chiều ngược cần $\frac{1}{n_{\text{out}}}$. Trung bình điều hòa hai chiều:
  $$\operatorname{Var}_{\text{Xavier}}(W) = \frac{2}{n_{\text{in}} + n_{\text{out}}}$$
- **He / Kaiming (2015 — cho `ReLU`):** Vì hàm `ReLU` cắt phăng **một nửa** trục âm về `0`, phương sai đầu ra sau ReLU giảm đúng **một nửa**: $\mathbb{E}[\text{ReLU}(z)^2] = \frac{1}{2}\operatorname{Var}(z)$! Do đó, để giữ nguyên phương sai $\operatorname{Var}(h) = \operatorname{Var}(x)$ xuyên suốt mạng `ReLU` 100 tầng, ta phải **nhân đôi phương sai trọng số**:
  $$\operatorname{Var}_{\text{He}}(W) = \frac{2}{n_{\text{in}}} \iff \sigma_W = \sqrt{\frac{2}{n_{\text{in}}}}$$
- **Lưu ý cấm kỵ:** Tuyệt đối **không khởi tạo toàn bộ $W = \mathbf{0}$** (nếu mọi nơ-ron trong cùng 1 lớp ẩn có trọng số giống hệt nhau, chúng luôn nhận gradient giống hệt nhau mãi mãi — lỗi **Phá vỡ Đối xứng / *Symmetry Breaking Failure***!).

### 2.2. Chuẩn hóa: BatchNorm vs LayerNorm vs RMSNorm
Cho tensor kích hoạt 3D của Transformer `(B, T, D)` (batch $B$, độ dài chuỗi $T$, số chiều đặc trưng $D$):

| Phương pháp | Trục tính trung bình & phương sai | Phụ thuộc `batch_size`? | Hành vi `train()` vs `eval()` | Dùng phổ biến ở đâu? |
|---|---|---|---|---|
| **BatchNorm** *(Ioffe & Szegedy, 2015)* | Dọc theo **Batch `B` (và không gian `H, W`)** cho từng kênh `C` | **CÓ!** (`B=1` làm nổ phương sai ước lượng!) | **`train()`:** dùng mean/var của batch hiện tại & cập nhật `running_mean/var`; **`eval()`:** dùng `running_mean/var` đã đóng băng! | **CNN / Computer Vision** (ResNet, YOLO) |
| **LayerNorm** *(Ba et al., 2016)* | Dọc theo **chiều đặc trưng `D` của TỪNG mẫu/token độc lập** | **KHÔNG!** (`B=1` chạy y hệt `B=64`) | **Giống nhau 100% lúc train và eval!** | **BERT, GPT-2/3, ViT** |
| **RMSNorm** *(Zhang & Sennrich, 2019)* | Bỏ phép trừ trung bình `mean`, chỉ chia cho $\text{RMS}(\mathbf{x}) = \sqrt{\frac{1}{D}\sum x_i^2 + \epsilon}$ rồi nhân $\gamma$ | **KHÔNG!** | **Giống nhau lúc train và eval**, nhanh hơn LayerNorm ~10–30% nhờ bớt 1 lượt giảm trừ! | **LLaMA, Mistral, Gemma, Qwen** |

### 2.3. Inverted Dropout (Chống Đồng Thích nghi Trọng số)
Tại mỗi bước huấn luyện, **Dropout** (Srivastava et al., 2014) ngẫu nhiên tắt mỗi phần tử kích hoạt với xác suất $p \in [0.1, 0.5]$ bằng mặt nạ Bernoulli $m_i \sim \operatorname{Bernoulli}(1 - p)$.
- **Kỹ thuật Inverted Dropout (mặc định trong PyTorch & Keras):** Chia đầu ra lúc huấn luyện cho $(1 - p)$:
  $$h_i^{\text{train}} = \frac{m_i}{1 - p} h_i \implies \mathbb{E}[h_i^{\text{train}}] = \frac{(1 - p)}{1 - p} h_i = h_i$$
  Nhờ giữ nguyên kỳ vọng lúc train, **tới lúc suy luận (`eval()`), ta tắt hẳn Dropout và giữ nguyên vẹn $h_i^{\text{eval}} = h_i$** mà không cần nhân hệ số `(1 - p)` như phiên bản cũ! *(Chú ý: Lượt `backward` cũng nhân đúng cùng mặt nạ $\frac{m_i}{1 - p}$).*

### 2.4. Residual Connection (Đường Cao tốc Đạo hàm — ResNet, 2015)
Thay vì bắt khối tầng học trực tiếp $H(\mathbf{x})$, ta thêm **kết nối tắt (*skip connection*)** học phần dư: $\mathbf{y} = \mathbf{x} + F(\mathbf{x})$. Lấy đạo hàm truyền ngược:

$$\frac{\partial \mathcal{L}}{\partial \mathbf{x}} = \frac{\partial \mathcal{L}}{\partial \mathbf{y}} \left(\mathbf{I} + \frac{\partial F(\mathbf{x})}{\partial \mathbf{x}}\right) = \underbrace{\frac{\partial \mathcal{L}}{\partial \mathbf{y}}}_{\text{Đường cao tốc nguyên vẹn!}} + \frac{\partial \mathcal{L}}{\partial \mathbf{y}}\frac{\partial F(\mathbf{x})}{\partial \mathbf{x}}$$

Ngay cả khi nhánh $F(\mathbf{x})$ có đạo hàm rất nhỏ ($\approx 0$), ma trận đơn vị **$\mathbf{I}$** đảm bảo tín hiệu đạo hàm thượng nguồn $\frac{\partial \mathcal{L}}{\partial \mathbf{y}}$ vẫn **chảy thẳng về tận tầng đầu tiên mà không suy giảm**!

```mermaid
flowchart LR
    X["Đầu vào x"] --> F["Khối biến đổi F(x)<br/>(Norm -> Linear/Conv -> Act -> Linear)"]
    X -->|"Skip Connection: phép cộng + I"| Add(("+"))
    F --> Add --> Y["y = x + F(x)<br/>(Gradient luôn có nhánh cộng nguyên vẹn!)"]
```

---

## 3. Triển khai Từ Đầu & Thí nghiệm Phương sai 30 Tầng (Ngây thơ vs He Init + RMSNorm)

```python
from __future__ import annotations
import math
import numpy as np


def rms_norm_forward_backward(
    x: np.ndarray, gamma: np.ndarray, grad_out: np.ndarray, eps: float = 1e-6
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Lan truyền xuôi & ngược RMSNorm trên trục cuối D: y = (x / rms(x)) * gamma."""
    # x: (..., D), gamma: (D,)
    ms = np.mean(x ** 2, axis=-1, keepdims=True)
    inv_rms = 1.0 / np.sqrt(ms + eps)
    x_norm = x * inv_rms
    y = x_norm * gamma

    # Backward: dL/dgamma = sum(grad_out * x_norm) theo mọi trục trừ trục cuối
    reduce_axes = tuple(range(x.ndim - 1))
    d_gamma = np.sum(grad_out * x_norm, axis=reduce_axes)

    dx_norm = grad_out * gamma
    # Đạo hàm theo x: inv_rms * (dx_norm - x_norm * mean(dx_norm * x_norm, axis=-1, keepdims=True))
    dot_mean = np.mean(dx_norm * x_norm, axis=-1, keepdims=True)
    dx = inv_rms * (dx_norm - x_norm * dot_mean)
    return y, dx, d_gamma


def inverted_dropout_forward_backward(
    x: np.ndarray, p: float, training: bool, rng: np.random.Generator, grad_out: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    if not training or p == 0.0:
        return x, grad_out
    keep = 1.0 - p
    mask = (rng.random(x.shape) < keep).astype(np.float64) / keep
    return x * mask, grad_out * mask


def experiment_30_layer_variance() -> dict[str, float]:
    rng = np.random.default_rng(2026)
    x0 = rng.normal(0.0, 1.0, size=(64, 256))
    h_bad_large = x0.copy()
    h_bad_small = x0.copy()
    h_he = x0.copy()

    for _ in range(30):
        # 1. Khởi tạo ngây thơ std = 1.0 -> NỔ thành inf!
        W_large = rng.normal(0.0, 1.0, size=(256, 256))
        h_bad_large = np.maximum(0.0, h_bad_large @ W_large)

        # 2. Khởi tạo quá nhỏ std = 0.01 -> CHẾT về 0.0!
        W_small = rng.normal(0.0, 0.01, size=(256, 256))
        h_bad_small = np.maximum(0.0, h_bad_small @ W_small)

        # 3. Khởi tạo He/Kaiming std = sqrt(2 / 256) -> Giữ ổn định gần ~1.0 sau 30 tầng!
        W_he = rng.normal(0.0, math.sqrt(2.0 / 256.0), size=(256, 256))
        h_he = np.maximum(0.0, h_he @ W_he)

    std_large = float(np.std(h_bad_large))
    std_small = float(np.std(h_bad_small))
    std_he = float(np.std(h_he))
    assert not math.isfinite(std_large) or std_large > 1e20
    assert std_small < 1e-25
    assert 0.2 <= std_he <= 3.0
    return {"std_naive_1_0": std_large, "std_naive_0_01": std_small, "std_he_init": round(std_he, 4)}


if __name__ == "__main__":
    # 1. Kiểm chứng thực nghiệm 30 tầng ReLU
    res = experiment_30_layer_variance()

    # 2. Gradient Check cho RMSNorm backward!
    rng = np.random.default_rng(7)
    x = rng.normal(size=(4, 6))
    gamma = rng.uniform(0.5, 1.5, size=(6,))
    go = rng.normal(size=(4, 6))
    _, dx_ana, dg_ana = rms_norm_forward_backward(x, gamma, go)

    def pseudo_loss(x_in: np.ndarray, g_in: np.ndarray) -> float:
        y_out, _, _ = rms_norm_forward_backward(x_in, g_in, go)
        return float(np.sum(y_out * go))

    h = 1e-6
    dx_num = np.zeros_like(x)
    for i in range(x.size):
        st = np.zeros_like(x); st.flat[i] = h
        dx_num.flat[i] = (pseudo_loss(x + st, gamma) - pseudo_loss(x - st, gamma)) / (2.0 * h)
    assert np.allclose(dx_ana, dx_num, atol=1e-8)

    # 3. Kiểm chứng Inverted Dropout giữ nguyên kỳ vọng lúc train!
    big_x = np.ones((200, 500), dtype=np.float64)
    y_drop, _ = inverted_dropout_forward_backward(big_x, p=0.3, training=True, rng=rng, grad_out=big_x)
    assert abs(float(np.mean(y_drop)) - 1.0) < 0.02
    print("Lesson 05 Init / RMSNorm / Dropout verification:", res, "Dropout mean=", round(float(np.mean(y_drop)), 4))
```

---

## 4. Bài tập & Tổng kết Module 04

- Hoàn thiện bộ bài tập tại **[exercises/module-04-exercises.md](../exercises/module-04-exercises.md)** và đối chiếu với **[solutions/module-04-solutions.md](../solutions/module-04-solutions.md)**.
- Tiếp theo tại **[Module 05 – Kỹ thuật PyTorch (PyTorch Engineering)](../../05-pytorch-engineering/README.md)**, ta sẽ mang toàn bộ lý thuyết này vào cơ chế `Tensor`, `Stride`, `Autograd`, `DataLoader`, Mixed Precision (`AMP`) và tối ưu bộ nhớ GPU thực chiến!

---
⬅️ [Bài 04 – Optimizers & LR Schedule](04-optimizers-sgd-momentum-rmsprop-adam-and-adamw.md) · 📝 [Làm Bài tập Module 04](../exercises/module-04-exercises.md)
