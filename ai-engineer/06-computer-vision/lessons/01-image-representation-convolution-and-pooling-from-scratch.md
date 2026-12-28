# Bài 01. Biểu diễn Ảnh, Phép Tích chập (`Conv2D`) & Pooling từ Đầu

> **Một câu tóm tắt cốt lõi:** Thay vì duỗi phẳng tấm ảnh màu `224 × 224 × 3` thành vector `150.528` chiều nối kín vào một lớp MLP khổng lồ (vừa tốn hàng trăm triệu tham số vừa phá hủy quan hệ láng giềng không gian!), **Phép Tích chập (`Conv2D`)** dùng chung một bộ lọc nhỏ (*shared kernel*) trượt khắp ảnh — giảm hàng nghìn lần số tham số và mang lại tính **bất biến dịch chuyển (*Translation Equivariance*)**.

- **Mục tiêu học tập (Learning Objectives):**
  - Hiểu cách lưu trữ ảnh số `uint8 [0..255]`, quy ước bố cục tensor **`NCHW` (PyTorch)** vs **`NHWC` (TensorFlow / OpenCV)** và chuẩn hóa theo mean/std ImageNet.
  - Tính tay chính xác kích thước không gian đầu ra $H_{\text{out}} = \left\lfloor \frac{H + 2P - K}{S} \right\rfloor + 1$, số tham số của `Conv2D` và **Vùng cảm nhận (*Receptive Field*)**.
  - Tự cài đặt từ đầu **`conv2d_forward`** và **`max_pool2d_forward`** bằng NumPy (kiểm chứng bằng bộ lọc phát hiện cạnh dọc **Sobel**).
- **Kiến thức tiên quyết (Prerequisites):** [Module 04 – Bài 01 & 03 (MLP & Backprop)](../../04-deep-learning/README.md).
- **Thời lượng tự học ước tính:** ~75 phút.

---

## 1. Đặt vấn đề: Tại sao MLP Sụp đổ trên Ảnh Độ Phân giải Cao?

Một ảnh RGB `224 × 224 × 3` có `150.528` giá trị pixel. Nếu nối thẳng vào lớp ẩn MLP đầu tiên `1024` nơ-ron, riêng **lớp số 1** đã tốn $150.528 \times 1024 + 1024 \approx \mathbf{154\text{ triệu tham số}}$ (`~588 MiB` FP32)! Tệ hơn, nếu con mèo dịch sang phải 5 pixel, MLP coi đó là một đầu vào hoàn toàn xa lạ!
Mạng Tích chập (**CNN** — LeCun et al., 1989) khai thác 2 **thiên kiến quy nạp (*inductive biases*)** đúng với bản chất vật lý của ảnh:
1. **Tính cục bộ (*Locality*):** Cạnh, góc, kết cấu chỉ được tạo thành bởi các pixel láng giềng trong cửa sổ nhỏ $K \times K$ (`3 × 3`).
2. **Chia sẻ trọng số (*Weight Sharing*):** Bộ lọc tìm cạnh dọc hay đôi mắt con mèo dùng chung cùng một ma trận `3 × 3` trượt khắp mọi tọa độ ảnh $\implies$ lớp `Conv2d(in_c=3, out_c=64, kernel_size=3)` chỉ tốn $64 \times (3 \times 3 \times 3 + 1) = \mathbf{1.792\text{ tham số}}$ (nhẹ hơn MLP **86.000 lần**!).

---

## 2. Công thức Kích thước Đầu ra & Vùng Cảm nhận (*Receptive Field*)

Cho đầu vào `(B, C_in, H_in, W_in)`, `C_out` bộ lọc kích thước `K × K`, đệm `padding = P`, bước nhảy `stride = S` (và độ giãn `dilation = D`, mặc định `1`):

$$H_{\text{out}} = \left\lfloor \frac{H_{\text{in}} + 2P - D(K - 1) - 1}{S} \right\rfloor + 1$$

- **Vùng cảm nhận (tại sao hai lớp `3×3` tốt hơn một lớp `5×5`?):** Hai lớp `3×3` (`stride=1`) chồng liên tiếp nhìn được đúng vùng **`5×5`** của ảnh gốc, nhưng chỉ tốn $2 \times (3^2 C^2) = 18 C^2$ tham số (ít hơn **`28%`** so với $5^2 C^2 = 25 C^2$) và chèn thêm được **1 tầng kích hoạt phi tuyến** nữa!
- **Lưu ý thuật ngữ:** Trong PyTorch/DL, phép `Conv2d` thực chất là **tương quan chéo (*cross-correlation*)** (không lật ngược $180^\circ$ ma trận kernel khi trượt), vì trọng số kernel do mạng tự học nên lật hay không cho tập nghiệm tương đương.

---

## 3. Triển khai Từ Đầu bằng NumPy (`Conv2D` & `MaxPool2D`)

```python
from __future__ import annotations
import numpy as np


def conv2d_forward_nchw(
    x: np.ndarray, weight: np.ndarray, bias: np.ndarray, stride: int = 1, padding: int = 0
) -> np.ndarray:
    """Cài đặt Conv2D chuẩn NCHW từ đầu bằng NumPy: x (B, C_in, H, W), weight (C_out, C_in, K, K)."""
    B, C_in, H, W = x.shape
    C_out, w_cin, Kh, Kw = weight.shape
    assert C_in == w_cin and bias.shape == (C_out,)

    x_pad = np.pad(x, ((0, 0), (0, 0), (padding, padding), (padding, padding)), mode="constant")
    H_out = (H + 2 * padding - Kh) // stride + 1
    W_out = (W + 2 * padding - Kw) // stride + 1
    out = np.zeros((B, C_out, H_out, W_out), dtype=np.float64)

    for i in range(H_out):
        hs = i * stride
        for j in range(W_out):
            ws = j * stride
            patch = x_pad[:, :, hs : hs + Kh, ws : ws + Kw]  # (B, C_in, Kh, Kw)
            # Tích vô hướng tensor trên (C_in, Kh, Kw) cho mọi mẫu B và mọi bộ lọc C_out
            out[:, :, i, j] = np.tensordot(patch, weight, axes=([1, 2, 3], [1, 2, 3])) + bias
    return out


def max_pool2d_nchw(x: np.ndarray, kernel_size: int = 2, stride: int = 2) -> np.ndarray:
    B, C, H, W = x.shape
    H_out = (H - kernel_size) // stride + 1
    W_out = (W - kernel_size) // stride + 1
    out = np.empty((B, C, H_out, W_out), dtype=x.dtype)
    for i in range(H_out):
        for j in range(W_out):
            patch = x[:, :, i * stride : i * stride + kernel_size, j * stride : j * stride + kernel_size]
            out[:, :, i, j] = np.max(patch, axis=(2, 3))
    return out


if __name__ == "__main__":
    # Tạo ảnh xám 6x6 có 1 cạnh dọc sắc nét (bên trái = 0, bên phải = 1)
    img = np.zeros((1, 1, 6, 6), dtype=np.float64)
    img[:, :, :, 3:] = 1.0
    # Bộ lọc Sobel phát hiện cạnh dọc
    sobel_x = np.array([[[[-1.0, 0.0, 1.0], [-2.0, 0.0, 2.0], [-1.0, 0.0, 1.0]]]])
    feat = conv2d_forward_nchw(img, sobel_x, np.array([0.0]), stride=1, padding=1)
    assert feat.shape == (1, 1, 6, 6)
    # Tại cột giáp ranh (cột 2 và 3), phản hồi Sobel đạt đỉnh +4.0, vùng đồng nhất bằng 0.0!
    assert float(feat[0, 0, 2, 0]) == 0.0 and float(feat[0, 0, 2, 2]) == 4.0

    pooled = max_pool2d_nchw(feat, kernel_size=2, stride=2)
    assert pooled.shape == (1, 1, 3, 3) and float(pooled[0, 0, 1, 1]) == 4.0
    print("Lesson 01 Conv2D & MaxPool2D verification passed! Out shape:", feat.shape, "-> Pooled:", pooled.shape)
```

- **Trong thực tế GPU (cuDNN / PyTorch):** Thư viện không chạy 2 vòng lặp `for (i, j)` Python chậm chạp mà dùng thuật toán **`im2col`** trải phẳng các cửa sổ `patch` thành ma trận 2D rồi gọi nhân ma trận tốc độ cao **`GEMM`** trên Tensor Core!

---
⬅️ [Mục lục Module 06](../README.md) · ➡️ [Bài 02 – ResNet, EfficientNet, Transfer Learning & ViT](02-cnn-architectures-resnet-transfer-learning-and-vit.md)
