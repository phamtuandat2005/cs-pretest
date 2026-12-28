# Bài 02. Kiến trúc CNN, ResNet, EfficientNet, Transfer Learning & Vision Transformer (ViT)

> **Một câu tóm tắt cốt lõi:** Từ **ResNet** (cộng tắt *Residual* mở khóa mạng 152 tầng) đến **EfficientNet** (tích chập tách chiều giảm ~8× FLOPs cho thiết bị biên) và **Vision Transformer — ViT** (cắt ảnh thành các ô vuông `16 × 16` coi như "từ vựng thị giác"), kiến trúc thị giác đã tiến hóa hội tụ về chung một ngôn ngữ Transformer với NLP!

- **Mục tiêu học tập (Learning Objectives):**
  - Hiểu và tính được tỉ lệ giảm FLOPs/tham số của **Depthwise Separable Convolution** (MobileNet / EfficientNet) so với Conv2D chuẩn.
  - Phân biệt chính xác chiến lược **Transfer Learning** khi dữ liệu mới ít (`Linear Probe` đóng băng backbone) vs nhiều (`Fine-Tune` phân tầng tốc độ học).
  - Nắm vững bước biến đổi tensor **`Patch Embedding`** của **Vision Transformer (ViT — Dosovitskiy et al., ICLR 2021)** và tự cài đặt `patchify` bằng NumPy kiểm chứng `shape`.
- **Kiến thức tiên quyết (Prerequisites):** [Bài 01 – Conv2D](01-image-representation-convolution-and-pooling-from-scratch.md), [Module 04 – Bài 05 (Residual Connections)](../../04-deep-learning/lessons/05-initialization-normalization-dropout-and-residual-connections.md).
- **Thời lượng tự học ước tính:** ~75 phút.

---

## 1. Bốn Bước Tiến hóa Kiến trúc Thị giác Máy tính

1. **ResNet (He et al., CVPR 2016):** Trước ResNet, tăng độ sâu từ 20 lên 56 tầng khiến **sai số huấn luyện cũng tăng ngược** (*Degradation Problem*). Kết nối tắt $\mathbf{y} = \mathbf{x} + F(\mathbf{x})$ (hoặc phép chiếu `1×1 Conv` khi đổi số kênh/`stride=2`) cho phép huấn luyện mượt mạng 50–152 tầng và **Global Average Pooling** thay lớp `Flatten -> FC` khổng lồ giảm hàng chục triệu tham số!
2. **Depthwise Separable Convolution (MobileNet / EfficientNet):** Tách một phép tích chập `K × K` trộn đồng thời không gian & kênh ($C_{\text{in}} \cdot C_{\text{out}} \cdot K^2$ tham số) thành 2 bước rẻ hơn:
   - *Depthwise:* Lọc riêng từng kênh ($C_{\text{in}} \cdot K^2$ tham số).
   - *Pointwise (`1×1 Conv`):* Trộn tuyến tính giữa các kênh ($C_{\text{in}} \cdot C_{\text{out}}$ tham số).
   - **Tỉ lệ giảm chi phí:** $\dfrac{C_{\text{in}} K^2 + C_{\text{in}} C_{\text{out}}}{C_{\text{in}} C_{\text{out}} K^2} = \dfrac{1}{C_{\text{out}}} + \dfrac{1}{K^2}$. Với `K = 3, C_out = 256`, chi phí **giảm xuống chỉ còn `~11.5%` (nhẹ gần 9 lần!)**.
3. **Transfer Learning (Học Chuyển giao — thực chiến số 1 trong doanh nghiệp!):** Không bao giờ train ResNet/ViT từ ngẫu nhiên khi chỉ có 1.000–5.000 ảnh miền hẹp (y tế, lỗi sản phẩm công nghiệp):
   - *Linear Probing:* Đóng băng toàn bộ backbone đã tiền huấn luyện ImageNet/DINOv2/CLIP, chỉ thay và huấn luyện lớp `head` phân loại cuối (`lr = 1e-3`).
   - *Full / Partial Fine-Tuning:* Mở băng các block cuối (hoặc toàn bộ), dùng `lr` rất nhỏ (`1e-5 .. 5e-5`) và **bắt buộc dùng cùng mean/std chuẩn hóa ảnh của mô hình gốc!**
4. **Vision Transformer (ViT-Base/16 — ICLR 2021):** Cắt ảnh `(B, 3, 224, 224)` thành lưới $\frac{224}{16} \times \frac{224}{16} = 14 \times 14 = \mathbf{196}$ ô vuông (*patches*), mỗi ô kích thước `16 × 16 × 3 = 768` số thực $\rightarrow$ chiếu tuyến tính sang vector `D = 768`, gắn thêm 1 token đặc biệt `[CLS]` (tổng `197` token) + Positional Embedding rồi đưa thẳng vào **Transformer Encoder** (Module 07)! *Đánh đổi:* ViT không có sẵn thiên kiến cục bộ như CNN nên **cần dữ liệu tiền huấn luyện lớn hơn** (hoặc Data Augmentation mạnh như *RandAugment, Mixup*) nhưng mở rộng (*scale*) vượt trội CNN trên quy mô dữ liệu lớn!

---

## 2. Triển khai Từ Đầu: `ViT Patchify` + So sánh Tham số `Conv2D` vs `Depthwise Separable`

```python
from __future__ import annotations
import numpy as np


def vit_patchify_nchw(images: np.ndarray, patch_size: int = 16) -> np.ndarray:
    """Chuyển lô ảnh (B, C, H, W) thành chuỗi patch phẳng (B, N_patches, C * P * P) cho ViT (0 copy nếu contiguous)."""
    B, C, H, W = images.shape
    P = patch_size
    assert H % P == 0 and W % P == 0, "H và W phải chia hết cho patch_size"
    gh, gw = H // P, W // P
    # (B, C, gh, P, gw, P) -> (B, gh, gw, C, P, P) -> (B, gh*gw, C*P*P)
    patches = images.reshape(B, C, gh, P, gw, P).transpose(0, 2, 4, 1, 3, 5)
    return patches.reshape(B, gh * gw, C * P * P)


def compare_conv_vs_dw_separable(c_in: int, c_out: int, k: int = 3) -> dict[str, float]:
    standard = c_in * c_out * k * k
    dw_sep = c_in * k * k + c_in * c_out
    return {"standard_params": standard, "dw_sep_params": dw_sep, "ratio_pct": round(100.0 * dw_sep / standard, 2)}


if __name__ == "__main__":
    batch_imgs = np.arange(2 * 3 * 224 * 224, dtype=np.float32).reshape(2, 3, 224, 224)
    tokens = vit_patchify_nchw(batch_imgs, patch_size=16)
    assert tokens.shape == (2, 196, 768)

    cmp = compare_conv_vs_dw_separable(128, 256, k=3)
    assert cmp["ratio_pct"] < 12.0
    print("Lesson 02 ViT Patchify shape:", tokens.shape, "| Depthwise Separable ratio:", cmp)
```

---
⬅️ [Bài 01 – Conv2D & Pooling](01-image-representation-convolution-and-pooling-from-scratch.md) · ➡️ [Bài 03 – Object Detection (YOLO/NMS) & Segmentation (U-Net/Dice)](03-object-detection-yolo-iou-nms-and-segmentation-unet.md)
