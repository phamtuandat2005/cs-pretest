# Bài 03. Phát hiện Đối tượng (YOLO, IoU, NMS) & Phân vùng Ảnh (U-Net, Dice Loss)

> **Một câu tóm tắt cốt lõi:** Phân loại ảnh chỉ trả lời *"có con mèo trong ảnh không?"*; thực tế xe tự hành và chẩn đoán y khoa cần biết **tọa độ chính xác từng đối tượng** (**Object Detection** qua **IoU + NMS + YOLO**) và **từng pixel biên khối u** (**Segmentation** qua **U-Net + Dice Loss**).

- **Mục tiêu học tập (Learning Objectives):**
  - Hiểu cách mạng phát hiện một giai đoạn (**YOLO**) dự đoán trực tiếp hộp bao `(x, y, w, h)` + độ tin cậy + phân phối lớp trong 1 lượt chạy xuôi.
  - Tự cài đặt từ đầu **`box_iou`**, **`non_max_suppression (NMS)`** (khử các khung dự đoán trùng lặp quanh cùng 1 vật thể) và hiểu thước đo **`mAP@0.5:0.95`**.
  - Hiểu kiến trúc mã hóa–giải mã kèm **Skip Connections** của **U-Net** (Ronneberger et al., 2015) và tự cài **`soft_dice_loss`** để trị mất cân bằng nặng (ví dụ khối u chỉ chiếm `1%` pixel ảnh!).
- **Kiến thức tiên quyết (Prerequisites):** [Bài 01 – Conv2D](01-image-representation-convolution-and-pooling-from-scratch.md), [Bài 02 – ResNet & Transfer Learning](02-cnn-architectures-resnet-transfer-learning-and-vit.md).
- **Thời lượng tự học ước tính:** ~70 phút.

---

## 1. Các Khối Toán học Cốt lõi: `IoU`, `NMS` và `Dice Loss`

1. **Intersection over Union (`IoU`):** Cho 2 khung chữ nhật $A = [x_1, y_1, x_2, y_2]$ và $B$:
   $$\operatorname{IoU}(A, B) = \frac{\operatorname{Area}(A \cap B)}{\operatorname{Area}(A) + \operatorname{Area}(B) - \operatorname{Area}(A \cap B)} \in [0, 1]$$
2. **Non-Maximum Suppression (`NMS`):** Vì nhiều ô lưới cạnh nhau cùng phát hiện ra 1 chiếc ô tô, YOLO sinh ra 15 khung bao hơi lệch nhau. Thuật toán NMS giữ lại khung điểm cao nhất $b^*$, sau đó **loại bỏ mọi khung cùng lớp có $\operatorname{IoU}(b^*, b) \ge \tau_{\text{nms}}$** (thường `0.45..0.60`), lặp lại tới khi hết khung!
3. **Thước đo `mAP@0.5:0.95`:** Một dự đoán được coi là đúng (`TP`) nếu đúng lớp **và** $\text{IoU} \ge \theta$. `AP@0.5` là diện tích đường cong Precision–Recall (`PR-AUC`) ở ngưỡng `0.5`; `mAP@0.5:0.95` lấy trung bình qua 10 ngưỡng khắt khe `0.50, 0.55, ..., 0.95` và qua mọi lớp.
4. **Phân vùng U-Net & `Soft Dice Loss`:** U-Net nối trực tiếp feature map độ phân giải cao từ nhánh **Encoder** sang nhánh **Decoder** để không đánh mất chi tiết đường biên sắc nét sau các tầng giảm mẫu. Nếu dùng `BCE` pixel thường trên ảnh y khoa mà khối u chỉ chiếm `1%` diện tích, mô hình đoán toàn bộ nền đen `0` vẫn đạt `99%` pixel accuracy! **`Dice Loss`** trực tiếp tối ưu độ chồng khít tập hợp (xấp xỉ `F1` theo pixel):
   $$\mathcal{L}_{\text{Dice}}(p, y) = 1 - \frac{2 \sum_i p_i y_i + \epsilon}{\sum_i p_i + \sum_i y_i + \epsilon}$$

---

## 2. Triển khai Từ Đầu bằng NumPy (`IoU`, `NMS` & `Soft Dice Loss`)

```python
from __future__ import annotations
import math
import numpy as np


def box_iou_xyxy(box_a: np.ndarray, boxes_b: np.ndarray) -> np.ndarray:
    """Tính IoU giữa 1 box (4,) và M box (M, 4) theo định dạng [x1, y1, x2, y2]."""
    x1 = np.maximum(box_a[0], boxes_b[:, 0])
    y1 = np.maximum(box_a[1], boxes_b[:, 1])
    x2 = np.minimum(box_a[2], boxes_b[:, 2])
    y2 = np.minimum(box_a[3], boxes_b[:, 3])
    inter = np.maximum(0.0, x2 - x1) * np.maximum(0.0, y2 - y1)

    area_a = max(0.0, float(box_a[2] - box_a[0])) * max(0.0, float(box_a[3] - box_a[1]))
    area_b = np.maximum(0.0, boxes_b[:, 2] - boxes_b[:, 0]) * np.maximum(0.0, boxes_b[:, 3] - boxes_b[:, 1])
    union = np.maximum(area_a + area_b - inter, 1e-12)
    return inter / union


def nms_from_scratch(boxes: np.ndarray, scores: np.ndarray, iou_thresh: float = 0.5) -> list[int]:
    """Trả về danh sách chỉ số các khung bao được giữ lại sau Non-Maximum Suppression."""
    order = np.argsort(-scores, kind="mergesort")
    kept: list[int] = []
    while order.size > 0:
        best = int(order[0])
        kept.append(best)
        if order.size == 1:
            break
        ious = box_iou_xyxy(boxes[best], boxes[order[1:]])
        order = order[1:][ious < iou_thresh]
    return kept


def soft_dice_loss(probs: np.ndarray, target_mask: np.ndarray, eps: float = 1e-6) -> float:
    p = probs.reshape(-1)
    y = target_mask.reshape(-1)
    return float(1.0 - (2.0 * np.sum(p * y) + eps) / (np.sum(p) + np.sum(y) + eps))


if __name__ == "__main__":
    # 3 khung bao: khung 0 và khung 1 đè lên cùng 1 vật thể (IoU > 0.5), khung 2 là vật thể khác!
    boxes = np.array([
        [10.0, 10.0, 50.0, 50.0],  # score = 0.92 (giữ!)
        [12.0, 11.0, 51.0, 49.0],  # score = 0.78 (trùng với box 0 -> bị loại!)
        [100.0, 100.0, 140.0, 140.0],  # score = 0.65 (tách biệt -> giữ!)
    ])
    scores = np.array([0.92, 0.78, 0.65])
    kept = nms_from_scratch(boxes, scores, iou_thresh=0.5)
    assert kept == [0, 2]

    # Kiểm chứng IoU tính tay: [0,0,10,10] và [5,0,15,10] -> inter=50, union=150 -> 1/3!
    iou_val = float(box_iou_xyxy(np.array([0, 0, 10, 10]), np.array([[5, 0, 15, 10]]))[0])
    assert math.isclose(iou_val, 1.0 / 3.0, rel_tol=1e-12)

    # Kiểm chứng Dice Loss trên mặt nạ hiếm (chỉ 1% pixel = 1)
    mask_true = np.zeros((10, 10)); mask_true[0, 0] = 1.0
    loss_all_zero = soft_dice_loss(np.zeros((10, 10)), mask_true)
    loss_perfect = soft_dice_loss(mask_true, mask_true)
    assert loss_all_zero > 0.999 and loss_perfect < 1e-6  # Phạt rất nặng kiểu đoán toàn 0!
    print("Lesson 03 IoU / NMS / Dice Loss verification passed! Kept boxes:", kept)
```

---
⬅️ [Bài 02 – ResNet & ViT](02-cnn-architectures-resnet-transfer-learning-and-vit.md) · ➡️ [Bài 04 – Autoencoder & VAE từ Đầu](04-generative-models-autoencoder-and-vae-from-scratch.md)
