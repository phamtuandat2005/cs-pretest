# Bài 05. Điện toán GPU, Mixed Precision (`FP16`/`BF16`), VRAM Budgeting & Profiling

> **Một câu tóm tắt cốt lõi:** Tối ưu hóa GPU thực chất là cuộc chiến chống **2 nút thắt**: **Nghẽn băng thông / Dung lượng VRAM** (giải bằng `BF16/FP16` Mixed Precision + **Activation Checkpointing**) và **Lãng phí chu kỳ nhân Tensor Core** (giải bằng `torch.compile`, `FlashAttention/SDPA` và profiling thay vì đoán mò!).

- **Mục tiêu học tập (Learning Objectives):**
  - Giải thích từ cấu trúc bit **IEEE 754** vì sao **`BF16` (*Brain Float 16*) không cần `GradScaler`** còn **`FP16` bắt buộc cần `GradScaler`** để không bị hụt gradient về `0.0` (*underflow*).
  - Tự tính toán trọn bộ **4 khoản mục GPU VRAM khi huấn luyện** (`Weights`, `Gradients`, `AdamW FP32 Master States`, `Activations`) và cơ chế **Activation / Gradient Checkpointing** đổi `+~33%` FLOPs lấy giảm VRAM từ $O(L)$ về $O(\sqrt{L})$.
  - Tự cài đặt **`MixedPrecisionVRAMCalculator`** và **`DynamicGradScaler`** bằng Python thuần để kiểm chứng logic phát hiện `inf/NaN` $\to$ bỏ qua bước optimizer + giảm hệ số scale.
- **Kiến thức tiên quyết (Prerequisites):** [Module 00 – Bài 01 (IEEE 754)](../../00-cs-and-dev-foundations/lessons/01-computer-architecture-cpu-ram-gpu-and-data-representation.md), [Module 04 – Bài 04 (AdamW Memory)](../../04-deep-learning/lessons/04-optimizers-sgd-momentum-rmsprop-adam-and-adamw.md), [Bài 04 – Gradient Accumulation](04-reproducible-training-loop-checkpointing-and-inference.md).
- **Thời lượng tự học ước tính:** ~85 phút.

---

## 1. Cấu trúc Bit: `FP32` vs `FP16` vs `BF16` (Tại sao `BF16` Là Tiêu chuẩn LLM Hiện đại?)

| Định dạng (bits) | Sign / Exponent / Mantissa | Dải số biểu diễn lớn nhất | Rủi ro số học chính | Cần `GradScaler`? |
|---|---|---|---|---|
| **`FP32` (32 bit)** | `1 / 8 / 23` | `~3.4 × 10^38` | Chính xác cao, nhưng tốn gấp đôi VRAM và chậm trên Tensor Core | Không |
| **`FP16` (16 bit)** | `1 / 5 / 10` | **`65.504`** (rất hẹp!) | **Rất dễ `overflow` (`>65504 -> inf`) và `underflow` (`<6e-5 -> 0.0`)!** | **BẮT BUỘC!** |
| **`BF16` (16 bit)** | `1 / 8 / 7` | **`~3.4 × 10^38`** (bằng hệt FP32!) | Độ phân giải phần lẻ thô hơn (~2–3 chữ số thập phân) nhưng **không tràn/hụt miền mũ** | **Không cần!** |

- **Cơ chế Mixed Precision (`torch.amp.autocast`) chuẩn:** Luôn giữ **bản sao trọng số gốc (*master weights*) + `m, v` của AdamW ở `FP32`** (để các cập nhật siêu nhỏ `lr * update ≈ 1e-6` không bị nuốt mất bởi bước lượng tử của 16-bit!), còn mọi phép nhân ma trận nặng (`Linear`, `Conv2d`, `Attention`) chạy ở **`BF16` hoặc `FP16`** trên Tensor Core!

```mermaid
flowchart LR
    Loss["loss (FP32 / FP16)"] -->|"1. Nhân hệ số scale (vd 65536)<br/>kéo gradient nhỏ khỏi vùng 0.0"| Scaled["scaled_loss.backward()"]
    Scaled -->|"2. Unscale về độ lớn thật"| Check{"Có inf / NaN?"}
    Check -->|"Có!"| Backoff["BỎ QUA optimizer.step()<br/>Giảm scale /= 2.0 (reset đếm ổn định)"]
    Check -->|"Không!"| Step["Chạy optimizer.step() trên Master FP32<br/>Sau 2000 bước sạch liên tiếp -> scale *= 2.0"]
```

---

## 2. Triển khai Từ Đầu: `MixedPrecisionVRAMCalculator` & `DynamicGradScaler`

```python
from __future__ import annotations
import math
import numpy as np


def estimate_training_vram_gib(
    num_params: int,
    mixed_precision_adamw: bool = True,
    activation_gib_baseline: float = 0.0,
    num_layers: int = 32,
    use_activation_checkpointing: bool = False,
) -> dict[str, float]:
    """Dự toán VRAM GPU huấn luyện (GiB = chia 2^30).

    - Full FP32 AdamW: 4 (param) + 4 (grad) + 4 (m) + 4 (v) = 16 B/param.
    - Mixed Precision (AMP BF16/FP16 + FP32 master weights):
      2 (param 16b) + 2 (grad 16b) + 4 (master FP32) + 4 (m) + 4 (v) = 16 B/param
      (Lưu ý: nhiều người tưởng dùng AMP là giảm nửa VRAM trọng số — thực tế CHỈ giảm VRAM **Activations**
       và tăng tốc độ Tensor Core! Phần static optimizer+master vẫn ~16 B/param, hoặc 18 B nếu giữ cả grad FP32!).
    """
    bytes_per_param_static = 16 if mixed_precision_adamw else 16
    static_gib = (num_params * bytes_per_param_static) / float(2 ** 30)
    act_gib = (
        activation_gib_baseline / math.sqrt(max(num_layers, 1))
        if use_activation_checkpointing
        else activation_gib_baseline
    )
    return {
        "static_model_and_opt_gib": round(static_gib, 2),
        "activation_gib": round(act_gib, 2),
        "total_estimated_gib": round(static_gib + act_gib, 2),
    }


class DynamicGradScalerScratch:
    """Mô phỏng chính xác thuật toán bỏ qua bước khi overflow của `torch.amp.GradScaler`."""

    def __init__(self, init_scale: float = 65536.0, backoff: float = 0.5, growth: float = 2.0, growth_interval: int = 3) -> None:
        self.scale = init_scale
        self.backoff = backoff
        self.growth = growth
        self.growth_interval = growth_interval
        self.good_steps = 0

    def step_if_finite(self, params: list[np.ndarray], scaled_grads: list[np.ndarray], lr: float) -> bool:
        """Trả về True nếu đã cập nhật tham số, False nếu phát hiện inf/NaN và giảm scale."""
        unscaled = [g / self.scale for g in scaled_grads]
        if any(not bool(np.all(np.isfinite(g))) for g in unscaled):
            self.scale *= self.backoff
            self.good_steps = 0
            return False
        for p, g in zip(params, unscaled):
            p -= lr * g
        self.good_steps += 1
        if self.good_steps >= self.growth_interval:
            self.scale *= self.growth
            self.good_steps = 0
        return True


if __name__ == "__main__":
    # 1. Tính VRAM cho mô hình 1B tham số, 32 lớp, activation nền 16 GiB
    no_ckpt = estimate_training_vram_gib(10 ** 9, True, activation_gib_baseline=16.0, num_layers=32, use_activation_checkpointing=False)
    with_ckpt = estimate_training_vram_gib(10 ** 9, True, activation_gib_baseline=16.0, num_layers=32, use_activation_checkpointing=True)
    assert with_ckpt["activation_gib"] < 3.0 and no_ckpt["total_estimated_gib"] > 30.0

    # 2. Kiểm chứng DynamicGradScaler: gặp inf -> bỏ qua cập nhật & chia đôi scale; 3 bước sạch -> nhân đôi scale!
    scaler = DynamicGradScalerScratch(init_scale=1024.0, growth_interval=3)
    w = [np.array([10.0])]
    assert scaler.step_if_finite(w, [np.array([np.inf])], lr=0.1) is False
    assert float(w[0][0]) == 10.0 and scaler.scale == 512.0  # Không làm hỏng trọng số!
    for _ in range(3):
        assert scaler.step_if_finite(w, [np.array([512.0])], lr=0.1) is True
    assert math.isclose(float(w[0][0]), 9.7, rel_tol=1e-12) and scaler.scale == 1024.0
    print("Lesson 05 VRAM & GradScaler verification:", {"no_ckpt": no_ckpt, "with_ckpt": with_ckpt})
```

---

## 3. Mã Đối chiếu PyTorch 2.x (`autocast` + `GradScaler`) *(AST-checked, chưa chạy runtime cục bộ)*

```python
import torch

def amp_train_step(model, batch_x, batch_y, criterion, optimizer, scaler, dtype=torch.bfloat16):
    use_scaler = dtype == torch.float16
    optimizer.zero_grad(set_to_none=True)
    with torch.amp.autocast(device_type="cuda", dtype=dtype):
        logits = model(batch_x)
        loss = criterion(logits, batch_y)
    if use_scaler:
        scaler.scale(loss).backward()
        scaler.unscale_(optimizer)  # BẮT BUỘC unscale TRƯỚC khi clip_grad_norm_!
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        scaler.step(optimizer)
        scaler.update()
    else:
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        optimizer.step()
    return float(loss.item())
```

- **Quy tắc chẩn đoán hiệu suất & bug trên GPU:** Dùng **`torch.profiler`** (xem GPU utilization) thay vì đoán; gặp `NaN` không rõ ở lớp nào thì bật **`torch.autograd.set_detect_anomaly(True)`** tạm thời khi debug (chậm ~5× nên tắt ngay khi chạy thật!). Luôn nhớ gọi `scaler.unscale_(optimizer)` **trước** `clip_grad_norm_` khi dùng `FP16`.

---
⬅️ [Bài 04 – Reproducible Loop & Checkpointing](04-reproducible-training-loop-checkpointing-and-inference.md) · 📝 [Làm Bài tập Module 05](../exercises/module-05-exercises.md)
