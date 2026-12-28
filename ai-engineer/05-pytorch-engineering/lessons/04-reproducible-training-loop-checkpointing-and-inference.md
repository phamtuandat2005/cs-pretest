# Bài 04. Vòng lặp Huấn luyện Tái lập, Checkpointing Nguyên tử, Kiểm chứng & Suy luận

> **Một câu tóm tắt cốt lõi:** Một thí nghiệm AI chỉ có giá trị khoa học khi **tái lập được kết quả (*Reproducible*)**, **không mất trắng sau 12 giờ chạy nếu mất điện/spot GPU bị thu hồi (*Atomic Checkpointing*)**, và tuân thủ đúng **Gradient Accumulation** để giả lập batch lớn trên GPU VRAM nhỏ.

- **Mục tiêu học tập (Learning Objectives):**
  - Hiểu đầy đủ các nguồn phi tất định (*non-determinism*) khi huấn luyện trên GPU và danh sách kiểm tra cố định `seed`.
  - Giải thích toán học chính xác của **Gradient Accumulation** (bắt buộc chia `loss / accum_steps` trước `.backward()`!).
  - Tự cài đặt **Atomic Checkpoint Save/Load** (`ghi ra .tmp -> fsync -> os.replace`) và **`EarlyStopping`** từ đầu bằng Python chuẩn.
- **Kiến thức tiên quyết (Prerequisites):** [Bài 02 – Autograd](02-autograd-engine-and-computational-graph-from-scratch.md), [Bài 03 – DataLoader](03-nn-module-dataset-dataloader-and-batching.md), [Module 04 – Bài 04 (Optimizers & Warmup Cosine)](../../04-deep-learning/lessons/04-optimizers-sgd-momentum-rmsprop-adam-and-adamw.md).
- **Thời lượng tự học ước tính:** ~70 phút.

---

## 1. Ba Yêu cầu Kỹ thuật Sống còn của Một Training Pipeline Chuyên nghiệp

1. **Gradient Accumulation (Giả lập `Effective Batch Size = B_micro × K`):**
   Khi GPU chỉ vừa `B_micro = 8` nhưng bài toán đòi hỏi `effective_batch_size = 64`, ta chạy `K = 8` bước thuận+ngược liên tiếp mà **chưa gọi `optimizer.step()`**, cộng dồn đạo hàm trên `model.parameters()`. Vì `loss` của mỗi micro-batch đã lấy trung bình (`mean`), ta bắt buộc phải **chia `loss / K`** trước `.backward()` để gradient tổng bằng đúng trung bình cộng trên 64 mẫu!
   *(Lưu ý tinh tế: với `BatchNorm`, thống kê batch vẫn chỉ tính trên `8` mẫu mỗi micro-batch chứ không phải 64 — lý do thêm nữa khiến LLM/ViT chuộng `LayerNorm`/`RMSNorm`!)*.
2. **Atomic Checkpointing (Chống hỏng file `.pt` khi sập máy giữa lúc đang ghi!):**
   Nếu bạn gọi trực tiếp `torch.save(ckpt, "best.pt")` và tiến trình bị kill ở `50%` quá trình ghi, bạn vừa **mất luôn checkpoint tốt cũ vừa tạo ra file rác bị cụt**. Quy tắc chuẩn kỹ thuật POSIX/Windows: **ghi đầy đủ ra tệp tạm `best.pt.tmp` trong cùng thư mục $\rightarrow$ `flush()` + `os.fsync()` $\rightarrow$ đổi tên nguyên tử `os.replace("best.pt.tmp", "best.pt")`**!
   Và để khôi phục tiếp (*resume training*), checkpoint **không chỉ lưu `model.state_dict()`** mà phải lưu đủ bộ 5: `epoch`, `global_step`, `model_state`, `optimizer_state` (chứa `m, v` của AdamW!), `scheduler_state` và `rng_state`!
3. **Tách bạch `train()`, `eval()` và `inference_mode()`:**
   - Gọi `model.eval()` trước vòng validation (đóng băng `BatchNorm`, tắt `Dropout`).
   - Bọc vòng validation trong `with torch.inference_mode():`.
   - **Quan trọng:** Gọi lại `model.train()` khi quay về epoch tiếp theo!

---

## 2. Triển khai Từ Đầu: Atomic JSON/NPZ Checkpoint & `EarlyStopping` + Kiểm chứng Gradient Accumulation

```python
from __future__ import annotations
import json
import math
import os
import pathlib
import tempfile
import numpy as np


class EarlyStopping:
    """Theo dõi validation metric (mode='min' cho loss, 'max' cho AUC/F1) với ngưỡng cải thiện tối thiểu."""

    def __init__(self, patience: int = 3, min_delta: float = 1e-4, mode: str = "min") -> None:
        if mode not in ("min", "max"):
            raise ValueError("mode phải là 'min' hoặc 'max'")
        self.patience = patience
        self.min_delta = min_delta
        self.mode = mode
        self.best_value: float = math.inf if mode == "min" else -math.inf
        self.bad_epochs: int = 0

    def step(self, metric: float) -> tuple[bool, bool]:
        """Trả về (is_new_best, should_stop)."""
        improved = (
            metric < self.best_value - self.min_delta
            if self.mode == "min"
            else metric > self.best_value + self.min_delta
        )
        if improved:
            self.best_value = metric
            self.bad_epochs = 0
            return True, False
        self.bad_epochs += 1
        return False, self.bad_epochs >= self.patience


def atomic_save_checkpoint(target_path: pathlib.Path, state: dict[str, object]) -> None:
    """Ghi checkpoint nguyên tử: ghi file tạm cùng thư mục -> fsync -> os.replace()."""
    target_path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(dir=target_path.parent, suffix=".tmp")
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            json.dump(state, f, indent=2)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp_name, target_path)
    except Exception:
        if os.path.exists(tmp_name):
            os.remove(tmp_name)
        raise


if __name__ == "__main__":
    # 1. Chứng minh toán học Gradient Accumulation khớp tuyệt đối Full-Batch Gradient!
    rng = np.random.default_rng(1)
    X_full = rng.normal(size=(16, 4))
    y_full = rng.normal(size=(16,))
    w = rng.normal(size=(4,))

    grad_full = (X_full.T @ (X_full @ w - y_full)) / len(X_full)
    accum_steps = 4
    grad_accum = np.zeros_like(w)
    for chunk_idx in range(accum_steps):
        s = slice(chunk_idx * 4, (chunk_idx + 1) * 4)
        g_micro = (X_full[s].T @ (X_full[s] @ w - y_full[s])) / 4.0
        grad_accum += g_micro / accum_steps  # Chia cho accum_steps!
    assert np.allclose(grad_full, grad_accum, atol=1e-13)

    # 2. Kiểm chứng EarlyStopping
    es = EarlyStopping(patience=2, min_delta=1e-3, mode="min")
    assert es.step(1.0) == (True, False)
    assert es.step(0.8) == (True, False)
    assert es.step(0.81) == (False, False)
    assert es.step(0.82) == (False, True)  # Hết patience=2 -> dừng!

    # 3. Kiểm chứng Atomic Save & Resume
    with tempfile.TemporaryDirectory() as tmpdir:
        ckpt_file = pathlib.Path(tmpdir) / "best_ckpt.json"
        atomic_save_checkpoint(ckpt_file, {"epoch": 5, "best_val_loss": 0.421, "step": 1200})
        loaded = json.loads(ckpt_file.read_text(encoding="utf-8"))
        assert loaded["epoch"] == 5 and loaded["step"] == 1200
    print("Lesson 04 Reproducible Loop, Grad Accum & Atomic Checkpoint verified!")
```

---
⬅️ [Bài 03 – `nn.Module` & `DataLoader`](03-nn-module-dataset-dataloader-and-batching.md) · ➡️ [Bài 05 – GPU Computing, Mixed Precision (AMP) & VRAM Optimization](05-gpu-computing-mixed-precision-amp-and-vram-optimization.md)
