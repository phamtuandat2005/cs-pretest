# Bài tập Thực hành — Module 05: PyTorch Engineering

> **Hướng dẫn làm bài:** Bao gồm tính tay `stride`/bộ nhớ VRAM, săn lỗi PyTorch thực chiến, lập trình **Starter Code có Automated Tests** (chạy thuần Python/NumPy!) và câu hỏi trắc nghiệm / phỏng vấn.

⬅️ [Mục lục Module 05](../README.md) · ✅ [Lời giải Chi tiết (`solutions/`)](../solutions/module-05-solutions.md) · 📚 [Tài liệu tham khảo](../references.md)

---

## Phần A — Tính tay Strides, Bộ nhớ & Lý thuyết

- **Bài 5.1:** Một tensor 3D `A` liên tiếp (*row-major contiguous*) có `shape = (2, 4, 5)` và `storage_offset = 0`.
  1. Tính `A.strides` (theo đơn vị **số phần tử** như PyTorch) và chỉ số phẳng của phần tử `A[1, 2, 3]`.
  2. Gọi `B = A.permute(2, 0, 1)`. Tìm `B.shape`, `B.strides`, `B.is_contiguous()` và chỉ ra phần tử nào của `B` trỏ cùng ô nhớ với `A[1, 2, 3]`.
- **Bài 5.2:** Giải thích vì sao một đồ thị tính toán có nút **`torch.amp.GradScaler`** phải gọi `scaler.unscale_(optimizer)` **trước** `clip_grad_norm_(params, 1.0)` chứ không được cắt gradient ngay sau `scaler.scale(loss).backward()`.
- **Bài 5.3:** Trong một mô hình LLM `3 tỷ` tham số huấn luyện bằng `AMP BF16 + AdamW` (có `FP32 master weights`), tính dung lượng bộ nhớ tĩnh tối thiểu theo `GiB` (`2^30 B`). Nếu `activations` nền chiếm `24 GiB` qua `36` lớp mà bật **Activation Checkpointing** ($\sim 1/\sqrt{L}$), tổng VRAM giảm còn khoảng bao nhiêu?

---

## Phần B — Lập trình từ Starter Code (Kèm Automated Tests)

```python
from __future__ import annotations
import math
import numpy as np


# ==================== STARTER CODE (HỌC VIÊN HOÀN THIỆN) ====================
def compute_flat_offset(
    indices: tuple[int, ...], strides: tuple[int, ...], storage_offset: int = 0
) -> int:
    """Tính vị trí phẳng storage_offset + sum(i_d * stride_d)."""
    raise NotImplementedError("Hãy tự cài đặt compute_flat_offset")


def unbroadcast_to_shape(grad: np.ndarray, target_shape: tuple[int, ...]) -> np.ndarray:
    """Thu gọn gradient sau phép Broadcasting về đúng target_shape (giống lõi PyTorch Autograd)."""
    raise NotImplementedError("Hãy tự cài đặt unbroadcast_to_shape")


def dynamic_pad_ids(sequences: list[list[int]], pad_id: int = 0) -> tuple[np.ndarray, np.ndarray]:
    """Đệm động một lô câu theo max_len của RIÊNG lô đó. Trả về (input_ids, attention_mask) shape (B, T_max)."""
    raise NotImplementedError("Hãy tự cài đặt dynamic_pad_ids")


# ==================== AUTOMATED TESTS (KHÔNG CHỈNH SỬA) ====================
def run_automated_tests() -> None:
    assert compute_flat_offset((1, 2, 3), (20, 5, 1), storage_offset=4) == 37
    assert compute_flat_offset((3, 1, 2), (1, 20, 5), storage_offset=4) == 37

    g_bcast = np.ones((4, 3, 5))
    assert np.allclose(unbroadcast_to_shape(g_bcast, (5,)), np.full((5,), 12.0))
    assert np.allclose(unbroadcast_to_shape(g_bcast, (1, 3, 1)), np.full((1, 3, 1), 20.0))

    ids, mask = dynamic_pad_ids([[7, 8], [9, 10, 11, 12], [1]], pad_id=0)
    assert ids.shape == (3, 4) and mask.shape == (3, 4)
    assert np.array_equal(ids[0], [7, 8, 0, 0]) and np.array_equal(mask[0], [1, 1, 0, 0])
    assert np.array_equal(ids[2], [1, 0, 0, 0]) and np.array_equal(mask[2], [1, 0, 0, 0])
    print("ALL MODULE 05 AUTOMATED TESTS PASSED!")
```

---

## Phần C — Trắc nghiệm & Phỏng vấn

**Câu 1:** Trong vòng lặp huấn luyện PyTorch, lỗi `total_loss += loss` (quên `.item()`) gây ra hậu quả nghiêm trọng nào?
- **A.** Sai số làm tròn số thực dấu phẩy động.
- **B.** Giữ tham chiếu sống tới toàn bộ đồ thị Autograd của từng bước lặp, gây **rò rỉ bộ nhớ (Memory Leak / OOM)**.
- **C.** PyTorch tự động tắt `requires_grad` của mọi tham số.
- **D.** Khiến `loss.backward()` chạy ngược chiều.

**Câu 2:** Tại sao **`BF16`** không cần `GradScaler` trong khi **`FP16`** bắt buộc cần?
- **A.** `BF16` có nhiều bit phần định trị (mantissa) hơn `FP32`.
- **B.** `BF16` giữ nguyên **8 bit phần mũ (*exponent*) như `FP32`** (dải số tới `~3.4 × 10^38`), nên gradient nhỏ không bị hụt về `0.0` và số lớn không tràn ở `65.504` như `FP16` (5 bit mũ).
- **C.** `BF16` là kiểu số nguyên.
- **D.** GPU tự động chuyển `BF16` thành `FP64`.

**Câu 3:** Thuộc tính mặt nạ `causal_mask` cố định (không học gradient) trong một `nn.Module` nên được khai báo bằng cách nào để tự động đi theo `.to("cuda")`?
- **A.** `self.causal_mask = torch.tril(...)`
- **B.** `self.register_buffer("causal_mask", torch.tril(...), persistent=False)`
- **C.** `self.causal_mask = nn.Parameter(torch.tril(...))`
- **D.** Lưu thành biến toàn cục trên CPU.
