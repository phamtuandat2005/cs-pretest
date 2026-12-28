# Lời giải Chi tiết — Module 05: PyTorch Engineering

⬅️ [Quay lại Đề bài Tập (`exercises/`)](../exercises/module-05-exercises.md) · 🏠 [Mục lục Module 05](../README.md)

---

## Phần A — Đáp án Tính tay & Lý thuyết

- **Bài 5.1:**
  1. `A.shape = (2, 4, 5)` $\implies$ `A.strides = (4*5, 5, 1) = (20, 5, 1)`. Chỉ số phẳng `A[1, 2, 3]` là `0 + 1*20 + 2*5 + 3*1 = 33`.
  2. `B = A.permute(2, 0, 1)` $\implies$ `B.shape = (5, 2, 4)`, `B.strides = (1, 20, 5)`, `B.is_contiguous() == False`. Phần tử `B[3, 1, 2]` có chỉ số phẳng `3*1 + 1*20 + 2*5 = 33` (trùng ô nhớ với `A[1, 2, 3]`).
- **Bài 5.2:** Sau `scaler.scale(loss).backward()`, mọi gradient đang bị phóng đại gấp `scale` lần (ví dụ `65.536×`). Nếu gọi `clip_grad_norm_(params, 1.0)` trước khi `unscale_`, hàm cắt chuẩn sẽ cắt nhầm toàn bộ gradient bình thường xuống `1 / 65536`! Do đó bắt buộc phải gọi `scaler.unscale_(optimizer)` trước rồi mới cắt chuẩn.
- **Bài 5.3:** Bộ nhớ tĩnh (`16 B/param` cho AMP + FP32 master AdamW): $3 \times 10^9 \times 16 / 2^{30} \approx \mathbf{44.70\text{ GiB}}$. Bật Activation Checkpointing trên $L = 36$ lớp ($\sqrt{36} = 6$): `activation` giảm từ `24 GiB` xuống còn $\approx \mathbf{4.0\text{ GiB}}$ $\implies$ tổng VRAM khoảng **`48.7 GiB`** (giảm từ `68.7 GiB`!).

---

## Phần B — Reference Solutions (Đã chạy kiểm chứng `RC=0`)

```python
from __future__ import annotations
import numpy as np


def compute_flat_offset(
    indices: tuple[int, ...], strides: tuple[int, ...], storage_offset: int = 0
) -> int:
    return storage_offset + sum(i * s for i, s in zip(indices, strides))


def unbroadcast_to_shape(grad: np.ndarray, target_shape: tuple[int, ...]) -> np.ndarray:
    g = np.asarray(grad, dtype=np.float64)
    while g.ndim > len(target_shape):
        g = np.sum(g, axis=0)
    for axis, dim in enumerate(target_shape):
        if dim == 1 and g.shape[axis] != 1:
            g = np.sum(g, axis=axis, keepdims=True)
    return g


def dynamic_pad_ids(sequences: list[list[int]], pad_id: int = 0) -> tuple[np.ndarray, np.ndarray]:
    B = len(sequences)
    max_len = max(len(s) for s in sequences)
    ids = np.full((B, max_len), pad_id, dtype=np.int64)
    mask = np.zeros((B, max_len), dtype=np.int64)
    for i, seq in enumerate(sequences):
        ids[i, : len(seq)] = seq
        mask[i, : len(seq)] = 1
    return ids, mask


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


if __name__ == "__main__":
    run_automated_tests()
```

---

## Phần C — Đáp án Trắc nghiệm
- **Câu 1 — B.** (Các lựa chọn A, C, D không phản ánh hành vi đồ thị giữ tham chiếu của PyTorch Autograd).
- **Câu 2 — B.** (A sai vì BF16 chỉ có 7 bit mantissa; C, D sai hoàn toàn).
- **Câu 3 — B.** (A kẹt trên CPU khi `.to("cuda")`; C lãng phí Optimizer cập nhật mặt nạ cố định; D không đồng bộ thiết bị).
