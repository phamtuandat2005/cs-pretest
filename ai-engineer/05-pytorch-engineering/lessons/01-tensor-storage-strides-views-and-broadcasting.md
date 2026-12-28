# Bài 01. `Tensor` Internals: `Storage`, `Stride`, `View` vs `Copy` & Broadcasting

> **Một câu tóm tắt cốt lõi:** Trong PyTorch và NumPy, một Tensor nhiều chiều thực chất chỉ là **một mảng phẳng 1 chiều (`Storage`)** được đọc qua một chiếc "kính lúp siêu dữ liệu" gồm `(storage_offset, shape, strides)` — nhờ vậy các thao tác như `transpose`, cắt lát (`slice`), `view` và `broadcast` diễn ra trong **`O(1)` thời gian và `0 byte` sao chép dữ liệu**!

- **Mục tiêu học tập (Learning Objectives):**
  - Tự tính tay công thức ánh xạ chỉ số đa chiều $(i_0, i_1, \dots, i_{k-1})$ sang vị trí phẳng trong bộ nhớ bằng **`storage_offset + sum(i_d * stride_d)`**.
  - Phân biệt chính xác **`is_contiguous()`**, **`view()`** (chỉ cho phép view $O(1)$, ném lỗi nếu không tương thích stride), **`reshape()`** (ưu tiên view, âm thầm copy nếu buộc phải!), và **`.contiguous()`**.
  - Hiểu cơ chế **`stride = 0`** đằng sau **Broadcasting** (mở rộng ảo không tốn thêm RAM) và tự cài đặt **`StridedTensorView`** kiểm chứng `transpose`, `slice`, `is_contiguous`, `expand`.
- **Kiến thức tiên quyết (Prerequisites):** [Module 01 – Chương 04 (NumPy `strides`)](../../01-python-for-ai/chapters/04-numpy-and-pandas-for-ai.md), [Module 02 – Bài 02 (Bộ nhớ Ma trận)](../../02-mathematics-for-ml/lessons/02-matrices-tensors-multiplication-and-memory-layout.md).
- **Thời lượng tự học ước tính:** ~75 phút.

---

## 1. Đặt vấn đề thực tế (Problem Statement)

Giả sử bạn đang làm việc với một tensor kích hoạt Attention `x` có `shape = (32, 16, 1024, 64)` (`33.5M` số thực, `128 MiB` VRAM). Khi viết mô hình Transformer, bạn liên tục gọi `permute(0, 2, 1, 3)`, `transpose(-2, -1)` và `reshape(...)`:
1. Nếu mỗi phép `transpose` phải sao chép lại `128 MiB` trong GPU VRAM, băng thông bộ nhớ sẽ nghẽn cứng và tốc độ huấn luyện giảm 5 lần!
2. Nhưng ngay sau khi gọi `x.transpose(1, 2)`, bạn gọi `x.view(32, 1024, 1024)` và PyTorch bỗng ném lỗi: **`RuntimeError: view size is not compatible with input tensor's size and stride`**! Tại sao `reshape` lại không báo lỗi, và điều gì ngầm xảy ra trong VRAM khi bạn đổi sang `reshape`?

---

## 2. Cơ chế Bộ nhớ Bên trong: `Storage` + `(offset, shape, strides)`

Mọi tensor $A$ có `shape = (d_0, d_1, ..., d_{k-1})` trỏ vào một vùng đệm phẳng 1D `storage` (CPU RAM hoặc GPU VRAM). Vị trí phần tử $A[i_0, i_1, \dots, i_{k-1}]$ (tính theo **số phần tử** trong PyTorch `tensor.stride()`, còn NumPy `arr.strides` tính theo **byte = phần tử × `itemsize`**!) là:

$$\text{flat\_index}(i_0, \dots, i_{k-1}) = \text{offset} + \sum_{d=0}^{k-1} i_d \cdot \text{stride}_d$$

- **Tensor liên tiếp chuẩn hàng (*Row-Major / C-Contiguous*):** Với `shape = (2, 3, 4)`, ta có `stride_2 = 1`, `stride_1 = 4`, `stride_0 = 3 * 4 = 12`, tức là `stride = (12, 4, 1)`.
- **Điều gì xảy ra khi gọi `transpose(0, 1)`?** PyTorch **không chạm vào một byte dữ liệu nào trong `storage`**! Nó chỉ tráo `shape` thành `(3, 2, 4)` và tráo `stride` thành **`(4, 12, 1)`**! Bây giờ các phần tử liền kề theo chiều `d_0` cách nhau 4 ô, còn theo `d_1` nhảy tận 12 ô $\implies$ `is_contiguous() == False`!
- **Broadcasting (`stride = 0`):** Khi cộng tensor `(B, T, D)` với bias `(D,)` (tự căn phải thành `(1, 1, D)` rồi mở rộng thành `(B, T, D)`), PyTorch đặt `stride = (0, 0, 1)` cho tensor bias! Mọi chỉ số `b` và `t` đều nhân với `0`, đọc lại đúng cùng 1 dòng `D` phần tử mà tốn **`0 byte` RAM phụ**!

```mermaid
flowchart LR
    subgraph Storage["Vùng nhớ phẳng 1D: Storage = [0, 1, 2, 3, 4, 5]"]
        Mem["[0] [1] [2] [3] [4] [5]"]
    end
    ViewA["Tensor A: shape=(2, 3), stride=(3, 1)<br/>Contiguous = True"] --> Mem
    ViewB["A.T: shape=(3, 2), stride=(1, 3)<br/>Contiguous = False (0 B copy!)"] --> Mem
    Note["A[0, 1] và A.T[1, 0] trỏ cùng 1 ô nhớ [1]!<br/>Sửa in-place A.T sẽ làm đổi A!"]
```

---

## 3. Triển khai Từ Đầu: Trình mô phỏng `StridedTensorView` (Kiểm chứng `transpose`, `slice`, `expand`)

```python
from __future__ import annotations
import math


class StridedTensorView:
    """Mô phỏng chính xác cơ chế (storage, offset, shape, strides) của torch.Tensor (đơn vị: số phần tử)."""

    def __init__(
        self,
        storage: list[float],
        shape: tuple[int, ...],
        strides: tuple[int, ...] | None = None,
        offset: int = 0,
    ) -> None:
        self.storage = storage
        self.shape = tuple(shape)
        self.offset = offset
        if strides is None:
            self.strides = self._contiguous_strides(self.shape)
        else:
            assert len(strides) == len(self.shape)
            self.strides = tuple(strides)

    @staticmethod
    def _contiguous_strides(shape: tuple[int, ...]) -> tuple[int, ...]:
        if not shape:
            return ()
        rev: list[int] = []
        acc = 1
        for dim in reversed(shape):
            rev.append(acc)
            acc *= dim
        return tuple(reversed(rev))

    def is_contiguous(self) -> bool:
        expected = 1
        for dim, st in zip(reversed(self.shape), reversed(self.strides)):
            # Chiều kích thước == 1 không làm gãy tính liên tiếp bất kể stride là gì!
            if dim != 1 and st != expected:
                return False
            expected *= dim
        return True

    def get(self, indices: tuple[int, ...]) -> float:
        assert len(indices) == len(self.shape)
        flat = self.offset
        for idx, dim, st in zip(indices, self.shape, self.strides):
            if not (0 <= idx < dim):
                raise IndexError(f"Chỉ số {idx} vượt quá kích thước {dim}")
            flat += idx * st
        return self.storage[flat]

    def transpose(self, dim0: int, dim1: int) -> StridedTensorView:
        """Hoán vị 2 chiều trong O(1) — CHIA SẺ cùng mảng storage gốc!"""
        new_shape = list(self.shape)
        new_strides = list(self.strides)
        new_shape[dim0], new_shape[dim1] = new_shape[dim1], new_shape[dim0]
        new_strides[dim0], new_strides[dim1] = new_strides[dim1], new_strides[dim0]
        return StridedTensorView(self.storage, tuple(new_shape), tuple(new_strides), self.offset)

    def expand_broadcast(self, target_shape: tuple[int, ...]) -> StridedTensorView:
        """Mở rộng ảo các chiều kích thước 1 bằng cách đặt stride = 0 (0 byte sao chép!)."""
        assert len(target_shape) == len(self.shape)
        new_strides: list[int] = []
        for cur_d, cur_s, tgt_d in zip(self.shape, self.strides, target_shape):
            if cur_d == tgt_d:
                new_strides.append(cur_s)
            elif cur_d == 1:
                new_strides.append(0)
            else:
                raise ValueError(f"Không thể broadcast chiều {cur_d} sang {tgt_d}")
        return StridedTensorView(self.storage, target_shape, tuple(new_strides), self.offset)

    def view(self, new_shape: tuple[int, ...]) -> StridedTensorView:
        """Mô phỏng strict view(): yêu cầu tổng phần tử khớp và tensor liên tiếp (không âm thầm copy)."""
        if math.prod(new_shape) != math.prod(self.shape):
            raise ValueError("Tổng số phần tử không khớp")
        if not self.is_contiguous():
            raise RuntimeError("view size is not compatible with input tensor's size and stride (call .contiguous() first)")
        return StridedTensorView(self.storage, new_shape, offset=self.offset)

    def contiguous(self) -> StridedTensorView:
        """Nếu đã liên tiếp -> trả về chính nó; nếu không -> cấp phát storage mới theo thứ tự C."""
        if self.is_contiguous():
            return self
        new_data: list[float] = []
        def _dump(dim_idx: int, acc_offset: int) -> None:
            if dim_idx == len(self.shape):
                new_data.append(self.storage[acc_offset])
                return
            for i in range(self.shape[dim_idx]):
                _dump(dim_idx + 1, acc_offset + i * self.strides[dim_idx])
        _dump(0, self.offset)
        return StridedTensorView(new_data, self.shape)


if __name__ == "__main__":
    data = [float(i) for i in range(6)]
    A = StridedTensorView(data, (2, 3))
    assert A.strides == (3, 1) and A.is_contiguous() is True

    AT = A.transpose(0, 1)
    assert AT.shape == (3, 2) and AT.strides == (1, 3) and AT.is_contiguous() is False
    assert AT.storage is A.storage  # Chia sẻ cùng buffer!
    assert AT.get((2, 1)) == A.get((1, 2)) == 5.0

    # view() trên AT phải nổ RuntimeError giống hệt PyTorch!
    try:
        AT.view((6,))
        raise AssertionError("Phải ném RuntimeError")
    except RuntimeError:
        pass

    AT_contig = AT.contiguous()
    assert AT_contig.is_contiguous() and AT_contig.storage is not A.storage
    assert AT_contig.view((6,)).storage == [0.0, 3.0, 1.0, 4.0, 2.0, 5.0]

    # Broadcasting bias (1, 3) -> (4, 3) bằng stride = 0 (tốn 0 byte copy!)
    bias = StridedTensorView([10.0, 20.0, 30.0], (1, 3)).expand_broadcast((4, 3))
    assert bias.strides == (0, 1) and len(bias.storage) == 3
    assert bias.get((0, 2)) == bias.get((3, 2)) == 30.0
    print("Lesson 01 StridedTensorView verification passed!")
```

---

## 4. Mã Đối chiếu PyTorch 2.x *(Kiểm tra cú pháp `ast.parse()`, chưa chạy runtime cục bộ thiếu `torch`)*

```python
import torch

x = torch.arange(6, dtype=torch.float32).reshape(2, 3)
xt = x.transpose(0, 1)         # shape=(3, 2), stride=(1, 3), xt.is_contiguous() == False
assert xt.untyped_storage().data_ptr() == x.untyped_storage().data_ptr()

# xt.view(6) -> ném RuntimeError!
flat_copy = xt.reshape(6)      # An toàn: tự tạo bản copy khi stride không tương thích
flat_explicit = xt.contiguous().view(6)
# Lời khuyên: trong Multi-Head Attention, nếu muốn đảm bảo không tốn bản sao ngầm hãy kiểm tra `is_contiguous()`.
```

- **Quy tắc sống còn khi dùng `view` vs `reshape`:** Dùng `x.view(...)` khi bạn muốn PyTorch **báo lỗi ngay lập tức** nếu vô tình phát sinh sao chép VRAM đắt đỏ; dùng `x.reshape(...)` khi ưu tiên mã sạch không crash (và hiểu rõ nó có thể tạo bản sao âm thầm!).

---
⬅️ [Mục lục Module 05](../README.md) · ➡️ [Bài 02 – Giải phẫu Autograd & Tự Xây DAG Engine](02-autograd-engine-and-computational-graph-from-scratch.md)
