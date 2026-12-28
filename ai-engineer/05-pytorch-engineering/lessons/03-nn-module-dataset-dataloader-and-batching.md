# Bài 03. Kiến trúc `nn.Module`, `Dataset`, `DataLoader` & Đóng gói Lô Biến thiên (`collate_fn`)

> **Một câu tóm tắt cốt lõi:** Trên GPU hiện đại, phần lớn thời gian huấn luyện bị lãng phí không phải vì GPU tính chậm mà vì **GPU phải ngồi chờ CPU đọc và gom lô dữ liệu (*I/O Starvation*)** — nắm chắc `nn.Module` (phân biệt `Parameter` vs `Buffer`) và `DataLoader` (`collate_fn` + Dynamic Padding) giúp lấp đầy 100% công suất phần cứng.

- **Mục tiêu học tập (Learning Objectives):**
  - Phân biệt rõ 3 thành phần trạng thái của một `torch.nn.Module`: **`nn.Parameter`** (được học bởi Optimizer), **`register_buffer`** (như `running_mean` của BatchNorm hay mặt nạ `causal_mask` — đi cùng `.to(device)` và `state_dict()` nhưng **không** nhận gradient), và thuộc tính Python thường.
  - Phân biệt **`Map-style Dataset`** (`__len__`, `__getitem__`) với **`IterableDataset`** (cho dữ liệu streaming hàng trăm GB không vừa ổ cứng cục bộ!).
  - Tự cài đặt **`DataLoader` + `collate_fn` Dynamic Padding** từ đầu (chứng minh tiết kiệm tính toán so với pad cứng toàn bộ về độ dài tối đa `max_len`).
- **Kiến thức tiên quyết (Prerequisites):** [Bài 02 – Autograd](02-autograd-engine-and-computational-graph-from-scratch.md), [Module 01 – Chương 02 (Iterators & Generators)](../../01-python-for-ai/chapters/02-decorators-generators-iterators-and-exceptions.md).
- **Thời lượng tự học ước tính:** ~70 phút.

---

## 1. Đặt vấn đề thực tế: Tại sao Lô Văn bản Padding Cứng Phá Hủy Tốc độ GPU?

Trong bài toán NLP / LLM, một tập dữ liệu có câu dài `8 token`, câu dài `12 token`, câu dài `512 token`. Nếu bạn pad **mọi câu** lên cứng `512 token` từ bước tiền xử lý:
- Với lô 4 câu ngắn `[8, 12, 10, 9]`, bạn bắt GPU phải thực hiện phép tính Self-Attention $O(T^2)$ trên $512^2 = 262.144$ cặp token thay vì chỉ $12^2 = 144$ cặp — **lãng phí hơn `99.9%` điện năng và FLOPs** chỉ để nhân các số `0` của `<pad>`!
- Giải pháp chuẩn của `DataLoader`: dùng **`collate_fn` Đệm Động (*Dynamic Padding*)** — chỉ đệm từng batch lên đúng độ dài của **câu dài nhất trong riêng batch đó** (kèm `attention_mask` nhị phân đánh dấu vị trí token thật `1` và đệm `0`!).

```mermaid
flowchart LR
    Disk[("Ổ đĩa SSD / S3<br/>(Dataset __getitem__)")] -->|"num_workers > 0<br/>(Tiến trình con đọc song song)"| Collate["collate_fn (Dynamic Padding)<br/>Pad đúng theo max_len CỦA BATCH ĐÓ!"]
    Collate -->|"pin_memory=True<br/>(RAM khóa trang page-locked)"| DMA["Chuyển DMA bất đồng bộ<br/>non_blocking=True -> GPU VRAM"]
    DMA --> GPU["GPU Compute Stream<br/>(Không bao giờ bị đói dữ liệu!)"]
```

---

## 2. Triển khai Từ Đầu: `BatchLoader` + `dynamic_pad_collate_fn`

```python
from __future__ import annotations
from dataclasses import dataclass
from typing import Callable, Iterator
import numpy as np


@dataclass
class TokenBatch:
    input_ids: np.ndarray      # shape (B, T_batch_max)
    attention_mask: np.ndarray # shape (B, T_batch_max), 1 = thật, 0 = <pad>
    labels: np.ndarray         # shape (B,)


def dynamic_pad_collate(
    samples: list[tuple[list[int], int]], pad_token_id: int = 0
) -> TokenBatch:
    """Gom một batch câu có độ dài khác nhau và CHỈ đệm tới max_len của riêng batch đó."""
    if not samples:
        raise ValueError("Batch rỗng")
    batch_size = len(samples)
    max_len = max(len(ids) for ids, _ in samples)

    input_ids = np.full((batch_size, max_len), pad_token_id, dtype=np.int64)
    attention_mask = np.zeros((batch_size, max_len), dtype=np.int64)
    labels = np.empty(batch_size, dtype=np.int64)

    for i, (ids, label) in enumerate(samples):
        seq_len = len(ids)
        input_ids[i, :seq_len] = ids
        attention_mask[i, :seq_len] = 1
        labels[i] = label

    return TokenBatch(input_ids=input_ids, attention_mask=attention_mask, labels=labels)


class MiniDataLoader:
    """Mô phỏng hành vi shuffle + drop_last + collate_fn của torch.utils.data.DataLoader."""

    def __init__(
        self,
        dataset: list[tuple[list[int], int]],
        batch_size: int,
        shuffle: bool = False,
        drop_last: bool = False,
        collate_fn: Callable[[list[tuple[list[int], int]]], TokenBatch] = dynamic_pad_collate,
        seed: int = 42,
    ) -> None:
        self.dataset = dataset
        self.batch_size = batch_size
        self.shuffle = shuffle
        self.drop_last = drop_last
        self.collate_fn = collate_fn
        self.rng = np.random.default_rng(seed)

    def __iter__(self) -> Iterator[TokenBatch]:
        indices = np.arange(len(self.dataset))
        if self.shuffle:
            self.rng.shuffle(indices)
        for start in range(0, len(indices), self.batch_size):
            batch_idx = indices[start : start + self.batch_size]
            if self.drop_last and len(batch_idx) < self.batch_size:
                break
            yield self.collate_fn([self.dataset[int(i)] for i in batch_idx])


if __name__ == "__main__":
    # Tạo 4 câu ngắn và 2 câu dài (giả sử max toàn tập là 512!)
    ds = [
        ([11, 22, 33], 0),
        ([44, 55, 66, 77, 88], 1),
        ([12, 13], 0),
        ([91, 92, 93, 94], 1),
    ]
    # So sánh tổng ô tính toán của Dynamic Padding (batch_size=2) vs Static Padding (max_len=512)
    loader = MiniDataLoader(ds, batch_size=2, shuffle=False)
    batches = list(loader)
    assert batches[0].input_ids.shape == (2, 5)
    assert batches[1].input_ids.shape == (2, 4)
    assert np.array_equal(batches[0].attention_mask[0], [1, 1, 1, 0, 0])
    assert np.array_equal(batches[1].attention_mask[0], [1, 1, 0, 0])

    dynamic_tokens = sum(b.input_ids.size for b in batches)   # 10 + 8 = 18 token!
    static_tokens = len(ds) * 512                             # 2048 token!
    assert dynamic_tokens == 18 and static_tokens == 2048
    print(f"Lesson 03 Dynamic Padding saved {(1 - dynamic_tokens / static_tokens) * 100:.2f}% token compute!")
```

---

## 3. Mã Đối chiếu PyTorch 2.x (`nn.Module` + `register_buffer` + `DataLoader`) *(AST-checked, chưa chạy runtime cục bộ)*

```python
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset


class TextDataset(Dataset):
    def __init__(self, samples: list[tuple[list[int], int]]) -> None:
        self.samples = samples

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> tuple[list[int], int]:
        return self.samples[idx]


class CausalMaskLinearBlock(nn.Module):
    def __init__(self, dim: int, max_seq_len: int) -> None:
        super().__init__()
        self.proj = nn.Linear(dim, dim)  # Tự động đăng ký vào model.parameters()
        # Mặt nạ nhân quả KHÔNG học gradient nhưng PHẢI đi theo .to("cuda") và state_dict():
        mask = torch.tril(torch.ones(max_seq_len, max_seq_len, dtype=torch.bool))
        self.register_buffer("causal_mask", mask, persistent=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.proj(x)
```

- **Bẫy chí tử hay gặp:** Nếu bạn viết `self.causal_mask = torch.tril(...)` (thuộc tính thường) thay vì `self.register_buffer("causal_mask", ...)`, khi gọi `model.to("cuda")`, `proj` nhảy lên GPU nhưng `causal_mask` **vẫn kẹt trên CPU**, ném lỗi `RuntimeError: Expected all tensors to be on the same device`!
- **Chiến lược tối ưu `DataLoader`:** Trên Linux dùng `num_workers=4..8`, `pin_memory=True` (bộ nhớ khóa trang để DMA chuyển lên GPU không qua buffer trung gian), `persistent_workers=True` (không hủy/tạo lại worker mỗi epoch). Trên **Windows**, đặt `num_workers > 0` bắt buộc phải bọc code chạy bên trong **`if __name__ == "__main__":`** (do cơ chế `spawn`).

---
⬅️ [Bài 02 – Autograd Engine](02-autograd-engine-and-computational-graph-from-scratch.md) · ➡️ [Bài 04 – Vòng lặp Huấn luyện Tái lập & Atomic Checkpointing](04-reproducible-training-loop-checkpointing-and-inference.md)
