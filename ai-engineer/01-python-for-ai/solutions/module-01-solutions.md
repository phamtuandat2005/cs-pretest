# Lời giải chi tiết – Module 01: Python for AI Engineering

⬅️ [Bài tập Module 01](../exercises/module-01-exercises.md) · [Mục lục Module 01](../README.md)

---

### Bài 1.1 — Lọc stopwords trong $O(n + m)$

```python
def filter_stopwords(doc_tokens: list[str], stopwords: list[str]) -> list[str]:
    stop_set = {w.lower() for w in stopwords}  # O(m)
    return [tok for tok in doc_tokens if tok.lower() not in stop_set]  # O(n)
```
**Phân tích:** Dựng `stop_set` một lần tốn $O(m)$, tra cứu `not in stop_set` tốn $O(1)$ trung bình nên tổng thời gian là $O(n + m)$ thay vì $O(n \cdot m)$.

### Bài 1.2 — `TokenRecord` tối ưu RAM & hashable

```python
from dataclasses import dataclass
import sys

@dataclass(slots=True, frozen=True)
class TokenRecord:
    token_id: int
    text: str
    score: float

rec = TokenRecord(42, "hello", 0.91)
d = {rec: "seen"}  # frozen=True => bất biến => hashable
print("Size (slots):", sys.getsizeof(rec), "bytes")
```
**Giải thích:** `slots=True` bỏ `__dict__` riêng từng instance; `frozen=True` sinh `__hash__` dựa trên tuple các field và cấm gán lại thuộc tính.

### Bài 1.3 — Schema Pydantic v2 hoàn chỉnh

```python
from datetime import datetime, timezone
from typing import Literal
from pydantic import BaseModel, Field, field_validator

class LLMExtractionResult(BaseModel):
    category: Literal["bug", "billing", "other"]
    confidence: float = Field(..., ge=0.0, le=1.0)
    tags: list[str] = Field(default_factory=list)
    created_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))

    @field_validator("tags")
    @classmethod
    def normalize_tags(cls, v: list[str]) -> list[str]:
        dedup = list(dict.fromkeys(t.strip().lower() for t in v if t.strip()))
        if len(dedup) > 5:
            raise ValueError("tối đa 5 tags")
        return dedup
```
**Lưu ý:** `dict.fromkeys(...)` loại trùng nhưng **giữ nguyên thứ tự** nhờ compact dict (Python 3.7+).

### Bài 1.4 — Generator sliding window

```python
from collections.abc import Generator

def windowed_chunks(tokens: list[str], size: int, overlap: int) -> Generator[list[str], None, None]:
    if size <= 0 or not (0 <= overlap < size):
        raise ValueError("Yêu cầu size > 0 và 0 <= overlap < size")
    step = size - overlap
    for start in range(0, len(tokens), step):
        yield tokens[start : start + size]
        if start + size >= len(tokens):
            break
```

### Bài 1.5 — Bug `buf.clear()` sau `yield`

**Nguyên nhân lỗi:** `yield buf` trả về **tham chiếu** đến đối tượng `list`. Nếu người gọi gom `list(make_batches(range(4), 2))`, tất cả phần tử sẽ trỏ tới **cùng một list** và bị `buf.clear()` xóa sạch ở vòng lặp sau, dẫn tới kết quả sai `[[], []]` (hoặc dữ liệu batch cuối lặp lại)!
**Cách sửa:** Thay `buf.clear()` bằng `buf = []` để cấp phát đối tượng `list` mới cho lô kế tiếp.

### Bài 1.6 — Decorator `@cache_with_ttl`

```python
from collections.abc import Callable
from functools import wraps
import time
from typing import ParamSpec, TypeVar

P = ParamSpec("P")
R = TypeVar("R")

def cache_with_ttl(ttl_seconds: float) -> Callable[[Callable[P, R]], Callable[P, R]]:
    def decorator(func: Callable[P, R]) -> Callable[P, R]:
        store: dict[tuple, tuple[float, R]] = {}

        @wraps(func)
        def wrapper(*args: P.args, **kwargs: P.kwargs) -> R:
            if kwargs:
                key = (args, tuple(sorted(kwargs.items())))
            else:
                key = (args, ())
            now = time.monotonic()  # monotonic không bị nhảy ngược khi đổi giờ hệ thống!
            if key in store:
                expires_at, val = store[key]
                if now < expires_at:
                    return val
            result = func(*args, **kwargs)
            store[key] = (now + ttl_seconds, result)
            return result

        return wrapper

    return decorator
```
**Điểm cộng:** Dùng `time.monotonic()` thay vì `time.time()` để không bị ảnh hưởng bởi NTP chỉnh đồng hồ hệ thống.

### Bài 1.7 — Shallow list multiplication

`[[0] * 3] * 2` nhân bản **tham chiếu** tới cùng 1 hàng con `[0, 0, 0]`, nên sửa `a[0][1] = 9` sẽ cho `[[0, 9, 0], [0, 9, 0]]`!
**Cách sửa đúng:** `a = [[0] * 3 for _ in range(2)]` (tạo 2 đối tượng `list` độc lập trên Heap).

### Bài 1.8 — `fetch_with_rate_limit` cô lập lỗi từng item

```python
import asyncio
from collections.abc import Awaitable, Callable
from typing import TypeVar

T = TypeVar("T")

async def fetch_with_rate_limit(
    ids: list[str],
    worker: Callable[[str], Awaitable[T]],
    concurrency: int = 5,
    timeout_s: float = 10.0,
) -> list[T | BaseException]:
    sem = asyncio.Semaphore(concurrency)

    async def _one(item_id: str) -> T:
        async with sem:
            return await asyncio.wait_for(worker(item_id), timeout=timeout_s)

    return await asyncio.gather(*(_one(i) for i in ids), return_exceptions=True)
```

### Bài 1.9 — Khoảng cách Euclid bình phương không vòng lặp

**Biến đổi đại số:**
$$\lVert \mathbf{x}_i - \mathbf{c}_j \rVert_2^2 = \lVert \mathbf{x}_i \rVert_2^2 + \lVert \mathbf{c}_j \rVert_2^2 - 2\mathbf{x}_i^\top \mathbf{c}_j$$
```python
import numpy as np

def pairwise_sq_dists(X: np.ndarray, C: np.ndarray) -> np.ndarray:
    x2 = np.sum(X * X, axis=1, keepdims=True)   # (N, 1)
    c2 = np.sum(C * C, axis=1, keepdims=True).T # (1, K)
    return np.maximum(x2 + c2 - 2.0 * (X @ C.T), 0.0)
```
**Tiết kiệm RAM:** Nếu dùng broadcasting trực tiếp `(X[:, None, :] - C[None, :, :]) ** 2`, NumPy phải cấp phát tensor 3D khổng lồ **`(N, K, d)`**! Công thức đại số chỉ cấp phát **`(N, K)`** và tận dụng BLAS GEMM (`X @ C.T`). Dùng `np.maximum(..., 0.0)` tránh số `-1e-16` do sai số floating-point.

### Bài 1.10 — Strides và non-contiguous view

- `arr` có `shape=(3, 4)`, `float32` (4 byte) → `strides = (16, 4)` bytes.
- `view = arr[:, ::2]` lấy cột `0` và `2` → `shape=(3, 2)`, **`strides = (16, 8)`** bytes.
- Vì khoảng cách giữa 2 phần tử liên tiếp trên hàng là `8` byte (lớn hơn `4` byte — bị nhảy cóc), `view.flags["C_CONTIGUOUS"]` là **`False`**.
- **Hệ quả:** Khi bạn gọi `view.reshape(-1)` hoặc đưa vào thư viện C/CUDA yêu cầu buffer liền kề, NumPy bắt buộc thực hiện **copy ngầm** (tốn thêm RAM và CPU).
