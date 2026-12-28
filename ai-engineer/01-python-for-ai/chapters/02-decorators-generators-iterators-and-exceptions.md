# Chương 2. Decorators, Iterators, Generators và Xử lý ngoại lệ

> **Tóm tắt chương:** Trong AI Engineering, dữ liệu huấn luyện và kho tài liệu RAG thường **lớn hơn RAM vật lý**. Iterators và Generators cho phép xử lý dữ liệu theo dòng (streaming) với bộ nhớ $O(1)$; Decorators giúp tách rời các mối quan tâm chéo (retry, timing, caching, logging); còn Exception Handling chuẩn xác giúp phân biệt lỗi tạm thời (nên retry) với lỗi dữ liệu (không bao giờ retry).

⬅️ [Chương 1](01-data-structures-oop-and-type-system.md) · ➡️ [Chương 3](03-memory-management-and-concurrency.md)

---

## 1. Bản chất và động cơ hình thành

1. **Vấn đề tràn RAM khi nạp dữ liệu:** Nếu bạn viết `docs = [json.loads(line) for line in open("corpus_20gb.jsonl")]`, chương trình chết ngay với `MemoryError` (hoặc OOM-kill trên container Docker) trước khi kịp xử lý dòng đầu tiên.
2. **Vấn đề trộn lẫn code nghiệp vụ và hạ tầng:** Nếu mọi hàm gọi LLM/Vector DB đều tự copy-paste 15 dòng đo thời gian, log lỗi và retry, code nhanh chóng trở nên rối rắm và dễ sai sót không đồng bộ.
3. **Vấn đề "nuốt lỗi" (`except Exception: pass`):** Bắt mọi lỗi như nhau khiến hệ thống retry điên cuồng cả lỗi `400 Bad Request` hoặc API key sai (lãng phí tiền & che giấu bug).

---

## 2. Nền tảng khái niệm và độ phức tạp

- **Iterator Protocol:** Mọi đối tượng là *Iterator* phải cài đặt hai phương thức:
  - `__iter__(self)` trả về chính nó (`self`).
  - `__next__(self)` trả về phần tử kế tiếp, hoặc ném `StopIteration` khi hết dữ liệu.
- **Eager vs Lazy Evaluation:**
  - *Eager (list comprehension):* Cấp phát và tính toàn bộ $N$ phần tử → Không gian bộ nhớ $O(N)$.
  - *Lazy (generator function / expression):* Chỉ giữ trạng thái phần tử hiện tại và tính khi `next()` được gọi → Không gian bộ nhớ **$O(1)$** (trừ kích thước 1 batch nếu gom theo lô).
- **Closure (trong Decorator):** Một hàm lồng bên trong giữ tham chiếu tới biến trong phạm vi bao ngoài thông qua tuple `__closure__` (các `cell` object), ngay cả sau khi hàm bao ngoài đã kết thúc thực thi.

---

## 3. Cơ chế hoạt động & Quản lý bộ nhớ

### 3.1. Điều gì xảy ra trên Stack & Heap khi gọi `yield`?

Với hàm Python thông thường: khi `return`, khung lời gọi (**frame object**) trên luồng thực thi bị hủy và toàn bộ biến cục bộ bị giải phóng.

Với **Generator function** (hàm chứa `yield`):
1. Gọi `gen = stream_jsonl(path)` **chưa chạy thân hàm** — nó chỉ cấp phát 1 `PyGenObject` trên Heap chứa con trỏ mã lệnh (`gi_code`) và 1 frame treo (`gi_frame`).
2. Mỗi lần gọi `next(gen)`: interpreter khôi phục `gi_frame`, chạy đến `yield item`, **đóng băng** con trỏ lệnh (`f_lasti`) cùng toàn bộ biến cục bộ trong `gi_frame` trên Heap, rồi trả về `item`.
3. Vì tại một thời điểm chỉ tồn tại **1 dòng văn bản** (hoặc 1 mini-batch $B$) được tham chiếu, các dòng cũ lập tức có `refcount = 0` và được thu hồi ngay lập tức!

### 3.2. Context Manager (`with`) và chống rò rỉ tài nguyên

Mọi file handle, kết nối DB hoặc `httpx.Client` đều nắm **file descriptor (FD)** của hệ điều hành (giới hạn mặc định Linux thường chỉ 1024 FD). Dùng `with` gọi cặp `__enter__` / `__exit__` đảm bảo tài nguyên luôn được đóng kể cả khi xảy ra ngoại lệ giữa chừng.

---

## 4. Ví dụ tính toán bộ nhớ thực tế

Giả sử cần chia batch cho một file `corpus.jsonl` nặng **10 GB** (mỗi dòng JSON trung bình `1 KB`, tức $10^7$ dòng) để tạo embedding theo lô `batch_size = 64`:

- **Eager loading (`list` toàn bộ):**
  - Chuỗi gốc + đối tượng `dict` sau `json.loads` thường phình gấp **3–5×** kích thước JSON thô.
  - Bộ nhớ cần: $10\text{ GB} \times 4 \approx \mathbf{40\text{ GB RAM}}$ (sập ngay trên laptop 16 GB hoặc pod 4 GB!).
- **Lazy streaming (Generator chain `read → parse → filter → batch(64)`):**
  - Bộ nhớ cần tại mọi thời điểm: $64 \times 1\text{ KB} \times 4 \approx \mathbf{256\text{ KB}}$ (chưa tới 1 MB!).
  - Dù file nặng 10 GB hay 1 TB, RAM tiêu thụ vẫn gần như **hằng số $O(B)$**!

---

## 5. Triển khai (Implementation)

Đoạn code dưới đây xây dựng một pipeline streaming JSONL hoàn chỉnh (không nạp toàn file vào RAM), kèm decorator đo thời gian giữ nguyên metadata (`@wraps`), retry có phân loại ngoại lệ (transient vs permanent):

```python
from __future__ import annotations

from collections.abc import Callable, Generator, Iterable, Iterator
from functools import wraps
from pathlib import Path
import json
import random
import time
from typing import ParamSpec, TypeVar

P = ParamSpec("P")
R = TypeVar("R")


class AIError(Exception):
    """Lớp ngoại lệ gốc cho toàn hệ thống AI."""


class TransientAPIError(AIError):
    """Lỗi tạm thời (429, 503, timeout) — AN TOÀN để retry."""


class NonRetryableError(AIError):
    """Lỗi dữ liệu / xác thực (400, 401, schema sai) — KHÔNG retry."""


def timed(label: str) -> Callable[[Callable[P, R]], Callable[P, R]]:
    """Decorator factory đo thời gian thực thi, giữ nguyên chữ ký hàm bằng ParamSpec + @wraps."""

    def decorator(func: Callable[P, R]) -> Callable[P, R]:
        @wraps(func)
        def wrapper(*args: P.args, **kwargs: P.kwargs) -> R:
            t0 = time.perf_counter()
            try:
                return func(*args, **kwargs)
            finally:
                elapsed_ms = (time.perf_counter() - t0) * 1000
                print(f"[TIMING] {label}: {elapsed_ms:.2f} ms")

        return wrapper

    return decorator


def retry_transient(
    max_retries: int = 3,
    base_delay: float = 0.05,
    jitter: float = 0.03,
) -> Callable[[Callable[P, R]], Callable[P, R]]:
    """Chỉ retry TransientAPIError (có exponential backoff + jitter) cho HÀM ĐỒNG BỘ.

    CẢNH BÁO: KHÔNG gắn decorator này lên hàm `async def` vì `time.sleep` sẽ chặn event loop!
    Với coroutine bất đồng bộ, dùng `retry_with_backoff` ở Chương 3.
    """

    def decorator(func: Callable[P, R]) -> Callable[P, R]:
        @wraps(func)
        def wrapper(*args: P.args, **kwargs: P.kwargs) -> R:
            for attempt in range(max_retries + 1):
                try:
                    return func(*args, **kwargs)
                except NonRetryableError:
                    raise
                except TransientAPIError:
                    if attempt == max_retries:
                        raise
                    delay = base_delay * (2 ** attempt) + random.uniform(0.0, jitter)
                    time.sleep(delay)
            raise RuntimeError("unreachable")

        return wrapper

    return decorator


def iter_jsonl(path: Path) -> Iterator[dict]:
    """Đọc file JSONL theo từng dòng với bộ nhớ O(1) — bỏ qua dòng trống."""
    with path.open("r", encoding="utf-8") as f:
        for line_no, raw in enumerate(f, start=1):
            line = raw.strip()
            if not line:
                continue
            try:
                yield json.loads(line)
            except json.JSONDecodeError as exc:
                raise NonRetryableError(f"JSON lỗi tại {path}:{line_no}") from exc


def batch_stream(items: Iterable[dict], batch_size: int) -> Generator[list[dict], None, None]:
    """Gom luồng phần tử bất kỳ thành từng lô kích thước batch_size."""
    if batch_size <= 0:
        raise ValueError("batch_size phải > 0")
    buf: list[dict] = []
    for item in items:
        buf.append(item)
        if len(buf) == batch_size:
            yield buf
            buf = []
    if buf:
        yield buf
```

---

## 6. Phân tích chi tiết từng dòng & thành phần (Code Analysis)

| Thành phần | Chức năng & Chi tiết | Lưu ý kỹ thuật quan trọng |
|---|---|---|
| `ParamSpec("P")` & `TypeVar("R")` | Bảo toàn **kiểu tham số và kiểu trả về** của hàm gốc sau khi gắn decorator | Nếu không dùng `ParamSpec`, type checker (`mypy`) sẽ mất gợi ý kiểu của hàm được bọc |
| `@wraps(func)` | Copy `__name__`, `__doc__`, `__annotations__`, `__wrapped__` từ `func` sang `wrapper` | Thiếu `@wraps` khiến stack trace/log và Swagger FastAPI hiển thị sai tên hàm thành `"wrapper"` |
| `try ... finally` trong `timed` | Đảm bảo thời gian thực thi luôn được ghi nhận **ngay cả khi hàm ném ngoại lệ** | Tránh mất số liệu latency đúng lúc hệ thống gặp sự cố |
| `raise NonRetryableError(...) from exc` | **Exception chaining** — giữ nguyên nguyên nhân gốc (`__cause__`) trong traceback | Hỗ trợ debug nhanh gấp nhiều lần so với nuốt mất exception gốc |
| `yield buf; buf = []` | Trả về lô hiện tại rồi gán **`buf` sang `list` mới** | *Bẫy kinh điển:* nếu viết `buf.clear()` sau `yield` thì người tiêu thụ nếu lưu giữ lô sẽ thấy toàn list rỗng! |
| Cây ngoại lệ `AIError` | Phân tách rõ `TransientAPIError` vs `NonRetryableError` | Cho phép tầng retry ra quyết định chính xác, tránh đốt tiền API trên lỗi logic |

---

## 7. Khái niệm nâng cao & Trường hợp đặc biệt

- **Generator chỉ duyệt được 1 lần (single-use):** Sau khi đi hết đến `StopIteration`, lặp lại lần hai sẽ trả rỗng `[]`. Nếu cần duyệt nhiều epoch (như training dataset), hãy đóng gói generator vào một class *Iterable* (`def __iter__(self): yield ...`).
- **`yield from sub_gen`:** Ủy quyền trực tiếp luồng sinh cho generator con (hữu ích khi duyệt đệ quy cây thư mục tài liệu PDF/Markdown).
- **`ExceptionGroup` & `except*` (Python 3.11+):** Khi chạy nhiều tác vụ song song (`asyncio.TaskGroup`), nhiều lỗi có thể xảy ra đồng thời; `except* TransientAPIError as eg:` giúp bắt chọn lọc từng loại lỗi trong nhóm.
- **Lưu ý không dùng `Generator` cho vòng lặp biến đổi mảng số nhỏ:** Overhead Python mỗi lần `yield` cao hơn vài lần so với vector hóa NumPy/PyTorch tensor.

---

## 8. So sánh: List Comprehension vs Generator vs Custom Iterator

| Tiêu chí | `list` Comprehension | Generator Function (`yield`) | Class `__iter__` + `__next__` |
|---|---|---|---|
| Bộ nhớ phụ | $O(N)$ | **$O(1)$** | $O(1)$ |
| Duyệt lại nhiều lần | Có | Không (1 lần) | Có (nếu `__iter__` reset/trả iterator mới) |
| Truy cập ngẫu nhiên `a[i]` / `len()` | Có | Không | Không (trừ khi thêm `__len__`/`__getitem__`) |
| Độ gọn & dễ đọc | Cao nhất | Rất cao | Trung bình (linh hoạt khi giữ nhiều state) |

---

## 9. Ứng dụng thực tế trong hệ thống AI

- **RAG Ingestion Pipeline:** `iter_files → parse_docs → iter_chunks → batch_stream(64) → embed_and_upsert` — xử lý hàng trăm nghìn trang PDF mà RAM luôn ổn định.
- **PyTorch `IterableDataset`:** Streaming dữ liệu huấn luyện LLM hàng terabyte từ S3/GCS/WebDataset.
- **Decorators cho API & Agent Tools:** `@timed`, `@retry_transient`, `@lru_cache`, `@require_role("admin")`.

---

## 10. Bài tập & Câu hỏi phỏng vấn nhanh

- Xem [exercises/module-01-exercises.md](../exercises/module-01-exercises.md) (Bài 1.4–1.6) và [solutions/module-01-solutions.md](../solutions/module-01-solutions.md).
- **Phỏng vấn Q1:** *Tại sao `buf.clear()` sau `yield buf` là bug nguy hiểm?*
  → `yield buf` trả về **tham chiếu** tới object `list` đó chứ không copy. Nếu caller gom các batch vào `all_batches.append(b)`, thì lệnh `buf.clear()` ngay sau đó sẽ xóa sạch phần tử của **mọi** batch đã lưu! Gán `buf = []` tạo `list` mới nên hoàn toàn an toàn.
- **Phỏng vấn Q2:** *Vì sao không nên gọi `retry` cho lỗi `400 Bad Request` hoặc `401 Unauthorized`?*
  → Đó là lỗi cố định (payload sai / key hết hạn); retry chỉ gây trễ, tăng tải vô ích và che giấu lỗi cần cảnh báo ngay.

---

## 11. Tài liệu tham khảo

Xem danh mục nguồn chính thống tại [references.md](../references.md).

---
⬅️ [Chương 1](01-data-structures-oop-and-type-system.md) · ➡️ [Chương 3](03-memory-management-and-concurrency.md)
