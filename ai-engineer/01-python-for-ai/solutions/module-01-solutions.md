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
import inspect
import time
from typing import ParamSpec, TypeVar

P = ParamSpec("P")
R = TypeVar("R")

def cache_with_ttl(ttl_seconds: float) -> Callable[[Callable[P, R]], Callable[P, R]]:
    def decorator(func: Callable[P, R]) -> Callable[P, R]:
        sig = inspect.signature(func)
        store: dict[tuple, tuple[float, R]] = {}

        @wraps(func)
        def wrapper(*args: P.args, **kwargs: P.kwargs) -> R:
            bound = sig.bind(*args, **kwargs)
            bound.apply_defaults()
            key = tuple(bound.arguments.items())
            try:
                hash(key)
            except TypeError:
                # Đối số không hashable (vd list/dict): bỏ qua cache an toàn thay vì crash!
                return func(*args, **kwargs)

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
**Điểm cộng:**
- Dùng `inspect.signature(func).bind(...)` + `.apply_defaults()` để **`f(1, 2)` và `f(1, b=2)` (và giá trị mặc định) ánh xạ về CÙNG 1 cache key** *(hiệu đính sau Audit `M5`)*.
- Kiểm tra `hash(key)` để các đối số không hashable (`list`, `dict`) không làm crash decorator.
- Dùng `time.monotonic()` thay vì `time.time()` để không bị ảnh hưởng bởi NTP chỉnh đồng hồ hệ thống.
- *Trade-off:* `sig.bind()` tốn thêm một ít overhead CPU trên hàm gọi cực dày, nhưng an toàn hơn nhiều cho caching kết quả hàm/API tốn kém.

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

---

### Bài 1.11 — Trắc nghiệm Silent Bug Broadcasting (`keepdims=True`)

- **Đáp án đúng: B.**
- **Giải thích bản chất:** `norms = np.linalg.norm(E, axis=1)` xóa chiều `axis=1`, trả về mảng 1D có `shape = (64,)`. Khi tính `E / norms`, quy tắc Broadcasting của NumPy **căn phải** hai shape: `(64, 64)` và `(1, 64)`, sau đó mở rộng chiều `1` thành `64` theo hàng. Hệ quả là phần tử `(i, j)` bị tính thành `E[i, j] / norms[j]` (**chia theo cột**) thay vì `E[i, j] / norms[i]` (**chia theo hàng**)! Cách sửa chuẩn là `np.linalg.norm(E, axis=1, keepdims=True)` để giữ `shape = (64, 1)`.
- **Vì sao các đáp án khác sai:**
  - *A sai:* Chỉ ném `ValueError` khi ma trận **không vuông** (`N != d`, ví dụ `(100, 64)` chia `(100,)`). Chính vì ma trận ở đề bài là vuông `(64, 64)` nên hai chiều căn phải vô tình khớp `64 == 64`, tạo ra *silent bug* cực kỳ nguy hiểm!
  - *C sai:* Mảng kết quả NumPy không lưu lịch sử "nó từng được rút gọn từ `axis` nào".
  - *D sai:* NumPy không bao giờ tự đoán ý định ngữ nghĩa để chuyển vị mảng 1D `(64,)` sang `(64, 1)`.

### Bài 1.12 — Trắc nghiệm Async Event Loop & Coroutine Single-Use

- **Đáp án đúng: C.**
- **Giải thích bản chất:** (1) `time.sleep(0.1)` là lời gọi đồng bộ cấp OS nên làm đóng băng toàn bộ event loop (phải dùng `await asyncio.sleep(0.1)`). (2) Biểu thức `call_llm_async("hello")` tại nơi gọi đã khởi tạo **duy nhất 1 coroutine object** `coro`. Khi `attempt = 0` đã `await coro` và kết thúc bằng `TimeoutError`, trạng thái frame của `coro` đã đóng; sang `attempt = 1` gọi `await coro` lần hai lập tức nổ `RuntimeError: cannot reuse already awaited coroutine`. Cách đúng là truyền **factory hàm không đối số** `fn: Callable[[], Awaitable[T]]` (ví dụ `lambda: call_llm_async("hello")`) để tạo coroutine mới ở mỗi lần retry.
- **Vì sao các đáp án khác sai:**
  - *A, B sai:* Coroutine trong Python là đối tượng dùng 1 lần (single-use state machine), không tự tua lại từ đầu.
  - *D sai:* Python không bao giờ tự nhân bản coroutine khi gặp ngoại lệ.

### Bài 1.13 — Trắc nghiệm mất độ chính xác IEEE 754 (`float64 → float32`)

- **Đáp án đúng: D.**
- **Giải thích toán học:** Chuẩn IEEE 754 `float32` có 1 bit dấu, 8 bit mũ và 23 bit phần định trị ẩn 1 (tổng **24 bit chính xác**, tương đương $24 \log_{10} 2 \approx 7.22$ chữ số thập phân). Với $x = 1{,}735{,}380{,}000.123$, ta có $2^{30} = 1{,}073{,}741{,}824 \le x < 2^{31}$, nên số mũ nhị phân là $e = 30$. Khoảng cách giữa hai số `float32` kế tiếp nhau ở vùng này là:
  $$\text{ULP}(x) = 2^{e - 23} = 2^{30 - 23} = 2^7 = \mathbf{128\text{ giây}}$$
  Bội gần nhất của $128$ quanh $1{,}735{,}380{,}000.123$ là $13{,}557{,}656 \times 128 = \mathbf{1{,}735{,}379{,}968.0}$ (sai lệch `32.123 giây`, làm đảo lộn hoàn toàn thứ tự sự kiện mili-giây!).
- **Vì sao các đáp án khác sai:**
  - *A sai:* Nhầm lẫn giữa **miền giá trị lớn nhất** (*dynamic range* $\approx 3.4 \times 10^{38}$ do 8 bit mũ quyết định) với **độ phân giải / số chữ số có nghĩa** (*precision* do 24 bit mantissa quyết định).
  - *B sai:* $1.735 \times 10^9 \ll 3.4 \times 10^{38}$ nên không tràn thành `inf` (chỉ tràn nếu ép sang kiểu nguyên có dấu `int32` khi vượt $2^{31}-1 \approx 2.147 \times 10^9$).
  - *C sai:* Ở bậc $10^9$, ngay cả phần nguyên hàng đơn vị và hàng chục cũng không biểu diễn được chính xác trong `float32` vì bước nhảy tối thiểu đã là $128$.

### Bài 1.14 — Trắc nghiệm giao thức HTTP khi lỗi giữa luồng SSE

- **Đáp án đúng: B.**
- **Giải thích bản chất:** Trong HTTP/1.1 chunked transfer (và HTTP/2 frames), dòng trạng thái `HTTP/1.1 200 OK` cùng headers được gửi xuống socket **trước** chunk body đầu tiên. Khi trình duyệt đã nhận 3 token, header đã rời khỏi server nên về mặt giao thức không thể "sửa ngược" status code thành `500`. Do đó `fetch()` phía client vẫn thấy `res.status === 200`, và logic đọc `EventSource`/stream bắt buộc phải kiểm tra trường lỗi trong JSON của từng frame SSE (cũng như xử lý trường hợp stream kết thúc mà chưa nhận sentinel `[DONE]`).
- **Vì sao các đáp án khác sai:**
  - *A sai:* HTTPException chỉ đổi được status code nếu được ném **trước khi** generator yield chunk đầu tiên.
  - *C sai:* HTTP là giao thức truyền dòng một chiều cho response đã flush; server không có quyền thu hồi dữ liệu mà client đã render.
  - *D sai:* `X-Accel-Buffering: no` yêu cầu Nginx chuyển tiếp từng chunk ngay lập tức thay vì giữ lại chờ kết thúc.
