# Lời giải chi tiết – Module 01: Python for AI Engineering

> Mọi đoạn mã lời giải trong tệp này đều sử dụng thư viện chuẩn, NumPy và Pydantic v2, đã được thực thi kiểm chứng trực tiếp trên **CPython `3.13.6` (64-bit AMD64, Windows 11)**, `numpy 2.5.5`, `pydantic 2.9.2`.
>
> ⬅️ [Đề bài tập Module 01](../exercises/module-01-exercises.md) · 📖 [Mục lục Module 01](../README.md) · 📚 [Tài liệu tham khảo](../references.md)

---

### Bài 1.0a & 1.0b — Lời giải Phần 0 (Bí danh Mutable & Đếm Bigram)

- **Bài 1.0a:** Cả `original` lẫn `result` đều in ra `['<bos>', 'xin', 'chào', '<eos>']`! Nguyên nhân là `tokens` bên trong hàm nhận tham chiếu trỏ tới chính đối tượng `list` của `original`, còn `.insert()` và `.append()` sửa đổi danh sách **tại chỗ (*in-place*)**. Cách sửa gọn nhất không gây tác dụng phụ: `return ["<bos>", *tokens, "<eos>"]` (cấp phát một danh sách mới, giữ nguyên `original == ['xin', 'chào']`).
- **Bài 1.0b (Reference Solution đạt Automated Tests):**

```python
from __future__ import annotations


def count_bigrams(text: str) -> dict[tuple[str, str], int]:
    words = text.strip().lower().split()
    counts: dict[tuple[str, str], int] = {}
    for i in range(len(words) - 1):
        pair = (words[i], words[i + 1])  # tuple bất biến nên làm khóa dict hợp lệ!
        counts[pair] = counts.get(pair, 0) + 1
    return counts


if __name__ == "__main__":
    assert count_bigrams("") == {}
    assert count_bigrams("   AI   ") == {}
    assert count_bigrams("Học sâu và học máy và học sâu") == {
        ("học", "sâu"): 2,
        ("sâu", "và"): 1,
        ("và", "học"): 2,
        ("học", "máy"): 1,
        ("máy", "và"): 1,
    }
```

---

### Bài 1.1 — Lọc stopwords trong $O(\lvert\text{doc}\rvert + \lvert\text{stop}\rvert)$ & Chống Hash Flooding

```python
from __future__ import annotations


def filter_stopwords(doc_tokens: list[str], stopwords: list[str]) -> list[str]:
    stop_set: set[str] = {w.lower() for w in stopwords}  # O(|stop|) kỳ vọng
    return [tok for tok in doc_tokens if tok.lower() not in stop_set]  # O(|doc|) kỳ vọng


if __name__ == "__main__":
    assert filter_stopwords(["The", "RAG", "is", "fast"], ["the", "IS"]) == ["RAG", "fast"]
```
- **Phân tích độ phức tạp:** Xây dựng bảng băm `stop_set` một lần tốn $O(\lvert\text{stop}\rvert)$ thời gian kỳ vọng và $O(\lvert\text{stop}\rvert)$ bộ nhớ phụ. Mỗi phép kiểm tra `tok.lower() not in stop_set` tốn $O(1)$ kỳ vọng nên tổng thời gian là $O(\lvert\text{doc}\rvert + \lvert\text{stop}\rvert)$ (thay vì $O(\lvert\text{doc}\rvert \cdot \lvert\text{stop}\rvert)$ nếu để `stopwords` là `list`).
- **Trường hợp xấu nhất & Bảo mật CPython:** Về lý thuyết, nếu tất cả $\lvert\text{stop}\rvert$ khóa đều rơi vào cùng chuỗi dò va chạm, một lần tra cứu suy biến về $O(\lvert\text{stop}\rvert)$. Để ngăn kẻ tấn công cố tình gửi dữ liệu đầu vào gây va chạm hàng loạt (*Hash-DoS*), CPython sử dụng hàm băm mật mã **SipHash-1-3 / SipHash-2-4** cho `str`/`bytes` với khóa ngẫu nhiên sinh mới mỗi khi khởi động tiến trình (trừ khi tắt qua `PYTHONHASHSEED`).

---

### Bài 1.2 — `TokenRecord` với `__slots__`: Phân biệt Shallow Size vs Transitive Graph Size

```python
from __future__ import annotations
from dataclasses import dataclass
import gc
import sys
from typing import Any


def deep_sizeof(obj: Any) -> int:
    skip = (type, type(sys))
    seen: set[int] = set()
    stack = [obj]
    total = 0
    while stack:
        cur = stack.pop()
        if id(cur) in seen or isinstance(cur, skip):
            continue
        seen.add(id(cur))
        total += sys.getsizeof(cur)
        for ref in gc.get_referents(cur):
            if not isinstance(ref, skip):
                stack.append(ref)
    return total


@dataclass(slots=True, frozen=True)
class TokenRecord:
    token_id: int
    text: str
    score: float


class RegularTokenRecord:
    def __init__(self, token_id: int, text: str, score: float) -> None:
        self.token_id = token_id
        self.text = text
        self.score = score


if __name__ == "__main__":
    payload_1kb = "a" * 1000
    slotted = TokenRecord(5000, payload_1kb, 0.91)
    regular = RegularTokenRecord(5000, payload_1kb, 0.91)

    # Kiểm chứng dùng làm khóa dict nhờ frozen=True
    cache = {slotted: True}
    assert cache[slotted] is True

    reg_shallow_before = sys.getsizeof(regular)
    reg_dict_sz = sys.getsizeof(regular.__dict__)  # materialize __dict__ trên CPython 3.11+
    slot_shallow = sys.getsizeof(slotted)

    assert slot_shallow < reg_shallow_before + reg_dict_sz
    # Khi kèm chuỗi 1000 ký tự (~1041B trên CPython 64-bit), chuỗi chiếm phần lớn tổng đồ thị!
    assert deep_sizeof(slotted) > 1000
```
- **Giải thích bản chất (đo trên CPython `3.13.6` 64-bit Windows):**
  1. `sys.getsizeof(slotted)` chỉ đo khung C trực tiếp của `TokenRecord` (`56 bytes` cho 3 slot + header). Với `RegularTokenRecord`, `sys.getsizeof(regular)` trước khi chạm `__dict__` là `48 bytes` (nhờ tối ưu inline values PEP 412 trên Python 3.11+) và sau khi hiện thực hóa `regular.__dict__` cộng thêm `296 bytes` (`tổng khung = 344 bytes`).
  2. Tuy nhiên cả hai đối tượng đều phải trỏ tới chuỗi `payload_1kb` (~`1.041 bytes`), `int` (`28 bytes`) và `float` (`24 bytes`). Khi chuỗi văn bản dài độc nhất trên mỗi bản ghi, phần dữ liệu chuỗi áp đảo tổng bộ nhớ (`~1.150 B` vs `~1.440 B`), nên `__slots__` giảm phần khung vỏ chứ không giảm 80% dung lượng của bản thân văn bản!

---

### Bài 1.3 — Schema Pydantic v2 chuẩn hóa Tags & Múi giờ UTC

```python
from __future__ import annotations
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
            raise ValueError("Tối đa 5 tags phân biệt sau chuẩn hóa")
        return dedup


if __name__ == "__main__":
    m = LLMExtractionResult(category="bug", confidence=0.85, tags=[" API ", "api", "Timeout", "  "])
    assert m.tags == ["api", "timeout"] and m.created_at.tzinfo == timezone.utc
```

---

### Bài 1.4 — Generator Cửa sổ trượt & Lớp `Iterable` Đa Epoch

```python
from __future__ import annotations
from collections.abc import Generator, Iterator


def windowed_chunks(tokens: list[str], size: int, overlap: int) -> Generator[list[str], None, None]:
    if size <= 0 or not (0 <= overlap < size):
        raise ValueError("Yêu cầu size > 0 và 0 <= overlap < size để bước nhảy step >= 1")
    if not tokens:
        return
    step = size - overlap
    for start in range(0, len(tokens), step):
        yield tokens[start : start + size]
        if start + size >= len(tokens):
            break


class WindowedCorpusIterable:
    """Iterable (không phải Iterator): mỗi Epoch gọi __iter__ sinh một Generator mới độc lập."""

    def __init__(self, tokens: list[str], size: int, overlap: int) -> None:
        if size <= 0 or not (0 <= overlap < size):
            raise ValueError("Tham số cửa sổ không hợp lệ")
        self.tokens = tokens
        self.size = size
        self.overlap = overlap

    def __iter__(self) -> Iterator[list[str]]:
        return windowed_chunks(self.tokens, self.size, self.overlap)


if __name__ == "__main__":
    ds = WindowedCorpusIterable(["t0", "t1", "t2", "t3", "t4"], size=3, overlap=1)
    epoch1 = list(ds)
    epoch2 = list(ds)
    assert epoch1 == [["t0", "t1", "t2"], ["t2", "t3", "t4"]]
    assert epoch2 == epoch1  # Không bị cạn kiệt ở Epoch 2!
```
- **Độ phức tạp bộ nhớ phụ:** Tại mỗi bước lặp, phép cắt lát `tokens[start : start + size]` trên `list` Python cấp phát một danh sách con mới chứa tối đa `size` con trỏ $\Rightarrow$ bộ nhớ phụ của bản thân generator là **$O(\text{size})$** (độc lập với tổng chiều dài `len(tokens)`, miễn là bên tiêu thụ không tích lũy tất cả các đoạn vào một danh sách mới).

---

### Bài 1.5 — Lỗi Tham chiếu `buf.clear()` & Độ phức tạp Bộ nhớ của Generator Khử trùng

1. **Nguyên nhân lỗi `buf.clear()`:** Lệnh `yield buf` trả ra **con trỏ tham chiếu** trỏ trực tiếp tới đối tượng `list` mà biến cục bộ `buf` đang giữ trong khung `gi_frame`. Khi bên ngoài gọi `list(make_batches(range(5), 2))`, danh sách kết quả lưu các tham chiếu tới **cùng một đối tượng `buf` duy nhất**; ở vòng lặp kế tiếp `buf.clear()` xóa sạch nội dung ngay bên dưới các tham chiếu đã thu thập, và cuối cùng cả 3 phần tử đều trỏ tới cùng trạng thái phần dư cuối `[4]` (`[[4], [4], [4]]`, hoặc `[[], []]` nếu chia chẵn `range(4), 2`)!
   - **Cách sửa:** Thay `buf.clear()` bằng `buf = []` để ràng buộc tên `buf` với một đối tượng `list` mới trên Heap, nhường quyền sở hữu danh sách cũ cho bên tiêu thụ.
2. **Vì sao `unique_lines` dùng `yield` vẫn tốn $O(U) \subseteq O(N)$ RAM:** Tập hợp `seen = set()` là biến cục bộ sống xuyên suốt mọi lần tạm dừng `yield` của `gi_frame`. Nếu luồng đầu vào có $U$ dòng phân biệt, bảng băm `seen` phải lưu giữ toàn bộ $U$ phần tử trên Heap cho tới khi generator kết thúc!

---

### Bài 1.6 — Decorator `@cache_with_ttl` chuẩn hóa chữ ký & Lý do không dùng cho `async def`

```python
from __future__ import annotations
from collections.abc import Callable
from functools import wraps
import inspect
import time
from typing import ParamSpec, TypeVar

P = ParamSpec("P")
R = TypeVar("R")


def cache_with_ttl(ttl_seconds: float) -> Callable[[Callable[P, R]], Callable[P, R]]:
    if ttl_seconds <= 0:
        raise ValueError("ttl_seconds phải > 0")

    def decorator(func: Callable[P, R]) -> Callable[P, R]:
        if inspect.iscoroutinefunction(func):
            raise TypeError("cache_with_ttl đồng bộ không được gắn lên hàm async def!")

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
                return func(*args, **kwargs)

            now = time.monotonic()
            if key in store:
                expires_at, val = store[key]
                if now < expires_at:
                    return val
            result = func(*args, **kwargs)
            store[key] = (now + ttl_seconds, result)
            return result

        return wrapper

    return decorator


if __name__ == "__main__":
    calls = {"count": 0}

    @cache_with_ttl(10.0)
    def compute(a: int, b: int = 5) -> int:
        calls["count"] += 1
        return a + b

    assert compute(1, 5) == 6 and compute(1, b=5) == 6 and compute(1) == 6
    assert calls["count"] == 1
    assert compute([1, 2], [3]) == [1, 2, 3]  # unhashable list bypasses cache safely
```
- **Tại sao phải cấm gắn lên `async def`?** Nếu gắn lên `async def fetch(x):`, lời gọi `func(*args)` bên trong `wrapper` không trả về dữ liệu mà trả về **một đối tượng coroutine dùng 1 lần**. Lần gọi đầu tiên người dùng `await` xong coroutine đó đã đóng; lần gọi thứ hai trúng cache sẽ trả lại **chính đối tượng coroutine đã chết** đó, làm nổ `RuntimeError: cannot reuse already awaited coroutine`!

---

### Bài 1.7 — Bí danh danh sách 2 chiều, `copy.copy` vs `copy.deepcopy`

- Trong `grid = [[0] * 3] * 2`, biểu thức bên trong `[0] * 3` tạo **1 đối tượng `list` hàng duy nhất**, sau đó phép nhân `* 2` bên ngoài chỉ nhân đôi **con trỏ tham chiếu** tới cùng hàng đó (`grid[0] is grid[1]`). Vì vậy `grid[0][1] = 9` làm cả `grid[0]` và `grid[1]` cùng hiển thị `[0, 9, 0]`.
- **Cách khởi tạo đúng:** `grid = [[0] * 3 for _ in range(2)]` (biểu thức `[0] * 3` được thực thi mới ở mỗi bước lặp, cấp phát 2 đối tượng `list` độc lập trên Heap).
- **`copy.copy(grid)` vs `copy.deepcopy(grid)`:** `copy.copy(grid)` chỉ tạo danh sách vỏ ngoài mới dài 2 phần tử nhưng 2 con trỏ bên trong vẫn trỏ về 2 hàng cũ (`shallow[0] is grid[0]`); `copy.deepcopy(grid)` đệ quy cấp phát mới cả danh sách ngoài lẫn từng danh sách hàng con bên trong.

---

### Bài 1.8 — Kết hợp `Semaphore` (Concurrency) + `AsyncTokenBucket` (Rate Limit theo thời gian)

```python
from __future__ import annotations
import asyncio
from collections.abc import Awaitable, Callable
import time
from typing import TypeVar

T = TypeVar("T")


class SimpleAsyncRateLimiter:
    def __init__(self, max_rps: float) -> None:
        if max_rps <= 0:
            raise ValueError("max_rps phải > 0")
        self.rate = max_rps
        self.capacity = max(1.0, max_rps)
        self._tokens = 1.0  # khởi đầu cho phép burst tối đa 1 request để giãn nhịp chặt
        self._last = time.monotonic()
        self._lock = asyncio.Lock()

    async def acquire(self) -> None:
        while True:
            async with self._lock:
                now = time.monotonic()
                self._tokens = min(self.capacity, self._tokens + (now - self._last) * self.rate)
                self._last = now
                if self._tokens >= 1.0:
                    self._tokens -= 1.0
                    return
                wait_s = (1.0 - self._tokens) / self.rate
            await asyncio.sleep(wait_s)


async def fetch_bounded_and_paced(
    ids: list[str],
    worker: Callable[[str], Awaitable[T]],
    max_concurrency: int = 5,
    max_rps: float = 50.0,
    timeout_s: float = 10.0,
) -> list[T | BaseException]:
    if max_concurrency <= 0:
        raise ValueError("max_concurrency phải > 0")
    sem = asyncio.Semaphore(max_concurrency)
    pacer = SimpleAsyncRateLimiter(max_rps=max_rps)

    async def _one(item_id: str) -> T:
        await pacer.acquire()  # Điều tiết tốc độ theo đồng hồ TRƯỚC khi chiếm slot Semaphore
        async with sem:
            return await asyncio.wait_for(worker(item_id), timeout=timeout_s)

    return await asyncio.gather(*(_one(i) for i in ids), return_exceptions=True)


if __name__ == "__main__":
    async def _demo_worker(x: str) -> str:
        await asyncio.sleep(0.005)
        if x == "bad":
            raise RuntimeError("item error")
        return f"ok:{x}"

    out = asyncio.run(fetch_bounded_and_paced(["1", "bad", "2"], _demo_worker, max_concurrency=2, max_rps=100.0))
    assert out[0] == "ok:1" and isinstance(out[1], RuntimeError) and out[2] == "ok:2"
```
- **Giải thích cơ chế:** Nếu `worker` chỉ mất `10 ms` (`0.01 s`) và chỉ có `Semaphore(5)`, thông lượng tối đa đạt $\frac{5}{0.01} = 500\text{ req/s}$ — gấp **25 lần** trần `20 req/s`! Cần `SimpleAsyncRateLimiter` đo `time.monotonic()` để đóng cổng theo thời gian thực, trong khi `Semaphore(5)` bảo vệ số kết nối mở đồng thời khi mạng bất ngờ chậm lại (ví dụ `worker` treo `8 giây`).

---

### Bài 1.9 — Khoảng cách Euclid bình phương Vector hóa & Kẹp sai số âm

$$\lVert \mathbf{x}_i - \mathbf{c}_j \rVert_2^2 = \lVert \mathbf{x}_i \rVert_2^2 + \lVert \mathbf{c}_j \rVert_2^2 - 2\mathbf{x}_i^\top \mathbf{c}_j$$

```python
from __future__ import annotations
import numpy as np


def pairwise_sq_dists(X: np.ndarray, C: np.ndarray) -> np.ndarray:
    x2 = np.sum(X * X, axis=1, keepdims=True)    # shape: (N, 1)
    c2 = np.sum(C * C, axis=1, keepdims=True).T  # shape: (1, K)
    sq = x2 + c2 - 2.0 * (X @ C.T)               # shape: (N, K), dùng BLAS GEMM
    return np.maximum(sq, 0.0)


if __name__ == "__main__":
    v = np.array([[0.1, 0.2, 0.3]], dtype=np.float64)
    d = pairwise_sq_dists(v, v)
    assert d.shape == (1, 1) and d[0, 0] == 0.0
```
- **Lý do kỹ thuật:** Cách trừ trực tiếp `(X[:, None, :] - C[None, :, :]) ** 2` cấp phát mảng trung gian 3D **`(N, K, d)`** (với $N=10^4, K=10^3, d=1024, \text{float32}$ tốn **`~40 GB RAM`**!). Biến đổi đại số chỉ cấp phát ma trận kết quả **`(N, K)`** (`~40 MB`, nhỏ hơn `1.024×`) và chạy nhân ma trận `X @ C.T` trên BLAS. Tuy nhiên vì phép trừ hai số thực lớn xấp xỉ nhau ($\lVert\mathbf{x}\rVert^2 + \lVert\mathbf{x}\rVert^2 - 2\mathbf{x}^\top\mathbf{x}$) chịu hủy chữ số có nghĩa (*catastrophic cancellation*), kết quả có thể ra `-1.33e-15` (làm `np.sqrt` sinh `NaN`!), nên `np.maximum(sq, 0.0)` là chốt bảo vệ bắt buộc.

---

### Bài 1.10 — Hiệu đính sâu: `reshape` trên mảng Non-Contiguous & `may_share_memory` vs `shares_memory`

Cho `arr = np.arange(12, dtype=np.float32).reshape(3, 4)` (`itemsize = 4` byte $\Rightarrow$ `strides = (16, 4)` byte):

1. **So sánh hai phép `reshape(-1)` trên hai mảng đều có `C_CONTIGUOUS == False`:**
   - **Với `v_even = arr[:, 0::2]`:** `shape = (3, 2)`, bước nhảy cột nhân đôi thành **`strides = (16, 8)`** byte (`C_CONTIGUOUS == False` vì $s_1 = 8 \ne 4$).
     Kiểm tra điều kiện gộp trục $(d_0, d_1) = (3, 2)$: ta có $s_0 = 16$ và $d_1 \cdot s_1 = 2 \times 8 = 16 \implies \mathbf{s_0 == d_1 \cdot s_1}$! Dãy 6 phần tử `[0, 2, 4, 6, 8, 10]` nằm tại các độ dời byte `0, 8, 16, 24, 32, 40` — cách đều nhau cố định `8 byte` trên toàn mảng! Do đó **`v_even.reshape(-1)` TRẢ VỀ MỘT VIEW (ZERO-COPY)** có `shape = (6,)`, `strides = (8,)` (`np.shares_memory(arr, v_even.reshape(-1)) == True`).
   - **Với `v_3col = arr[:, :3]`:** `shape = (3, 3)`, **`strides = (16, 4)`** byte (`C_CONTIGUOUS == False` vì $s_0 = 16 \ne 3 \times 4 = 12$).
     Dãy 9 phần tử nằm tại các độ dời byte `0, 4, 8,  16, 20, 24,  32, 36, 40` — khoảng cách giữa phần tử liền nhau nhảy `4, 4, 8, 4, 4, 8...` không hằng định, nên không tồn tại bất kỳ giá trị `stride` 1D đơn lẻ nào biểu diễn được. Vì vậy **`v_3col.reshape(-1)` BẮT BUỘC CẤP PHÁT BẢN SAO (COPY)** (`np.shares_memory(arr, v_3col.reshape(-1)) == False`, và `np.reshape(v_3col, (-1,), copy=False)` ném `ValueError`).

2. **So sánh `v_even = arr[:, 0::2]` và `v_odd = arr[:, 1::2]`:**
   - `v_even` chiếm các byte bắt đầu tại `{0, 8, 16, 24, 32, 40}` (đoạn bao `[0, 44)`). `v_odd` chiếm các byte bắt đầu tại `{4, 12, 20, 28, 36, 44}` (đoạn bao `[4, 48)`).
   - **`np.may_share_memory(v_even, v_odd)`** chỉ kiểm tra giao nhau của hai đoạn bao `[0, 44)` và `[4, 48)` trong thời gian **$O(\text{ndim})$** $\Rightarrow$ trả về **`True`** (*dương tính giả*).
   - **`np.shares_memory(v_even, v_odd)`** giải phương trình Diophantine tuyến tính bị chặn $16i_1 + 8j_1 = 4 + 16i_2 + 8j_2$ (vế trái chia hết cho 8, vế phải dư 4 modulo 8 $\Rightarrow$ vô nghiệm!) $\Rightarrow$ trả về **`False`** chính xác tuyệt đối, đổi lại bài toán tổng quát là **NP-hard** theo số chiều (có giới hạn `max_work`).

```python
from __future__ import annotations
import numpy as np

if __name__ == "__main__":
    arr = np.arange(12, dtype=np.float32).reshape(3, 4)
    v_even = arr[:, 0::2]
    v_odd = arr[:, 1::2]
    v_3col = arr[:, :3]
    assert not v_even.flags["C_CONTIGUOUS"] and not v_3col.flags["C_CONTIGUOUS"]
    assert np.shares_memory(arr, v_even.reshape(-1)) is True
    assert np.shares_memory(arr, v_3col.reshape(-1)) is False
    assert np.may_share_memory(v_even, v_odd) is True
    assert np.shares_memory(v_even, v_odd) is False
```

---

### Bài 1.11 — Trắc nghiệm Silent Bug Broadcasting (`keepdims=True`)

- **Đáp án đúng: B.**
- **Giải thích bản chất:** `np.linalg.norm(E, axis=1)` rút gọn mất trục 1, trả về mảng 1D `shape = (64,)`. Khi thực hiện `E / norms`, quy tắc Broadcasting căn phải thành `(64, 64) / (1, 64)` rồi kéo giãn trục 0 từ `1` lên `64` (`stride = 0`), dẫn tới `E[i, j] / norms[j]` (**chia dọc theo từng cột** cho chuẩn của hàng tương ứng!). Sửa đúng: `np.linalg.norm(E, axis=1, keepdims=True)` giữ `shape = (64, 1)`.
- **Vì sao các đáp án nhiễu sai:** *A* chỉ xảy ra khi ma trận không vuông (`N != d`); *C* và *D* sai vì `ndarray` không lưu lịch sử trục rút gọn và không bao giờ tự đoán để chuyển vị mảng 1D.

### Bài 1.12 — Trắc nghiệm Async Event Loop & Coroutine Dùng Một Lần

- **Đáp án đúng: C.**
- **Giải thích bản chất:** `time.sleep(0.1)` là hàm đồng bộ chặn cứng luồng Event Loop; đồng thời đối số `call_llm_async("hello")` chỉ tạo **1 đối tượng coroutine duy nhất** trước khi vào hàm `retry_bad`. Sau khi `attempt = 0` đã `await` và kết thúc vì ngoại lệ, khung trạng thái của coroutine đã đóng vĩnh viễn, nên `await coro` ở `attempt = 1` ném `RuntimeError: cannot reuse already awaited coroutine`. Phải truyền hàm factory `Callable[[], Awaitable[T]]` và ngủ bằng `await asyncio.sleep(...)`.
- **Vì sao các đáp án nhiễu sai:** *A, B, D* sai vì coroutine trong Python không thể tua lại và không bao giờ được interpreter tự nhân bản.

### Bài 1.13 — Trắc nghiệm IEEE 754 `float32` & Cạm bẫy chỉ kiểm tra `rtol`

- **Đáp án đúng: D.**
- **Giải thích toán học:** Ở vùng $2^{30} \le x < 2^{31}$ ($x \approx 1.735 \times 10^9$), `float32` (24 bit chính xác) có khoảng cách giữa hai số biểu diễn liên tiếp là $\text{ULP} = 2^{30-23} = 2^7 = \mathbf{128\text{ giây}}$, làm tròn `1_735_380_000.123` thành `1_735_379_968.0` (sai lệch tuyệt đối **`32.123 giây`**). Thế nhưng sai số tương đối chỉ là $\frac{32.123}{1.73538 \times 10^9} \approx 1.85 \times 10^{-8} < 10^{-5}$, khiến `np.allclose(..., rtol=1e-5, atol=0.0)` vẫn báo `True`! Đây là lý do hàm downcast an toàn ở Chương 4 bắt buộc kiểm tra **cả sai số tương đối lẫn sai số tuyệt đối tối đa**.
- **Vì sao các đáp án nhiễu sai:** *A* nhầm miền giá trị mũ ($3.4 \times 10^{38}$) với số chữ số có nghĩa (~7.2 chữ số); *B* sai vì không tràn số mũ; *C* sai vì ở bậc $10^9$ bước nhảy ULP đã là `128`, không giữ nổi cả hàng đơn vị và hàng chục.

### Bài 1.14 — Trắc nghiệm Giao thức HTTP SSE & Đo độ trễ Middleware

- **Đáp án đúng: B.**
- **Giải thích bản chất:** Trong ASGI, thông điệp `http.response.start` mang mã `200 OK` đã được đẩy qua socket ngay ở đầu luồng nên không thể thu hồi hay đổi thành `500` khi lỗi xảy ra ở token thứ 60. Đồng thời, trong `@app.middleware("http")`, lệnh `await call_next(request)` hoàn tất ngay khi đối tượng `StreamingResponse` được khởi tạo/bắt đầu (chỉ vài ms), trước khi vòng lặp truyền hết 60–100 chunk body qua mạng. Muốn đo đúng `first_chunk_ms` và `stream_total_ms`, phải bọc hàm `send(message)` ở tầng Pure ASGI Middleware như Chương 5.
- **Vì sao các đáp án nhiễu sai:** *A* và *C* vi phạm cơ chế truyền dòng HTTP đã flush header (`StreamingResponse` không đệm toàn bộ luồng trong RAM); *D* hoàn toàn vô nghĩa về mặt kỹ thuật.

### Bài 1.15 — Trắc nghiệm Tổng hợp Generator, `Semaphore` và `sys.getsizeof`

- **Đáp án đúng: C.**
- **Vì sao các đáp án nhiễu sai:**
  - *A sai:* Một generator tích lũy tập `seen = set()` hoặc nạp toàn bộ tệp vào biến cục bộ trước khi `yield` vẫn tiêu tốn $O(U)$ đến $O(N)$ RAM.
  - *B sai:* `asyncio.Semaphore(8)` không có đồng hồ thời gian; nếu mỗi request mất `50 ms`, 8 tác vụ đồng thời có thể bắn tới `160 req/s = 9.600 RPM >> 60 RPM`.
  - *D sai:* `sys.getsizeof` chỉ đo kích thước nông trực tiếp của bản thân container `PyListObject` + mảng con trỏ 8-byte, không đệ quy cộng kích thước các đối tượng chuỗi được trỏ tới.
