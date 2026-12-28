# Chương 3. Quản lý bộ nhớ chuyên sâu, Chu trình thu gom rác và Đồng thời / Song song

> **Mục tiêu học thuật & kỹ thuật:** Nắm vững cơ chế **Reference Counting**, **Cyclic Garbage Collector**, **`copy.deepcopy`** và **GIL** qua các phiên bản/cấu hình CPython (3.11, 3.12 PEP 683, 3.13+ PEP 703 Free-Threaded); phân biệt nghiêm ngặt **Concurrency (Đồng thời)** với **Parallelism (Song song)**; và hiểu vì sao **`asyncio.Semaphore` KHÔNG tự đảm bảo giới hạn tốc độ theo thời gian (RPM / TPM)** mà phải kết hợp với thuật toán điều tiết tốc độ (Token Bucket).

⬅️ [Chương 2](02-decorators-generators-iterators-and-exceptions.md) · ➡️ [Chương 4](04-numpy-and-pandas-for-ai.md)

---

## 1. Bản chất và động cơ hình thành

Một dịch vụ AI thực tế thường phải xử lý cùng lúc ba loại tải có bản chất tài nguyên hoàn toàn trái ngược nhau:
1. **Tải chờ mạng (I/O-bound):** Gọi hàng chục API LLM, Embedding, Vector DB, Redis, PostgreSQL — phần lớn thời gian tiến trình chỉ chờ gói tin phản hồi từ socket mạng.
2. **Tải tính toán mã máy nhả GIL (Native Compute):** Các phép toán mảng/tensor trong NumPy, PyTorch, ONNX Runtime hay `tokenizers` viết bằng Rust/C++/CUDA thường giải phóng khóa GIL khi chạy bên ngoài không gian đối tượng Python.
3. **Tải tính toán bytecode Python thuần (Pure-Python CPU-bound):** Hậu xử lý regex phức tạp, biến đổi cây cú pháp AST, chuẩn hóa văn bản thuần Python giữ chặt khóa GIL trên bản build CPython chuẩn.

Hai sai lầm thiết kế gây sự cố nhiều nhất trên môi trường thật là:
- **Đồng nhất Concurrency với Parallelism**, hoặc gọi hàm chặn luồng (`time.sleep`, `requests.get`, CPU loop nặng) ngay bên trong `async def` làm tê liệt toàn bộ Event Loop.
- **Đồng nhất `asyncio.Semaphore(N)` với Rate Limiter (RPM / TPM)**, dẫn tới hiện tượng khi độ trễ mạng giảm hoặc trúng cache, chỉ 5–10 tác vụ đồng thời cũng bắn hàng nghìn request/phút làm cháy hạn mức HTTP `429` của nhà cung cấp LLM.

---

## 2. Cơ chế Thu hồi Bộ nhớ, Sao chép Đồ thị Đối tượng và GIL theo Phiên bản CPython

### 2.1. Reference Counting và Sự tiến hóa trên CPython 3.12–3.13+

Trong bản build CPython tiêu chuẩn (có GIL), cơ chế thu hồi bộ nhớ chính là **đếm tham chiếu tức thời**:
- Mỗi khi tạo thêm một bí danh trỏ tới đối tượng (`b = a`, đưa vào `list`, truyền làm đối số hàm), bộ đếm `ob_refcnt` tăng thêm `1` (**không sao chép dữ liệu**).
- Mỗi khi một tham chiếu rời phạm vi, bị gán lại hoặc `del`, `ob_refcnt` giảm `1`. Ngay khoảnh khắc `ob_refcnt == 0`, hàm hủy (`tp_dealloc`) chạy **ngay lập tức và tất định (deterministic)** để giải phóng vùng nhớ về `pymalloc` (hoặc hệ điều hành nếu khối $> 512$ B).

**Ba khác biệt quan trọng theo phiên bản và cấu hình CPython:**
1. **Tham chiếu tạm của `sys.getrefcount(x)`:** Bản thân lời gọi hàm truyền `x` vào khung đối số làm tăng tạm thời bộ đếm thêm `1`, nên giá trị hiển thị cao hơn số biến đang trỏ tới `x` ít nhất 1 đơn vị.
2. **Immortal Objects từ Python 3.12+ (PEP 683):** Các đối tượng toàn cục dùng chung liên tục (`None`, `True`, `False`, số nguyên nhỏ `[-5, 256]`, một số chuỗi interned) được gắn cờ bit *bất tử*. Mọi thao tác tăng/giảm refcount trên chúng đều trở thành no-op (không ghi bẩn dòng cache CPU, giúp giữ nguyên trang nhớ Copy-on-Write khi `fork` tiến trình trên Linux!). Trên CPython 3.13.6 64-bit, `sys.getrefcount(None)` trả về hằng số lớn cỡ $2^{30}$ hoặc $2^{32}-1$ và không đổi khi gán thêm biến.
3. **Biased & Deferred Reference Counting trên bản Free-Threaded (`python3.13t` / `--disable-gil`, PEP 703):** Khi tắt GIL, nếu mọi thao tác đọc/ghi `ob_refcnt` từ nhiều thread đều dùng lệnh atomic CPU (`LOCK XADD`) thì hiệu năng đơn luồng tụt rất nặng. Do đó bản free-threaded tách bộ đếm thành hai trường: bộ đếm cục bộ **không atomic** dành riêng cho thread sở hữu đối tượng (*biased refcounting*) và bộ đếm **atomic** cho các thread khác, kết hợp trì hoãn đếm tham chiếu (*deferred refcounting*) cho các đối tượng cấp module/function/code. Bạn có thể kiểm tra cấu hình GIL thực tế tại runtime bằng `sys._is_gil_enabled()`.

### 2.2. Bộ thu gom rác chu trình (Generational / Incremental Cyclic GC)

- **Vì sao Reference Counting không đủ?** Nếu hai đối tượng container trỏ vòng nhau (`a["peer"] = b; b["peer"] = a`), sau khi xóa hết biến bên ngoài (`del a, b`), mỗi đối tượng vẫn còn `ob_refcnt == 1` giữ bởi đối phương — Reference Counting không bao giờ tự thu hồi được vùng đảo cô lập này!
- **Cơ chế phát hiện chu trình của module `gc`:**
  - Bộ GC **chỉ theo dõi các đối tượng container** có khả năng chứa tham chiếu tới đối tượng khác (`gc.is_tracked(obj)`). Các kiểu nguyên tử (`int`, `float`, `str`, `bytes`) không bao giờ bị đưa vào danh sách GC (`gc.is_tracked("abc") == False`). Thậm chí, một `tuple` chỉ chứa toàn phần tử nguyên tử bất biến như `(1, "a")` sau khi kiểm tra cũng được CPython **gỡ khỏi danh sách theo dõi (`gc.is_tracked((1, "a")) == False`)** để giảm chi phí quét!
  - CPython chuẩn (đến 3.13) chia container thành **3 thế hệ (Generation 0, 1, 2)** với ngưỡng mặc định trên CPython 3.13.6 là `gc.get_threshold() == (2000, 10, 10)` (các bản cũ hơn thường là `(700, 10, 10)`). Khi số lượt cấp phát trừ số lượt giải phóng ở Gen 0 vượt `2000`, GC chạy thuật toán **trừ thử tham chiếu nội bộ (*tentative reference subtraction*)**: tạm thời trừ đi mọi cung tham chiếu nằm hoàn toàn bên trong tập đang xét; những đối tượng nào sau khi trừ mà số tham chiếu hiệu dụng tụt về `0` và không nối được từ các đối tượng còn tham chiếu ngoài (*external roots*) chính là rác chu trình cô lập và sẽ bị phá vòng, thu hồi!
  - *Cảnh báo vận hành:* Tránh gọi `gc.collect()` thủ công ở mỗi HTTP request vì quét toàn bộ Gen 2 gây tạm dừng luồng thực thi (*stop-the-world pause*), tạo gai độ trễ P99.

### 2.3. Cơ chế bên trong của `copy.copy()` và `copy.deepcopy()`

Theo tài liệu chính thức của module `copy` (`https://docs.python.org/3/library/copy.html`):

| Phương thức | Hành vi trên bộ nhớ Heap | Cơ chế xử lý đồ thị chia sẻ & chu trình | Giới hạn & Đối tượng không hỗ trợ |
|---|---|---|---|
| **Gán bí danh `b = a`** | Không cấp phát đối tượng mới; chỉ tăng `ob_refcnt` của `a` ($O(1)$) | Cùng `id(a) == id(b)` | Sửa `b` làm thay đổi trực tiếp `a` |
| **Shallow Copy `copy.copy(a)`** | Cấp phát **1 vỏ container ngoài cùng mới**, nhưng chép nguyên mảng con trỏ bên trong sang ($O(n)$ theo kích thước lớp ngoài) | Các phần tử lồng bên trong (`a[0] is b[0]`) vẫn dùng chung vùng nhớ | Nhanh, nhưng sửa `b[0].append(...)` vẫn làm bẩn `a[0]`! |
| **Deep Copy `copy.deepcopy(a, memo)`** | Đệ quy cấp phát mới toàn bộ cây/đồ thị đối tượng mutable khả sao chép ($O(\lvert V\rvert + \lvert E\rvert)$) | Dùng từ điển **`memo: dict[int, Any]`** lưu `id(gốc) -> bản_sao` (đồng thời giữ tham chiếu sống tới đối tượng gốc trong `memo` để ngăn tái sử dụng địa chỉ `id` giữa chừng!) | **Không lặp vô hạn trên đồ thị có vòng**, và bảo toàn cấu trúc chia sẻ con bên trong bản sao! Không copy được tài nguyên hệ điều hành (`socket`, file mở, `Lock`, module, running generator); chậm nếu lạm dụng trong vòng lặp nóng |

---

## 3. Phân biệt Concurrency vs Parallelism và Semaphore vs Rate Limiting (RPM / TPM)

### 3.1. Concurrency (Đồng thời) khác Parallelism (Song song) như thế nào?

- **Concurrency (Đồng thời):** Là thuộc tính **cấu trúc điều phối** — nhiều tác vụ được khởi chạy, đan xen tiến độ và hoàn tất trong những khoảng thời gian chồng lấp nhau, **dù tại mỗi khoảnh khắc nano-giây có thể chỉ có duy nhất 1 nhân CPU đang chạy lệnh** (điển hình là `asyncio` Event Loop đơn luồng: khi Task A dừng ở `await socket.read()`, luồng duy nhất đó lập tức chuyển sang chạy Task B).
- **Parallelism (Song song thực sự):** Là thuộc tính **thực thi phần cứng** — nhiều luồng lệnh chạy **cùng một thời điểm vật lý** trên nhiều nhân CPU hoặc nhiều Streaming Multiprocessors của GPU.
  - Trên CPython chuẩn (GIL bật): muốn chạy song song **bytecode Python thuần** trên $P$ nhân CPU bắt buộc dùng **`multiprocessing` / `ProcessPoolExecutor`** ($P$ tiến trình có không gian bộ nhớ và GIL riêng; trên Linux chế độ `fork` dùng trang nhớ Copy-on-Write ban đầu — nhưng lưu ý việc đọc `PyObject` trên bản có GIL không bất tử vẫn sửa `ob_refcnt` làm bẩn trang nhớ CoW; trên Windows và macOS mặc định dùng **`spawn`**, khởi tạo interpreter mới hoàn toàn và truyền dữ liệu qua `pickle`).
  - Ngược lại, các hàm tính toán nặng của **NumPy (BLAS), PyTorch, ONNX, `tokenizers` (Rust)** chủ động **nhả GIL** ở tầng C/Rust, nên có thể chạy song song đa nhân ngay trong cùng một tiến trình (hoặc bọc qua `await asyncio.to_thread(...)` để không chặn Event Loop).

### 3.2. Tại sao `asyncio.Semaphore(K)` KHÔNG phải là bộ giới hạn tốc độ theo thời gian (Rate Limiter)?

Đây là nhầm lẫn rất phổ biến khi viết client gọi OpenAI / Anthropic / Gemini API:

- **`asyncio.Semaphore(K)` chỉ chặn *số lượng yêu cầu đang xử lý đồng thời* ($L \le K$ — *In-Flight Concurrency*).** Nó **không hề biết thời gian đã trôi qua bao nhiêu giây**!
  Ngay khi 1 task rời khỏi khối `async with sem:`, khe đó mở ra **tức thì (0 ms)** cho task tiếp theo nhảy vào.
- Theo mối quan hệ thông lượng $\lambda = \frac{K}{W}$ (với $W$ là thời gian hoàn tất trung bình của 1 yêu cầu):
  - Giả sử nhà cung cấp áp giới hạn **`60 RPM`** ($1\text{ request/giây}$) và bạn đặt `Semaphore(10)`.
  - Nếu mỗi request ngắn chỉ mất $W = 0.05\text{ s}$ (`50 ms`), 10 khe đồng thời sẽ bắn tới **$\frac{10}{0.05} = 200\text{ requests/giây}$** (tương đương tốc độ tức thời `12.000 RPM` — vượt ngưỡng `60 RPM` ngay trong `0.3 giây` đầu tiên và nhận hàng loạt lỗi `429 Too Many Requests`!).
- **Sự khác biệt giữa `RPM` và `TPM` trong hệ thống LLM:**
  - **RPM (*Requests Per Minute*):** Giới hạn **tần suất số lời gọi** theo cửa sổ thời gian (ví dụ 500 request/phút).
  - **TPM (*Tokens Per Minute*):** Giới hạn **tổng lưu lượng token** (input + output ước tính) theo thời gian (ví dụ 100.000 token/phút). Dù bạn chỉ gửi `1 request` duy nhất với `Semaphore(1)` (`1 RPM`), nếu request đó mang tài liệu dài `120.000` token thì vẫn lập tức bị từ chối vì vượt trần `TPM`!

```mermaid
flowchart LR
    REQ["Hàng đợi Task gọi LLM<br/>(kèm ước tính est_tokens)"] --> RL["Tầng 1: Time-based Rate Limiter<br/>(Token Bucket kiểm soát RPM & TPM theo đồng hồ)"]
    RL --> SEM["Tầng 2: asyncio.Semaphore(K)<br/>(Giới hạn tối đa K socket đang bay đồng thời)"]
    SEM --> RET["Tầng 3: Exponential Backoff + Jitter<br/>(Chỉ xử lý 429/503 phát sinh ngoài dự kiến)"]
    RET --> API["LLM / Embedding API"]
```

---

## 4. Triển khai & Thực nghiệm Kiểm chứng Trực tiếp

Đoạn mã dưới đây chạy độc lập bằng thư viện chuẩn Python (đã kiểm thử thực tế trên **CPython `3.13.6`**), cho phép người học quan sát bằng số đo thật:
1. Hành vi của `ob_refcnt`, `gc.is_tracked()` trên container mutable vs atomic tuple, thu hồi chu trình bằng `gc.collect()`, kiểm tra trạng thái GIL bằng `sys._is_gil_enabled()`, và bảo toàn cấu trúc đồ thị có chu trình của `copy.deepcopy()`.
2. **Thực nghiệm đối chứng:** Cùng chạy 12 yêu cầu nhanh (`15 ms`/yêu cầu) dưới hạn mức giả lập `25 requests/giây`:
   - Chỉ dùng `asyncio.Semaphore(4)` → bắn xong toàn bộ 12 yêu cầu chỉ trong `~50–60 ms` (tốc độ tương đương `> 200 req/s` → **vi phạm hạn mức tốc độ!**).
   - Kết hợp `asyncio.Semaphore(4)` + **`AsyncDualRateLimiter` (kiểm soát đồng thời cả tốc độ Request/s lẫn Token/s)** → tự động giãn nhịp chính xác theo thời gian thực mà vẫn tận dụng concurrency trong ngưỡng an toàn!

```python
from __future__ import annotations

import asyncio
from collections.abc import Awaitable, Callable
import copy
import gc
import random
import sys
import time
from typing import Any, TypeVar

T = TypeVar("T")


def inspect_memory_gc_and_deepcopy() -> dict[str, Any]:
    """Thực nghiệm quan sát Refcount, GC tracking, GIL status và Deepcopy đồ thị vòng."""
    box = [10, 20, 30]
    rc_single = sys.getrefcount(box) - 1
    alias = box
    rc_aliased = sys.getrefcount(box) - 1
    del alias
    rc_restored = sys.getrefcount(box) - 1

    # Kiểm chứng GC tracking: list được theo dõi, tuple nguyên tử không bị theo dõi
    atomic_tuple = (1, "token")
    gc.collect()  # cho phép CPython hoàn tất tối ưu untrack tuple bất biến
    list_tracked = gc.is_tracked(box)
    atomic_tuple_tracked = gc.is_tracked(atomic_tuple)

    # Tạo đồ thị có cả đối tượng chia sẻ chung (shared_leaf) lẫn chu trình (node_a <-> node_b)
    shared_leaf = ["shared"]
    node_a: dict[str, Any] = {"leaf1": shared_leaf, "leaf2": shared_leaf}
    node_b: dict[str, Any] = {"back": node_a}
    node_a["next"] = node_b

    # deepcopy xử lý chu trình không lặp vô hạn VÀ giữ nguyên quan hệ leaf1 is leaf2 trong bản sao!
    cloned_a = copy.deepcopy(node_a)
    preserves_cycle = cloned_a["next"]["back"] is cloned_a
    preserves_internal_sharing = cloned_a["leaf1"] is cloned_a["leaf2"]
    isolated_from_original = cloned_a["leaf1"] is not shared_leaf

    # Xóa tham chiếu ngoài để kiểm chứng Cyclic GC thu hồi chu trình node_a <-> node_b
    del node_a, node_b, cloned_a
    reclaimed_in_cycle = gc.collect()

    gil_fn = getattr(sys, "_is_gil_enabled", None)
    gil_enabled = gil_fn() if callable(gil_fn) else True

    return {
        "gil_enabled": gil_enabled,
        "gc_thresholds": gc.get_threshold(),
        "refcounts": (rc_single, rc_aliased, rc_restored),
        "list_tracked": list_tracked,
        "atomic_tuple_tracked": atomic_tuple_tracked,
        "deepcopy_preserves_cycle": preserves_cycle,
        "deepcopy_preserves_sharing": preserves_internal_sharing,
        "deepcopy_isolated": isolated_from_original,
        "cycle_reclaimed_count": reclaimed_in_cycle,
    }


class AsyncTokenBucket:
    """Bộ giới hạn tốc độ theo thời gian thực (Token Bucket bất đồng bộ an toàn coroutine)."""

    def __init__(self, rate_per_sec: float, capacity: float) -> None:
        if rate_per_sec <= 0.0 or capacity <= 0.0:
            raise ValueError("rate_per_sec và capacity phải > 0")
        self.rate = rate_per_sec
        self.capacity = capacity
        self._tokens = capacity
        self._last = time.monotonic()
        self._lock = asyncio.Lock()

    async def acquire(self, amount: float = 1.0) -> None:
        if amount <= 0.0 or amount > self.capacity:
            raise ValueError(f"amount={amount} phải nằm trong (0, capacity={self.capacity}]")
        while True:
            async with self._lock:
                now = time.monotonic()
                self._tokens = min(self.capacity, self._tokens + (now - self._last) * self.rate)
                self._last = now
                if self._tokens >= amount:
                    self._tokens -= amount
                    return
                wait_s = (amount - self._tokens) / self.rate
            # Nhả lock trong lúc ngủ để không chặn sai hoặc giữ khóa lâu không cần thiết
            await asyncio.sleep(wait_s)


class AsyncDualRateLimiter:
    """Kết hợp kiểm soát ĐỒNG THỜI 3 chiều: Concurrency (Semaphore) + Request Rate (RPM) + Token Rate (TPM)."""

    def __init__(
        self,
        max_concurrency: int,
        rpm: float,
        tpm: float,
        burst_requests: float | None = None,
        burst_tokens: float | None = None,
    ) -> None:
        self.sem = asyncio.Semaphore(max_concurrency)
        req_rate = rpm / 60.0
        tok_rate = tpm / 60.0
        self.req_bucket = AsyncTokenBucket(req_rate, burst_requests or max(1.0, req_rate))
        self.tok_bucket = AsyncTokenBucket(tok_rate, burst_tokens or max(1.0, tok_rate))

    async def run(self, estimated_tokens: int, coro_factory: Callable[[], Awaitable[T]]) -> T:
        await self.req_bucket.acquire(1.0)
        await self.tok_bucket.acquire(float(estimated_tokens))
        async with self.sem:
            return await coro_factory()


async def retry_with_backoff(
    coro_factory: Callable[[], Awaitable[T]],
    max_retries: int = 3,
    base_delay: float = 0.05,
    jitter: float = 0.03,
) -> T:
    """Retry bất đồng bộ nhận FACTORY `Callable[[], Awaitable[T]]` để tạo coroutine mới mỗi lượt thử."""
    for attempt in range(max_retries + 1):
        try:
            return await coro_factory()
        except (TimeoutError, ConnectionError):
            if attempt == max_retries:
                raise
            await asyncio.sleep(base_delay * (2 ** attempt) + random.uniform(0.0, jitter))
    raise RuntimeError("unreachable")


async def compare_semaphore_vs_rate_limiter() -> dict[str, float]:
    """Chứng minh thực nghiệm: Semaphore(4) đơn lẻ bắn vượt ngưỡng tốc độ khi độ trễ nhỏ."""

    async def fast_cached_call() -> int:
        await asyncio.sleep(0.015)  # 15 ms
        return 1

    # 1. Chỉ dùng Semaphore(4): 12 request x 15ms chạy 3 đợt mất ~45-65ms (~200+ req/s!)
    sem_only = asyncio.Semaphore(4)

    async def _sem_worker() -> int:
        async with sem_only:
            return await fast_cached_call()

    t0 = time.perf_counter()
    await asyncio.gather(*(_sem_worker() for _ in range(12)))
    sem_only_ms = (time.perf_counter() - t0) * 1000.0

    # 2. Kết hợp Semaphore(4) + giới hạn 1.800 RPM (= 30 req/s, burst tối đa 3 req ban đầu):
    #    3 req đầu qua ngay từ burst, 9 req còn lại phải giãn cách 9 / 30 = 0.30s (~300+ ms)!
    limiter = AsyncDualRateLimiter(
        max_concurrency=4,
        rpm=1_800.0,       # 30 req/s
        tpm=600_000.0,     # 10.000 tok/s
        burst_requests=3.0,
        burst_tokens=5_000.0,
    )
    t1 = time.perf_counter()
    await asyncio.gather(*(limiter.run(100, fast_cached_call) for _ in range(12)))
    rate_limited_ms = (time.perf_counter() - t1) * 1000.0

    return {
        "sem_only_ms": round(sem_only_ms, 1),
        "rate_limited_ms": round(rate_limited_ms, 1),
    }


if __name__ == "__main__":
    mem_info = inspect_memory_gc_and_deepcopy()
    assert mem_info["refcounts"] == (1, 2, 1)
    assert mem_info["list_tracked"] is True and mem_info["atomic_tuple_tracked"] is False
    assert mem_info["deepcopy_preserves_cycle"] is True
    assert mem_info["deepcopy_preserves_sharing"] is True
    assert mem_info["deepcopy_isolated"] is True
    assert mem_info["cycle_reclaimed_count"] >= 2

    timing_info = asyncio.run(compare_semaphore_vs_rate_limiter())
    # Semaphore đơn lẻ bắn nhanh dưới ~150ms; bộ giới hạn tốc độ 30 req/s giữ đúng nhịp >= ~290ms!
    assert timing_info["rate_limited_ms"] >= 280.0
    assert timing_info["sem_only_ms"] < timing_info["rate_limited_ms"] * 0.5
    print("Memory/GC:", mem_info)
    print("Semaphore vs RateLimiter:", timing_info)
```

---

## 5. Phân tích chi tiết Mã nguồn & Kết quả Thực nghiệm

### 5.1. Số liệu thực nghiệm đo trên CPython `3.13.6` (Windows 11, 64-bit)
- **Trạng thái Runtime:** `gil_enabled = True`, `gc_thresholds = (2000, 10, 10)`, `list_tracked = True`, `atomic_tuple_tracked = False`.
- **Đối chứng `Semaphore(4)` vs `AsyncDualRateLimiter` trên 12 tác vụ nhanh (`15 ms`):**
  - Chỉ dùng `Semaphore(4)`: hoàn tất cả 12 yêu cầu trong **`~50–65 ms`** (tốc độ tức thời đạt **~185–240 req/s**, vượt gấp **6–8×** trần `30 req/s`!).
  - Kết hợp `AsyncDualRateLimiter` (`30 req/s`, `burst = 3`): 3 yêu cầu đầu tiên dùng hết dung lượng burst, 9 yêu cầu tiếp theo được giãn nhịp đều đặn mất **`~315–340 ms`** ($\approx \frac{9}{30}\text{ s} + 15\text{ ms}$), giữ tốc độ gửi nằm chặt trong ngưỡng an toàn.

### 5.2. Phân tích từng thành phần triển khai

| Thành phần | Đầu vào → Đầu ra | Ý nghĩa kỹ thuật & Lý do thiết kế |
|---|---|---|
| `AsyncTokenBucket.acquire(amount)` | Số đơn vị (1 req hoặc $k$ token) → `None` (chờ hợp tác) | Tách phần kiểm tra/cập nhật bình bên trong `asyncio.Lock` khỏi lệnh `await asyncio.sleep(wait_s)` bên ngoài lock để các coroutine không khóa cứng nhau vô ích và không gặp race condition khi tính `self._tokens` |
| `AsyncDualRateLimiter.run(...)` | `estimated_tokens`, `coro_factory` → kết quả `T` | Xin giấy phép theo thứ tự `RPM → TPM → Semaphore(in-flight)`: không giữ khư khư slot `Semaphore` trong lúc đang ngủ chờ nạp token bucket! |
| `coro_factory: Callable[[], Awaitable[T]]` | Hàm không đối số sinh coroutine mới → `T` | Một đối tượng coroutine trong Python là máy trạng thái dùng 1 lần; truyền factory (`lambda: call_api(x)`) giúp chỉ khởi tạo coroutine khi đã qua cổng rate limit và tạo mới an toàn ở mỗi lần retry |
| `copy.deepcopy(node_a)` | Đồ thị có vòng & nút lá chia sẻ → bản sao đẳng cấu độc lập | Kiểm chứng trực tiếp vai trò kép của từ điển `memo`: phá đệ quy vô hạn trên `node_a <-> node_b` đồng thời giữ nguyên `cloned_a["leaf1"] is cloned_a["leaf2"]` |

---

## 6. Bảng lựa chọn Mô hình Thực thi & Các lỗi thường gặp

| Bài toán thực tế trong hệ thống AI | Mô hình đúng nên chọn | Giải thích cơ chế |
|---|---|---|
| Gọi đồng thời hàng trăm LLM / Vector DB / HTTP API bất đồng bộ | `asyncio` + `AsyncDualRateLimiter` (`Semaphore` + Token Bucket) | Đồng thời I/O hợp tác trên 1 thread, chi phí bộ nhớ vài KB mỗi coroutine, kiểm soát được cả in-flight lẫn RPM/TPM |
| Gọi thư viện đồng bộ cũ hoặc hàm C/Rust nhả GIL ngắn trong ứng dụng `async` | `await asyncio.to_thread(fn, *args)` | Đẩy lời gọi chặn sang `ThreadPoolExecutor` mặc định để Event Loop chính vẫn tiếp tục phục vụ các kết nối SSE khác |
| Tiền xử lý CPU-bound Python thuần nặng (parse hàng nghìn file, regex lớn) trên CPython chuẩn | `ProcessPoolExecutor` / Hàng đợi Worker tách rời (Celery / RQ) | Vượt qua giới hạn 1 luồng bytecode của GIL bằng nhiều tiến trình trên nhiều nhân vật lý *(lưu ý chi phí serialize `pickle` qua IPC)* |
| Chia sẻ mảng embedding lớn chỉ đọc giữa nhiều worker process trên máy đơn | `multiprocessing.shared_memory` hoặc `numpy.memmap` | Tránh nhân bản dữ liệu qua `pickle` và tránh hiện tượng sửa `ob_refcnt` của `list` Python làm vỡ trang nhớ Copy-on-Write trên Linux `fork` |

---

## 7. Bài tập & Câu hỏi phỏng vấn chuyên sâu

- Thực hành tại [exercises/module-01-exercises.md](../exercises/module-01-exercises.md) và xem lời giải tại [solutions/module-01-solutions.md](../solutions/module-01-solutions.md).
- **Câu hỏi phỏng vấn 1:** *Một kỹ sư đặt `asyncio.Semaphore(5)` cho pipeline gọi API có giới hạn `60 RPM` và `40.000 TPM`, nhưng hệ thống vẫn liên tục gặp lỗi HTTP `429`. Hãy chỉ ra ít nhất 2 kịch bản cụ thể khiến `Semaphore(5)` thất bại.*
  → (1) *Vượt RPM:* Khi độ trễ mỗi request thấp (ví dụ 200 ms), 5 slot đồng thời gửi tới $5 / 0.2 = 25\text{ req/s} = 1{,}500\text{ RPM} \gg 60\text{ RPM}$ vì Semaphore chỉ chặn số lượng đang bay chứ không giới hạn số lượt theo phút. (2) *Vượt TPM:* Ngay cả khi chỉ gửi 3 request trong cả phút (`3 RPM << 60 RPM`), nếu mỗi request đính kèm ngữ cảnh RAG dài `16.000` token thì tổng lưu lượng là `48.000 TPM > 40.000 TPM`, lập tức bị chặn `429`.
- **Câu hỏi phỏng vấn 2:** *Điều gì xảy ra bên trong `copy.deepcopy(a)` nếu `a` là một danh sách tự chứa chính nó (`a = []; a.append(a)`)?*
  → Ngay khi cấp phát danh sách mới `b = []`, `deepcopy` ghi `memo[id(a)] = b` **trước khi** đệ quy sao chép các phần tử con. Khi gặp phần tử `a[0]` (có cùng `id(a)` đã nằm trong `memo`), nó không đệ quy nữa mà lấy trực tiếp tham chiếu `b` gắn vào `b.append(b)`, kết thúc trong $O(1)$ mà không gây `RecursionError`.

---

## 8. Tài liệu tham khảo

Xem nguồn chính thức tại [references.md](../references.md) (*Python `gc` module*, *Python `copy` module*, *Python `asyncio` Synchronization Primitives*, *What's New in Python 3.12 / 3.13*, PEP 683 và PEP 703).

---
⬅️ [Chương 2](02-decorators-generators-iterators-and-exceptions.md) · ➡️ [Chương 4](04-numpy-and-pandas-for-ai.md)
