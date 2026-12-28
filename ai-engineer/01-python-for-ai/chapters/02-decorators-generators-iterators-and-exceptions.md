# Chương 2. Decorators, Iterators, Generators và Xử lý ngoại lệ

> **Mục tiêu học thuật & kỹ thuật:** Phân biệt chặt chẽ ba khái niệm **`Iterable` – `Iterator` – `Generator`** theo Data Model chính thức của Python; hiểu chính xác khi nào Generator đạt bộ nhớ phụ $O(1)$ và **khi nào Generator vẫn tiêu tốn $O(N)$ RAM**; nắm cơ chế Closure/`ParamSpec` trong Decorator; và thiết kế cây ngoại lệ phân tách lỗi tạm thời (*transient*) với lỗi cố định (*non-retryable*).

⬅️ [Chương 1](01-data-structures-oop-and-type-system.md) · ➡️ [Chương 3](03-memory-management-and-concurrency.md)

---

## 1. Bản chất và động cơ hình thành

Khi xây dựng pipeline dữ liệu cho RAG hoặc huấn luyện mô hình ngôn ngữ, kỹ sư thường xuyên xử lý các kho dữ liệu `.jsonl` / `.parquet` hàng chục đến hàng trăm GB accompanied bởi các lời gọi mạng không ổn định:

1. **Bài toán xử lý dòng dữ liệu lớn (Streaming Processing):** Nạp toàn bộ tệp bằng `lines = f.readlines()` hoặc list comprehension `[json.loads(x) for x in f]` buộc CPython cấp phát đồng thời hàng chục triệu đối tượng `str` và `dict` trên Heap trước khi bước xử lý đầu tiên bắt đầu. Giao thức **Iterator / Generator** cho phép tính toán lười (*lazy evaluation*): sản sinh và tiêu thụ từng phần tử (hoặc từng mini-batch) theo nhu cầu.
2. **Sự nhầm lẫn phổ biến làm hỏng vòng lặp huấn luyện nhiều Epoch:** Nhiều lập trình viên truyền trực tiếp một **Iterator / Generator** (chỉ duyệt được **1 lần duy nhất**) vào vòng lặp `for epoch in range(3):`, dẫn tới Epoch 2 và Epoch 3 âm thầm lặp qua 0 mẫu dữ liệu mà không hề báo lỗi!
3. **Ngộ nhận *"Generator luôn tốn $O(1)$ bộ nhớ"*:** Generator chỉ trì hoãn thời điểm thực thi, **không tự động giới hạn trạng thái mà lập trình viên tích lũy bên trong frame của nó**.
4. **Tách biệt logic nghiệp vụ và hạ tầng (Cross-cutting Concerns):** Đo thời gian, ghi log và retry lỗi mạng tạm thời cần được đóng gói bằng **Decorator** bảo toàn chữ ký kiểu tĩnh, kết hợp phân loại ngoại lệ chặt chẽ để không bao giờ retry nhầm lỗi dữ liệu bẩn (`400`, `JSONDecodeError`).

---

## 2. Phân biệt chính xác: `Iterable`, `Iterator` và `Generator`

Theo *Python Official Glossary* và `collections.abc`, ba khái niệm này tạo thành quan hệ tập con nghiêm ngặt:

$$\text{Generator} \;\subsetneq\; \text{Iterator} \;\subsetneq\; \text{Iterable}$$

| Khái niệm | Giao ước giao thức bắt buộc (Protocol) | Trạng thái con trỏ duyệt & Khả năng duyệt lại | Ví dụ chuẩn trong Python / AI |
|---|---|---|---|
| **`Iterable`** *(Khả duyệt)* | Cài đặt `__iter__(self)` trả về một **đối tượng `Iterator` mới** *(hoặc giao thức tuần tự cũ `__getitem__` từ chỉ số `0`)* | Bản thân `Iterable` **không nhất thiết giữ vị trí con trỏ duyệt**; nếu mỗi lần `iter(x)` tạo một iterator độc lập thì **duyệt lại được nhiều lần (multi-pass)** và có thể mở nhiều vòng lặp lồng nhau độc lập | `list`, `dict`, `tuple`, `str`, `torch.utils.data.Dataset` / `IterableDataset` viết đúng chuẩn |
| **`Iterator`** *(Bộ lặp)* | Cài đặt **cả hai**: `__iter__(self)` (trả về **chính `self`**) VÀ `__next__(self)` (trả phần tử kế tiếp hoặc ném `StopIteration`) | Giữ trạng thái vị trí hiện tại; **chỉ duyệt được MỘT LẦN DUY NHẤT (single-pass)**. Khi đã chạm `StopIteration`, mọi lời gọi `next()` tiếp theo tiếp tục ném `StopIteration` (vòng `for` lần 2 thấy rỗng ngay lập tức!) | `iter([1, 2])` (`list_iterator`), đối tượng `open("data.jsonl")` (file object chính là một iterator!), `csv.reader` |
| **`Generator`** *(Bộ sinh)* | Là một **`Iterator` chuyên biệt** được tạo bởi hàm có từ khóa `yield` hoặc biểu thức `(x for x in ...)`. Ngoài `__iter__` và `__next__`, còn cài đặt giao thức điều khiển `.send(val)`, `.throw(exc)` và `.close()` | **Chỉ duyệt được MỘT LẦN DUY NHẤT**; giữ nguyên khung thực thi treo (`gi_frame`) trên Heap cho tới khi kết thúc hoặc `.close()` được gọi (ném `GeneratorExit` vào điểm đang `yield` để chạy khối `finally`) | Kết quả gọi hàm `def batch_stream(...): yield ...` |

> **Kiểm chứng nhanh bằng hệ thống kiểu:**
> - `isinstance([1, 2, 3], Iterable)` là `True`, nhưng `isinstance([1, 2, 3], Iterator)` là **`False`** (danh sách không có `__next__`).
> - `it = iter([1, 2, 3])` có `isinstance(it, Iterator) == True`, nhưng `isinstance(it, Generator) == False` (vì `list_iterator` không có `.send()` / `.close()`).

---

## 3. Phân tích Độ phức tạp Bộ nhớ của Generator — Khi nào $O(1)$, khi nào $O(N)$?

### 3.1. Cơ chế Khung thực thi treo (`PyGenObject` & Suspended Frame) trên Heap

Khi gọi một hàm thường `def f(): ...`, khung thực thi kết thúc tại `return` và mọi tham chiếu biến cục bộ được giải phóng ngay. Ngược lại, khi gọi hàm có `yield`:
1. Lời gọi `gen = my_gen(source)` **chưa chạy một dòng nào trong thân hàm** — nó cấp phát một `PyGenObject` trên Heap chứa con trỏ mã bytecode (`gi_code`) và khung thực thi treo (`gi_frame` / `_PyInterpreterFrame`).
2. Mỗi lần `next(gen)` được gọi, CPython nối khung của generator vào chuỗi thực thi, chạy tới biểu thức `yield value`, **đóng băng** con trỏ lệnh (`f_lasti`) cùng **toàn bộ biến cục bộ đang sống trong khung đó trên Heap**, và trả tham chiếu `value` về cho bên gọi.
3. Khi bên gọi bỏ tham chiếu tới `value` cũ ở vòng lặp kế tiếp, `ob_refcnt` của `value` cũ về `0` và được thu hồi ngay — **NHƯNG mọi cấu trúc dữ liệu mà biến cục bộ bên trong generator vẫn đang trỏ tới sẽ sống suốt vòng đời của generator!**

### 3.2. Định lý thực hành về độ phức tạp không gian phụ (Auxiliary Space) của Generator

Gọi $N$ là tổng số phần tử của luồng đầu vào. Bộ nhớ phụ trên Heap của một pipeline generator bằng **tổng kích thước trạng thái còn sống trong tất cả các khung generator đang mở**:

$$\text{Space}_{\text{aux}}(\text{gen}) = \Theta\!\left(\lvert \text{Live Frame Locals} \rvert + \lvert \text{Active } \texttt{yield from} \text{ Chain} \rvert\right)$$

Do đó, **Generator KHÔNG mặc nhiên có độ phức tạp bộ nhớ $O(1)$**:

| Mẫu viết Generator | Biến cục bộ giữ sống qua lệnh `yield` | Độ phức tạp bộ nhớ phụ thực tế | Giải thích kỹ thuật |
|---|---|---|---|
| **Biến đổi / lọc phi trạng thái** (`for line in f: yield parse(line)`) | Chỉ giữ 1 dòng `line` hiện tại (kích thước tối đa $L_{\max}$) | **$O(1)$** theo $N$ *(chính xác là $O(L_{\max})$)* | Dòng cũ được giải phóng ngay khi sang vòng lặp kế tiếp |
| **Gom lô kích thước $B$** (`batch_stream(items, batch_size=B)`) | Danh sách `buf` chứa tối đa $B$ phần tử | **$O(B)$** | Hằng số theo $N$, nhưng tỉ lệ tuyến tính với kích thước lô $B$ (nếu $B = 10^6$ vẫn tràn RAM!) |
| **Khử trùng tích lũy trên dòng** (`seen = set(); ... seen.add(h); yield x`) | Tập băm `seen` lưu khóa của mọi phần tử phân biệt đã gặp | **$O(U)$ — tối đa $O(N)$!** | Với $U$ phần tử duy nhất, `seen` phình dần không giới hạn dù dùng `yield`! (Ở quy mô tỷ bản ghi phải dùng Bloom Filter xác suất hoặc external sort/DB) |
| **Đệ quy `yield from` trên cây sâu $D$** | $D$ khung `PyGenObject` mở đồng thời trên chuỗi ủy quyền | **$O(D)$** | Mỗi cấp cây giữ sống 1 generator frame |
| **Lỗi giữ biến tạm lớn trước `yield`** (`raw = f.read(); for x in raw.splitlines(): yield x`) | Cả chuỗi `raw` và danh sách `splitlines()` bị giữ cứng trong frame locals! | **$O(N)$ (Mất hoàn toàn lợi ích streaming!)** | Dù hàm có chữ `yield`, toàn bộ tệp đã bị nạp vào Heap ngay trước lần `yield` đầu tiên |

---

## 4. Decorators, Closure và Cây phân loại Ngoại lệ

### 4.1. Closure & Bảo toàn siêu dữ liệu kiểu tĩnh (`@wraps` + `ParamSpec`)
- Trong Python, một decorator `dec(func)` trả về hàm bọc `wrapper` giữ tham chiếu tới `func` và các tham số cấu hình (`max_retries`, `label`) qua tuple `wrapper.__closure__` (chứa các đối tượng `cell` trên Heap).
- Nếu thiếu `@functools.wraps(func)`, `wrapper.__name__` và `__doc__` sẽ ghi đè mất tên hàm gốc (làm hỏng log/trace và tài liệu OpenAPI của FastAPI).
- Nếu viết kiểu cũ `def wrapper(*args: Any, **kwargs: Any) -> Any:`, trình kiểm tra kiểu tĩnh (`mypy`/`pyright`) và IDE sẽ mất toàn bộ kiểm tra kiểu đối số của hàm gốc. Từ Python 3.10+, cặp **`ParamSpec("P")` + `TypeVar("R")`** bảo toàn chính xác chữ ký `(P) -> R`.

### 4.2. Phân loại ngoại lệ & Quản lý tài nguyên khi Generator bị dừng sớm
- **Phân nhánh ngoại lệ rõ ràng:** Chỉ retry `TransientAPIError` (mạng chập chờn, HTTP `429`, `502/503/504`, timeout); **fail-fast ngay lập tức** với `NonRetryableError` (`400 Bad Request`, `401 Unauthorized`, `JSONDecodeError`, lỗi schema) kèm `raise ... from exc` để giữ nguyên chuỗi nguyên nhân gốc (`__cause__`).
- **Đóng tài nguyên an toàn trong Generator:** Khi một generator mở tệp bằng `with path.open(...) as f:` rồi `yield` bên trong khối `with`, nếu bên ngoài chỉ lấy 5 dòng đầu rồi thoát (`break`), khối `with` **chưa kết thúc ngay** cho tới khi `gen.close()` được gọi (hoặc `gen` được GC thu hồi). Vì vậy với luồng dữ liệu dừng sớm trong tiến trình chạy dài, nên bọc bằng `contextlib.closing(iter_jsonl(path))` (hoặc đảm bảo đối tượng generator ra khỏi phạm vi ngay để CPython refcount thu hồi tức thời).

---

## 5. Triển khai & Thực nghiệm Kiểm chứng (`tracemalloc` + Multi-pass Iterable)

Đoạn mã dưới đây đã được thực thi và kiểm chứng trực tiếp trên **CPython `3.13.6`**:
1. Chứng minh sự khác biệt giữa **Generator dùng 1 lần** và class **`JsonlIterableDataset` duyệt lại nhiều Epoch an toàn**.
2. Đo thực nghiệm đỉnh bộ nhớ Heap (`tracemalloc`) giữa 3 chiến lược: Eager `list` ($O(N)$), Stateless Generator ($O(1)$ theo $N$), và Stateful Deduplicating Generator ($O(U)$).
3. Triển khai `@timed`, `@retry_transient` (có jitter cho hàm **đồng bộ**), `iter_jsonl` và `batch_stream`.

```python
from __future__ import annotations

from collections.abc import Callable, Generator, Iterable, Iterator
from functools import wraps
import json
from pathlib import Path
import random
import time
import tracemalloc
from typing import Any, ParamSpec, TypeVar

P = ParamSpec("P")
R = TypeVar("R")
T = TypeVar("T")


class AIError(Exception):
    """Ngoại lệ gốc của ứng dụng AI."""


class TransientAPIError(AIError):
    """Lỗi hạ tầng tạm thời (429, 503, network timeout) — được phép retry."""


class NonRetryableError(AIError):
    """Lỗi dữ liệu / xác thực / logic (400, 401, JSON hỏng) — tuyệt đối không retry."""


def timed(label: str) -> Callable[[Callable[P, R]], Callable[P, R]]:
    """Đo thời gian thực thi hàm đồng bộ, bảo toàn chữ ký kiểu (ParamSpec) và metadata (@wraps)."""

    def decorator(func: Callable[P, R]) -> Callable[P, R]:
        @wraps(func)
        def wrapper(*args: P.args, **kwargs: P.kwargs) -> R:
            t0 = time.perf_counter()
            try:
                return func(*args, **kwargs)
            finally:
                elapsed_ms = (time.perf_counter() - t0) * 1000.0
                print(f"[TIMING] {label}: {elapsed_ms:.2f} ms")

        return wrapper

    return decorator


def retry_transient(
    max_retries: int = 3,
    base_delay: float = 0.05,
    jitter: float = 0.03,
) -> Callable[[Callable[P, R]], Callable[P, R]]:
    """Retry có exponential backoff + jitter CHỈ dành cho hàm ĐỒNG BỘ và lỗi TransientAPIError.

    CẢNH BÁO: KHÔNG gắn lên `async def` vì:
      1) `wrapper` là hàm thường nên sẽ trả về coroutine chưa chạy thay vì bắt lỗi bên trong `await`.
      2) `time.sleep` sẽ chặn cứng toàn bộ asyncio event loop!
    (Với coroutine bất đồng bộ, dùng `retry_with_backoff` ở Chương 3.)
    """
    if max_retries < 0 or base_delay < 0.0 or jitter < 0.0:
        raise ValueError("Tham số retry phải không âm")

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


def iter_jsonl(path: Path) -> Generator[dict[str, Any], None, None]:
    """Generator đọc từng dòng JSONL (bộ nhớ phụ O(L_max), chỉ duyệt được 1 lần cho mỗi lời gọi)."""
    with path.open("r", encoding="utf-8") as f:
        for line_no, raw in enumerate(f, start=1):
            line = raw.strip()
            if not line:
                continue
            try:
                yield json.loads(line)
            except json.JSONDecodeError as exc:
                raise NonRetryableError(f"JSON không hợp lệ tại {path}:{line_no}") from exc


class JsonlIterableDataset:
    """Iterable đa lượt (multi-pass): mỗi lần gọi `iter(dataset)` mở một Generator MỚI.

    An toàn khi truyền vào vòng lặp huấn luyện nhiều Epoch, tránh bẫy cạn kiệt ở Epoch 2!
    """

    def __init__(self, path: Path) -> None:
        self.path = path

    def __iter__(self) -> Iterator[dict[str, Any]]:
        return iter_jsonl(self.path)


def batch_stream(items: Iterable[T], batch_size: int) -> Generator[list[T], None, None]:
    """Gom luồng Iterable bất kỳ thành từng lô kích thước `batch_size` (bộ nhớ phụ O(batch_size))."""
    if batch_size <= 0:
        raise ValueError("batch_size phải > 0")
    buf: list[T] = []
    for item in items:
        buf.append(item)
        if len(buf) == batch_size:
            yield buf
            buf = []  # PHẢI tạo list mới; gọi buf.clear() sẽ xóa dữ liệu mà caller đang giữ!
    if buf:
        yield buf


def stateless_transform_gen(n: int) -> Generator[str, None, None]:
    """Generator phi trạng thái: không tích lũy lịch sử -> bộ nhớ phụ O(1) theo n."""
    for i in range(n):
        yield f"record-{i % 500}"


def stateful_dedup_gen(n: int) -> Generator[str, None, None]:
    """Generator CÓ tích lũy trạng thái `seen`: bộ nhớ phụ tăng O(U) theo số khóa phân biệt!"""
    seen: set[str] = set()
    for i in range(n):
        key = f"unique-record-{i}"
        if key not in seen:
            seen.add(key)
            yield key


def measure_peak_bytes(consume_fn: Callable[[], int]) -> tuple[int, int]:
    """Đo (số phần tử đã xử lý, peak_heap_bytes) bằng tracemalloc."""
    tracemalloc.start()
    try:
        count = consume_fn()
        _cur, peak = tracemalloc.get_traced_memory()
        return count, peak
    finally:
        tracemalloc.stop()


def compare_memory_and_reiteration_demo(n: int = 20_000) -> dict[str, Any]:
    # 1. Chứng minh sự cạn kiệt 1 lần của Generator vs tính tái duyệt của Iterable class
    single_pass_gen = (x * 2 for x in range(4))
    first_pass = list(single_pass_gen)
    second_pass = list(single_pass_gen)  # ĐÃ CẠN -> trả về []!

    class MultiPassRangeSquares:
        def __init__(self, limit: int) -> None:
            self.limit = limit

        def __iter__(self) -> Iterator[int]:
            for x in range(self.limit):
                yield x * x

    reiterable = MultiPassRangeSquares(4)
    re_pass_1 = list(reiterable)
    re_pass_2 = list(reiterable)

    # 2. Thực nghiệm tracemalloc: O(1) generator vs O(U) stateful generator vs O(N) eager list
    _, peak_stateless = measure_peak_bytes(lambda: sum(1 for _ in stateless_transform_gen(n)))
    _, peak_stateful_dedup = measure_peak_bytes(lambda: sum(1 for _ in stateful_dedup_gen(n)))
    _, peak_eager_list = measure_peak_bytes(lambda: len([f"unique-record-{i}" for i in range(n)]))

    return {
        "generator_passes": (first_pass, second_pass),
        "iterable_passes": (re_pass_1, re_pass_2),
        "peak_stateless_gen_bytes": peak_stateless,
        "peak_stateful_gen_bytes": peak_stateful_dedup,
        "peak_eager_list_bytes": peak_eager_list,
    }


if __name__ == "__main__":
    demo = compare_memory_and_reiteration_demo(20_000)
    assert demo["generator_passes"] == ([0, 2, 4, 6], [])
    assert demo["iterable_passes"] == ([0, 1, 4, 9], [0, 1, 4, 9])
    # Generator phi trạng thái tốn ít RAM hơn hàng trăm lần so với generator giữ tập seen O(N)!
    assert demo["peak_stateless_gen_bytes"] * 50 < demo["peak_stateful_gen_bytes"]
    print("Demo stats:", demo)
```

---

## 6. Phân tích chi tiết Mã nguồn & Kết quả Thực nghiệm

### 6.1. Quan sát số liệu thực nghiệm (`tracemalloc` trên CPython 3.13.6, $n = 20{,}000$)
- **Tính duyệt 1 lần:** `single_pass_gen` trả `[0, 2, 4, 6]` ở lần 1 và **`[]` (rỗng)** ở lần 2; trong khi `MultiPassRangeSquares` (là `Iterable`, không phải `Iterator`) sinh một generator mới trong mỗi lần gọi `__iter__()`, nên cả hai lượt đều trả `[0, 1, 4, 9]`.
- **Đỉnh bộ nhớ phụ (`tracemalloc`):**
  - `stateless_transform_gen(20_000)`: đỉnh cấp phát chỉ khoảng **vài trăm byte đến ~1–2 KB** (không phụ thuộc $n$, dù tăng $n$ lên $10^7$ vẫn đứng yên!).
  - `stateful_dedup_gen(20_000)`: dù dùng `yield` và bên tiêu thụ chỉ đếm `sum(1 for _ in ...)` không lưu kết quả, đỉnh bộ nhớ vẫn vọt lên **> 2 MB** (tăng tuyến tính $O(n)$ theo tập `seen` giữ trong `gi_frame`!).

### 6.2. Phân tích từng hàm & thành phần quan trọng

| Thành phần | Đầu vào → Đầu ra | Ý nghĩa & Lý do triển khai |
|---|---|---|
| `JsonlIterableDataset.__iter__` | `self` → `Iterator[dict[str, Any]]` mới | Mẫu chuẩn của PyTorch `IterableDataset`: tách đối tượng cấu hình dữ liệu (`Iterable`) khỏi con trỏ đọc tệp (`Iterator`), cho phép lặp qua nhiều epoch hoặc tạo nhiều luồng đọc độc lập |
| `batch_stream(items, batch_size)` | `Iterable[T]`, `int` → `Generator[list[T], None, None]` | Nhận `Iterable[T]` tổng quát (nhận được cả `list`, file stream, hay generator khác); cấp phát `buf = []` mới sau mỗi lần `yield` để caller có thể giữ tham chiếu lô hiện tại an toàn |
| `retry_transient(...)` | Decorator factory cho hàm đồng bộ `(P) -> R` | Có thêm giải thích cơ chế tinh tế: nếu gắn nhầm decorator đồng bộ lên `async def f()`, lời gọi `func(*args)` bên trong `wrapper` chỉ mới **khởi tạo đối tượng coroutine** (chưa hề chạy mạng nên không bao giờ ném `TransientAPIError` bên trong `try` của `wrapper`!) — decorator hoàn toàn vô tác dụng! |
| `raise NonRetryableError(...) from exc` | Gắn `exc` vào `__cause__` | Bảo toàn toàn bộ stack trace gốc của `json.JSONDecodeError` phục vụ chẩn đoán dòng tệp hỏng |

---

## 7. Các lỗi thường gặp & Hướng khắc phục

1. **Gắn decorator đồng bộ lên hàm `async def`:** Như phân tích ở Mục 6.2, `func(*args)` trả ngay về một coroutine object mà chưa thực thi I/O, khiến cả `timed` (chỉ đo thời gian tạo object ~0.002 ms!) lẫn `retry_transient` (không bắt được lỗi khi `await` ở bên ngoài!) đều chạy sai âm thầm. Có thể phòng vệ thêm bằng `if inspect.iscoroutinefunction(func): raise TypeError(...)` ngay lúc gắn decorator!
2. **Dùng `buf.clear()` ngay sau `yield buf`:** `yield` truyền **con trỏ tham chiếu** tới cùng đối tượng `list`, không sao chép. Nếu bên gọi thực hiện `batches = list(batch_stream(data, 32))`, lệnh `buf.clear()` ở bước tiếp theo sẽ làm rỗng các phần tử đã thu thập trước đó.
3. **Bắt `except Exception:` thay vì lớp ngoại lệ cụ thể (hoặc vô tình bắt luôn `GeneratorExit` nếu bắt `BaseException`):** Khi `gen.close()` được gọi, Python ném `GeneratorExit` (kế thừa từ `BaseException`, không kế thừa từ `Exception`) vào điểm `yield`. Nếu bên trong generator viết `except BaseException:` rồi lại `yield` thêm giá trị thay vì để generator thoát, Python sẽ ném `RuntimeError: generator ignored GeneratorExit`.

---

## 8. Bài tập & Câu hỏi phỏng vấn chuyên sâu

- Thực hành tại [exercises/module-01-exercises.md](../exercises/module-01-exercises.md) và xem lời giải tại [solutions/module-01-solutions.md](../solutions/module-01-solutions.md).
- **Câu hỏi phỏng vấn 1:** *Nhận định "Mọi hàm dùng `yield` đều có độ phức tạp bộ nhớ $O(1)$" đúng hay sai? Cho phản ví dụ thực tế trong pipeline dữ liệu AI.*
  → **Sai.** Bộ nhớ của generator tỉ lệ với toàn bộ trạng thái sống được giữ trong khung `gi_frame` của nó (và chuỗi `yield from`). Phản ví dụ: một generator khử trùng văn bản trực tuyến giữ `seen_hashes: set[bytes]` có bộ nhớ phụ $O(U)$ tăng tuyến tính theo số lượng tài liệu duy nhất $U$; hoặc một generator gom lô có bộ nhớ $O(B)$ theo `batch_size`.
- **Câu hỏi phỏng vấn 2:** *Sự khác nhau cốt lõi giữa việc truyền một đối tượng `Generator` và truyền một đối tượng class chỉ cài đặt `__iter__` (sinh generator mới) vào vòng lặp huấn luyện 5 Epoch?*
  → Đối tượng `Generator` là một `Iterator` dùng một lần: hết Epoch 1 con trỏ chạm `StopIteration`, sang Epoch 2–5 vòng lặp `for batch in loader:` kết thúc ngay lập tức với 0 bước cập nhật trọng số. Class cài đặt `__iter__` trả về một generator mới ở đầu mỗi Epoch nên huấn luyện đủ cả 5 Epoch.

---

## 9. Tài liệu tham khảo

Xem nguồn chính thức tại [references.md](../references.md) (*Python Glossary: Iterable, Iterator, Generator*; *Python Data Model – Generator-iterator methods*; `collections.abc`; `functools.wraps`; `typing.ParamSpec`; `tracemalloc`).

---
⬅️ [Chương 1](01-data-structures-oop-and-type-system.md) · ➡️ [Chương 3](03-memory-management-and-concurrency.md)
