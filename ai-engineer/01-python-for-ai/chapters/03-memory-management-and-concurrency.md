# Chương 3. Quản lý bộ nhớ Python và Đồng thời (`asyncio`, Thread, Process)

> **Tóm tắt chương:** Hiểu rõ mô hình **Reference Counting + Cyclic GC + GIL** trong CPython là chìa khóa để giải quyết cả hai bài toán hóc búa nhất của AI backend: *rò rỉ bộ nhớ (memory leak)* khi phục vụ lâu dài và *chọn đúng mô hình song song* (`asyncio` vs `threading` vs `multiprocessing`) để tăng thông lượng gấp nhiều lần.

⬅️ [Chương 2](02-decorators-generators-iterators-and-exceptions.md) · ➡️ [Chương 4](04-numpy-and-pandas-for-ai.md)

---

## 1. Bản chất và động cơ hình thành

Một dịch vụ AI thực tế thường thực hiện đồng thời 3 nhóm tác vụ có đặc tính CPU/IO hoàn toàn khác nhau:
- **Gọi LLM / Embedding / Vector DB qua mạng:** 99% thời gian ngồi chờ I/O (**I/O-bound**).
- **Gọi thư viện C/C++/CUDA (NumPy, PyTorch, ONNX, Tokenizers):** Tính toán nặng nhưng phần lớn **nhả GIL** ở lõi C.
- **Tiền xử lý chuỗi, regex, parsing Python thuần nặng:** Chiếm cứng CPU và giữ GIL (**CPU-bound**).

Nếu chọn sai mô hình concurrency — ví dụ dùng `threading` cho CPU-bound Python thuần hoặc gọi hàm chặn luồng `requests.get()` trong `async def` — hệ thống không những **không nhanh hơn** mà còn có thể chậm hơn cả code tuần tự!

---

## 2. Cơ chế hoạt động của bộ nhớ trong CPython

### 2.1. Stack, Heap và hai tầng thu gom rác (GC)

- **Call Stack:** Mỗi thread có stack gồm các *frame* lưu tham chiếu biến cục bộ.
- **Private Heap:** Toàn bộ `PyObject` (kể cả `int`, `str`, `list`, `dict`, closure, class) nằm trên Heap do **pymalloc** quản lý (với object nhỏ ≤ 512 bytes: chia theo *arena 256 KB → pool 4 KB → block*).
- **Tầng 1 — Reference Counting (`ob_refcnt`):**
  - Mọi `PyObject` đều giữ số lượng tham chiếu trỏ tới nó.
  - Khi gán `b = a` → `ob_refcnt += 1` (**không** copy dữ liệu!).
  - Khi biến ra khỏi phạm vi hoặc `del a` → `ob_refcnt -= 1`. Ngay khi `ob_refcnt == 0`, bộ nhớ được giải phóng **tức thời (deterministic)**.
  - *(Lưu ý Python 3.12+ — **Immortal Objects, PEP 683**):* Một số hằng đối tượng dùng chung toàn cục như `None`, `True`, `False` hoặc các số nguyên nhỏ (small ints) được đánh dấu **bất tử (immortal)** nên `sys.getrefcount(None)` hoặc `sys.getrefcount(1)` có thể trả về một hằng số cực lớn (vd `>= 10^9`) và **không thay đổi** khi bạn gán thêm alias. Vì vậy khi tự đo minh họa reference counting, hãy dùng object tạo mới như `obj = [1, 2, 3]`.
- **Tầng 2 — Generational Cyclic GC:**
  - *Điểm yếu của Reference Counting:* Không thể tự giải phóng **tham chiếu vòng** (ví dụ node `a.next = b; b.next = a`, sau khi `del a, b` cả hai vẫn có `refcnt = 1`!).
  - CPython giải quyết bằng bộ thu gom thế hệ (Gen 0, Gen 1, Gen 2) quét các container object định kỳ theo giả thuyết *"phần lớn object chết sớm"*.

### 2.2. Tham chiếu (Reference), Shallow Copy và Deep Copy

| Thao tác | Điều gì xảy ra với cấu trúc con (ví dụ `list` lồng `dict`)? | Độ phức tạp |
|---|---|---|
| Gán `b = a` | **Cùng trỏ 1 object** — sửa `b` làm đổi `a` | $O(1)$ |
| `copy.copy(a)` / `a[:]` | Tạo container ngoài mới, nhưng **phần tử con vẫn dùng chung tham chiếu** | $O(n)$ |
| `copy.deepcopy(a)` | Đệ quy tạo mới **toàn bộ** object bên trong (có bảng `memo` tránh lặp vô hạn) | $O(\text{tổng nút})$, chậm |

> **Bẫy memory leak hay gặp trong AI service:** Lưu lịch sử chat hoặc cache embedding vào `dict` toàn cục không có giới hạn kích thước / TTL → `refcount` không bao giờ về 0 → RAM tăng dần đến khi Kubernetes/Docker OOM-kill pod!

---

## 3. GIL (Global Interpreter Lock) và bảng chọn mô hình Concurrency

**GIL** là một khóa mutex trong CPython đảm bảo tại một thời điểm chỉ có **1 thread** thực thi bytecode Python (nhằm bảo vệ cấu trúc `ob_refcnt` khỏi race condition).

*(Ghi chú cập nhật phiên bản:* **Python 3.13+** giới thiệu bản build thử nghiệm **free-threaded / no-GIL (PEP 703)** và Python 3.14 tiếp tục hoàn thiện; tuy nhiên trên đa số môi trường production hiện tại bạn vẫn nên giả định GIL đang bật mặc định, trừ khi chủ động cấu hình bản free-threaded và kiểm tra tương thích toàn bộ thư viện C.)*

| Mô hình | Phù hợp nhất cho | Chia sẻ RAM? | Overhead khởi tạo | Cạm bẫy kinh điển |
|---|---|---|---|---|
| **`asyncio`** (1 thread, event loop hợp tác) | Hàng trăm–nghìn cuộc gọi **I/O mạng** (LLM API, Vector DB, Redis, Postgres async) | Có | Rất thấp (~KB/task) | **Gọi hàm đồng bộ chặn luồng** (`time.sleep`, `requests`) làm đóng băng toàn bộ event loop! |
| **`threading`** (multi-thread OS, chuyển mạch giành quyền) | I/O đồng bộ cũ (SDK chưa có async), hoặc gọi lõi C **nhả GIL** (NumPy/PyTorch) | Có (cần `Lock`) | Thấp | Race condition nếu sửa dữ liệu chung không có `Lock`; vô ích cho CPU-bound Python thuần do GIL |
| **`multiprocessing` / `ProcessPoolExecutor`** | **CPU-bound Python thuần** (parse PDF, regex, tokenize thuần Python nặng) | Không chia sẻ ghi trực tiếp *(IPC/pickle; riêng Linux `fork` dùng **Copy-on-Write (CoW)** chia sẻ trang chỉ đọc ban đầu — nhưng việc sửa `ob_refcnt` khi đọc Python object vẫn kích hoạt copy trang! Windows/macOS mặc định dùng **`spawn`**, tạo process mới hoàn toàn)* | Cao (~chục MB/process) | Chi phí serialize (pickle) lớn; luôn đặt `if __name__ == "__main__":` để tránh lỗi trên `spawn` |

![So sánh Async và Sync](../../../images/ai_async_vs_sync.png)

---

## 4. Ví dụ tính toán hiệu năng (I/O-bound)

Giả sử pipeline cần gọi LLM API cho **100 câu hỏi**, mỗi câu có độ trễ mạng trung bình `t = 1.5s`, và giới hạn rate limit cho phép tối đa `C = 10` request đồng thời:

- **Chạy tuần tự:**
  $$T_{seq} = 100 \times 1.5\text{ s} = \mathbf{150\text{ s}}\ (2.5\text{ phút})$$
- **Chạy `asyncio` + `Semaphore(10)`:**
  $$T_{async} \approx \left\lceil\frac{100}{10}\right\rceil \times 1.5\text{ s} = \mathbf{15\text{ s}}$$
  → Nhanh hơn **10×** trong khi vẫn chỉ dùng **1 thread** và không vượt rate limit (`429 Too Many Requests`).
- Nếu không đặt `Semaphore`, cả 100 request bắn cùng một mili-giây → ~90 request bị `429`, phải retry tốn thêm thời gian backoff và làm ngập hệ thống (*thundering herd*).

---

## 5. Triển khai (Implementation)

Đoạn code dưới đây tích hợp cả hai phần: (1) minh họa Reference Counting + phát hiện tham chiếu vòng bằng `gc`, và (2) `asyncio.Semaphore` + retry exponential backoff có **jitter**:

```python
from __future__ import annotations

import asyncio
from collections.abc import Awaitable, Callable
import gc
import random
import sys
import time
from typing import TypeVar

T = TypeVar("T")


def inspect_refcount_and_cycle() -> dict[str, int | bool]:
    """Minh họa refcount tức thời và cách Cyclic GC xử lý tham chiếu vòng."""
    obj = [1, 2, 3]
    # getrefcount tự tạo thêm 1 tham chiếu tạm khi truyền vào hàm
    rc_before = sys.getrefcount(obj) - 1
    alias = obj
    rc_with_alias = sys.getrefcount(obj) - 1
    del alias
    rc_after_del = sys.getrefcount(obj) - 1

    # Tạo tham chiếu vòng: a -> b -> a
    a: dict = {}
    b: dict = {"peer": a}
    a["peer"] = b
    del a, b
    collected = gc.collect()

    return {
        "rc_before": rc_before,
        "rc_with_alias": rc_with_alias,
        "rc_after_del": rc_after_del,
        "cycle_collected_objects": collected,
    }


async def retry_with_backoff(
    fn: Callable[[], Awaitable[T]],
    max_retries: int = 3,
    base_delay: float = 0.05,
) -> T:
    """Retry bất đồng bộ với exponential backoff + full/partial jitter."""
    for attempt in range(max_retries + 1):
        try:
            return await fn()
        except (TimeoutError, RuntimeError):
            if attempt == max_retries:
                raise
            delay = base_delay * (2 ** attempt) + random.uniform(0.0, 0.03)
            await asyncio.sleep(delay)
    raise RuntimeError("unreachable")


async def run_bounded_batch(
    items: list[str],
    worker: Callable[[str], Awaitable[T]],
    concurrency: int = 4,
) -> list[T]:
    """Thực thi đồng thời tối đa `concurrency` task bằng asyncio.Semaphore."""
    if concurrency <= 0:
        raise ValueError("concurrency phải > 0")
    sem = asyncio.Semaphore(concurrency)

    async def _guarded(item: str) -> T:
        async with sem:
            return await retry_with_backoff(lambda: worker(item))

    return await asyncio.gather(*(_guarded(x) for x in items))


async def benchmark_io_demo() -> float:
    async def simulated_llm_call(text: str) -> int:
        await asyncio.sleep(0.05)
        return len(text)

    payloads = [f"query-{i}" for i in range(12)]
    t0 = time.perf_counter()
    results = await run_bounded_batch(payloads, simulated_llm_call, concurrency=4)
    assert len(results) == 12
    return (time.perf_counter() - t0) * 1000
```

---

## 6. Phân tích chi tiết từng dòng & thành phần (Code Analysis)

| Hàm / Dòng | Input → Output | Cơ chế hoạt động | Tại sao cần lưu ý? |
|---|---|---|---|
| `sys.getrefcount(obj) - 1` | Object → số tham chiếu thật | Bản thân lời gọi hàm truyền đối số đẩy `refcnt` tăng thêm 1 tạm thời | Nếu quên trừ 1 rất dễ hiểu nhầm khi debug memory |
| `gc.collect()` | Không tham số → số object vòng bị thu hồi | Dựng đồ thị container bị cô lập khỏi root, phá và giải phóng chu trình `a ↔ b` | Không nên gọi `gc.collect()` trong hot loop mỗi request vì nó **stop-the-world** gây spike latency! |
| `retry_with_backoff()` | Coroutine factory `fn` → `T` | Nhận hàm không đối số `lambda: worker(item)` (chứ **không** nhận `worker(item)` đã tạo sẵn coroutine!) | Một coroutine object chỉ `await` được đúng **1 lần** — truyền nhầm sẽ lỗi `RuntimeError: cannot reuse already awaited coroutine` |
| `random.uniform(0.0, 0.03)` | Khoảng ngẫu nhiên → jitter (giây) | Phân tán thời điểm thử lại của nhiều task lỗi cùng lúc | Chống hiện tượng *thundering herd* đánh sập API vừa hồi phục |
| `asyncio.Semaphore(concurrency)` | Số slot `N` → async context manager | Giữ tối đa `N` task chạy đồng thời bên trong `async with sem:` | Bảo vệ cả RAM local lẫn hạn mức RPM/TPM của nhà cung cấp LLM |
| `asyncio.gather(...)` | Iterable các coroutine → `list[T]` **giữ đúng thứ tự đầu vào** | Thu thập kết quả tất cả task (nếu muốn bắt riêng lỗi từng phần tử, truyền `return_exceptions=True`) | Giữ thứ tự giúp ánh xạ lại đúng embedding với `chunk_id` |

---

## 7. Khái niệm nâng cao & Trường hợp đặc biệt

- **`asyncio.TaskGroup` (Python 3.11+):** Quản lý vòng đời *structured concurrency* an toàn hơn `gather` — nếu 1 task chết, toàn bộ task anh em trong nhóm tự động bị hủy sạch, tránh rò rỉ task nền.
- **Định vị rò rỉ RAM thực tế:** Dùng module chuẩn `tracemalloc` (`tracemalloc.start()`, chụp 2 snapshot cách nhau 100 request rồi `snap2.compare_to(snap1, "lineno")`) để tìm chính xác dòng code đang giữ object tăng liên tục.
- **Trong PyTorch DataLoader:** Khi dùng `num_workers > 0`, tránh lưu một `list` lớn Python thường ở class `Dataset` rồi chia sẻ giữa các process trên Linux (`fork`) vì việc sửa `ob_refcnt` khi đọc kích hoạt **copy-on-write**, làm RAM nhân bản theo số worker! (Giải pháp: dùng NumPy memmap hoặc Arrow/LMDB).

---

## 8. Ứng dụng thực tế trong hệ thống AI

- **Batch Embedding & Evaluation Runner:** Chạy 500 câu eval qua LLM Judge với `Semaphore(10)` trong vài chục giây thay vì nửa tiếng.
- **Parallel RAG Sub-queries:** Chạy song song tìm kiếm Dense, BM25 và query rewrite cho 2 sub-queries.
- **Chạy tác vụ CPU nặng trong FastAPI:** Dùng `await asyncio.to_thread(cpu_fn, x)` (nếu thư viện C nhả GIL) hoặc đẩy sang worker riêng (`ProcessPoolExecutor` / Celery / RQ).

---

## 9. Bài tập & Câu hỏi phỏng vấn nhanh

- Làm bài tập 1.7–1.8 tại [exercises/module-01-exercises.md](../exercises/module-01-exercises.md) và xem [solutions/module-01-solutions.md](../solutions/module-01-solutions.md).
- **Phỏng vấn Q1:** *Sự khác nhau giữa `async def` và `threading` khi gọi 50 LLM API cùng lúc?*
  → Cả hai đều chạy song song tốt cho I/O mạng, nhưng `asyncio` dùng 1 thread với coroutine cực nhẹ (không tốn chi phí context-switch cấp OS và dễ kiểm soát hủy/timeout), ít nguy cơ race condition hơn multi-threading.
- **Phỏng vấn Q2:** *Vì sao phải truyền `lambda: worker(item)` vào `retry_with_backoff` thay vì truyền thẳng `worker(item)`?*
  → Vì mỗi lần retry cần tạo một coroutine object **mới**; một coroutine object trong Python chỉ thực thi được một lần duy nhất.

---

## 10. Tài liệu tham khảo

Xem danh mục nguồn chính thống tại [references.md](../references.md).

---
⬅️ [Chương 2](02-decorators-generators-iterators-and-exceptions.md) · ➡️ [Chương 4](04-numpy-and-pandas-for-ai.md)
