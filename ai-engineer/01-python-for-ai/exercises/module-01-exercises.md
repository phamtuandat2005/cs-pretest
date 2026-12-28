# Bài tập Module 01 – Python for AI Engineering

> Thực hành từ cơ bản đến nâng cao. Không xem lời giải trước khi tự suy nghĩ ít nhất 10 phút cho mỗi bài!
>
> ⬅️ [Mục lục Module 01](../README.md) · ✅ [Lời giải chi tiết](../solutions/module-01-solutions.md)

---

### Phần A — Data Structures, OOP & Type System (Chương 1)

- **Bài 1.1 (Cơ bản):** Cho hai danh sách `doc_tokens` ($10^5$ phần tử) và `stopwords` ($10^3$ phần tử). Viết hàm lọc bỏ `stopwords` có độ phức tạp $O(|doc| + |stop|)$, giữ nguyên thứ tự gốc.
- **Bài 1.2 (Trung bình):** Thiết kế class `TokenRecord(token_id: int, text: str, score: float)` tối ưu RAM và dùng được làm khóa `dict`/`set`. So sánh kích thước bộ nhớ với class thường bằng `sys.getsizeof`.
- **Bài 1.3 (Nâng cao):** Dùng **Pydantic v2** thiết kế schema `LLMExtractionResult` gồm `category` (chỉ nhận `"bug"`, `"billing"`, `"other"`), `confidence` $\in [0, 1]$, `tags` (tối đa 5 phần tử, tự lowercase & loại trùng), và `created_at` (UTC timezone-aware).

### Phần B — Decorators, Generators & Exceptions (Chương 2)

- **Bài 1.4 (Cơ bản):** Viết generator `windowed_chunks(tokens: list[str], size: int, overlap: int)` sinh các đoạn trượt không nạp toàn bộ danh sách chunk vào RAM.
- **Bài 1.5 (Trung bình):** Tìm và sửa lỗi trong đoạn code sau (gợi ý: liên quan đến `yield` và tham chiếu Heap):
  ```python
  def make_batches(items, n):
      buf = []
      for x in items:
          buf.append(x)
          if len(buf) == n:
              yield buf
              buf.clear()
      if buf:
          yield buf
  ```
- **Bài 1.6 (Nâng cao):** Viết decorator `@cache_with_ttl(ttl_seconds: float)` dùng closure để cache kết quả hàm theo đối số vị trí trong `ttl_seconds` giây, giữ nguyên chữ ký/metadata hàm gốc bằng `@wraps`.

### Phần C — Memory Management & Concurrency (Chương 3)

- **Bài 1.7 (Trung bình):** Giải thích kết quả khi chạy `a = [[0] * 3] * 2; a[0][1] = 9`. Viết lại đúng để 2 hàng độc lập trong RAM.
- **Bài 1.8 (Nâng cao):** Viết hàm bất đồng bộ `fetch_with_rate_limit(ids, worker, concurrency, timeout_s)` dùng `asyncio.Semaphore`, `asyncio.wait_for` và `return_exceptions=True` để một phần tử lỗi không làm sập cả batch.

### Phần D — NumPy & Pandas (Chương 4)

- **Bài 1.9 (Trung bình):** Cho ma trận `X` kích thước `(N, d)` và tâm cụm `C` kích thước `(K, d)`. Tính ma trận khoảng cách Euclid bình phương `(N, K)` **không dùng bất kỳ vòng lặp Python nào**, giải thích mẹo đại số dùng để tiết kiệm RAM trung gian.
- **Bài 1.10 (Nâng cao):** Giải thích vì sao đoạn code `arr = np.arange(12, dtype=np.float32).reshape(3, 4); view = arr[:, ::2]; print(view.strides, view.flags["C_CONTIGUOUS"])` in ra `C_CONTIGUOUS = False`. Khi nào điều đó dẫn tới **copy ngầm**?
