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

### Phần E — Trắc nghiệm phân tích lỗi & Cơ chế nội bộ (Chương 1–5)

Chọn **1 đáp án đúng nhất** cho mỗi câu và giải thích **tại sao từng phương án còn lại sai**:

- **Bài 1.11 (Silent Bug – Broadcasting):** Một kỹ sư chuẩn hóa $L_2$ từng hàng của ma trận embedding vuông `E` có `shape = (64, 64)` để tính Cosine Similarity bằng tích vô hướng:
  ```python
  norms = np.linalg.norm(E, axis=1)
  E_unit = E / norms
  ```
  Chuyện gì thực sự xảy ra khi chạy đoạn code trên?
  - **A.** NumPy ném `ValueError: operands could not be broadcast together with shapes (64,64) (64,)`.
  - **B.** Code chạy không báo lỗi nhưng **chia từng cột** $j$ cho chuẩn của hàng $j$ (`E[i, j] / norms[j]`), làm sai lệch toàn bộ điểm Cosine Similarity mà không có cảnh báo.
  - **C.** Code chuẩn hóa đúng từng hàng vì `axis=1` tự động ghi nhớ chiều hàng khi chia.
  - **D.** NumPy tự động copy và chuyển vị `norms` thành `(64, 1)` khi thấy hai chiều của `E` bằng nhau.

- **Bài 1.12 (Async & Retry Bug):** Xét hàm retry bất đồng bộ sau:
  ```python
  async def retry_bad(coro, retries: int = 2):
      for attempt in range(retries + 1):
          try:
              return await coro
          except TimeoutError:
              if attempt == retries:
                  raise
              time.sleep(0.1)

  # Lời gọi:
  res = await retry_bad(call_llm_async("hello"))
  ```
  Nếu lần thử đầu tiên (`attempt = 0`) gặp `TimeoutError`, điều gì xảy ra ở lần lặp kế tiếp?
  - **A.** Hàm ngủ bất đồng bộ `0.1s` rồi gọi lại `call_llm_async("hello")` thành công ở `attempt = 1`.
  - **B.** Hàm chỉ bị chậm nhẹ do `time.sleep(0.1)`, sau đó `await coro` chạy lại bình thường từ đầu thân hàm `call_llm_async`.
  - **C.** Hàm gặp **hai lỗi thiết kế đồng thời**: `time.sleep(0.1)` chặn cứng toàn bộ event loop trong `100 ms`, và ngay sau đó `await coro` ở `attempt = 1` ném `RuntimeError: cannot reuse already awaited coroutine`.
  - **D.** Python tự động clone coroutine `coro` trên Heap mỗi lần gặp `TimeoutError` nhưng làm rò rỉ bộ nhớ vì không gọi `gc.collect()`.

- **Bài 1.13 (IEEE 754 Precision Bug):** Một cột bảng log lưu thời điểm sự kiện dạng Unix timestamp có mili-giây: `ts = 1_735_380_000.123` (`float64`). Nếu pipeline "tối ưu RAM" ép toàn bộ cột `float64` sang `float32` (`np.float32(ts)`), kết quả xấp xỉ là gì và tại sao?
  - **A.** Giữ nguyên chính xác `1735380000.123` vì `float32` biểu diễn được tới $3.4 \times 10^{38}$.
  - **B.** Bị tràn số thành `inf` vì `1.735 × 10^9` vượt quá miền biểu diễn của kiểu 32-bit.
  - **C.** Chỉ mất phần lẻ `.123` thành đúng `1735380000.0` (sai số dưới 1 giây).
  - **D.** Bị làm tròn thành `1735379968.0` (lệch tới **~32.12 giây**!), vì `float32` chỉ có 24 bit mantissa (~7 chữ số thập phân có nghĩa); ở bậc độ lớn $10^9 \approx 2^{30}$, khoảng cách giữa hai số `float32` liên tiếp ($\text{ULP} = 2^{30-23} = 128$ giây!).

- **Bài 1.14 (FastAPI SSE Streaming):** Trong endpoint `StreamingResponse(..., media_type="text/event-stream")`, generator đã `yield` được 3 token đầu tiên tới trình duyệt, sau đó ở token thứ 4 thì upstream LLM bị đứt kết nối và ném ngoại lệ. Hành vi chuẩn của giao thức HTTP là gì?
  - **A.** FastAPI tự động đổi HTTP status code của response từ `200 OK` sang `500 Internal Server Error` để frontend bắt ở `if (!res.ok)`.
  - **B.** HTTP status code đã được gửi đi là **`200 OK`** ngay từ chunk đầu tiên và không thể đổi lại; server chỉ có thể gửi một SSE error event (ví dụ `data: {"error": "..."}`) trước khi đóng stream (hoặc ngắt kết nối TCP), nên client bắt buộc phải parse lỗi ở từng event.
  - **C.** Uvicorn tự động rollback 3 token đã hiển thị trên trình duyệt của người dùng.
  - **D.** Reverse proxy Nginx luôn giữ toàn bộ SSE stream đến khi thấy `[DONE]` mới gửi status code cho client, kể cả khi đã bật `X-Accel-Buffering: no`.
