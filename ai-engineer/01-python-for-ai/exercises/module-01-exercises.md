# Bài tập Module 01 – Python for AI Engineering

> **Hướng dẫn học tập:** Bộ bài tập này kiểm tra khả năng hiểu bản chất cơ chế bên trong của CPython / NumPy / ASGI, kỹ năng triển khai có kiểm soát trường hợp biên, và năng lực chẩn đoán lỗi thực tế. Tự giải và chạy thử trước khi xem lời giải chi tiết!
>
> ⬅️ [Mục lục Module 01](../README.md) · ✅ [Lời giải chi tiết & Phân tích đáp án nhiễu](../solutions/module-01-solutions.md) · 📚 [Tài liệu tham khảo](../references.md)

---

### Phần 0 — Nhập môn Lập trình Python từ Con số 0 (Chương 00a & 00b)

- **Bài 1.0a (Dự đoán kết quả & Bí danh Mutable):** Không chạy máy, hãy dự đoán giá trị in ra của `original` và `result` trong đoạn mã dưới đây, chỉ ra nguyên nhân lỗi tác dụng phụ và cách sửa để `original` không bị biến đổi:
  ```python
  def add_special_tokens(tokens: list[str]) -> list[str]:
      tokens.insert(0, "<bos>")
      tokens.append("<eos>")
      return tokens

  original = ["xin", "chào"]
  result = add_special_tokens(original)
  print(original, result)
  ```
- **Bài 1.0b (Lập trình từ Starter Code với Automated Tests — Đếm Tần suất N-gram Từ):**
  Trong Xử lý ngôn ngữ tự nhiên, một **Bigram** là một cặp 2 từ đứng liền kề nhau (ví dụ `"tôi học ai"` có 2 bigram là `("tôi", "học")` và `("học", "ai")`). Hãy hoàn thiện hàm `count_bigrams` trong khung Starter Code dưới đây sao cho vượt qua `test_count_bigrams()`:
  ```python
  from __future__ import annotations

  # --- STARTER CODE ---
  def count_bigrams(text: str) -> dict[tuple[str, str], int]:
      """Chuyển chuỗi về chữ thường, tách từ theo khoảng trắng và đếm tần suất mọi cặp 2 từ liền kề.
      Nếu chuỗi có ít hơn 2 từ -> trả về từ điển rỗng {}.
      (Gợi ý: dùng tuple (w1, w2) bất biến làm khóa của dict!)
      """
      raise NotImplementedError("Hãy tự cài đặt hàm count_bigrams")

  # --- AUTOMATED TESTS ---
  def test_count_bigrams() -> None:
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

### Phần A — Cấu trúc dữ liệu, Mô hình bộ nhớ CPython & Hệ thống kiểu (Chương 1)

- **Bài 1.1 (Độ phức tạp tra cứu):** Cho hai danh sách `doc_tokens` ($10^5$ phần tử) và `stopwords` ($10^3$ phần tử). Viết hàm `filter_stopwords(doc_tokens, stopwords)` lọc bỏ từ dừng không phân biệt hoa thường trong thời gian kỳ vọng $O(\lvert\text{doc}\rvert + \lvert\text{stop}\rvert)$ và giữ nguyên thứ tự xuất hiện gốc. Phân tích trường hợp xấu nhất về mặt lý thuyết của bảng băm và cơ chế CPython dùng để ngăn tấn công va chạm băm trên chuỗi.
- **Bài 1.2 (Đo lường bộ nhớ nông vs sâu với `__slots__`):** Thiết kế lớp bất biến `TokenRecord(token_id: int, text: str, score: float)` dùng được làm khóa `dict`/`set` và tối ưu khung vỏ bộ nhớ. So sánh với lớp thường `RegularTokenRecord` trên **hai thước đo**:
  1. Kích thước nông trực tiếp bằng `sys.getsizeof()` (trước và sau khi truy cập `obj.__dict__` trên CPython 3.11+).
  2. Tổng kích thước đồ thị đối tượng tham chiếu khi `text` là chuỗi dài `1.000` ký tự. Giải thích vì sao không được lấy tỉ lệ tiết kiệm của `sys.getsizeof()` để kết luận *"tổng RAM toàn chương trình giảm cùng tỉ lệ đó"*.
- **Bài 1.3 (Hợp đồng kiểu biên với Pydantic v2):** Thiết kế schema `LLMExtractionResult` gồm `category` (`"bug" | "billing" | "other"`), `confidence` $\in [0.0, 1.0]$, `tags` (tối đa 5 thẻ sau khi đã cắt khoảng trắng, chuyển chữ thường và khử trùng giữ nguyên thứ tự), và `created_at` (mốc thời gian UTC có múi giờ, sinh mới cho từng instance).

---

### Phần B — `Iterable` vs `Iterator` vs `Generator`, Độ phức tạp Bộ nhớ & Decorators (Chương 2)

- **Bài 1.4 (Cửa sổ trượt tái duyệt nhiều Epoch):**
  1. Viết hàm generator `windowed_chunks(tokens: list[str], size: int, overlap: int)` kiểm tra chặt điều kiện dừng hữu hạn `size > 0` và `0 <= overlap < size`, sinh các đoạn trượt không tạo trước danh sách toàn bộ các đoạn. Xác định chính xác độ phức tạp bộ nhớ phụ của một bước lặp theo `size`.
  2. Bọc nó vào lớp `WindowedCorpusIterable` để khi truyền vào vòng lặp huấn luyện `for epoch in range(3):`, Epoch 2 và Epoch 3 **không bị rỗng**!
- **Bài 1.5 (Chẩn đoán lỗi tham chiếu & Ngộ nhận bộ nhớ $O(1)$):**
  1. Phân tích lỗi tham chiếu Heap khi người gọi thu thập `list(make_batches(range(5), 2))` trên đoạn mã sau và sửa lại cho đúng:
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
  2. Xét tiếp hàm `def unique_lines(lines): seen = set(); ...`. Giải thích vì sao dù dùng `yield`, hàm này **không** có độ phức tạp bộ nhớ phụ $O(1)$.
- **Bài 1.6 (Decorator `@cache_with_ttl` chuẩn hóa chữ ký):** Viết decorator `@cache_with_ttl(ttl_seconds: float)` dùng `time.monotonic()`, `@wraps`, `ParamSpec`, và `inspect.signature(func).bind(...)` để hai lời gọi tương đương ngữ nghĩa `f(1, 2)` và `f(1, b=2)` trúng **cùng một khóa cache**, đồng thời xử lý an toàn không crash khi gặp đối số không băm được (`list`, `dict`). Giải thích vì sao không được gắn trực tiếp decorator đồng bộ này lên hàm `async def`.

---

### Phần C — Quản lý Bộ nhớ, `deepcopy`, Concurrency & Điều tiết tốc độ (Chương 3)

- **Bài 1.7 (Bí danh tham chiếu vs Sao chép):** Giải thích sơ đồ con trỏ trên Heap khi thực thi `grid = [[0] * 3] * 2; grid[0][1] = 9`. Viết lại đúng để tạo 2 hàng độc lập, và giải thích thêm điều gì xảy ra nếu áp dụng `copy.copy(grid)` so với `copy.deepcopy(grid)`.
- **Bài 1.8 (Giới hạn Concurrency kết hợp Rate Limiting cô lập lỗi):** Viết hàm bất đồng bộ `fetch_bounded_and_paced(ids: list[str], worker, max_concurrency: int = 5, max_rps: float = 20.0, timeout_s: float = 10.0)` sử dụng **đồng thời** `asyncio.Semaphore(max_concurrency)` (giới hạn số yêu cầu đang bay) **và** bộ điều tiết tốc độ theo thời gian (Token Bucket giới hạn `max_rps` yêu cầu/giây), kèm `asyncio.wait_for` và cô lập lỗi từng phần tử (`return_exceptions=True`). Giải thích vì sao chỉ dùng riêng `Semaphore(5)` không thể ngăn vượt ngưỡng `20 req/s` khi `worker` phản hồi trong `10 ms`.

---

### Phần D — NumPy `strides`, `reshape`, Độ chính xác Số học & FastAPI ASGI (Chương 4 & 5)

- **Bài 1.9 (Vector hóa khoảng cách Euclid bình phương & Bẫy số âm dấu phẩy động):** Cho ma trận dữ liệu `X` kích thước `(N, d)` và ma trận tâm cụm `C` kích thước `(K, d)`. Viết hàm `pairwise_sq_dists(X, C)` tính ma trận khoảng cách Euclid bình phương `(N, K)` không dùng vòng lặp Python và **không cấp phát tensor trung gian 3 chiều `(N, K, d)`**. Giải thích tại sao với hai vector giống hệt nhau, biểu thức đại số $\lVert\mathbf{x}\rVert^2 + \lVert\mathbf{c}\rVert^2 - 2\mathbf{x}^\top\mathbf{c}$ trong số thực dấu phẩy động có thể ra `-1e-15` và cách xử lý.
- **Bài 1.10 (`reshape` trên mảng non-contiguous & `may_share_memory` vs `shares_memory`):** Cho `arr = np.arange(12, dtype=np.float32).reshape(3, 4)`.
  1. Xét hai lát cắt đều có `C_CONTIGUOUS == False`: `v_even = arr[:, 0::2]` và `v_3col = arr[:, :3]`. Hãy tính `shape` và `strides` của từng lát cắt, sau đó chứng minh bằng điều kiện bước nhảy byte vì sao **`v_even.reshape(-1)` tạo View (0-copy)** trong khi **`v_3col.reshape(-1)` bắt buộc tạo Copy**!
  2. Giải thích vì sao giữa `v_even = arr[:, 0::2]` và `v_odd = arr[:, 1::2]`, hàm `np.may_share_memory(v_even, v_odd)` trả về `True` còn `np.shares_memory(v_even, v_odd)` trả về `False`, và so sánh độ phức tạp thuật toán của hai hàm.

---

### Phần E — Trắc nghiệm Phân tích lỗi & Cơ chế Nội bộ (Chọn 1 đáp án đúng & giải thích các đáp án sai)

- **Bài 1.11 (Silent Bug – Broadcasting ma trận vuông):** Một kỹ sư chuẩn hóa $L_2$ từng hàng của ma trận embedding vuông `E` có `shape = (64, 64)`:
  ```python
  norms = np.linalg.norm(E, axis=1)
  E_unit = E / norms
  ```
  Chuyện gì thực sự xảy ra?
  - **A.** NumPy ném `ValueError: operands could not be broadcast together`.
  - **B.** Code chạy không báo lỗi nhưng **chia từng cột** $j$ cho chuẩn của hàng $j$ (`E[i, j] / norms[j]`), làm sai toàn bộ vector hàng mà không hề có cảnh báo.
  - **C.** Code chuẩn hóa đúng từng hàng vì `axis=1` được lưu kèm trong metadata của `norms`.
  - **D.** NumPy tự động chuyển vị `norms` thành `(64, 1)` khi phát hiện `E` là ma trận vuông.

- **Bài 1.12 (Async Event Loop Blocking & Single-use Coroutine):** Xét hàm retry bất đồng bộ viết sai sau:
  ```python
  async def retry_bad(coro, retries: int = 2):
      for attempt in range(retries + 1):
          try:
              return await coro
          except TimeoutError:
              if attempt == retries:
                  raise
              time.sleep(0.1)

  res = await retry_bad(call_llm_async("hello"))
  ```
  Nếu `attempt = 0` ném `TimeoutError`, điều gì xảy ra tiếp theo?
  - **A.** Ngủ hợp tác `0.1s` rồi chạy lại `call_llm_async("hello")` thành công ở `attempt = 1`.
  - **B.** Chỉ bị chậm nhẹ do `time.sleep(0.1)`, sau đó `await coro` tự tua lại từ đầu thân hàm `call_llm_async`.
  - **C.** Xảy ra đồng thời hai lỗi cơ chế: `time.sleep(0.1)` khóa cứng toàn bộ Event Loop trong `100 ms`, và ngay sau đó `await coro` ở `attempt = 1` ném `RuntimeError: cannot reuse already awaited coroutine`.
  - **D.** CPython tự nhân bản `coro` trên Heap mỗi lần gặp ngoại lệ nhưng gây rò rỉ bộ nhớ.

- **Bài 1.13 (Mất độ chính xác IEEE 754 khi ép `float64 → float32`):** Cột thời gian lưu Unix timestamp `ts = 1_735_380_000.123` (`float64`). Nếu ép sang `np.float32(ts)` và kiểm tra bằng `np.allclose(ts, ts32, rtol=1e-5, atol=0.0)`, chuyện gì xảy ra?
  - **A.** Giữ nguyên chính xác `1735380000.123` vì `float32` biểu diễn được tới $3.4 \times 10^{38}$.
  - **B.** Bị tràn số thành `inf`.
  - **C.** Chỉ mất phần thập phân `.123` thành `1735380000.0`, và `np.allclose` trả về `False`.
  - **D.** Bị làm tròn tới bội của $\text{ULP} = 2^{30-23} = 128$ giây thành `1735379968.0` (**lệch tuyệt đối `32.123 giây`!**), NHƯNG `np.allclose(..., rtol=1e-5, atol=0.0)` **vẫn trả về `True`** vì sai số tương đối chỉ là `32.123 / 1.735e9 ≈ 1.85e-8 < 1e-5`!

- **Bài 1.14 (Giao thức HTTP & Đo độ trễ trên FastAPI `StreamingResponse`):** Một endpoint SSE `StreamingResponse` truyền 100 token mất `8.000 ms` (token đầu tiên xuất hiện ở `250 ms`), được bọc bởi `@app.middleware("http")` đo `elapsed_ms = (perf_counter() - t0) * 1000` ngay sau dòng `response = await call_next(request)`. Nếu ở token thứ 60 upstream LLM đứt kết nối và generator phát khung lỗi rồi dừng, khẳng định nào sau đây là **đúng cho cả mã trạng thái HTTP lẫn giá trị `elapsed_ms`**?
  - **A.** Client nhận HTTP `500 Internal Server Error` và `elapsed_ms` ghi nhận khoảng `4.800 ms`.
  - **B.** Client nhận HTTP **`200 OK`** (vì `http.response.start` đã gửi từ đầu luồng không thể thu hồi), và middleware kiểu `await call_next(request)` chỉ đo thời gian khởi tạo đối tượng phản hồi (**vài mili-giây**, trước khi các chunk body được truyền xong) chứ không phản ánh tổng thời gian truyền luồng nhiều giây!
  - **C.** FastAPI tự giữ toàn bộ 60 token trong RAM chờ hết luồng mới gửi status code nên đổi được thành `502 Bad Gateway`.
  - **D.** `elapsed_ms` luôn bằng chính xác `TTFT` (`250 ms`) nhân với số lượng worker Uvicorn.

- **Bài 1.15 (`Iterable` vs `Generator` & Concurrency `Semaphore` vs `RPM`):** Chọn khẳng định **ĐÚNG** về mặt kỹ thuật:
  - **A.** Mọi hàm Python chứa từ khóa `yield` đều đảm bảo tiêu thụ bộ nhớ phụ $O(1)$ bất kể cấu trúc dữ liệu khai báo bên trong thân hàm.
  - **B.** Đặt `asyncio.Semaphore(8)` đảm bảo tuyệt đối tiến trình không bao giờ gửi quá `60 requests/phút (60 RPM)` tới LLM API.
  - **C.** Một đối tượng `Generator` là một `Iterator` dùng một lần (duyệt vòng `for` lần thứ hai trên cùng đối tượng đó sẽ nhận dãy rỗng), và `asyncio.Semaphore(8)` chỉ giới hạn tối đa 8 tác vụ đang thực thi đồng thời chứ không giới hạn tần suất yêu cầu theo đơn vị thời gian.
  - **D.** `sys.getsizeof(my_list)` trả về tổng dung lượng RAM của cả danh sách lẫn toàn bộ các chuỗi văn bản mà danh sách đó trỏ tới.
