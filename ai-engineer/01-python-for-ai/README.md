# Module 01 – Python for AI Engineering

> **Mục tiêu học thuật & kỹ thuật:** Làm chủ Python ở mức kỹ sư hệ thống AI — hiểu chính xác mô hình đối tượng CPython trên Heap và kiến trúc bộ cấp phát `pymalloc` / `mimalloc`, phân biệt rõ `Iterable` – `Iterator` – `Generator` và độ phức tạp bộ nhớ thực tế của khung treo `gi_frame`, nắm vững cơ chế Reference Counting / Cyclic GC / GIL cùng sự khác biệt giữa Concurrency (`Semaphore`) và Time-based Rate Limiting (`RPM` / `TPM`), làm chủ ánh xạ `strides` / View vs Copy / độ chính xác số học trong NumPy & Pandas, và thiết kế dịch vụ ASGI FastAPI Streaming SSE có đo lường chuẩn xác.

**Trạng thái:** ✅ Đã nghiên cứu đối chiếu tài liệu chính thức & kiểm chứng thực nghiệm (CPython `3.13.6`, NumPy `2.5.5`, Pydantic `2.9.2`, FastAPI `0.115.0`)
**Yêu cầu đầu vào:** [Module 00 – Nền tảng CS & Môi trường Dev](../00-cs-and-dev-foundations/README.md). Không yêu cầu biết Python từ trước (bắt đầu từ `Chương 00a–00b`; nếu đã vững cú pháp Python cơ bản, bạn có thể nhảy thẳng vào `Chương 1`).
**Liên kết tiến độ:** ⬅️ [Module 00 – CS & Dev Foundations](../00-cs-and-dev-foundations/README.md) · [Trang chủ](../README.md) · [Roadmap](../ROADMAP.md) · ➡️ [Module 02 – Mathematics for AI](../02-mathematics-for-ml/README.md)

---

## Mục lục Module 01 (7 Chương: Từ Con số 0 đến CPython & ASGI Internals)

| Chương | Chủ đề trọng tâm | Trọng tâm cơ chế bên trong & bộ nhớ |
|---|---|---|
| [Chương 00a](chapters/00a-python-programming-basics-variables-control-flow-and-functions.md) | Nhập môn Python từ Số 0: Biến, Luồng điều khiển, Hàm & LEGB | Mô hình thẻ nhãn tham chiếu, kiểu nguyên thủy, đoản mạch logic, `if/for/while`, `return` vs `print`, quy tắc phạm vi LEGB |
| [Chương 00b](chapters/00b-core-containers-mutability-files-and-modules.md) | Cấu trúc chứa cơ bản (`list/tuple/dict/set`), Mutability, Tệp & Module | Mutable vs Immutable (`id()`), chống sửa bẩn qua bí danh, `with open(..., encoding='utf-8')`, JSONL, cấu trúc Module/Package |
| [Chương 1](chapters/01-data-structures-oop-and-type-system.md) | Data Structures, OOP chuyên sâu & Type System | `PyObject`, `PyGC_Head`, 3 miền cấp phát & `pymalloc` (Arena `1 MiB` trên 64-bit) / `mimalloc` (`3.13t`), `list_resize`, compact `dict`, giới hạn `sys.getsizeof` vs `deep_sizeof`, `__slots__`, `Protocol`, Pydantic v2 |
| [Chương 2](chapters/02-decorators-generators-iterators-and-exceptions.md) | Decorators, Iterators, Generators & Exception Handling | Phân biệt `Iterable` $\supsetneq$ `Iterator` $\supsetneq$ `Generator`, khung treo `gi_frame`, khi nào Generator tốn $O(1)$ vs $O(U)/O(N)$ RAM (`tracemalloc`), multi-pass dataset, Closure/`ParamSpec`, cây ngoại lệ |
| [Chương 3](chapters/03-memory-management-and-concurrency.md) | Memory Management, GC, GIL & Concurrency / Rate Limiting | Refcount, Immortal Objects (PEP 683), Cyclic GC (`gc.is_tracked`), `deepcopy` `memo`, GIL vs Free-Threaded (PEP 703), Concurrency vs Parallelism, vì sao `Semaphore` $\ne$ `RPM/TPM` Rate Limiter (`AsyncTokenBucket`) |
| [Chương 4](chapters/04-numpy-and-pandas-for-ai.md) | NumPy & Pandas chuyên sâu: Strides, View/Copy & Số học | Ánh xạ `strides`, khi nào `reshape` mảng non-contiguous vẫn tạo View (`copy=False`), `may_share_memory` $O(\text{ndim})$ vs `shares_memory` (NP-hard Diophantine), `cosine_top_k` an toàn số học, Pandas Copy-on-Write & downcast kép (`rtol` + `max_abs_err`) |
| [Chương 5](chapters/05-production-python-fastapi-and-docker.md) | Thiết kế Dịch vụ AI: FastAPI ASGI, Event Loop, SSE & Docker | `async def` (Event Loop) vs `def` (AnyIO Threadpool), vòng đời ASGI `StreamingResponse`, tách bạch `headers_ms` vs `first_chunk_ms` (TTFT) vs `stream_total_ms`, `JsonFormatter`, kiểm thử ASGI nội bộ & `Dockerfile` non-root |

## Bài tập, Lời giải & Tài liệu tham khảo

- 📝 [Bài tập Module 01 (Suy luận cơ chế, Lập trình & Trắc nghiệm phân tích lỗi)](exercises/module-01-exercises.md)
- ✅ [Lời giải chi tiết & Phân tích phương án nhiễu](solutions/module-01-solutions.md)
- 📚 [Tài liệu tham khảo chính thức đã kiểm chứng (Official Docs & CPython Source)](references.md)

## Chuẩn đầu ra năng lực (Competency Checklist)

- [ ] Giải thích được kiến trúc `pymalloc` (Block / Pool / Arena 1 MiB trên 64-bit), lý do `sys.getsizeof()` chỉ đo nông 1 cấp, và đánh giá đúng hiệu quả thực tế của `__slots__` trên khung đối tượng so với toàn bộ đồ thị tham chiếu.
- [ ] Phân biệt chính xác `Iterable`, `Iterator`, `Generator`; tránh được lỗi cạn kiệt dữ liệu ở Epoch 2 và lỗi tích lũy trạng thái $O(N)$ bên trong khung generator.
- [ ] Giải thích chính xác hành vi của Reference Counting, Cyclic GC, `copy.deepcopy` và GIL theo phiên bản CPython; kết hợp đúng `asyncio.Semaphore` (giới hạn in-flight) với Token Bucket (giới hạn `RPM`/`TPM` theo thời gian).
- [ ] Xác định chính xác khi nào phép biến đổi NumPy tạo View hay Copy dựa trên phương trình `strides` (kể cả trên mảng non-contiguous), phân biệt `may_share_memory` với `shares_memory`, và xử lý chặt chẽ `0-norm`/`NaN`/`Inf`/sai số IEEE 754.
- [ ] Lý giải được luồng Event Loop vs Threadpool trong FastAPI, đo đúng `first_chunk_ms` và `stream_total_ms` cho luồng SSE bằng Pure ASGI Middleware, và nhận diện rõ các yêu cầu còn phải bổ sung trước khi vận hành production thực tế.
