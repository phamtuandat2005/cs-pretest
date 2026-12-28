# Module 01 – Python for AI Engineering

> **Mục tiêu học tập:** Làm chủ Python ở mức kỹ sư hệ thống AI — không chỉ viết code *"chạy được"*, mà hiểu chính xác cách Python biểu diễn object trong bộ nhớ, độ phức tạp của cấu trúc dữ liệu, cơ chế lazy evaluation, lập trình bất đồng bộ (`asyncio`), vector hóa NumPy/Pandas, và cách đóng gói dịch vụ AI an toàn chuẩn production.

**Trạng thái:** ✅ Hoàn thành (5 chương + bài tập + lời giải + tài liệu tham khảo)
**Yêu cầu đầu vào:** Lập trình cơ bản (biến, vòng lặp, hàm). Không yêu cầu kiến thức ML trước.
**Liên kết tiến độ:** ⬅️ [Trang chủ giáo trình](../README.md) · [Roadmap](../ROADMAP.md) · ➡️ [Module 02 – Mathematics for ML](../02-mathematics-for-ml/README.md)

---

## Mục lục Module 01

| Chương | Chủ đề trọng tâm | Trọng tâm kỹ thuật & bộ nhớ |
|---|---|---|
| [Chương 1](chapters/01-data-structures-oop-and-type-system.md) | Data Structures, OOP chuyên sâu & Type System | Hash table (`dict`/`set`), dynamic array (`list`), `PyObject`, `__slots__`, `dataclass`, `Protocol`, Pydantic v2 |
| [Chương 2](chapters/02-decorators-generators-iterators-and-exceptions.md) | Decorators, Iterators, Generators & Exception Handling | Closure, stack frame khi `yield`, streaming dataset hàng chục GB với $O(1)$ RAM, custom exception & `ExceptionGroup` |
| [Chương 3](chapters/03-memory-management-and-concurrency.md) | Memory Management & Concurrency (`asyncio` / Thread / Process) | Stack vs Heap, Reference Counting, Cyclic GC, GIL, Event loop, `Semaphore`, exponential backoff + jitter |
| [Chương 4](chapters/04-numpy-and-pandas-for-ai.md) | NumPy & Pandas chuyên sâu cho AI | `ndarray` buffer, `stride`, View vs Copy, Broadcasting, vectorization, Copy-on-Write (Pandas), tối ưu dtype |
| [Chương 5](chapters/05-production-python-fastapi-and-docker.md) | Production Python: FastAPI SSE, Logging, Testing & Docker | Cấu trúc repo chuẩn, middleware `request_id`, SSE streaming, mock unit test (`pytest`), multi-stage Dockerfile |

## Bài tập, Lời giải & Tài liệu tham khảo

- 📝 [Bài tập Module 01 (Cơ bản → Nâng cao)](exercises/module-01-exercises.md)
- ✅ [Lời giải chi tiết & Phân tích độ phức tạp](solutions/module-01-solutions.md)
- 📚 [Tài liệu tham khảo chính thống (Verified References)](references.md)

## Kiến thức đầu ra (Checklist năng lực)

- [ ] Giải thích chính xác độ phức tạp thời gian/không gian của `list`, `deque`, `dict`, `set` và chọn đúng cho pipeline dữ liệu AI.
- [ ] Thiết kế class sạch bằng `dataclass(slots=True)`, `Protocol` và validate biên hệ thống bằng Pydantic v2.
- [ ] Viết generator streaming xử lý file dữ liệu lớn hơn dung lượng RAM vật lý mà không bị `MemoryError`.
- [ ] Giải thích rõ Stack vs Heap, Reference Counting, Cyclic GC, GIL, và phân biệt đúng lúc dùng `asyncio` vs `threading` vs `multiprocessing`.
- [ ] Phân biệt chính xác NumPy **View vs Copy** dựa trên `strides` và `base`; dùng Broadcasting không tạo bản sao thừa.
- [ ] Dựng được API FastAPI streaming SSE có retry/backoff, structured JSON logging, unit test mock bằng `pytest` và `Dockerfile` an toàn.
