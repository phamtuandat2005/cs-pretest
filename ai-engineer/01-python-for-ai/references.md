# Tài liệu tham khảo — Module 01: Python for AI Engineering

> Toàn bộ đường dẫn trong danh mục này là tài liệu chính thức (Official Documentation), PEP hoặc mã nguồn gốc CPython đã được truy cập và xác minh HTTP `200 OK`.

⬅️ [Mục lục Module 01](README.md)

---

## 1. Python Official Documentation & CPython Source Code

1. **Python C-API — Memory Management (`RAW` / `MEM` / `OBJ` domains & `pymalloc`)**
   - https://docs.python.org/3/c-api/memory.html
   - Kiến trúc 3 miền cấp phát bộ nhớ của CPython và bộ cấp phát đối tượng nhỏ `pymalloc`.
2. **CPython 3.13 Source Code — `pymalloc` (`pycore_obmalloc.h`) & `list_resize` (`Objects/listobject.c`)**
   - https://raw.githubusercontent.com/python/cpython/3.13/Include/internal/pycore_obmalloc.h
   - https://raw.githubusercontent.com/python/cpython/3.13/Objects/listobject.c
   - Mã nguồn gốc xác thực ngưỡng `SMALL_REQUEST_THRESHOLD = 512`, `ALIGNMENT = 16`, `ARENA_BITS = 20` (`1 MiB` trên 64-bit) và công thức mở rộng `list` `((newsize + (newsize >> 3) + 6) & ~3)`.
3. **Python Data Model, Glossary (`iterable`, `iterator`, `generator`) & `sys.getsizeof`**
   - https://docs.python.org/3/reference/datamodel.html
   - https://docs.python.org/3/glossary.html#term-iterator
   - https://docs.python.org/3/library/sys.html#sys.getsizeof
   - Giao ước giao thức `__slots__`, `__iter__`/`__next__`, `.send()`/`.throw()`/`.close()`, và giới hạn đo nông trực tiếp của `sys.getsizeof()`.
4. **Python Standard Library — `gc`, `copy`, `tracemalloc`, `asyncio`, `typing`**
   - https://docs.python.org/3/library/gc.html
   - https://docs.python.org/3/library/copy.html
   - https://docs.python.org/3/library/tracemalloc.html
   - https://docs.python.org/3/library/asyncio.html
   - https://docs.python.org/3/library/typing.html
   - Cơ chế Cyclic GC (`gc.is_tracked`, `gc.get_threshold`), từ điển `memo` của `copy.deepcopy`, đo đỉnh Heap bằng `tracemalloc`, `asyncio.Semaphore` và `ParamSpec`.
5. **What's New in Python 3.13, PEP 683 (Immortal Objects) & PEP 703 (Free-Threaded CPython / Optional GIL)**
   - https://docs.python.org/3/whatsnew/3.13.html
   - https://peps.python.org/pep-0683/
   - https://peps.python.org/pep-0703/
   - Sự thay đổi sang `mimalloc` và biased/deferred reference counting trên bản build free-threaded (`--disable-gil`).
6. **Python Time Complexity (Official Python Wiki)**
   - https://wiki.python.org/moin/TimeComplexity

---

## 2. NumPy & Pandas Official Documentation

7. **NumPy — Copies and Views, `reshape`, `shares_memory`, `may_share_memory` & Broadcasting**
   - https://numpy.org/doc/stable/user/basics.copies.html
   - https://numpy.org/doc/stable/reference/generated/numpy.reshape.html
   - https://numpy.org/doc/stable/reference/generated/numpy.shares_memory.html
   - https://numpy.org/doc/stable/reference/generated/numpy.may_share_memory.html
   - https://numpy.org/doc/stable/user/basics.broadcasting.html
   - https://numpy.org/doc/stable/reference/arrays.ndarray.html
   - Xác thực điều kiện tạo View trên mảng non-contiguous (`copy=False`), sự khác biệt giữa kiểm tra đoạn bao $O(\text{ndim})$ (`may_share_memory`) và bài toán Diophantine chính xác (`shares_memory`, `max_work`).
8. **Pandas — Copy-on-Write (CoW) & Scaling to Large Datasets**
   - https://pandas.pydata.org/docs/user_guide/copy_on_write.html
   - https://pandas.pydata.org/docs/user_guide/scale.html

---

## 3. Pydantic, FastAPI & Docker Official Documentation

9. **Pydantic v2 Official Documentation**
   - https://docs.pydantic.dev/latest/
10. **FastAPI — Concurrency (`async def` vs `def`), Lifespan, `StreamingResponse` & Middleware**
    - https://fastapi.tiangolo.com/async/
    - https://fastapi.tiangolo.com/advanced/events/
    - https://fastapi.tiangolo.com/advanced/custom-response/
    - https://fastapi.tiangolo.com/tutorial/middleware/
11. **Docker — Best Practices for Writing Dockerfiles**
    - https://docs.docker.com/build/building/best-practices/

---

## 4. Sách giáo trình tham khảo bổ trợ

- **Luciano Ramalho**, *Fluent Python* (2nd Edition, O'Reilly) — Data Model, Iterators/Generators, Decorators, `Protocol` và Concurrency.
- **Wes McKinney**, *Python for Data Analysis* (3rd Edition, O'Reilly) — Cấu trúc mảng NumPy và xử lý dữ liệu bảng Pandas.
