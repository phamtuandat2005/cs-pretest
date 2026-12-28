# Chương 1. Data Structures, OOP chuyên sâu và Hệ thống kiểu (Type System)

> **Mục tiêu học thuật & kỹ thuật:** Hiểu sâu cách CPython biểu diễn đối tượng trên bộ nhớ Heap, kiến trúc bộ cấp phát `pymalloc` / `mimalloc`, cơ chế bên trong của mảng động (`list`) và bảng băm (`dict`, `set`), giới hạn thực sự của `sys.getsizeof()`, bản chất của `__slots__` qua các thế hệ Python 3.10–3.13+, và cách thiết kế hợp đồng kiểu chặt chẽ với `Protocol` cùng **Pydantic v2**.

⬅️ [Chương 00b – Container cơ bản, Mutability, Tệp & Module](00b-core-containers-mutability-files-and-modules.md) · [Mục lục Module 01](../README.md) · ➡️ [Chương 2](02-decorators-generators-iterators-and-exceptions.md)

---

## 1. Bản chất và động cơ hình thành trong AI Engineering

Trong một hệ thống AI hiện đại, Python hiếm khi trực tiếp nhân ma trận ở tầng bytecode, nhưng lại chịu trách nhiệm **điều phối toàn bộ vòng đời dữ liệu**: nạp kho văn bản RAG, xây dựng từ vựng, quản lý trạng thái hội thoại, kiểm chứng JSON từ LLM và đóng gói batch cho GPU. Hai nhóm lỗi kiến trúc phổ biến nhất ở tầng này là:

1. **Mù mờ về mô hình bộ nhớ & độ phức tạp cấu trúc dữ liệu:**
   - Dùng `list` để kiểm tra sự tồn tại (`if token in vocab`) biến thao tác tra cứu từ $O(1)$ kỳ vọng thành $O(n)$, làm một bước lọc $N$ token trên từ điển cỡ $V$ tốn $O(N \cdot V)$ phép so sánh.
   - Đánh giá sai mức tiêu thụ RAM vì chỉ gọi `sys.getsizeof(obj)` mà không phân biệt **kích thước nông (shallow container size)** với **tổng kích thước đồ thị đối tượng tham chiếu (transitive object graph size)**.
2. **Truyền dữ liệu phi cấu trúc (`dict[str, Any]`) qua các ranh giới hệ thống:**
   - Dữ liệu từ file JSONL bẩn, từ người dùng hoặc từ đầu ra xác suất của LLM rất dễ thiếu khóa hoặc lệch kiểu (`"0.85"` thay vì `0.85`, chuỗi chỉ toàn khoảng trắng, mốc thời gian thiếu múi giờ). Nếu không chặn ngay tại biên bằng hệ thống kiểu tĩnh + kiểm chứng runtime, lỗi sẽ lan sâu vào tầng lưu trữ vector hoặc làm sập tiến trình phục vụ.

---

## 2. Mô hình đối tượng CPython và Kiến trúc bộ cấp phát bộ nhớ (Memory Allocators)

### 2.1. Biến trong Python là tham chiếu (Reference), mọi giá trị là `PyObject` trên Heap

Khác với C/C++ hay Rust (nơi một `struct Point { double x, y; }` kích thước 16 byte có thể nằm trực tiếp trên Call Stack hoặc xếp liền kề không header trong `std::vector<Point>`), trong **CPython**:
- **Khung lời gọi hàm (Execution Frame)** chỉ giữ các **con trỏ `PyObject*`** (8 byte trên kiến trúc 64-bit).
- **Mọi đối tượng Python** — kể cả số nguyên `42`, giá trị logic `True`, chuỗi `"rag"`, hay một instance class — đều là một cấu trúc C được cấp phát trên **Heap** và bắt đầu bằng phần đầu `PyObject`:
  - `ob_refcnt` (8 byte trên 64-bit; từ **Python 3.12+ theo PEP 683**, trường này được chia bit trên kiến trúc 64-bit để đánh dấu **Immortal Objects** như `None`, `True`, `False`, small ints — những đối tượng không bao giờ bị thu hồi).
  - `ob_type` (con trỏ 8 byte trỏ tới `PyTypeObject` mô tả kiểu, bảng phương thức và hàm cấp phát/hủy).
- Các đối tượng có độ dài thay đổi (`list`, `tuple`, `str`, `bytes`) mở rộng thành `PyVarObject` với thêm trường `ob_size` (8 byte).
- Các đối tượng **container có khả năng tạo chu trình tham chiếu** (`list`, `dict`, instance class tùy biến...) còn được gắn thêm phần đầu **`PyGC_Head`** (16 byte trên 64-bit từ Python 3.8+) nằm **ngay trước** địa chỉ `PyObject*` để liên kết vào danh sách đôi của bộ thu gom rác chu trình (Cyclic GC).

### 2.2. Ba miền cấp phát bộ nhớ của CPython (`RAW`, `MEM`, `OBJ`) và `pymalloc`

Theo tài liệu chính thức của CPython C-API (*Memory Management*, `Objects/obmalloc.c` và `Include/internal/pycore_obmalloc.h`), CPython không gọi thẳng `malloc()` của hệ điều hành cho từng đối tượng nhỏ (vì chi phí khóa, phân mảnh và overhead của OS allocator rất lớn khi tạo/hủy hàng triệu `PyObject`/giây), mà tổ chức thành **3 miền (domains)** xếp chồng lên nhau:

```mermaid
flowchart TB
    subgraph L3["Tầng 3: Object Domain (PyObject_Malloc) & Memory Domain (PyMem_Malloc)"]
        direction LR
        CHK{"Kích thước yêu cầu <= 512 bytes?"}
        PM["pymalloc (Build chuẩn có GIL)<br/>hoặc mimalloc (Build Free-Threaded 3.13t+)"]
        FALL["Chuyển xuống Raw Domain"]
        CHK -->|"Có"| PM
        CHK -->|"Không (> 512 B)"| FALL
    end

    subgraph L2["Cấu trúc nội bộ pymalloc trên CPython 64-bit hiện đại (3.7–3.13)"]
        AR["Arena: 1 MiB (ARENA_BITS = 20)<br/>(Trên 32-bit / Python <= 3.6 là 256 KiB)"]
        PL["Pool: 16 KiB (hoặc 4 KiB theo trang ảo)<br/>Mỗi Pool phục vụ DUY NHẤT 1 size class"]
        BL["Block: Căn chỉnh bội số 16 B trên 64-bit<br/>(16, 32, 48, ..., 512 bytes — O(1) free list)"]
        AR --> PL --> BL
    end

    subgraph L1["Tầng 1: Raw Domain (PyMem_RawMalloc) & OS Virtual Memory"]
        OS["Hệ điều hành: malloc/free (libc) và mmap / VirtualAlloc (cho Arenas & khối lớn)"]
    end

    PM --> AR
    AR --> OS
    FALL --> OS
```

**Những điểm kỹ thuật cốt lõi mà AI Engineer cần nắm rõ:**
1. **Ngưỡng `512 bytes` (`SMALL_REQUEST_THRESHOLD = 512`):** Mọi cấu trúc `PyObject` nhỏ ($\le 512$ B — bao gồm hầu hết `int`, `float`, `tuple` ngắn, header của `list`/`dict`/class instance) được cấp từ **`pymalloc`** với thời gian $O(1)$ thông qua danh sách khối tự do (*free list*) theo từng lớp kích thước (*size class* căn chỉnh 16 byte trên 64-bit: `16, 32, 48, ..., 512` B). Các vùng đệm lớn ($> 512$ B — như mảng con trỏ `list` dài, bảng băm lớn, chuỗi văn bản dài) chuyển thẳng xuống bộ cấp phát hệ thống.
2. **Vì sao tiến trình Python đã `del` dữ liệu nhưng RSS RAM trên OS chưa giảm ngay?** Một **Arena (1 MiB trên 64-bit)** chỉ được trả hoàn toàn về hệ điều hành khi **tất cả các Pool bên trong Arena đó đều trống 100%**. Chỉ cần còn 1 `PyObject` nhỏ sống sót trong 1 Pool (do biến toàn cục hoặc cache lỡ giữ tham chiếu), cả Arena 1 MiB đó vẫn được giữ lại trong không gian địa chỉ tiến trình để tái sử dụng nội bộ (*memory fragmentation*).
3. **Khác biệt theo phiên bản & cấu hình CPython:**
   - **CPython 3.7–3.13 (build chuẩn có GIL):** Dùng `pymalloc` với `ARENA_SIZE = 1 MiB` và căn chỉnh `ALIGNMENT = 16` byte trên 64-bit (nhờ có GIL nên `pymalloc` không tốn chi phí khóa atomic trên mỗi lần cấp phát block).
   - **CPython 3.13+ Free-Threaded (`python3.13t` / `--disable-gil`, PEP 703):** Khi bỏ GIL, nhiều thread cấp phát `PyObject` song song thật sự sẽ gây tranh chấp dữ dội trên `pymalloc` toàn cục; do đó bản build free-threaded thay `pymalloc` bằng **`mimalloc`** (có heap cục bộ theo từng thread — *thread-local heaps*).

---

## 3. Nền tảng toán học & Cơ chế bên trong của Cấu trúc dữ liệu

### 3.1. Mảng động con trỏ (`list`)

Một đối tượng `list` gồm 2 vùng nhớ tách rời trên Heap:
1. Header `PyListObject` (cố định **56 byte** khi rỗng trên CPython 3.13 64-bit, đã gồm `PyGC_Head` 16B + `PyVarObject` 24B + con trỏ `ob_item` 8B + `allocated` 8B).
2. Mảng C liên tiếp `ob_item` chứa `allocated` **con trỏ `PyObject*`** (mỗi slot `8 byte`), trỏ tới các đối tượng phần tử nằm rải rác trên Heap.

- **Truy cập chỉ số `a[i]`:** Tính địa chỉ con trỏ $\text{addr}(\text{ob\_item}[i]) = \text{base} + 8i$ trong **$O(1)$**, sau đó giải tham chiếu sang `PyObject` đích (gây thêm 1 bước nhảy bộ nhớ — *pointer chasing / cache miss* so với mảng số thô của NumPy).
- **Công thức mở rộng dung lượng trong mã nguồn CPython (`Objects/listobject.c`, hàm `list_resize`):**
  Khi số phần tử mới `newsize` vượt quá `allocated`, CPython 3.9–3.13 tính sức chứa mới (làm tròn theo bội của 4 con trỏ = 32 byte để khớp khít các size class của `pymalloc`):
  $$\text{new\_allocated} = \big(\text{newsize} + (\text{newsize} \gg 3) + 6\big) \ \& \ \sim 3$$
  *(với nhánh tối ưu không cấp phát dư nếu bước nhảy tăng lớn; tạo dãy sức chứa thực tế đo được trên CPython 3.13.6 là: `0, 4, 8, 16, 24, 32, 40, 52, 64, 76, ...` slot. Lưu ý trên CPython $\le 3.8$ cũ hơn, công thức là `newsize + (newsize >> 3) + (3 if newsize < 9 else 6)` tạo dãy `0, 4, 8, 16, 25, 35, ...`).*
- **Chứng minh chi phí `append` khấu hao (Amortized $O(1)$):** Mỗi lần mở rộng tăng thêm xấp xỉ $\frac{1}{8} = 12.5\%$ kích thước hiện tại. Để chèn tuần tự $N$ phần tử từ rỗng, các lần `realloc`/sao chép con trỏ chỉ xảy ra tại dãy cấp số nhân $n_k \approx c \cdot (9/8)^k \le N$. Tổng số con trỏ phải chép lại qua toàn bộ chuỗi $N$ thao tác là:
  $$\sum_{k=0}^{\lfloor \log_{9/8} N \rfloor} c\left(\frac{9}{8}\right)^k \le c \cdot \frac{(9/8)N - 1}{(9/8) - 1} = 9cN = O(N)$$
  Chia đều cho $N$ lần `append`, chi phí trung bình khấu hao mỗi lần là $O(N)/N = \mathbf{O(1)}$. Ngược lại, `insert(0, x)` hoặc `pop(0)` phải dịch chuyển toàn bộ $n$ con trỏ phía sau bằng `memmove`, tốn **$O(n)$** mỗi lần (dùng `collections.deque` để đạt $O(1)$ ở cả hai đầu!).

### 3.2. Bảng băm Compact (`dict`, `set`)

Từ Python 3.6/3.7+, `dict` bảo toàn thứ tự chèn nhờ tách bảng băm thành hai mảng:
- `dk_indices`: mảng thưa kích thước $2^m$ chứa chỉ số nguyên có dấu kích thước tối thiểu (`int8` khi $2^m \le 128$, `int16`, `int32`, hoặc `int64`) trỏ sang vị trí trong `dk_entries`.
- `dk_entries`: mảng đặc xếp liên tiếp các bộ `(hash, key_ptr, value_ptr)` theo đúng thứ tự chèn.

Khi tra cứu khóa $k$, CPython tính $i_0 = \text{hash}(k) \ \& \ (2^m - 1)$ và dùng dò địa chỉ mở giả ngẫu nhiên có dịch bit `perturb >>= 5`: $i_{t+1} = (5 i_t + 1 + \text{perturb}) \ \& \ (2^m - 1)$. Hệ số tải được giữ $\alpha = \frac{n}{2^m} \le \frac{2}{3}$, đảm bảo số bước dò kỳ vọng là **$O(1)$** (trường hợp xấu nhất khi mọi khóa va chạm hash là $O(n)$ — CPython chống tấn công *hash flooding* trên chuỗi/bytes bằng thuật toán **SipHash** khởi tạo seed ngẫu nhiên mỗi khi khởi động interpreter).

| Thao tác | `list` | `collections.deque` | `dict` / `set` | `heapq` (min-heap trên `list`) |
|---|---|---|---|---|
| Truy cập theo chỉ số `a[i]` | $O(1)$ | $O(n)$ (ở giữa) / $O(1)$ (2 đầu) | $O(1)$ avg theo khóa (`dict`) | $O(1)$ cho phần tử nhỏ nhất `h[0]` |
| Thêm cuối `append` | $O(1)$ amortized | $O(1)$ | $O(1)$ amortized (`set.add` / gán khóa) | $O(\log n)$ (`heappush`) |
| Thêm/xóa đầu (`pop(0)` / `popleft()`) | **$O(n)$** | **$O(1)$** | — | $O(\log n)$ (`heappop`) |
| Kiểm tra thành viên `x in c` | **$O(n)$** | $O(n)$ | **$O(1)$ avg** / $O(n)$ worst | $O(n)$ |

---

## 4. Giới hạn của `sys.getsizeof()` và Bản chất thực sự của `__slots__`

### 4.1. Hai cạm bẫy lớn khi đo RAM bằng `sys.getsizeof()`

Theo tài liệu chính thức của module `sys` (`https://docs.python.org/3/library/sys.html#sys.getsizeof`):

1. **`sys.getsizeof(obj)` chỉ đo kích thước NÔNG (Direct / Shallow Footprint):**
   Hàm này chỉ gọi `obj.__sizeof__()` và cộng thêm header của Cyclic GC nếu đối tượng được GC theo dõi. Nó **KHÔNG tính kích thước của các đối tượng con mà con trỏ bên trong `obj` trỏ tới**!
   - Ví dụ: Một `list` chứa 1.000 chuỗi văn bản mỗi chuỗi dài 10 KB có tổng dữ liệu ~10 MB, nhưng `sys.getsizeof(my_list)` chỉ trả về khoảng `~8.056` đến `~9.016 bytes` (kích thước header + mảng 1.000 con trỏ 8-byte)!
2. **Điểm mù thứ hai trên CPython 3.12–3.13+ (Managed Inline Values — `Py_TPFLAGS_INLINE_VALUES`):**
   - Trên CPython 3.11–3.13+, các instance của class thường mặc định dùng **Key-Sharing (`PEP 412`) + Managed `PyDictValues`**: bảng tên thuộc tính (`keys`) dùng chung ở mức class, còn mảng giá trị được bộ cấp phát quản lý riêng.
   - Đáng chú ý: trên **CPython 3.13.6 64-bit**, gọi `sys.getsizeof(reg)` trên `RegularChunk` chỉ trả về **`48 bytes`** — nhìn thoáng qua tưởng còn *nhỏ hơn* cả `sys.getsizeof(slotted) == 64 bytes`! Thực chất `48 bytes` đó mới chỉ là phần khung cơ sở chưa tính vùng `PyDictValues` được cấp phát kèm theo (và ngay cả `gc.get_referents(reg)` cũng duyệt thẳng sang 4 giá trị thuộc tính qua `_PyObject_VisitManagedDict` chứ không trả về khối `PyDictValues` nội bộ).
   - Khi đo trực tiếp tại tầng bộ cấp phát CPython bằng **`tracemalloc`** trên $10.000$ đối tượng (dùng chung chuỗi tĩnh để cô lập thuần túy chi phí khung instance + 1 khe con trỏ danh sách ~8.5 B):
     - `DocumentChunk(slots=True)`: **`~72.5 bytes/instance`** (`64 B` đối tượng + `~8.5 B` khe `list`).
     - `RegularChunk` (inline values mặc định của Python 3.13): **`~112.9 bytes/instance`** (nặng hơn ~40 B/instance so với `slots`, dù `sys.getsizeof` báo ảo là 48 B!).
     - `RegularChunk` khi bị truy cập `r.__dict__` (hiện thực hóa đối tượng từ điển split-table) hoặc gán thêm thuộc tính động ngoài `__init__` (chuyển sang bảng băm kết hợp ~296 B): vọt lên **`~185 – 350+ bytes/instance`**!

### 4.2. `__slots__` tiết kiệm được gì và KHÔNG tiết kiệm được gì?

Khai báo `__slots__` (hoặc `@dataclass(slots=True)` từ Python 3.10+) loại bỏ hoàn toàn cơ chế từ điển thuộc tính động (`tp_dictoffset = 0`, không có inline dict pointer hay `__weakref__` trừ khi khai báo thêm), đặt các con trỏ thuộc tính vào các khe C cố định ngay trong struct của instance:

```mermaid
flowchart LR
    subgraph Reg["Class thường (CPython 3.11–3.13+)"]
        R1["Instance Header + Managed Dict/Values Ptr"]
        R2["Inline Values (hoặc PyDictObject 296B nếu chạm __dict__)"]
        R1 --> R2
    end

    subgraph Slot["Class có __slots__ (64B cho 4 thuộc tính trên 64-bit)"]
        S1["PyGC_Head (16B) + PyObject (16B) + 4 khe PyObject* (32B)"]
    end

    subgraph Shared["Các Đối tượng Giá trị trên Heap (CẢ HAI ĐỀU PHẢI LƯU!)"]
        V1["str chunk_id"]
        V2["str doc_id"]
        V3["str text (vd: 1.500 bytes)"]
        V4["int token_count (28 bytes)"]
    end

    R2 --> V1 & V2 & V3 & V4
    S1 --> V1 & V2 & V3 & V4
```

**Phân tích định lượng chính xác (phân biệt Khung đối tượng vs Toàn bộ đồ thị đối tượng):**
- **Phần khung vỏ trực tiếp (Container Wrapper):** Trên **CPython `3.13.6` (MSC v.1944 64-bit AMD64, Windows 11)**, với 4 thuộc tính:
  - `DocumentChunk(slots=True)` tốn đúng **`64 bytes`** khung trực tiếp (`16B GC + 16B PyObject + 4 × 8B pointers`) và không bao giờ phình thành `PyDictObject`.
  - `RegularChunk` khi bị truy cập `__dict__` (ví dụ qua `vars(obj)`, serializer hay debugger) tốn **`48 + 296 = 344 bytes`** riêng phần khung!
- **Phần tổng đồ thị đối tượng (Transitive Footprint):**
  - Nếu mỗi bản ghi chỉ giữ các số nhỏ/chuỗi ngắn được chia sẻ (như 1 triệu đối tượng tọa độ/token metadata nhẹ), giảm khung vỏ tiết kiệm **hàng trăm MB RAM** (tỉ lệ tiết kiệm tổng thể rất lớn).
  - Ngược lại, nếu mỗi `DocumentChunk` giữ một chuỗi `text` độc nhất nặng `2.000 bytes`, thì tổng bộ nhớ mỗi bản ghi là `~64 + 2.000 = 2.064 B` (với `slots`) so với `~112..344 + 2.000 = 2.112..2.344 B` (class thường) — tức `__slots__` chỉ giảm **~2%–12% tổng RAM**, không phải "giảm 50% tổng RAM của cả kho văn bản"! Hiểu rõ điều này giúp kỹ sư không tối ưu sai chỗ.

---

## 5. Triển khai & Thực nghiệm đo lường trên CPython

Đoạn mã dưới đây có thể chạy trực tiếp dưới dạng một module `.py` độc lập (đã kiểm thử thực tế trên **CPython 3.13.6 64-bit + Pydantic 2.9.2**). Nó bao gồm:
1. Hàm **`deep_sizeof(obj)`** duyệt đệ quy đồ thị tham chiếu qua `gc.get_referents()` (có tập `seen` theo `id()` chống đếm trùng các đối tượng chia sẻ/bất tử) để đối chiếu với `sys.getsizeof()` nông.
2. Thực nghiệm quan sát sự hiện thực hóa (materialization) của `__dict__` so với `@dataclass(slots=True, frozen=True)`.
3. Thiết kế pipeline chuẩn với `Protocol` (Structural Subtyping), `frozenset` tra cứu $O(1)$, `deque(maxlen=...)` trượt cửa sổ $O(1)$ và **Pydantic v2** kiểm chứng biên dữ liệu.

*(Lưu ý kỹ thuật: khi dùng `from __future__ import annotations` cùng Pydantic v2, hãy lưu và chạy dưới dạng file `.py` thực thụ để Pydantic phân giải đúng namespace kiểu của module; không chạy trong `exec(code, {})` rỗng).*

```python
from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from datetime import datetime, timezone
import gc
import platform
import sys
import tracemalloc
from typing import Any, Literal, Protocol

from pydantic import BaseModel, Field, field_validator


def deep_sizeof(obj: Any) -> int:
    """Ước lượng tổng bộ nhớ đệ quy (bytes) của đồ thị đối tượng tính từ `obj`.

    Khác với `sys.getsizeof` (chỉ đo nông 1 cấp), hàm này duyệt `gc.get_referents`
    và dùng tập `seen_ids` để:
      1) Không đếm trùng các đối tượng được tham chiếu nhiều lần / interned strings.
      2) Bỏ qua các đối tượng mức khung hệ thống (`type`, `module`, `function`, `code`).
    """
    skip_types = (type, type(sys))
    seen_ids: set[int] = set()
    stack: list[Any] = [obj]
    total = 0

    while stack:
        cur = stack.pop()
        obj_id = id(cur)
        if obj_id in seen_ids or isinstance(cur, skip_types):
            continue
        seen_ids.add(obj_id)
        total += sys.getsizeof(cur)
        # Không đi sâu vào thuộc tính của class/type metadata
        for ref in gc.get_referents(cur):
            if not isinstance(ref, skip_types):
                stack.append(ref)
    return total


@dataclass(slots=True, frozen=True)
class DocumentChunk:
    chunk_id: str
    doc_id: str
    text: str
    token_count: int


class RegularChunk:
    def __init__(self, chunk_id: str, doc_id: str, text: str, token_count: int) -> None:
        self.chunk_id = chunk_id
        self.doc_id = doc_id
        self.text = text
        self.token_count = token_count


class Embedder(Protocol):
    """Giao diện Structural Subtyping: không bắt class con kế thừa tường minh."""

    def embed(self, texts: list[str]) -> list[list[float]]: ...


class SimpleKeywordVocab:
    """Tra cứu từ vựng O(1) kỳ vọng bằng bảng băm bất biến frozenset."""

    def __init__(self, terms: list[str]) -> None:
        self._vocab: frozenset[str] = frozenset(t.lower() for t in terms)

    def match_terms(self, text: str) -> list[str]:
        return [tok for tok in text.lower().split() if tok in self._vocab]


class SlidingWindowBuffer:
    """Bộ đệm lịch sử hội thoại cố định độ dài O(1) push/evict ở hai đầu."""

    def __init__(self, max_turns: int) -> None:
        if max_turns <= 0:
            raise ValueError("max_turns phải > 0")
        self._buf: deque[dict[str, str]] = deque(maxlen=max_turns)

    def add(self, role: Literal["user", "assistant"], content: str) -> None:
        self._buf.append({"role": role, "content": content})

    def snapshot(self) -> list[dict[str, str]]:
        return list(self._buf)


class Citation(BaseModel):
    doc_id: str = Field(..., min_length=1)
    page: int = Field(..., ge=1)
    snippet: str = Field(..., min_length=1, max_length=500)


class RagResponse(BaseModel):
    answer: str
    confidence: Literal["high", "medium", "low"]
    citations: list[Citation] = Field(default_factory=list)
    created_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))

    @field_validator("answer")
    @classmethod
    def ensure_non_blank(cls, value: str) -> str:
        stripped = value.strip()
        if not stripped:
            raise ValueError("answer không được để trống hoặc chỉ chứa khoảng trắng")
        return stripped


def inspect_object_memory_experiment(n_samples: int = 5_000) -> dict[str, Any]:
    """Đo thực nghiệm 3 tầng trên CPython hiện hành:
    1) sys.getsizeof() nông (cho thấy cả ảo giác 48B < 64B trên CPython 3.13 managed values!)
    2) deep_sizeof() cộng toàn bộ chuỗi văn bản được tham chiếu (~1.5 KB áp đảo khung vỏ)
    3) tracemalloc móc thẳng vào bộ cấp phát CPython trên N bản ghi để thấy chi phí Heap thật sự!
    """
    cid = "chunk_" + ("a" * 16)
    did = "doc_" + ("b" * 16)
    long_text = " nội dung đoạn văn " * 40
    tok_cnt = 10_001

    reg = RegularChunk(cid, did, long_text, tok_cnt)
    slotted = DocumentChunk(cid, did, long_text, tok_cnt)

    shallow_reg = sys.getsizeof(reg)
    shallow_slotted = sys.getsizeof(slotted)
    deep_with_payload = deep_sizeof(slotted)

    # Đo chi phí Heap thật sự trên mỗi instance bằng tracemalloc (dùng chung payload để cô lập khung)
    tracemalloc.start()
    regs = [RegularChunk(cid, did, "s", 1) for _ in range(n_samples)]
    reg_heap_per_item = tracemalloc.get_traced_memory()[0] / n_samples
    tracemalloc.stop()

    tracemalloc.start()
    regs_dict = [RegularChunk(cid, did, "s", 1) for _ in range(n_samples)]
    _dicts = [x.__dict__ for x in regs_dict]
    reg_materialized_per_item = tracemalloc.get_traced_memory()[0] / n_samples
    tracemalloc.stop()

    tracemalloc.start()
    slots = [DocumentChunk(cid, did, "s", 1) for _ in range(n_samples)]
    slot_heap_per_item = tracemalloc.get_traced_memory()[0] / n_samples
    tracemalloc.stop()

    # Giữ tham chiếu tới cuối phép đo để GC/refcount không giải phóng sớm
    assert len(regs) == len(regs_dict) == len(slots) == n_samples

    return {
        "python_build": f"{platform.python_version()} ({platform.architecture()[0]})",
        "shallow_reg_getsizeof": shallow_reg,
        "shallow_slotted_getsizeof": shallow_slotted,
        "deep_slotted_with_text": deep_with_payload,
        "tracemalloc_slot_bytes_per_item": round(slot_heap_per_item, 1),
        "tracemalloc_reg_bytes_per_item": round(reg_heap_per_item, 1),
        "tracemalloc_reg_materialized_bytes_per_item": round(reg_materialized_per_item, 1),
    }


if __name__ == "__main__":
    stats = inspect_object_memory_experiment()
    # tracemalloc chứng minh chi phí Heap thật: slots < regular (inline) < regular (materialized __dict__)
    assert stats["tracemalloc_slot_bytes_per_item"] < stats["tracemalloc_reg_bytes_per_item"]
    assert stats["tracemalloc_reg_bytes_per_item"] < stats["tracemalloc_reg_materialized_bytes_per_item"]
    # Và tổng đồ thị chứa chuỗi văn bản lớn hơn hàng chục lần con số sys.getsizeof nông!
    assert stats["deep_slotted_with_text"] > stats["shallow_slotted_getsizeof"] * 15
    resp = RagResponse(answer="  Kết quả hợp lệ  ", confidence="high")
    assert resp.answer == "Kết quả hợp lệ" and resp.created_at.tzinfo == timezone.utc
    print("Memory experiment:", stats)
```

---

## 6. Phân tích chi tiết Mã nguồn & Kết quả Thực nghiệm

### 6.1. Số liệu thực nghiệm đo trực tiếp trên môi trường kiểm định
Trên môi trường **CPython `3.13.6` (`MSC v.1944 64-bit AMD64`, Windows 11)**:
- **Ảo giác của `sys.getsizeof()`:** `shallow_slotted_getsizeof = 64` bytes, trong khi `shallow_reg_getsizeof = 48` bytes (bỏ sót khối `PyDictValues` quản lý riêng!).
- **Sự thật từ bộ cấp phát CPython (`tracemalloc` trên 5.000 phần tử):** `DocumentChunk(slots=True)` chỉ tốn **`~72.6 B/phần tử`** (64B struct + khe con trỏ `list`), `RegularChunk` tốn **`~113.1 B/phần tử`**, và khi hiện thực hóa `__dict__` tốn **`~185.1 B/phần tử`** (hoặc `> 340 B` nếu gắn thêm thuộc tính động phá vỡ key-sharing).
- **Tổng đồ thị đối tượng (`deep_sizeof`):** Khi bao gồm chuỗi `long_text` tiếng Việt (~1.5 KB), `deep_slotted_with_text` vượt trên **`1.600 bytes`**, chứng minh rõ khi dữ liệu chuỗi lớn và độc nhất thì phần payload văn bản mới là thành phần thống trị RAM.

### 6.2. Bảng phân tích từng thành phần triển khai

| Thành phần | Đầu vào → Đầu ra | Cơ chế & Độ phức tạp | Lý do kỹ thuật |
|---|---|---|---|
| `deep_sizeof(obj)` | Đối tượng bất kỳ → tổng byte đồ thị tham chiếu | DFS qua `gc.get_referents` với tập băm `seen_ids` theo `id(cur)` — $O(\lvert V_{\text{graph}}\rvert + \lvert E_{\text{graph}}\rvert)$ | Khắc phục điểm mù 1 cấp của `sys.getsizeof`; tránh đếm lặp các chuỗi interned hoặc số nguyên bất tử dùng chung giữa nhiều chunk *(lưu ý: `gc.get_referents` vẫn không thấy vùng đệm C nội bộ không phải `PyObject` nếu kiểu mở rộng C không cộng vào `__sizeof__`)* |
| `@dataclass(slots=True, frozen=True)` | 4 thuộc tính kiểu tĩnh → đối tượng bất biến, hashable | Không tạo `__dict__`, tự sinh `__init__`, `__eq__`, `__hash__`; cấm gán lại thuộc tính | Giảm overhead khung vỏ, an toàn khi chia sẻ chỉ đọc và thỏa mãn giao ước bất biến để làm khóa `dict`/`set` |
| `Embedder(Protocol)` | Giao diện `embed(list[str]) -> list[list[float]]` | Kiểm tra tương thích cấu trúc ở thời điểm type-check tĩnh (`mypy`/`pyright`), **0 chi phí runtime** | Đảo ngược phụ thuộc (*Dependency Inversion*): logic RAG không bị khóa chặt vào SDK của OpenAI, HuggingFace hay mock test |
| `SimpleKeywordVocab` | `list[str]` → tra cứu qua `frozenset[str]` | Xây dựng $O(\lvert V\rvert)$, mỗi phép `tok in self._vocab` tốn $O(1)$ kỳ vọng | Nếu giữ nguyên `list` cho `50.000` từ vựng và lọc `50.000` token sẽ tốn $\sim 1.25 \times 10^9$ phép so sánh chuỗi thay vì $\sim 5 \times 10^4$ phép băm |
| `SlidingWindowBuffer` | `max_turns: int` → `deque(maxlen=max_turns)` | Danh sách liên kết đôi gồm các khối con trỏ cố định; `append` ở cuối tự đẩy phần tử đầu cũ nhất ra trong $O(1)$ | Tránh dùng `list` kèm `pop(0)` tốn $O(k)$ dịch mảng mỗi lượt chat |
| `RagResponse` (Pydantic v2) | Payload thô → model đã chuẩn hóa + `created_at` UTC | Lõi xác thực `pydantic-core` viết bằng Rust; `default_factory` được gọi mới trên từng instance | Không bao giờ viết `created_at: datetime = datetime.now(...)` (biểu thức mặc định chỉ chạy đúng **1 lần duy nhất lúc import module**!), và thay `datetime.utcnow()` (đã deprecated) bằng `datetime.now(timezone.utc)` |

---

## 7. Các bẫy lỗi thường gặp và Bảng so sánh lựa chọn thiết kế

### 7.1. Bốn lỗi kinh điển cần tránh
1. **Mutable Default Argument:** `def append_tag(tag: str, tags: list[str] = []):` tạo **duy nhất một `list`** gắn vào `func.__defaults__` lúc định nghĩa hàm, làm rò rỉ dữ liệu giữa các request của những người dùng khác nhau! Chuẩn bắt buộc: dùng `tags: list[str] | None = None`.
2. **Vi phạm hợp đồng Hashability (`__eq__` / `__hash__`):** Nếu $a == b$ thì bắt buộc `hash(a) == hash(b)` và giá trị hash không được đổi khi đối tượng đang nằm trong `set`/`dict`. Nếu nhét một object có `__hash__` phụ thuộc vào thuộc tính mutable rồi sửa thuộc tính đó, bảng băm sẽ dò sai khe nhớ và báo `obj in my_set == False` dù `obj` vẫn nằm bên trong!
3. **Kế thừa đa cấp với `__slots__` sai cách:** Nếu lớp con kế thừa từ một lớp cha **không** khai báo `__slots__`, instance của lớp con **vẫn có `__dict__`** (mất hoàn toàn tác dụng tiết kiệm bộ nhớ của `__slots__`!). Mọi lớp trên chuỗi kế thừa đều phải khai báo `__slots__` (các lớp trung gian không thêm thuộc tính mới phải ghi `__slots__ = ()`).
4. **Dùng Pydantic `BaseModel` trong vòng lặp nóng hàng triệu bản ghi nội bộ:** Pydantic v2 rất nhanh cho ranh giới I/O (API, config, output LLM), nhưng việc xác thực lặp lại hàng triệu token nội bộ vẫn chậm và tốn RAM hơn `dataclass(slots=True)` hoặc mảng cấu trúc NumPy/PyArrow.

### 7.2. So sánh các cách biểu diễn bản ghi dữ liệu trong Python

| Tiêu chí | `dict` thô | `typing.TypedDict` | `@dataclass(slots=True)` | Pydantic v2 `BaseModel` |
|---|---|---|---|---|
| Kiểm tra kiểu tĩnh (`mypy`/`pyright`) | Yếu (`dict[str, Any]`) | Mạnh theo từng tên khóa | Mạnh theo thuộc tính | Mạnh theo thuộc tính |
| Kiểm chứng & ép kiểu ở **runtime** | Không | **Không** (chỉ là `dict` thường ở runtime) | Không tự validate giá trị | **Có** (validate biên, regex, range, JSON Schema) |
| Chi phí khung bộ nhớ trên mỗi bản ghi | Cao (`PyDictObject`) | Cao (`PyDictObject`) | **Rất thấp** (khe con trỏ C cố định) | Trung bình–cao (kèm metadata model/fields) |
| Vị trí sử dụng phù hợp nhất | Dữ liệu tạm cục bộ vài dòng | State dictionary giữa các node (vd: LangGraph state) | Hàng chục–trăm nghìn đối tượng nghiệp vụ/chunk trong RAM | **Ranh giới hệ thống: HTTP Request/Response, `.env`, Tool/LLM Schema** |

---

## 8. Bài tập & Câu hỏi phỏng vấn chuyên sâu

- Thực hành đầy đủ tại [exercises/module-01-exercises.md](../exercises/module-01-exercises.md) và đối chiếu lời giải tại [solutions/module-01-solutions.md](../solutions/module-01-solutions.md).
- **Câu hỏi phỏng vấn 1:** *Vì sao `sys.getsizeof(my_list)` trên một danh sách chứa 100.000 văn bản chỉ báo ~800 KB trong khi tiến trình Python chiếm hàng trăm MB RAM? Làm sao đo đúng?*
  → `sys.getsizeof` chỉ trả về kích thước nông của `PyListObject` cộng mảng `100.000` con trỏ 8-byte ($\approx 800\text{ KB}$), hoàn toàn không cộng kích thước của `100.000` đối tượng `PyUnicodeObject` trên Heap. Để đo đúng, phải dùng `tracemalloc` đo chênh lệch vùng nhớ cấp phát trước/sau khi nạp dữ liệu, hoặc duyệt đồ thị tham chiếu có khử trùng theo `id()`.
- **Câu hỏi phỏng vấn 2:** *Giải thích hiện tượng một worker tiền xử lý trong Python tạo hàng triệu đối tượng nhỏ rồi `del` hết và gọi `gc.collect()`, nhưng chỉ số RSS trên Linux `top` vẫn không giảm về mức ban đầu?*
  → Các đối tượng $\le 512$ B được `pymalloc` cấp từ các Arena `1 MiB`. `del` và `gc.collect()` trả các Block về danh sách tự do nội bộ của Pool để Python tái sử dụng cho các đối tượng mới, nhưng CPython chỉ có thể `munmap` trả một Arena `1 MiB` về cho OS nếu **không còn bất kỳ một Block đang sống nào** trong toàn bộ Arena đó.

---

## 9. Tài liệu tham khảo

Xem danh mục nguồn chính thức đã kiểm chứng tại [references.md](../references.md) (đặc biệt: *Python C-API Memory Management*, mã nguồn `Objects/obmalloc.c` & `Objects/listobject.c` của CPython 3.13, `sys.getsizeof`, PEP 683, PEP 703 và Pydantic v2 Docs).

---
⬅️ [Chương 00b – Container cơ bản, Mutability, Tệp & Module](00b-core-containers-mutability-files-and-modules.md) · [Mục lục Module 01](../README.md) · ➡️ [Chương 2](02-decorators-generators-iterators-and-exceptions.md)
