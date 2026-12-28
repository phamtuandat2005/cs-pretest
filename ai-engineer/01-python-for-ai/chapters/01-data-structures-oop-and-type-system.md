# Chương 1. Data Structures, OOP chuyên sâu và Hệ thống kiểu (Type System)

> **Tóm tắt chương:** Tại sao cùng một tác vụ tiền xử lý dữ liệu AI, một cách cài đặt có thể chạy chỉ vài trăm mili-giây còn cách cài đặt ngây thơ mất hàng chục giây hoặc tràn RAM? *(Minh họa bậc độ lớn — thời gian/RAM cụ thể phụ thuộc phần cứng, kích thước dữ liệu và phiên bản Python.)* Câu trả lời nằm ở cấu trúc bộ nhớ của các kiểu dữ liệu Python, thiết kế đối tượng (OOP) và kỷ luật kiểm soát kiểu dữ liệu.

⬅️ [Mục lục Module 01](../README.md) · ➡️ [Chương 2](02-decorators-generators-iterators-and-exceptions.md)

---

## 1. Bản chất và động cơ hình thành

Trong các hệ thống AI thực tế, Python đóng vai trò ngôn ngữ điều phối dữ liệu, định nghĩa mô hình và giao tiếp mạng. Hai nguyên nhân phổ biến nhất khiến code AI chậm và dễ sập là:

1. **Chọn sai cấu trúc dữ liệu:** Dùng `list` để kiểm tra phần tử thuộc tập từ vựng (`if token in vocab`) biến phép tra cứu từ $O(1)$ thành $O(n)$. Trên một triệu token, chi phí tăng lên $O(n^2)$ — từ vài mili-giây biến thành nhiều giờ.
2. **Dữ liệu không có hợp đồng kiểu (contract):** Truyền `dict` tự do giữa các bước ingestion, retrieval và LLM API khiến chỉ một trường bị thiếu hoặc sai kiểu (`"12"` thay vì `12`) làm sập cả dịch vụ ở runtime.

Do đó, nắm vững cấu trúc dữ liệu chuẩn, OOP hiện đại (`dataclass`, `__slots__`, `Protocol`) và **Type Hints + Pydantic v2** là điều kiện bắt buộc trước khi bước vào NumPy, PyTorch hay RAG/Agents.

---

## 2. Nền tảng toán học và độ phức tạp thuật toán

Hiệu năng cấu trúc dữ liệu được phân tích thông qua độ phức tạp thời gian/không gian tiệm cận (Big-O):

- **Mảng động (`list`):** Truy cập chỉ số $i$ tốn $O(1)$ nhờ địa chỉ phần tử được tính trực tiếp:
  $$\text{addr}(a[i]) = \text{base} + i \cdot p$$
  trong đó $p = 8$ byte trên kiến trúc 64-bit (vì `list` lưu **con trỏ tới `PyObject`**, không lưu trực tiếp giá trị số). Khi cần mở rộng lên kích thước yêu cầu mới $\text{newsize}$, mã nguồn CPython (`Objects/listobject.c`) cấp phát theo công thức:
  $$\text{new\_allocated} = \text{newsize} + (\text{newsize} \gg 3) + \begin{cases} 3 & \text{nếu } \text{newsize} < 9 \\ 6 & \text{nếu } \text{newsize} \ge 9 \end{cases}$$
  (rồi làm tròn nhẹ để tối ưu cấp phát; công thức phụ thuộc **`newsize`**, không phải dung lượng cũ $C$). Nhờ tăng theo tỉ lệ ~12.5% kích thước, chi phí `append` **trung bình khấu hao (amortized)** vẫn là $O(1)$.
- **Bảng băm (`dict`, `set`):** Ánh xạ khóa $k$ sang chỉ số khe nhớ bằng hàm băm:
  $$\text{slot}(k) = h(k) \bmod 2^m$$
  Với hệ số tải (load factor) $\alpha = \frac{n}{2^m} \le \frac{2}{3}$, xác suất đụng độ nhỏ và thời gian tra cứu kỳ vọng là $O(1)$. Khi $\alpha > \frac{2}{3}$, bảng băm mở rộng kích thước gấp đôi (hoặc hơn), chi phí chèn khấu hao vẫn là $O(1)$.
- **Phép so sánh độ phức tạp cốt lõi:**

| Thao tác | `list` | `collections.deque` | `dict` / `set` | `heapq` (min-heap trên `list`) |
|---|---|---|---|---|
| Truy cập theo chỉ số `a[i]` | $O(1)$ | $O(n)$ | $O(1)$ theo khóa | $O(1)$ cho min (`h[0]`) |
| Thêm cuối `append` | $O(1)$ amortized | $O(1)$ | $O(1)$ amortized | $O(\log n)$ (`heappush`) |
| Thêm/xóa đầu `pop(0)` | **$O(n)$** (dịch con trỏ) | **$O(1)$** | — | $O(\log n)$ (`heappop`) |
| Kiểm tra `x in c` | **$O(n)$** | $O(n)$ | **$O(1)$ avg** / $O(n)$ worst | $O(n)$ |
| Bộ nhớ phụ | Thấp | Trung bình (linked blocks) | Cao (compact hash + indices) | Không đáng kể |

---

## 3. Cơ chế hoạt động bên trong (CPython)

### 3.1. `list` không chứa dữ liệu thô — nó chứa mảng con trỏ

Trong CPython, mỗi đối tượng Python đều có header (`PyObject`: bộ đếm tham chiếu `ob_refcnt` và con trỏ kiểu `ob_type`). Một `list` gồm 3 số nguyên `[10, 20, 30]` thực chất là:
1. Một object `PyListObject` chứa độ dài `ob_size=3`, sức chứa `allocated`, và con trỏ `ob_item`.
2. Một mảng liên tiếp các con trỏ 8 byte `ob_item[0..2]` trỏ đến 3 object `PyLongObject` nằm rải rác trên Heap.

Đó là lý do `list` Python linh hoạt (chứa lẫn `int`, `str`, `dict`) nhưng kém hiệu quả cache và tốn bộ nhớ hơn `np.ndarray` rất nhiều (xem Chương 4).

```mermaid
flowchart LR
    subgraph Stack["Call Stack Frame"]
        V1["Biến cục bộ nums"]
        V2["Biến reg (class thường)"]
        V3["Biến slot_obj (__slots__)"]
    end

    subgraph Heap["CPython Private Heap"]
        L["PyListObject (ob_size=3, allocated=4)"]
        ARR["Mảng con trỏ ob_item: ptr0 | ptr1 | ptr2"]
        I0["PyLongObject 10 (28B, rải rác)"]
        I1["PyLongObject 20 (28B, rải rác)"]
        I2["PyLongObject 30 (28B, rải rác)"]

        RC["RegularChunk header + __dict__ ptr (344B tổng khung)"]
        DCT["PyDictObject (bảng băm lưu tên & con trỏ field)"]
        SC["DocumentChunk slots=True (64B khung cố định 4 con trỏ)"]
    end

    V1 --> L --> ARR
    ARR --> I0
    ARR --> I1
    ARR --> I2
    V2 --> RC --> DCT
    V3 --> SC
```

### 3.2. Compact `dict` (từ Python 3.7+)

Từ Python 3.7+, `dict` **đảm bảo giữ nguyên thứ tự chèn** nhờ tách làm hai mảng:
- `dk_indices`: mảng thưa kích thước $2^m$ chứa chỉ số nguyên nhỏ (1, 2, 4 hoặc 8 byte tùy dung lượng) trỏ vào `dk_entries`.
- `dk_entries`: mảng đặc chứa các bộ `(hash, key_ptr, value_ptr)` theo đúng thứ tự chèn.

Cơ chế *open addressing* dùng thăm dò giả ngẫu nhiên khi xảy ra đụng độ (`j = (5*j + 1 + perturb) & mask`). Thiết kế này vừa tiết kiệm ~20–25% RAM so với bảng băm cũ, vừa giúp lặp qua `dict` thân thiện với CPU cache hơn.

### 3.3. OOP nâng cao: `__slots__` và `Protocol`

- Mỗi instance của class thường sở hữu một `dict` riêng (`obj.__dict__`) để lưu thuộc tính động. Với **1 triệu bản ghi dữ liệu** (ví dụ `TokenSample` hay `DocumentChunk`), `1.000.000` bảng băm `dict` tốn hơn **100 MB RAM lãng phí** chỉ cho cấu trúc nội bộ.
- **`__slots__`** thay `__dict__` bằng một mảng con trỏ kích thước cố định gắn ngay trong cấu trúc object trên Heap → thường giảm đáng kể RAM cho **phần khung đối tượng** (ví dụ đo thực tế bên dưới bằng `compare_object_size()` trên CPython 3.13 / 64-bit: `RegularChunk` = **344 bytes** vs `DocumentChunk(slots=True)` = **64 bytes**, **chưa tính** kích thước các giá trị `str`/`int` bên trong) và giúp truy cập thuộc tính nhanh hơn.
- **`typing.Protocol` (Structural Subtyping / Duck Typing tĩnh):** Cho phép định nghĩa giao diện (`Embedder`, `VectorStore`) mà class con **không cần kế thừa tường minh** (`class MyEmbedder:`), miễn có đúng chữ ký phương thức. Điều này giúp tách rời hoàn toàn kiến trúc AI khỏi thư viện bên thứ ba.

---

## 4. Quản lý bộ nhớ (Memory Management)

| Biểu diễn 1 triệu bản ghi 2 số thực `(x, y)` | Cấu trúc trên Heap | RAM ước tính (64-bit CPython) |
|---|---|---|
| `dict` `{"x": 1.0, "y": 2.0}` | `PyDictObject` + indices + entries + 2 float | ~230–280 MB |
| Class thường `Point(x, y)` | `PyObject` + `obj.__dict__` + 2 float | ~150–180 MB |
| `dataclass(slots=True)` | `PyObject` + 2 con trỏ cố định + 2 float | ~96–112 MB |
| `np.ndarray` shape `(1_000_000, 2)`, `float64` | 1 buffer liên tiếp duy nhất | **16 MB** |

*(Ghi chú: các con số trong bảng trên là **ước lượng minh họa bậc độ lớn** trên 64-bit CPython, chưa đo toàn phần với `tracemalloc` cho riêng tập 1 triệu bản ghi và phụ thuộc phiên bản 3.11–3.13 + allocator. Riêng phép đo khung đối tượng `compare_object_size()` đã chạy thực tế trên Python `3.13.6` 64-bit cho kết quả `344 bytes` vs `64 bytes`.)*

**Stack vs Heap:** Khung lời gọi hàm (stack frame) chứa biến cục bộ (thực chất là **con trỏ tham chiếu**), còn **mọi đối tượng** (`int`, `list`, `dict`, `class instance`, tensor buffer) đều nằm trên Heap.

---

## 5. Ví dụ tính toán chi tiết

**Bài toán:** Bạn cần lọc `50.000` token trong một tài liệu để xem bao nhiêu token nằm trong từ điển `vocab` gồm `50.000` từ.

- **Cách 1 (`vocab` là `list`):** Mỗi phép kiểm tra `t in vocab` trung bình duyệt qua $n/2 = 25.000$ phần tử nếu không có, hoặc xấu nhất $50.000$. Tổng số phép so sánh trong trường hợp phần lớn token không khớp sớm:
  $$50.000 \times 25.000 = 1{,}25 \times 10^9\ \text{phép so sánh}$$
  *Ước lượng minh họa bậc độ lớn* (tùy CPU và tốc độ so sánh chuỗi của phiên bản Python): ở mức vài chục triệu phép so sánh/giây trong CPython, thời gian rơi vào hàng **chục giây** (ví dụ ~40 giây nếu ~30M phép/giây).
- **Cách 2 (`vocab` là `set`):**
  1. Chi phí xây `set`: $50.000 \times O(1) = O(n)$ (ước lượng vài ms).
  2. Chi phí tra cứu `50.000` token: $50.000 \times O(1) \approx 50.000$ phép băm/so sánh (ước lượng vài ms).
  3. Tổng thời gian: **cỡ vài mili-giây đến ~10 ms** — nhanh hơn **nhiều nghìn lần** so với quét tuyến tính, đổi lại `set` tốn thêm vài MB RAM cho bảng chỉ mục băm. *(Chú ý: đây là ước lượng lý thuyết minh họa, hãy tự đo bằng `time.perf_counter()` trên máy của bạn.)*

---

## 6. Triển khai (Implementation)

Đoạn code dưới đây minh họa cách kết hợp `dataclass(slots=True)`, `Protocol`, `deque`, `set`, và **Pydantic v2** (`datetime.now(timezone.utc)` thay vì `datetime.utcnow()` đã deprecated từ Python 3.12+). *(Lưu ý khi chạy thử: lưu thành file `.py` độc lập để Python phân giải đúng module namespace khi kết hợp `from __future__ import annotations` với Pydantic v2 — tránh chạy trực tiếp trong `exec(code, {})` rỗng!)*

```python
from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Literal, Protocol
import sys

from pydantic import BaseModel, Field, field_validator


@dataclass(slots=True, frozen=True)
class DocumentChunk:
    chunk_id: str
    doc_id: str
    text: str
    token_count: int


class Embedder(Protocol):
    def embed(self, texts: list[str]) -> list[list[float]]: ...


class SimpleKeywordVocab:
    def __init__(self, terms: list[str]) -> None:
        self._vocab: frozenset[str] = frozenset(t.lower() for t in terms)

    def match_terms(self, text: str) -> list[str]:
        return [tok for tok in text.lower().split() if tok in self._vocab]


class SlidingWindowBuffer:
    """Bộ đệm lịch sử hội thoại cố định độ dài O(1) push/pop."""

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
            raise ValueError("answer không được để trống")
        return stripped


def compare_object_size() -> tuple[int, int]:
    class RegularChunk:
        def __init__(self, chunk_id: str, doc_id: str, text: str, token_count: int) -> None:
            self.chunk_id = chunk_id
            self.doc_id = doc_id
            self.text = text
            self.token_count = token_count

    reg = RegularChunk("c1", "d1", "hello", 1)
    slotted = DocumentChunk("c1", "d1", "hello", 1)
    reg_bytes = sys.getsizeof(reg) + sys.getsizeof(reg.__dict__)
    slotted_bytes = sys.getsizeof(slotted)
    return reg_bytes, slotted_bytes
```

---

## 7. Phân tích chi tiết từng dòng & từng thành phần (Code Analysis)

| Thành phần | Input → Output | Cơ chế & Độ phức tạp | Lý do thiết kế |
|---|---|---|---|
| `@dataclass(slots=True, frozen=True)` | 4 field cố định → object bất biến (hashable) | Sinh `__slots__`, `__init__`, `__eq__`, `__hash__`. Loại bỏ `__dict__` | Tiết kiệm RAM khi giữ hàng trăm nghìn chunk; bất biến giúp an toàn khi dùng làm khóa `dict`/`set` hoặc chia sẻ giữa các luồng đọc |
| `Embedder(Protocol)` | Interface có `embed(list[str]) -> list[list[float]]` | Kiểm tra tĩnh bởi `mypy`/`pyright` (không tốn chi phí runtime) | Cho phép hoán đổi OpenAI/BGE/mock embedder trong unit test mà không cần kế thừa chung |
| `SimpleKeywordVocab` | `list[str]` → `frozenset[str]` | Khởi tạo $O(\lvert V\rvert)$, mỗi lần `tok in self._vocab` là $O(1)$ trung bình | `frozenset` bất biến nên không bị vô tình sửa sau khi khởi tạo |
| `SlidingWindowBuffer` | `max_turns: int` → `deque(maxlen=...)` | `append` là $O(1)$, tự đẩy phần tử cũ nhất ra khi đầy | Nếu dùng `list` + `pop(0)` sẽ tốn $O(k)$ mỗi lượt |
| `RagResponse.created_at` | Factory `lambda: datetime.now(timezone.utc)` | `default_factory` được gọi mới ở **mỗi instance** | Không bao giờ dùng `default=datetime.now(...)` (nó tính đúng 1 lần lúc import module!), và dùng timezone-aware UTC thay cho `utcnow()` đã deprecated |
| `compare_object_size()` | Không tham số → `(reg_bytes, slotted_bytes)` | Cộng cả `reg.__dict__` để phản ánh đúng chi phí RAM thực | Cho thấy chênh lệch thực tế giữa class có `__dict__` và class có `__slots__` |

---

## 8. Khái niệm nâng cao & Trường hợp đặc biệt

- **Mutable default argument bug:** Viết `def add_item(x, buf=[]):` khiến mọi lời gọi hàm **dùng chung duy nhất 1 `list`**. Luôn dùng `buf: list[str] | None = None` rồi gán `buf = [] if buf is None else buf` bên trong hàm.
- **Hashability Contract:** Nếu hai object bằng nhau (`a == b`), bắt buộc `hash(a) == hash(b)` và giá trị hash không được đổi trong suốt thời gian object nằm trong `dict`/`set`. Vì vậy object mutable (`list`, `dict`) không thể làm khóa `dict`.
- **Generic TypeVar & `TypedDict`:** Dùng `TypedDict` cho các JSON payload nhẹ không cần validate runtime lặp lại; dùng **Pydantic** ở ranh giới hệ thống (API input, `.env`, output LLM).

---

## 9. So sánh các lựa chọn thiết kế dữ liệu

| Tiêu chí | `dict` thô | `TypedDict` | `dataclass(slots=True)` | Pydantic `BaseModel` |
|---|---|---|---|---|
| Validate ở runtime | Không | Không (chỉ static type check) | Không (chỉ kiểu tùy chọn) | **Có** (rất mạnh) |
| Tốc độ khởi tạo | Rất nhanh | Rất nhanh (= `dict`) | Nhanh | Chậm hơn (nhưng v2 viết bằng Rust rất nhanh) |
| Tiết kiệm RAM | Thấp | Thấp | **Tốt nhất** | Trung bình |
| Phù hợp nhất cho | Dữ liệu tạm nội bộ | Khai báo state/dict kiểu LangGraph | Hàng trăm nghìn bản ghi nội bộ | **API request/response, config `.env`, LLM JSON** |

---

## 10. Ứng dụng thực tế trong hệ thống AI

- **Tokenizer / Vocabulary Lookup:** dùng `dict`/`set` cho $O(1)$ tra cứu ID.
- **Conversation History Manager:** dùng `deque(maxlen=N)` làm sliding window trước khi nén context.
- **Structured LLM Extraction:** dùng Pydantic v2 `BaseModel` để sinh JSON Schema và kiểm chứng câu trả lời LLM trước khi ghi vào database.
- **Chunk / Batch Metadata:** dùng `dataclass(slots=True, frozen=True)` giảm hàng trăm MB RAM trong pipeline ingestion.

---

## 11. Bài tập & Câu hỏi phỏng vấn nhanh

- Làm bài tập thực hành tại [exercises/module-01-exercises.md](../exercises/module-01-exercises.md) (Bài 1.1–1.3) và đối chiếu [solutions/module-01-solutions.md](../solutions/module-01-solutions.md).
- **Phỏng vấn Q1:** *Tại sao kiểm tra `x in my_list` chậm hơn nhiều so với `x in my_set`? Có trường hợp nào `set` cũng suy biến về $O(n)$ không?*
  → `list` quét tuyến tính $O(n)$, `set` dùng hash table $O(1)$ kỳ vọng. Khi bị **hash collision** hàng loạt (ví dụ khóa tự định nghĩa trả cùng 1 giá trị `__hash__`, hoặc tấn công hash flooding không dùng SipHash ngẫu nhiên hóa), tra cứu trong `set`/`dict` suy biến về $O(n)$.
- **Phỏng vấn Q2:** *Khi nào không nên dùng `__slots__`?*
  → Khi cần gắn thuộc tính động tùy ý lúc runtime, khi đa kế thừa nhiều class đều định nghĩa `__slots__` khác rỗng (xung đột layout C), hoặc khi framework yêu cầu `__dict__` đặc biệt.

---

## 12. Tài liệu tham khảo

Xem danh mục nguồn chính thống đầy đủ tại [references.md](../references.md).

---
⬅️ [Mục lục Module 01](../README.md) · ➡️ [Chương 2](02-decorators-generators-iterators-and-exceptions.md)
