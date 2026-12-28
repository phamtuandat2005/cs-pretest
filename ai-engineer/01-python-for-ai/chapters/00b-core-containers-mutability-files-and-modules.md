# Chương 00b. Cấu trúc Dữ liệu Cơ bản (`list`, `tuple`, `dict`, `set`), Mutability, Đọc/Ghi Tệp và Tổ chức Module

> **Một câu tóm tắt cốt lõi:** Nắm vững sự khác biệt giữa đối tượng **Khả biến (*Mutable*)** và **Bất biến (*Immutable*)** cùng bốn cấu trúc chứa dữ liệu cốt lõi là chiếc cầu nối quan trọng nhất đưa bạn từ người biết viết cú pháp cơ bản thành kỹ sư hiểu sâu kiến trúc CPython ở Chương 1.

- **Mục tiêu học tập (Learning Objectives):**
  - Sử dụng thành thạo 4 cấu trúc chứa dữ liệu tích hợp sẵn: **`list`** (danh sách có thứ tự, sửa được), **`tuple`** (bộ giá trị cố định, bất biến), **`dict`** (ánh xạ khóa → giá trị) và **`set`** (tập hợp phần tử duy nhất).
  - Hiểu sâu bản chất **Mutable vs Immutable** thông qua định danh đối tượng `id()` để không bao giờ mắc lỗi sửa nhầm dữ liệu qua bí danh (*aliasing side-effects*).
  - Đọc và ghi tệp văn bản, CSV, JSON/JSONL an toàn bằng trình quản lý ngữ cảnh `with open(..., encoding="utf-8")`, và biết cách tách mã nguồn thành các **Module & Package** sạch sẽ (`import`, `__name__ == "__main__"`).
- **Kiến thức tiên quyết (Prerequisites):** [Chương 00a – Nhập môn Lập trình Python](00a-python-programming-basics-variables-control-flow-and-functions.md).
- **Thời lượng tự học ước tính:** ~80 phút.

---

## 1. Đặt vấn đề thực tế (Problem Statement)

Trong mọi dự án AI, dữ liệu hiếm khi chỉ là một con số lẻ loi:
- Một câu văn bản sau khi tách từ là một **dãy có thứ tự** các từ: `["mô", "hình", "ngôn", "ngữ", "mô", "hình"]`.
- Kích thước của một bức ảnh màu là một **bộ cố định không được phép vô tình bị sửa đổi**: `(224, 224, 3)`.
- Bảng từ vựng ánh xạ từng từ sang mã số nguyên duy nhất: `{"mô": 0, "hình": 1, "ngôn": 2, "ngữ": 3}`.
- Tập hợp các mã tài liệu đã xử lý không được chứa phần tử trùng: `{"doc_01", "doc_02"}`.

Nếu dùng nhầm cấu trúc hoặc không hiểu chuyện gì xảy ra khi truyền một `list` vào bên trong hàm, hàm tiền xử lý của bạn có thể **xóa sạch dữ liệu gốc của người gọi ngoài ý muốn**, hoặc để rò rỉ hàng nghìn tệp mở không đóng làm sập máy chủ với lỗi `OSError: Too many open files`!

---

## 2. Trực giác & Lý thuyết: Bốn Cấu trúc Chứa và Tính Khả biến (*Mutability*)

### 2.1. Bảng Đối chiếu 4 Cấu trúc Chứa Tích hợp Sẵn

| Cấu trúc | Cú pháp ví dụ | Giữ thứ tự? | Sửa được tại chỗ (*Mutable*)? | Cho phép trùng lặp? | Khi nào dùng trong AI? |
|---|---|---|---|---|---|
| **`list`** | `scores = [0.9, 0.8, 0.9]` | Có | **Có** (`.append()`, `scores[0] = ...`) | Có | Thu thập lô dữ liệu, dãy token, lịch sử tin nhắn |
| **`tuple`** | `img_shape = (3, 224, 224)` | Có | **Không (*Immutable*)** | Có | Kích thước tensor `shape`, trả về nhiều giá trị từ hàm, làm khóa của `dict` |
| **`dict`** | `vocab = {"<pad>": 0, "ai": 1}` | Có (theo thứ tự chèn, Python 3.7+) | **Có** (`vocab["ml"] = 2`) *(nhưng bản thân **khóa** phải bất biến!)* | Khóa duy nhất; giá trị được trùng | Cấu hình siêu tham số, JSON payload, bảng tra cứu từ vựng $O(1)$ |
| **`set`** | `seen_ids = {"d1", "d2"}` *(rỗng phải viết `set()`, vì `{}` là `dict` rỗng!)* | Không đảm bảo thứ tự chỉ số | **Có** (`.add()`, `.discard()`) *(phần tử bên trong phải bất biến!)* | **Không** (tự loại trùng) | Khử trùng văn bản, phép giao `A & B` / hợp `A \| B` / hiệu `A - B` tốc độ $O(1)$ mỗi phần tử |

### 2.2. Bản chất Mutable vs Immutable qua Sơ đồ Tham chiếu

Hãy quan sát sự khác biệt căn bản giữa đối tượng **Bất biến** (`int`, `float`, `str`, `tuple`) và đối tượng **Khả biến** (`list`, `dict`, `set`):

```mermaid
flowchart TB
    subgraph Imm["1. Đối tượng Bất biến (Immutable — vd: tuple / str)"]
        T1["a = 'hello'<br/>b = a (cùng trỏ 'hello')"] --> T2["a = a + ' AI'<br/>Tạo đối tượng MỚI 'hello AI' cho a;<br/>b VẪN giữ nguyên 'hello'!"]
    end

    subgraph Mut["2. Đối tượng Khả biến (Mutable — vd: list / dict)"]
        L1["xs = [1, 2]<br/>ys = xs (cùng trỏ 1 list duy nhất trên Heap!)"] --> L2["ys.append(3)  <-- Sửa TẠI CHỖ (in-place)!<br/>Cả xs VÀ ys đều thấy [1, 2, 3]!"]
    end
```

- **Hệ quả cực kỳ quan trọng khi truyền tham số vào Hàm (*Pass-by-Object-Reference*):**
  Khi bạn gọi `normalize_list(my_data)`, tham số bên trong hàm nhận **tham chiếu trỏ tới chính `my_data` của bạn**. Nếu bên trong hàm gọi `.append()`, `.pop()`, `.sort()` hay `d[key] = ...`, dữ liệu gốc bên ngoài **bị thay đổi trực tiếp**! Nếu muốn hàm không gây tác dụng phụ (*pure function*), hãy tạo bản sao mới (ví dụ `items = list(input_items)` hoặc dùng List Comprehension `[x * 2 for x in input_items]`).

---

## 3. Cắt lát (*Slicing*), Comprehensions, Đọc/Ghi Tệp và Tổ chức Module

### 3.1. Cắt lát `seq[start : stop : step]` và Comprehension gọn sạch
- Trên `list`, `tuple`, `str`: chỉ số âm đếm ngược từ cuối (`seq[-1]` là phần tử cuối cùng); `seq[1:4]` lấy chỉ số `1, 2, 3` (tạo bản sao nông cho vùng được cắt); `seq[::-1]` đảo ngược dãy.
- **List / Dict / Set Comprehension:** Cách viết đặc trưng, rõ ràng và nhanh hơn vòng `for` + `.append()` lẻ tẻ cho các phép ánh xạ và lọc đơn giản:
  - List: `squares = [x * x for x in range(6) if x % 2 == 0]` $\rightarrow$ `[0, 4, 16]`.
  - Dict: `word_to_id = {word: idx for idx, word in enumerate(["<pad>", "học", "sâu"])}`.

### 3.2. Đọc & Ghi Tệp An toàn với `with open(...)` và Định dạng JSON / JSONL
- Mỗi khi mở một tệp trên ổ đĩa, Hệ điều hành cấp một tay cầm tài nguyên hữu hạn (*File Descriptor*). Dùng khối **`with open(path, mode, encoding="utf-8") as f:`** đảm bảo Python **tự động đóng tệp ngay khi ra khỏi khối `with`**, kể cả khi bên trong xảy ra lỗi!
- Trong AI Engineering, định dạng phổ biến nhất để lưu tập dữ liệu hội thoại/văn bản là **JSON Lines (`.jsonl`)**: mỗi dòng là một đối tượng JSON độc lập trên 1 dòng duy nhất, giúp đọc cuốn chiếu từng dòng mà không cần nạp cả tệp lớn vào RAM.

### 3.3. Tổ chức Mã nguồn thành Module và Package (`__name__ == "__main__"`)
- Mỗi tệp `utils.py` chính là một **Module**; một thư mục chứa nhiều tệp `.py` (cùng tệp `__init__.py`) tạo thành một **Package**.
- **Ý nghĩa thật sự của dòng `if __name__ == "__main__":` ở cuối mỗi tệp:**
  - Khi bạn chạy trực tiếp tệp đó từ Terminal (`python utils.py`), Python tự gán biến đặc biệt `__name__ = "__main__"` $\rightarrow$ khối kiểm thử/demo bên dưới sẽ chạy.
  - Khi một tệp khác tái sử dụng hàm của nó (`from utils import build_vocab`), Python gán `__name__ = "utils"` $\rightarrow$ khối demo **không bị chạy ngoài ý muốn** lúc `import`!

---

## 4. Triển khai từ đầu: Xây dựng Bộ Từ vựng (*Vocabulary Builder*) & Lưu/Đọc JSONL

Đoạn mã dưới đây tổng hợp trọn vẹn `list`, `tuple`, `dict`, `set`, kiểm soát không sửa bẩn đầu vào (*immutability discipline*), và đọc/ghi tệp `.jsonl` tiếng Việt chuẩn UTF-8 bằng thư mục tạm an toàn (`tempfile`):

```python
from __future__ import annotations
import json
from pathlib import Path
import tempfile


def build_vocabulary(sentences: list[str], min_freq: int = 1) -> tuple[dict[str, int], dict[int, str]]:
    """Xây dựng từ điển ánh xạ hai chiều (token -> id và id -> token) từ danh sách câu.

    Không làm thay đổi danh sách `sentences` truyền vào!
    """
    if min_freq < 1:
        raise ValueError("min_freq phải >= 1")

    counts: dict[str, int] = {}
    for sent in sentences:
        for tok in sent.strip().lower().split():
            counts[tok] = counts.get(tok, 0) + 1

    # Luôn dành ID 0 và 1 cố định cho token đệm <pad> và từ chưa biết <unk>
    token_to_id: dict[str, int] = {"<pad>": 0, "<unk>": 1}
    for tok in sorted(counts):
        if counts[tok] >= min_freq and tok not in token_to_id:
            token_to_id[tok] = len(token_to_id)

    id_to_token: dict[int, str] = {idx: tok for tok, idx in token_to_id.items()}
    return token_to_id, id_to_token


def encode_sentence(sentence: str, token_to_id: dict[str, int]) -> list[int]:
    """Biến một câu văn bản thành dãy số nguyên token ID (từ lạ ánh xạ về <unk> = 1)."""
    unk_id = token_to_id["<unk>"]
    return [token_to_id.get(tok, unk_id) for tok in sentence.strip().lower().split()]


def write_and_read_jsonl_roundtrip(records: list[dict[str, object]], target_path: Path) -> list[dict[str, object]]:
    """Ghi danh sách bản ghi ra tệp .jsonl chuẩn UTF-8 và đọc ngược trở lại an toàn bằng `with`."""
    with target_path.open("w", encoding="utf-8") as fw:
        for rec in records:
            line = json.dumps(rec, ensure_ascii=False)
            fw.write(line + "\n")

    loaded: list[dict[str, object]] = []
    with target_path.open("r", encoding="utf-8") as fr:
        for raw_line in fr:
            stripped = raw_line.strip()
            if stripped:
                loaded.append(json.loads(stripped))
    return loaded


if __name__ == "__main__":
    corpus = ["Học máy và Học sâu", "Học sâu xử lý ngôn ngữ"]
    corpus_backup = list(corpus)

    w2i, i2w = build_vocabulary(corpus, min_freq=2)
    # Chỉ từ 'học' (3 lần) và 'sâu' (2 lần) đạt min_freq=2
    assert corpus == corpus_backup  # đầu vào không bị sửa bẩn!
    assert w2i == {"<pad>": 0, "<unk>": 1, "học": 2, "sâu": 3}
    assert encode_sentence("Học sâu và AI", w2i) == [2, 3, 1, 1]
    assert [i2w[i] for i in (2, 3)] == ["học", "sâu"]

    # Kiểm chứng hiện tượng bí danh Mutable vs bản sao độc lập
    a = [1, 2]
    alias_b = a
    copy_c = a[:]
    alias_b.append(99)
    assert a == [1, 2, 99] and copy_c == [1, 2]
    assert id(a) == id(alias_b) and id(a) != id(copy_c)

    # Kiểm chứng ghi/đọc tệp JSONL tiếng Việt trong thư mục tạm tự dọn sạch
    sample_records: list[dict[str, object]] = [
        {"id": 1, "query": "Vector là gì?", "tags": ["math", "linear-algebra"]},
        {"id": 2, "query": "Cách tránh rò rỉ dữ liệu?", "tags": ["ml"]},
    ]
    with tempfile.TemporaryDirectory() as tmp_dir:
        jsonl_file = Path(tmp_dir) / "samples.jsonl"
        restored = write_and_read_jsonl_roundtrip(sample_records, jsonl_file)
        assert restored == sample_records

    print("00b Vocabulary & JSONL roundtrip passed:", w2i)
```

---

## 5. Các lỗi thường gặp (Common Mistakes)

1. **Viết `empty_set = {}` tưởng là tập hợp rỗng:** `{}` trong Python là một **từ điển `dict` rỗng** (`type({}) is dict`)! Tập hợp rỗng bắt buộc phải viết là **`set()`**.
2. **Sửa đổi một `list` hoặc `dict` ngay trong lúc đang duyệt vòng `for` trực tiếp trên chính nó:**
   Ví dụ viết `for x in items: if x < 0: items.remove(x)` sẽ làm các phần tử phía sau bị trượt chỉ số sang trái, khiến vòng lặp **nhảy cóc bỏ sót phần tử âm nằm liền kề**! Cách đúng và nhanh hơn nhiều: tạo danh sách lọc mới `items = [x for x in items if x >= 0]`.
3. **Dùng `list` làm khóa của `dict` hoặc phần tử của `set`:** `d[[1, 2]] = "ok"` ném ngay `TypeError: unhashable type: 'list'` vì `list` khả biến. Hãy chuyển khóa sang kiểu bất biến `tuple`: `d[(1, 2)] = "ok"`.

---

## 6. Bước chuyển tiếp lên Chiều sâu Kỹ sư Hệ thống (Chương 1 → Chương 5)

Chúc mừng bạn đã hoàn thành phần nền tảng Python từ con số 0! Bắt đầu từ **[Chương 1](01-data-structures-oop-and-type-system.md)** ngay kế tiếp, chúng ta sẽ mở nắp ca-pô của trình thông dịch **CPython** để xem những danh sách `list`, từ điển `dict` và lớp đối tượng bạn vừa học thực sự nằm trên bộ nhớ Heap qua các khối `pymalloc` 1 MiB như thế nào, vì sao `x in my_set` nhanh hơn hàng nghìn lần `x in my_list`, và cách xây dựng các dịch vụ AI chịu tải thực tế!

- Làm bài tập **Phần 0** tại [exercises/module-01-exercises.md](../exercises/module-01-exercises.md) trước khi bước vào Chương 1.

---
⬅️ [Chương 00a – Nhập môn Biến, Luồng Điều khiển & Hàm](00a-python-programming-basics-variables-control-flow-and-functions.md) · ➡️ [Chương 1 – Data Structures, CPython Internals, OOP & Type System](01-data-structures-oop-and-type-system.md)
