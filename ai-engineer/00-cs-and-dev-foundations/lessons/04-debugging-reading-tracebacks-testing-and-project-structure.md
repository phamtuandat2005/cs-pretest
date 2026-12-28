# Bài 04. Phương pháp Đọc lỗi (Traceback), Gỡ lỗi Khoa học, Kiểm thử `pytest` và Tổ chức Dự án

> **Một câu tóm tắt cốt lõi:** Lập trình viên chuyên nghiệp không phải người viết code không bao giờ có lỗi, mà là người đọc hiểu Traceback trong 10 giây, khoanh vùng nguyên nhân bằng phương pháp thực nghiệm và khóa chặt lỗi đó bằng bài kiểm thử tự động.

- **Mục tiêu học tập (Learning Objectives):**
  - Đọc và giải phẫu chính xác một **Python Traceback** theo quy tắc từ dưới lên trên; nhận diện ngay 8 loại ngoại lệ nền tảng.
  - Áp dụng quy trình **Gỡ lỗi theo phương pháp khoa học (*Scientific Debugging*)** đặc thù cho các hệ thống dữ liệu và AI (tái lập lỗi với dữ liệu tối giản và hạt giống ngẫu nhiên cố định).
  - Tự viết hàm kiểm thử tự động (*Automated Unit Tests*) với `assert` / `pytest`, phân biệt khi nào dùng `logging` thay vì `print()`, và tổ chức cấu trúc thư mục dự án sạch sẽ.
- **Kiến thức tiên quyết (Prerequisites):** [Bài 02 – Tư duy Giải thuật](02-algorithmic-thinking-and-big-o-from-scratch.md), [Bài 03 – Terminal, Môi trường ảo & Git](03-terminal-linux-git-and-python-environment.md).
- **Thời lượng tự học ước tính:** ~65 phút.

---

## 1. Đặt vấn đề thực tế (Problem Statement)

Người mới học lập trình thường có hai phản ứng cực đoan khi màn hình hiện ra 25 dòng chữ đỏ báo lỗi:
1. **Hoảng sợ nhìn từ dòng đầu tiên xuống**, thấy toàn đường dẫn lạ sâu trong thư viện hệ thống (`site-packages/...`) rồi copy nguyên câu hỏi mơ hồ *"Code em bị lỗi gì đây?"* mà không đọc dòng cuối cùng — nơi Python đã chỉ đích danh tên lỗi và lý do!
2. **Sửa mò ngẫu nhiên ("Shotgun Debugging"):** Đổi thử dấu cộng thành dấu trừ, thêm bừa `try ... except: pass` để che dấu chữ đỏ rồi chạy lại một quy trình huấn luyện dài 40 phút để xem... nó có sập nữa không. Trong AI Engineering, che giấu lỗi còn nguy hiểm gấp mười lần để chương trình sập ngay (*Fail-fast*), vì chương trình không sập nhưng âm thầm học trên dữ liệu toàn số `0` hoặc `NaN` sẽ đốt sạch thời gian và tiền thuê GPU mà cho ra một mô hình vô dụng!

---

## 2. Giải phẫu một Python Traceback (Quy tắc Đọc Ngược 3 Bước)

Khi một lỗi chưa được xử lý xảy ra, Python in ra **Ngăn xếp lời gọi (*Call Stack Traceback*)** theo thứ tự thời gian từ hàm ngoài cùng đi sâu vào nơi phát nổ. Do đó, **bạn luôn đọc từ DƯỚI LÊN TRÊN theo đúng 3 bước**:

```text
Traceback (most recent call last):
  File "/app/src/pipeline.py", line 18, in run_pipeline        <-- [Bước 3] Luồng gọi dẫn tới hàm lỗi
    avg = compute_average_score(records)
  File "/app/src/metrics.py", line 7, in compute_average_score <-- [Bước 2] Tệp, số dòng & câu lệnh NƠI NỔ LỖI
    return sum(scores) / len(scores)
ZeroDivisionError: division by zero                            <-- [Bước 1] ĐỌC DÒNG CUỐI TRƯỚC: Loại lỗi & Lý do!
```

1. **Bước 1 (Dòng cuối cùng):** `ZeroDivisionError: division by zero` → Phép chia có mẫu số bằng `0`.
2. **Bước 2 (Khung ngay phía trên thuộc mã của bạn):** Tệp `src/metrics.py`, dòng `7`, câu lệnh `return sum(scores) / len(scores)` → Mẫu số `len(scores)` đang bằng `0` (danh sách rỗng!).
3. **Bước 3 (Lần ngược lên một khung):** Ai đã truyền danh sách rỗng vào đây? Chính là `run_pipeline` ở `pipeline.py` dòng `18` (có thể bộ lọc dữ liệu phía trước đã lọc mất sạch mọi bản ghi!).

### Bảng Chẩn đoán Nhanh 8 Loại Ngoại lệ Phổ biến Nhất

| Tên ngoại lệ | Ý nghĩa cốt lõi | Nguyên nhân thường gặp nhất |
|---|---|---|
| `SyntaxError` / `IndentationError` | Sai ngữ pháp / sai thụt lề trước khi chạy | Thiếu dấu `:`, ngoặc chưa đóng, trộn lẫn phím Tab và Space |
| `NameError` | Tên biến/hàm chưa từng được định nghĩa | Gõ sai chính tả tên biến hoặc quên `import` |
| `TypeError` | Áp phép toán lên sai kiểu dữ liệu hoặc truyền sai số lượng đối số | Cộng chuỗi với số `"10" + 5`, gọi `None(...)` do hàm trước quên `return` |
| `ValueError` | Đúng kiểu dữ liệu nhưng **giá trị không hợp lệ** | `int("abc")`, căn bậc hai số âm, chiều mảng không khớp |
| `IndexError` | Chỉ số vượt ngoài biên danh sách `0 .. len-1` | Quên rằng mảng dài `n` chỉ có chỉ số tối đa là `n - 1` |
| `KeyError` | Tra cứu khóa không tồn tại trong từ điển `dict` | Dữ liệu JSON thiếu trường; nên kiểm tra hoặc dùng `.get(key, default)` khi trường tùy chọn |
| `FileNotFoundError` | Đường dẫn tệp không tồn tại | Chạy lệnh từ sai thư mục làm việc hiện tại (`pwd`) |
| `ZeroDivisionError` | Chia cho số `0` | Tập dữ liệu/lô sau khi lọc bị rỗng (`len == 0`) hoặc độ lệch chuẩn bằng `0` |

---

## 3. Quy trình Gỡ lỗi Khoa học 5 Bước (*Scientific Debugging*)

```mermaid
flowchart LR
    S1["1. Tái lập tất định<br/>(Thu nhỏ dữ liệu còn 3–5 mẫu + cố định random seed)"] --> S2["2. Đặt giả thuyết<br/>& Chia đôi khoanh vùng<br/>(Kiểm tra trung gian giữa pipeline)"]
    S2 --> S3["3. Quan sát bất biến<br/>(Kiểm tra kiểu, shape, min/max, NaN)"]
    S3 --> S4["4. Sửa nguyên nhân gốc<br/>(Chỉ sửa 1 thứ mỗi lần thử!)"]
    S4 --> S5["5. Viết Unit Test khóa lỗi<br/>(Đảm bảo lỗi không bao giờ quay lại)"]
```

- **Bí quyết sống còn trong AI:** Không bao giờ debug trên tập dữ liệu 50 GB! Hãy cắt ra một mẫu siêu nhỏ **5 dòng dữ liệu** làm tái hiện được lỗi để mỗi lần chạy thử chỉ mất **`0.1 giây`** thay vì `30 phút`, đồng thời cố định hạt giống ngẫu nhiên (`random.seed(42)`).

---

## 4. Kiểm thử Tự động (`pytest`), `logging` vs `print()` và Cấu trúc Dự án

### 4.1. Tại sao phải viết Kiểm thử Tự động (*Automated Unit Tests*)?
Kiểm tra bằng tay (chạy rồi nhìn màn hình) sẽ sụp đổ ngay khi dự án lớn lên 10 hàm: sửa hàm thứ 10 làm hỏng hàm thứ 2 mà bạn không hề biết. Một bài kiểm thử đơn vị (*Unit Test*) là một hàm nhỏ `def test_...():` tự động gọi hàm cần kiểm tra trên cả **dữ liệu chuẩn (happy path)** lẫn **trường hợp biên (edge cases)** và dùng lệnh `assert` để xác nhận kết quả. Với công cụ **`pytest`**, bạn chỉ cần chạy một lệnh `pytest` là hàng trăm bài kiểm tra hoàn tất trong tích tắc.

### 4.2. Khi nào dùng `logging` thay vì `print()`?
`print()` rất tiện khi nháp nhanh 5 dòng code, nhưng trong dự án thật nó không có thời gian xảy ra, không ghi rõ tệp nào in ra và không tắt/bật theo mức độ nghiêm trọng được. Module chuẩn **`logging`** phân cấp thông điệp rõ ràng:
- `DEBUG`: Chi tiết biến trung gian (tắt khi chạy thật).
- `INFO`: Các mốc tiến trình bình thường (*"Đã nạp xong 10.000 mẫu"*).
- `WARNING`: Tình huống bất thường nhưng hệ thống vẫn tự xử lý tiếp được.
- `ERROR` / `CRITICAL`: Sự cố thất bại cần can thiệp kèm dấu vết ngoại lệ.

### 4.3. Cấu trúc Thư mục Dự án Python/AI Sạch ngay từ Nhỏ

```text
my-first-ai-project/
├── .gitignore               # Chặn .env, .venv/, __pycache__/, dữ liệu & trọng số lớn
├── .env.example             # Mẫu tên các biến môi trường cần thiết (không chứa khóa thật)
├── pyproject.toml           # Khai báo tên dự án, phiên bản Python & danh sách thư viện
├── README.md                # Mô tả bài toán, cách cài đặt và lệnh chạy kiểm thử
├── src/
│   └── my_project/
│       ├── __init__.py
│       ├── preprocessing.py # Hàm xử lý dữ liệu thuần túy (dễ viết unit test!)
│       └── model.py         # Thuật toán / mô hình
└── tests/
    └── test_preprocessing.py # Các hàm test_* chạy tự động bằng pytest
```

---

## 5. Triển khai từ đầu: Bộ Chạy Kiểm thử Thu nhỏ & Hàm Tiền xử lý Có Phòng vệ

Đoạn mã dưới đây minh họa sự khác biệt giữa một hàm tính trung bình dễ sập với một hàm được thiết kế phòng vệ chặt chẽ, đi kèm một bộ chạy kiểm thử tự động viết từ đầu bằng Python chuẩn (và tương thích 100% với `pytest`):

```python
from __future__ import annotations
from collections.abc import Callable
import logging
import math


def setup_basic_logger(name: str = "module00") -> logging.Logger:
    logger = logging.getLogger(name)
    if not logger.handlers:
        handler = logging.StreamHandler()
        formatter = logging.Formatter("%(asctime)s | %(levelname)-7s | %(name)s | %(message)s")
        handler.setFormatter(formatter)
        logger.addHandler(handler)
    logger.setLevel(logging.INFO)
    logger.propagate = False
    return logger


def safe_mean(values: list[float]) -> float:
    """Tính trung bình cộng an toàn: kiểm tra danh sách rỗng và chặn NaN/Inf âm thầm làm hỏng kết quả."""
    if not values:
        raise ValueError("Không thể tính trung bình trên danh sách rỗng (values=[])")
    total = 0.0
    for idx, v in enumerate(values):
        if isinstance(v, bool) or not isinstance(v, (int, float)):
            raise TypeError(f"Phần tử tại chỉ số {idx} không phải kiểu số: {type(v).__name__}")
        if not math.isfinite(float(v)):
            raise ValueError(f"Phần tử tại chỉ số {idx} không hữu hạn (NaN hoặc Inf): {v}")
        total += float(v)
    return total / len(values)


# ---- Bộ bài kiểm thử đơn vị (chạy được trực tiếp với lệnh `pytest` HOẶC bộ runner tự viết bên dưới) ----
def test_safe_mean_normal_values() -> None:
    assert math.isclose(safe_mean([1.0, 2.0, 3.0, 4.0]), 2.5, rel_tol=1e-12)


def test_safe_mean_single_negative() -> None:
    assert math.isclose(safe_mean([-5.5]), -5.5, rel_tol=1e-12)


def test_safe_mean_rejects_empty_list() -> None:
    try:
        safe_mean([])
        raise AssertionError("Phải ném ValueError khi danh sách rỗng")
    except ValueError as exc:
        assert "rỗng" in str(exc)


def test_safe_mean_rejects_nan_and_bool() -> None:
    for bad in ([1.0, math.nan], [1.0, True]):
        raised = False
        try:
            safe_mean(bad)  # type: ignore[arg-type]
        except (ValueError, TypeError):
            raised = True
        assert raised is True


def run_mini_test_suite(tests: list[Callable[[], None]]) -> dict[str, int]:
    """Bộ chạy kiểm thử tự viết từ đầu để hiểu cơ chế bên trong của pytest."""
    passed = 0
    failed = 0
    for test_fn in tests:
        try:
            test_fn()
            passed += 1
        except Exception as exc:
            failed += 1
            print(f"[FAIL] {test_fn.__name__}: {type(exc).__name__}: {exc}")
    return {"passed": passed, "failed": failed}


if __name__ == "__main__":
    lg = setup_basic_logger()
    summary = run_mini_test_suite([
        test_safe_mean_normal_values,
        test_safe_mean_single_negative,
        test_safe_mean_rejects_empty_list,
        test_safe_mean_rejects_nan_and_bool,
    ])
    lg.info("Kết quả chạy bộ kiểm thử tự động: %s", summary)
    assert summary == {"passed": 4, "failed": 0}
```

---

## 6. Giải thích Mã nguồn & Chi tiết Tinh tế trong Python

- **Tại sao trong `safe_mean` phải kiểm tra `isinstance(v, bool)` TRƯỚC `isinstance(v, (int, float))`?**
  Trong hệ thống kiểu của Python, kiểu logic **`bool` là một lớp con của `int`** (`issubclass(bool, int) == True`, trong đó `True == 1` và `False == 0`)! Nếu chỉ viết `isinstance(True, (int, float))`, nó sẽ trả về `True` và âm thầm cộng `1.0` vào trung bình điểm số thay vì phát hiện dữ liệu bẩn! Đây là ví dụ điển hình của việc hiểu bản chất ngôn ngữ giúp viết code kiểm chứng dữ liệu chắc chắn.
- **`run_mini_test_suite`:** Minh họa đúng cốt lõi của mọi framework kiểm thử như `pytest`: tìm các hàm `test_*`, thực thi từng hàm trong khối cô lập `try ... except`, đếm số ca vượt qua và báo cáo chính xác tên hàm cùng ngoại lệ của ca thất bại.

---

## 7. Bài tập thực hành & Tài liệu tham khảo

- Hoàn thành toàn bộ bộ bài tập tổng hợp của Module 00 tại [exercises/module-00-exercises.md](../exercises/module-00-exercises.md) và đối chiếu [solutions/module-00-solutions.md](../solutions/module-00-solutions.md).
- Nguồn chính thức tại [references.md](../references.md) (*Python Errors and Exceptions Tutorial*, *Python `logging` HOWTO*, *`pytest` Official Documentation*).

---
⬅️ [Bài 03 – Terminal, Linux, Môi trường ảo & Git](03-terminal-linux-git-and-python-environment.md) · ➡️ [Bài tập Thực hành Module 00](../exercises/module-00-exercises.md)
