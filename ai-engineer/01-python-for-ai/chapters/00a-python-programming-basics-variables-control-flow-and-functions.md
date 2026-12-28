# Chương 00a. Nhập môn Lập trình Python từ Con số 0: Biến, Luồng Điều khiển, Hàm và Phạm vi Biến

> **Một câu tóm tắt cốt lõi:** Mọi hệ thống Trí tuệ nhân tạo phức tạp đều được lắp ghép từ bốn viên gạch lập trình cơ bản nhất: lưu trạng thái bằng **Biến**, ra quyết định bằng **Rẽ nhánh**, tự động hóa lặp lại bằng **Vòng lặp**, và đóng gói tư duy bằng **Hàm**.

- **Mục tiêu học tập (Learning Objectives):**
  - Viết và chạy được chương trình Python đầu tiên; hiểu rõ các kiểu dữ liệu nguyên thủy (`int`, `float`, `bool`, `str`, `None`) và các toán tử số học / so sánh / logic.
  - Điều khiển luồng thực thi bằng câu lệnh điều kiện (`if / elif / else`) và vòng lặp (`for`, `while`, `break`, `continue`, `enumerate`, `zip`).
  - Thiết kế hàm (*Function*) sạch có chú thích kiểu cơ bản (*Type Hints*), giá trị trả về `return`, và nắm vững quy tắc tra cứu phạm vi biến **LEGB** (*Local → Enclosing → Global → Built-in*).
- **Kiến thức tiên quyết (Prerequisites):** [Module 00 – Nền tảng CS & Môi trường Dev](../../00-cs-and-dev-foundations/README.md). *(Dành cho người chưa từng học lập trình; nếu bạn đã thành thạo Python cơ bản, có thể lướt nhanh và làm bài tự kiểm tra để sang Chương 00b hoặc Chương 1).*
- **Thời lượng tự học ước tính:** ~80 phút.

---

## 1. Đặt vấn đề thực tế (Problem Statement)

Khi bạn muốn dạy máy tính xử lý $10.000$ phản hồi của khách hàng để đếm xem có bao nhiêu phản hồi tiêu cực, kiểm tra độ dài hợp lệ và chuẩn hóa chữ thường:
- Nếu không có **biến và kiểu dữ liệu**, bạn không có cách nào giữ lại bộ đếm hay phân biệt con số điểm đánh giá `5` với chữ `"5"`.
- Nếu không có **rẽ nhánh và vòng lặp**, bạn sẽ phải viết tay $10.000$ dòng lệnh giống hệt nhau.
- Nếu viết toàn bộ $500$ dòng lệnh nối dài từ trên xuống dưới mà không tách thành **hàm có phạm vi biến độc lập**, chỉ cần đặt trùng tên một biến tạm `score` ở dòng 420 cũng đủ làm hỏng âm thầm kết quả tính toán ở dòng 30, và bạn không thể viết bất kỳ bài kiểm thử tự động nào (như đã học ở Module 00 Bài 04)!

---

## 2. Trực giác & Mô hình tư duy (Intuition)

1. **Biến trong Python là "Thẻ Nhãn Dán" (*Name Tag*), không phải "Chiếc Hộp Cố Định":**
   Nhiều ngôn ngữ cổ điển dạy biến là một chiếc hộp kích thước cố định gắn chặt vào một ô RAM. Trong Python, dữ liệu thật (số `42`, chuỗi `"Xin chào"`) được tạo ra trên bộ nhớ Heap, còn lệnh `x = 42` chỉ là **buộc một sợi dây mang nhãn `x` vào đối tượng `42`**. Khi bạn gán tiếp `x = 100`, Python tạo đối tượng `100` rồi **tháo dây `x` khỏi `42` buộc sang `100`**. Mô hình "thẻ nhãn" này là chìa khóa để bạn hiểu mọi cơ chế bộ nhớ sâu ở Chương 00b và Chương 1!
2. **Hàm (*Function*) như một Cỗ máy Chế biến Kín:**
   Có cửa nạp nguyên liệu rõ ràng (**Tham số đầu vào — *Parameters***), buồng xử lý riêng biệt bên trong (biến cục bộ không rò rỉ ra ngoài), và cửa trả thành phẩm (**Giá trị trả về — `return`**, khác hoàn toàn với `print()` chỉ chiếu hình lên màn hình cho người nhìn chứ không đưa nguyên liệu cho bước sau!).

```mermaid
flowchart LR
    IN["Đầu vào (Arguments)<br/>text='  AI TỐT!  ', max_len=20"] --> FN["Hàm clean_and_check(text, max_len)<br/>• Biến cục bộ (Local Scope)<br/>• Rẽ nhánh if / else"]
    FN -->|"return ('ai tốt!', True)"| OUT["Giá trị trả về (Return Value)<br/>Truyền tiếp được cho hàm kế tiếp!"]
    FN -.->|"print(...) chỉ hiện chữ ra màn hình"| SCR["Màn hình Terminal<br/>(Hàm sau KHÔNG lấy lại tính toán được!)"]
```

---

## 3. Lý thuyết Hệ thống & Cơ chế Bên trong

### 3.1. Năm Kiểu Dữ liệu Cơ sở và Toán tử Cốt lõi

| Kiểu (`type`) | Ví dụ | Đặc điểm quan trọng trong Python & AI |
|---|---|---|
| **`int`** *(Số nguyên)* | `0`, `-42`, `10_000_000` | Độ lớn **tùy ý** (Python tự mở rộng số byte khi số rất lớn, không bị tràn 32-bit như C; dấu `_` chỉ giúp mắt người dễ đọc hàng nghìn) |
| **`float`** *(Số thực)* | `3.14`, `1e-4` ($10^{-4}$) | Số thực dấu phẩy động 64-bit chuẩn IEEE 754 (xem Module 00 Bài 01) |
| **`bool`** *(Logic)* | `True`, `False` | Kết quả của phép so sánh; kết hợp bằng `and`, `or`, `not` (có **đoản mạch *short-circuit***: trong `A and B`, nếu `A` đã `False` thì Python **không chạy `B`**!) |
| **`str`** *(Chuỗi ký tự)* | `"Xin chào"`, `f"Điểm: {s:.2f}"` | Chuỗi Unicode **bất biến (*immutable*)** — mọi phép `.lower()`, `.strip()` đều tạo ra **chuỗi mới**, không sửa chuỗi gốc! |
| **`NoneType`** | `None` | Đại diện tường minh cho *"không có giá trị / giá trị trống"*; luôn kiểm tra bằng **`if x is None:`** (không dùng `==`) |

**Bốn toán tử số học người mới hay nhầm:**
- `/` là **chia thực** (`7 / 2` ra `3.5`, luôn trả về `float`).
- `//` là **chia lấy phần nguyên làm tròn xuống $-\infty$** (`7 // 2` ra `3`; `-7 // 2` ra `-4`).
- `%` là **chia lấy phần dư** (`7 % 2` ra `1` — dùng kiểm tra chẵn lẻ hoặc chia chu kỳ).
- `**` là **lũy thừa** (`2 ** 10` ra `1024`; lưu ý trong Python ký hiệu `^` là phép XOR từng bit chứ **không phải** lũy thừa!).

### 3.2. Cấu trúc Thụt lề (*Indentation*) và Luồng Điều khiển
Python không dùng cặp ngoặc nhọn `{ ... }` để gom khối lệnh mà dùng **thụt lề 4 khoảng trắng (4 spaces)** sau dấu hai chấm `:`:
- **Rẽ nhánh `if / elif / else`:** Kiểm tra lần lượt từ trên xuống dưới; ngay khi gặp nhánh đầu tiên đúng (`True`), thực thi khối đó và **bỏ qua toàn bộ các nhánh `elif / else` còn lại**.
- **Vòng lặp `for`:** Duyệt qua từng phần tử của một dãy hữu hạn hoặc bộ sinh `range(start, stop, step)` (lưu ý quy ước nửa mở kinh điển **`[start, stop)` — bao gồm `start`, KHÔNG bao gồm `stop`**! Ví dụ `range(0, 5)` sinh `0, 1, 2, 3, 4` gồm đúng $5 - 0 = 5$ số).
  - Dùng `enumerate(items)` khi cần cả `(chỉ_số, giá_trị)` thay vì viết `for i in range(len(items)):`.
  - Dùng `zip(list_a, list_b)` khi cần ghép đôi song song hai danh sách (ví dụ ghép từng `dự_đoán` với `nhãn_thật`).
- **Vòng lặp `while`:** Lặp chừng nào điều kiện còn đúng (dùng khi chưa biết trước số bước, như vòng lặp tối ưu Gradient Descent dừng khi sai số nhỏ hơn ngưỡng; bắt buộc đảm bảo biến điều kiện tiến tới điểm dừng!).
- `break` thoát hẳn khỏi vòng lặp gần nhất; `continue` bỏ qua phần còn lại của lượt hiện tại để nhảy sang lượt kế tiếp.

### 3.3. Quy tắc Phạm vi Biến LEGB (*Local → Enclosing → Global → Built-in*)
Khi bên trong một hàm bạn nhắc tới một tên biến `alpha`, Python dò tìm tên đó theo đúng thứ tự 4 tầng từ trong ra ngoài:
1. **L — Local:** Biến được gán hoặc là tham số ngay bên trong hàm hiện tại.
2. **E — Enclosing:** Biến trong thân hàm bao ngoài (khi viết hàm lồng trong hàm — nền tảng của *Closure/Decorator* ở Chương 2).
3. **G — Global:** Biến khai báo ở cấp cao nhất của tệp `.py` hiện tại (nên đặt tên hằng số IN HOA như `DEFAULT_LR = 1e-3`, tuyệt đối hạn chế sửa biến toàn cục từ bên trong hàm!).
4. **B — Built-in:** Các tên tích hợp sẵn của ngôn ngữ (`len`, `sum`, `max`, `min`, `range` — *cảnh báo:* đừng bao giờ đặt tên biến của bạn là `list = ...` hay `sum = 0` vì nó sẽ che khuất mất hàm `list()` và `sum()` gốc của Python!).

---

## 4. Triển khai từ đầu & Thực nghiệm Kiểm chứng

Đoạn mã dưới đây kết hợp toàn bộ kiến thức của bài để xây dựng một bộ tính chỉ số đánh giá phân loại nhị phân cơ bản (**Accuracy** và **F1-score** — những chỉ số bạn sẽ gặp xuyên suốt Machine Learning) từ danh sách nhãn dự đoán và nhãn thật, kèm kiểm chứng quy tắc LEGB và đoản mạch logic:

```python
from __future__ import annotations
import math

DEFAULT_DECIMALS: int = 4  # Biến hằng cấp Global (G trong LEGB)


def clean_prompt_text(raw_text: str | None, max_chars: int = 100) -> str:
    """Làm sạch chuỗi văn bản đầu vào: xử lý None, cắt khoảng trắng thừa và giới hạn độ dài."""
    if raw_text is None:
        return ""
    if max_chars <= 0:
        raise ValueError("max_chars phải là số nguyên dương")

    # Đoản mạch (short-circuit): chỉ tách và nối lại các từ khác rỗng
    words = raw_text.strip().split()
    normalized = " ".join(words)
    if len(normalized) > max_chars:
        return normalized[:max_chars]
    return normalized


def compute_binary_classification_metrics(
    y_true: list[int],
    y_pred: list[int],
) -> dict[str, float]:
    """Tính Accuracy, Precision, Recall và F1 từ đầu bằng vòng lặp zip, rẽ nhánh và phòng vệ chia 0.

    Quy ước nhãn: 1 là Dương tính (Positive), 0 là Âm tính (Negative).
    """
    if len(y_true) == 0 or len(y_true) != len(y_pred):
        raise ValueError("y_true và y_pred phải khác rỗng và có cùng độ dài")

    tp = 0  # True Positive:  thật = 1, đoán = 1
    fp = 0  # False Positive: thật = 0, đoán = 1 (Báo động giả)
    fn = 0  # False Negative: thật = 1, đoán = 0 (Bỏ sót!)
    tn = 0  # True Negative:  thật = 0, đoán = 0

    for idx, (truth, pred) in enumerate(zip(y_true, y_pred)):
        if truth not in (0, 1) or pred not in (0, 1):
            raise ValueError(f"Nhãn tại vị trí {idx} phải là 0 hoặc 1, nhận được ({truth}, {pred})")
        if truth == 1 and pred == 1:
            tp += 1
        elif truth == 0 and pred == 1:
            fp += 1
        elif truth == 1 and pred == 0:
            fn += 1
        else:
            tn += 1

    total = len(y_true)
    accuracy = (tp + tn) / total
    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1 = (2.0 * precision * recall / (precision + recall)) if (precision + recall) > 0.0 else 0.0

    return {
        "accuracy": round(accuracy, DEFAULT_DECIMALS),
        "precision": round(precision, DEFAULT_DECIMALS),
        "recall": round(recall, DEFAULT_DECIMALS),
        "f1": round(f1, DEFAULT_DECIMALS),
    }


if __name__ == "__main__":
    assert clean_prompt_text(None) == ""
    assert clean_prompt_text("   Học   Python   từ   đầu   ", max_chars=50) == "Học Python từ đầu"
    assert clean_prompt_text("Chuỗi rất dài", max_chars=5) == "Chuỗi"

    # Thử nghiệm với 6 mẫu: TP=2, FP=1, FN=1, TN=2 -> Acc=4/6=0.6667, Prec=2/3, Rec=2/3, F1=2/3
    metrics = compute_binary_classification_metrics(
        y_true=[1, 1, 1, 0, 0, 0],
        y_pred=[1, 1, 0, 1, 0, 0],
    )
    assert math.isclose(metrics["accuracy"], 0.6667, abs_tol=1e-4)
    assert math.isclose(metrics["f1"], 0.6667, abs_tol=1e-4)

    # Trường hợp biên: mô hình đoán toàn 0 (tp + fp == 0) -> không bị ZeroDivisionError!
    zero_pred_metrics = compute_binary_classification_metrics([1, 0], [0, 0])
    assert zero_pred_metrics["precision"] == 0.0 and zero_pred_metrics["f1"] == 0.0
    print("00a Metrics check:", metrics)
```

---

## 5. Các lỗi thường gặp của Người mới Bắt đầu (Common Mistakes)

1. **Nhầm `print(ket_qua)` với `return ket_qua`:** Nếu hàm chỉ có `print(x)` mà không có `return x`, Python mặc định trả về **`None`**. Khi bạn viết `diem = tinh_diem() + 1`, chương trình nổ ngay `TypeError: unsupported operand type(s) for +: 'NoneType' and 'int'`.
2. **Quên chuỗi `str` là Bất biến (*Immutable*):** Viết `s = "  AI  "; s.strip()` mà không gán lại `s = s.strip()` thì biến `s` vẫn giữ nguyên `"  AI  "` có khoảng trắng!
3. **Đặt tên biến đè lên hàm Built-in (`sum`, `list`, `max`, `id`, `type`):** Viết `sum = 10` xong ở dưới gọi `sum([1, 2, 3])` sẽ nổ `TypeError: 'int' object is not callable`. Hãy đặt tên rõ nghĩa như `total_sum`, `items`, `max_score`.
4. **Dùng `^` tưởng là lũy thừa:** Trong Python `10 ^ 2` là phép XOR nhị phân ra **`8`**, còn $10^2 = 100$ phải viết là **`10 ** 2`**!

---

## 6. Bài tập & Tự kiểm tra

- Thực hành các bài tập nhập môn tại **Phần 0** của [exercises/module-01-exercises.md](../exercises/module-01-exercises.md) và đối chiếu [solutions/module-01-solutions.md](../solutions/module-01-solutions.md).
- **Tự kiểm tra nhanh:** `range(2, 10, 3)` sinh ra chính xác những con số nào? Và biểu thức `(0 != 0) and (1 / 0 > 0)` khi chạy trong Python trả về `False` hay nổ `ZeroDivisionError`? *(Gợi ý: nhớ lại quy tắc đoản mạch của `and`!).*

---
⬅️ [Mục lục Module 01](../README.md) · ➡️ [Chương 00b – Container Cơ bản, Mutability, Tệp & Module](00b-core-containers-mutability-files-and-modules.md)
