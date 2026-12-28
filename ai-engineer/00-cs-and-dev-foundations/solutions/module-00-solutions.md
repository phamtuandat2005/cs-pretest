# Lời giải Tham khảo & Phân tích Chi tiết — Module 00

> Mọi lời giải lập trình dưới đây đã được thực thi và vượt qua 100% bộ kiểm thử tự động trên **CPython `3.13.6`**.

⬅️ [Đề bài tập Module 00](../exercises/module-00-exercises.md) · 📖 [Mục lục Module 00](../README.md) · 📚 [Tài liệu tham khảo](../references.md)

---

## Phần A — Lời giải Suy luận & Tính toán Thủ công

### Lời giải Bài 0.1 — Đổi hệ đếm & Bù 2
1. **Đổi `173` sang nhị phân 8-bit và Hex:**
   - Phân tích lũy thừa của 2: $173 = 128 + 32 + 8 + 4 + 1 = 1\cdot 2^7 + 0\cdot 2^6 + 1\cdot 2^5 + 0\cdot 2^4 + 1\cdot 2^3 + 1\cdot 2^2 + 0\cdot 2^1 + 1\cdot 2^0 \implies \mathbf{(10101101)_2}$.
   - Gom nhóm 4 bit sang Hex: `1010` $= 8 + 2 = 10 \rightarrow \text{A}$; `1101` $= 8 + 4 + 1 = 13 \rightarrow \text{D} \implies \mathbf{\text{0xAD}}$.
2. **Giải mã `11100110`:**
   - Hiểu là **không dấu (`uint8`)**: $128 + 64 + 32 + 0 + 0 + 4 + 2 + 0 = \mathbf{230}$.
   - Hiểu là **có dấu bù 2 (`int8`)**: bit đầu tiên mang trọng số $-128 \implies -128 + (64 + 32 + 4 + 2) = -128 + 102 = \mathbf{-26}$ *(lưu ý nhanh: $230 - 2^8 = 230 - 256 = -26$)*.

### Lời giải Bài 0.2 — Dự toán VRAM cho Mô hình 14 Tỷ Tham số ($14 \times 10^9$)
1. **Tính dung lượng trọng số:**
   - `float32` (`4 B`): $14 \times 10^9 \times 4 = 56 \times 10^9\text{ B} = \mathbf{56.00\text{ GB}}$ (thập phân); chia cho $2^{30} = 1{,}073{,}741{,}824 \implies \mathbf{52.15\text{ GiB}}$.
   - `bfloat16` (`2 B`): $14 \times 10^9 \times 2 = 28 \times 10^9\text{ B} = \mathbf{28.00\text{ GB}} \approx \mathbf{26.08\text{ GiB}}$.
   - `int4` (`0.5 B` $\times 1.15$ overhead): $14 \times 10^9 \times 0.5 \times 1.15 = 8.05 \times 10^9\text{ B} = \mathbf{8.05\text{ GB}} \approx \mathbf{7.50\text{ GiB}}$.
2. **Khả năng nạp trên 1 GPU `24 GiB VRAM` (ngân sách tối đa cho trọng số là `24 - 4 = 20 GiB`):**
   - Cả `float32` (`52.15 GiB`) lẫn `bfloat16` (`26.08 GiB`) đều vượt quá `24 GiB` (nạp thẳng sẽ nổ `Out of Memory`). **Chỉ có chế độ lượng tử hóa 4-bit (`~7.50 GiB <= 20 GiB`)** nạp vừa và còn dư rộng rãi `~16.5 GiB` cho KV Cache ngữ cảnh dài!

### Lời giải Bài 0.3 — Đếm bước & Phân tích Big-O
1. **Cộng phần tử đầu và cuối mảng:** Chỉ gồm 2 lần truy cập địa chỉ trực tiếp và 1 phép cộng (3 phép toán cố định dù $n = 10$ hay $n = 10^9$) $\implies$ Thời gian **$O(1)$**, bộ nhớ phụ **$O(1)$**.
2. **Vòng ngoài $n$ lần, vòng trong hằng số `5` lần:** Tổng số bước là $5n$. Bỏ hằng số nhân `5` $\implies$ Thời gian vẫn là **$O(n)$** (tuyến tính, **không phải** $O(n^2)$ vì vòng trong không tăng theo $n$!), bộ nhớ phụ **$O(1)$**.
3. **Kiểm tra $n$ từ bằng cách quét tuần tự từ điển $n$ từ:** Tệ nhất mỗi từ quét đủ $n$ mục từ điển $\implies n \times n = n^2$ phép so sánh $\implies$ Thời gian **$O(n^2)$**, bộ nhớ phụ $O(1)$. **Cải tiến:** Đưa $n$ từ của từ điển vào một bảng băm (`set`) một lần ở đầu tốn $O(n)$ thời gian và $O(n)$ bộ nhớ phụ, sau đó tra cứu từng từ trong $n$ từ chỉ tốn $n \times O(1) = O(n)$ $\implies$ Tổng thời gian giảm xuống **$O(n)$** kỳ vọng!

---

## Phần B — Phân tích Bug & Reference Solution Đạt Automated Tests

### Lời giải Bài 0.4 — Phân tích 2 lỗi chết người trong `buggy_binary_search`
1. **Với `buggy_binary_search([10], 10)`:** Khởi tạo `left = 0, right = 0`. Vì điều kiện vòng lặp viết thiếu dấu bằng (`while left < right:` tức `0 < 0` là `False`), vòng lặp **không chạy lần nào** và trả về sai **`-1`** ngay cho phần tử đang nằm trước mắt!
2. **Với `buggy_binary_search([10, 20], 20)`:**
   - Bước 1: `left = 0, right = 1` (`0 < 1` đúng) $\rightarrow$ `mid = (0 + 1) // 2 = 0`. Ta có `sorted_nums[0] = 10 < 20`, nhánh `elif` gán `left = mid = 0`!
   - Bước 2: `left` vẫn là `0`, `right` vẫn là `1` $\rightarrow$ `mid` lại bằng `0` $\rightarrow$ lại gán `left = 0`!
   - Bước 3..$\infty$: `(0, 1, 0)` lặp lại mãi mãi — **Treo cứng trong vòng lặp vô hạn (*Infinite Loop*)** vì phép chia nguyên làm tròn xuống khiến `mid == left` khi `right == left + 1`! Bắt buộc phải tiến biên lên `left = mid + 1`.

### Lời giải Bài 0.5 — Reference Solution (Đã Kiểm thử Tự động)

```python
from __future__ import annotations
import math

GIB_BYTES = float(1 << 30)  # 2^30 = 1_073_741_824 bytes


def estimate_tensor_gib(shape: tuple[int, ...], bytes_per_element: int) -> float:
    """Reference Solution: nhân tích số phần tử các chiều rồi quy đổi sang GiB nhị phân."""
    if not shape:
        raise ValueError("shape không được rỗng (vô hướng bậc 0 biểu diễn riêng hoặc dùng (1,))")
    if bytes_per_element <= 0:
        raise ValueError("bytes_per_element phải > 0")

    num_elements = 1
    for dim in shape:
        if dim < 0:
            raise ValueError(f"Kích thước chiều không được âm: {dim}")
        num_elements *= dim

    total_bytes = num_elements * bytes_per_element
    return total_bytes / GIB_BYTES


def find_first_occurrence(sorted_nums: list[int], target: int) -> int:
    """Reference Solution: khi gặp sorted_nums[mid] == target, ghi nhận ứng viên rồi TIẾP TỤC ép biên phải
    `right = mid - 1` để tìm xem bên trái còn bản sao nào có chỉ số nhỏ hơn nữa không -> giữ trọn O(log n)!
    *(Nếu gặp mid rồi dùng vòng while lùi từng bước sang trái sẽ bị suy biến về O(n) khi mảng toàn số 5!)*
    """
    left = 0
    right = len(sorted_nums) - 1
    first_idx = -1

    while left <= right:
        mid = left + (right - left) // 2
        val = sorted_nums[mid]
        if val == target:
            first_idx = mid
            right = mid - 1  # tiếp tục tìm nửa trái để lấy chỉ số xuất hiện ĐẦU TIÊN
        elif val < target:
            left = mid + 1
        else:
            right = mid - 1

    return first_idx


def run_automated_tests() -> None:
    assert math.isclose(estimate_tensor_gib((1024, 1024, 256), 4), 1.0, rel_tol=1e-12)
    assert estimate_tensor_gib((0, 1024), 4) == 0.0
    for bad_args in (((), 4), ((10, -2), 4), ((10, 10), 0)):
        try:
            estimate_tensor_gib(*bad_args)
            raise AssertionError(f"Phải ném ValueError cho {bad_args}")
        except ValueError:
            pass

    assert find_first_occurrence([], 5) == -1
    assert find_first_occurrence([5], 5) == 0
    assert find_first_occurrence([2, 5, 5, 5, 5, 9], 5) == 1
    assert find_first_occurrence([5, 5, 5, 5], 5) == 0
    assert find_first_occurrence([1, 3, 7, 9], 6) == -1


if __name__ == "__main__":
    run_automated_tests()
    print("Module 00 Reference Solutions: ALL AUTOMATED TESTS PASSED!")
```

---

## Phần C — Giải thích Trắc nghiệm & Phân tích Phương án Nhiễu

### Lời giải Bài 0.6 — `float16` vs `bfloat16`
- **Đáp án đúng: B.**
- **Giải thích:** Tổng 16 bit phải chia cho `1 bit dấu + mũ + định trị`. `float16` chọn `(1, 5, 10)` nên số mũ dương tối đa sau khi trừ bias 15 chỉ là $2^{15} \times (2 - 2^{-10}) = 65{,}504$ — gradient hoặc tổng tích vô hướng Attention chưa chia tỉ lệ rất dễ vượt ngưỡng này biến thành `inf`. `bfloat16` (*Brain Floating Point* do Google Brain thiết kế cho Deep Learning) chọn `(1, 8, 7)` giữ nguyên **8 bit mũ y hệt `float32`** ($\sim 3.4 \times 10^{38}$), chấp nhận bước làm tròn phần lẻ thô hơn (mạng nơ-ron chịu nhiễu lượng tử hóa nhỏ tốt nhưng sập ngay khi gặp `inf`/`NaN`!).
- **Vì sao các đáp án khác sai:** *A* sai vì `bfloat16` vẫn có 1 bit dấu biểu diễn số âm; *C* sai vì `bfloat16` vẫn là nhị phân cơ số 2; *D* sai vì cắt từ 64 bit xuống 16 bit chắc chắn là nén có mất thông tin (*lossy*).

### Lời giải Bài 0.7 — Lộ Khóa Bí mật trong Lịch sử Git
- **Đáp án đúng: C.**
- **Giải thích:** Mỗi commit trong Git là một bản chụp bất biến được định danh bằng mã băm SHA. Commit thứ hai xóa tệp `.env` chỉ tạo một bản chụp mới không có tệp đó, còn bản chụp ở commit thứ nhất vẫn nằm công khai trên máy chủ và có thể đã bị các dịch vụ thu thập dữ liệu lưu bản sao ngay trong vài chục giây đầu tiên.
- **Vì sao các đáp án khác sai:** *A* nhầm giao diện thư mục hiện tại với toàn bộ kho lịch sử `.git`; *B* sai vì `.gitignore` chỉ bảo Git bỏ qua các tệp **chưa từng được theo dõi (*untracked*)**, không có tác dụng xóa lịch sử quá khứ; *D* sai vì đổi tên repo không làm thay đổi chuỗi khóa bí mật bên phía nhà cung cấp API.

### Lời giải Bài 0.8 — Quan hệ Kế thừa `bool` $\subset$ `int` trong Python
- **Đáp án đúng: C.**
- **Giải thích:** Vì lý do lịch sử từ Python 2.2/2.3 (khi Python chưa có kiểu `bool` riêng mà dùng `1` và `0`), lớp `bool` được thiết kế kế thừa từ `int` (`isinstance(True, int) == True` và `True + True == 2`). Trong kiểm chứng dữ liệu đầu vào cho AI pipeline, luôn phải tách kiểm tra `not isinstance(x, bool)` nếu không muốn cờ `True/False` lọt vào cột số học!
- **Vì sao các đáp án khác sai:** *A* sai vì `isinstance` hỗ trợ truyền một `tuple` các kiểu hợp lệ; *B* và *D* trái ngược trực tiếp với Data Model chính thức của Python.
