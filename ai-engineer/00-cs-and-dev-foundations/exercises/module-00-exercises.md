# Bài tập Thực hành — Module 00: Nền tảng Khoa học Máy tính & Môi trường Phát triển

> **Hướng dẫn làm bài:** Bộ bài tập phân tầng theo 4 cấp độ nhận thức (Nhận biết & Tính tay → Đọc hiểu & Dự đoán kết quả → Tự lập trình từ Starter Code có Automated Tests → Chẩn đoán lỗi & Trắc nghiệm). Hãy tự hoàn thiện các hàm `Starter Code` và chạy hàm `run_tests()` đạt thông báo `ALL TESTS PASSED` trước khi mở tệp lời giải tham khảo!

⬅️ [Mục lục Module 00](../README.md) · ✅ [Lời giải Tham khảo (`solutions/`)](../solutions/module-00-solutions.md) · 📚 [Tài liệu tham khảo](../references.md)

---

## Phần A — Nhận biết, Thông hiểu & Tính toán Thủ công (Bài 01 & Bài 02)

- **Bài 0.1 (Đổi hệ đếm & Bù 2):**
  1. Đổi số nguyên không dấu thập phân `173` sang biểu diễn nhị phân 8-bit và thập lục phân (Hex).
  2. Chuỗi 8 bit `11100110` khi hiểu là **số không dấu (`uint8`)** có giá trị bằng bao nhiêu, và khi hiểu là **số có dấu bù 2 (`int8`)** có giá trị bằng bao nhiêu?
- **Bài 0.2 (Dự toán Bộ nhớ Phần cứng cho Mô hình AI):**
  Một mô hình ngôn ngữ có **14 tỷ tham số ($14 \times 10^9$)**.
  1. Tính dung lượng lưu trữ riêng phần trọng số tĩnh theo cả hai đơn vị **`GB` (thập phân, $10^9$ B)** và **`GiB` (nhị phân, $2^{30}$ B)** ở 3 chế độ: `float32` (4 B/tham số), `bfloat16` (2 B/tham số) và lượng tử hóa `int4` (0.5 B/tham số, giả sử cộng thêm `15%` chi phí lưu hệ số tỉ lệ theo khối).
  2. Với một card GPU có `24 GiB VRAM` (giả sử cần dành tối thiểu `4 GiB VRAM` cho bộ đệm ngữ cảnh KV Cache và hệ thống), chế độ nào ở trên có thể nạp vừa mô hình lên duy nhất 1 card GPU này?
- **Bài 0.3 (Đếm bước & Phân tích Big-O):** Xác định độ phức tạp thời gian và bộ nhớ phụ theo $n$ của 3 quy trình sau (giải thích ngắn gọn số phép toán):
  1. Lấy phần tử đầu tiên và phần tử cuối cùng của một mảng dài $n$ rồi cộng lại.
  2. Vòng lặp ngoài chạy $i$ từ $0$ đến $n-1$; bên trong có vòng lặp chạy $j$ từ $0$ đến **hằng số cố định `5`** (không phụ thuộc $n$).
  3. Với mỗi từ trong danh sách $n$ từ của văn bản, quét từ đầu đến cuối một danh sách từ điển dài $n$ từ để kiểm tra xem từ đó có đúng chính tả không. Làm thế nào để cải tiến quy trình (3) từ $O(n^2)$ xuống $O(n)$?

---

## Phần B — Đọc hiểu Code, Tìm lỗi & Tự Cài đặt với Automated Tests (Bài 01 – Bài 04)

### Bài 0.4 — Dự đoán kết quả & Sửa lỗi Tìm kiếm Nhị phân

Đọc đoạn code tìm kiếm nhị phân có lỗi dưới đây:

```python
def buggy_binary_search(sorted_nums: list[int], target: int) -> int:
    left = 0
    right = len(sorted_nums) - 1
    while left < right:              # <-- Điểm nghi vấn 1
        mid = (left + right) // 2
        if sorted_nums[mid] == target:
            return mid
        elif sorted_nums[mid] < target:
            left = mid               # <-- Điểm nghi vấn 2
        else:
            right = mid - 1
    return -1
```

1. **Không chạy máy, hãy truy vết bằng tay:**
   - Điều gì xảy ra khi gọi `buggy_binary_search([10], 10)` (danh sách chỉ có 1 phần tử đúng bằng `target`)?
   - Điều gì xảy ra khi gọi `buggy_binary_search([10, 20], 20)`? Giá trị `(left, right, mid)` ở bước 1, bước 2, bước 3 là gì?
2. Viết lại hàm đúng trong khung **Starter Code** của Bài 0.5 bên dưới.

### Bài 0.5 — Lập trình từ Starter Code (Kèm Bộ Kiểm thử Tự động)

Sao chép khung **Starter Code** dưới đây vào tệp cục bộ của bạn, thay thế phần `raise NotImplementedError(...)` bằng mã của bạn (không sửa hàm `run_automated_tests`), và chạy để kiểm chứng:

```python
from __future__ import annotations
import math


# ==================== STARTER CODE (HỌC VIÊN HOÀN THIỆN) ====================
def estimate_tensor_gib(shape: tuple[int, ...], bytes_per_element: int) -> float:
    """Tính dung lượng bộ nhớ của một mảng đa chiều theo đơn vị nhị phân GiB (chia cho 2^30).

    - Ném ValueError nếu `shape` rỗng, có chiều < 0, hoặc `bytes_per_element <= 0`.
    """
    raise NotImplementedError("Hãy tự cài đặt hàm estimate_tensor_gib")


def find_first_occurrence(sorted_nums: list[int], target: int) -> int:
    """Biến thể Tìm kiếm nhị phân O(log n): trả về CHỈ SỐ ĐẦU TIÊN (nhỏ nhất) bằng `target`.

    Ví dụ: với [2, 5, 5, 5, 9] và target=5 -> phải trả về 1 (không phải 2!).
    Nếu không tồn tại -> trả về -1. Yêu cầu độ phức tạp thời gian O(log n).
    """
    raise NotImplementedError("Hãy tự cài đặt hàm find_first_occurrence trong O(log n)")


# ==================== AUTOMATED TESTS (KHÔNG CHỈNH SỬA) ====================
def run_automated_tests() -> None:
    # 1. Kiểm thử estimate_tensor_gib
    # 1024 x 1024 x 256 phần tử x 4 bytes = 2^30 bytes = đúng 1.0 GiB!
    assert math.isclose(estimate_tensor_gib((1024, 1024, 256), 4), 1.0, rel_tol=1e-12)
    assert estimate_tensor_gib((0, 1024), 4) == 0.0
    for bad_args in (((), 4), ((10, -2), 4), ((10, 10), 0)):
        try:
            estimate_tensor_gib(*bad_args)
            raise AssertionError(f"Phải ném ValueError cho {bad_args}")
        except ValueError:
            pass

    # 2. Kiểm thử find_first_occurrence
    assert find_first_occurrence([], 5) == -1
    assert find_first_occurrence([5], 5) == 0
    assert find_first_occurrence([2, 5, 5, 5, 5, 9], 5) == 1
    assert find_first_occurrence([5, 5, 5, 5], 5) == 0
    assert find_first_occurrence([1, 3, 7, 9], 6) == -1
    print("ALL AUTOMATED TESTS PASSED!")
```

---

## Phần C — Trắc nghiệm Kiểm tra Kiến thức (Chọn 1 đáp án đúng & Giải thích các phương án sai)

- **Bài 0.6 (`float16` vs `bfloat16` trong Huấn luyện AI):** Tại sao khi huấn luyện mô hình ngôn ngữ lớn ở độ chính xác 16-bit, kiểu **`bfloat16`** giảm thiểu đáng kể nguy cơ nổ giá trị thành vô cực (`inf`) so với **`float16`**, dù cả hai đều chiếm đúng `2 bytes` (16 bits) mỗi tham số?
  - **A.** Vì `bfloat16` không có bit dấu nên dành toàn bộ 16 bit cho số dương.
  - **B.** Vì `bfloat16` phân bổ **8 bit cho phần số mũ** (bằng đúng 8 bit số mũ của `float32`, đạt miền giá trị tối đa $\sim 3.4 \times 10^{38}$), đánh đổi việc giảm bit định trị lẻ xuống 7 bit; trong khi `float16` chỉ có **5 bit số mũ** nên tràn thành `inf` ngay khi vượt `65.504`.
  - **C.** Vì `bfloat16` lưu dữ liệu ở hệ thập phân cơ số 10 nên `0.1 + 0.2 == 0.3` chính xác tuyệt đối.
  - **D.** Vì `bfloat16` tự động nén lossless mọi số `float64` mà không mất bất kỳ chữ số thập phân nào.

- **Bài 0.7 (Bảo mật Git & Khóa Bí mật `.env`):** Một sinh viên lỡ `git add .env`, `git commit` và `git push` tệp chứa khóa API thật lên repository GitHub công khai. Năm phút sau phát hiện ra, sinh viên xóa tệp `.env`, thêm `.env` vào `.gitignore`, rồi tạo một commit mới `"Remove .env"` đẩy lên. Hệ thống hiện tại đã an toàn chưa?
  - **A.** Hoàn toàn an toàn vì tệp `.env` không còn hiển thị ở nhánh `main` hiện tại trên trang chủ GitHub.
  - **B.** Hoàn toàn an toàn vì `.gitignore` tự động xóa toàn bộ lịch sử các commit trong quá khứ trên máy chủ GitHub.
  - **C.** **KHÔNG AN TOÀN:** Khóa API vẫn nằm nguyên vẹn dưới dạng văn bản rõ trong **lịch sử commit cũ** của đồ thị Git (bất kỳ ai hoặc bot tự động nào chạy `git log -p` đều đọc được ngay!). Bắt buộc phải **thu hồi / hủy (Revoke & Rotate) khóa API đó ngay lập tức** trên trang quản trị nhà cung cấp, sau đó mới dọn lịch sử Git nếu cần.
  - **D.** Chỉ cần đổi tên repository trên GitHub là khóa API cũ tự đổi giá trị.

- **Bài 0.8 (Đọc Traceback & Kiểm tra Kiểu trong Python):** Một lập trình viên viết hàm kiểm tra đầu vào `if isinstance(x, (int, float)):` để chỉ nhận các con số đưa vào tính điểm trung bình. Khi dữ liệu bẩn truyền giá trị logic `x = True` vào, điều gì xảy ra trong Python?
  - **A.** Python ném `SyntaxError` vì `isinstance` không nhận tuple kiểu dữ liệu.
  - **B.** Điều kiện trả về `False` và từ chối `True` đúng như mong muốn.
  - **C.** Điều kiện trả về **`True`** và cho lọt qua (coi `True` như số `1`), bởi trong hệ phân cấp kiểu của Python **`bool` là lớp con trực tiếp của `int`** (`issubclass(bool, int) == True`)! Muốn loại trừ `bool`, phải kiểm tra `not isinstance(x, bool)` trước.
  - **D.** Python tự động biến `True` thành `NaN`.
