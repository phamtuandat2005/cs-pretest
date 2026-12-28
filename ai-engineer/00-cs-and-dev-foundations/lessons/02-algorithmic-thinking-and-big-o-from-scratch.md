# Bài 02. Tư duy Giải thuật, Đếm bước thực thi và Độ phức tạp Big-O Trực quan

> **Một câu tóm tắt cốt lõi:** Phần cứng nhanh hơn chỉ giúp chương trình chạy nhanh gấp vài lần, nhưng thay đổi thuật toán từ $O(n^2)$ sang $O(n)$ hay $O(\log n)$ có thể rút ngắn thời gian chạy từ nhiều ngày xuống vài phần nghìn giây.

- **Mục tiêu học tập (Learning Objectives):**
  - Hiểu bản chất của một **Giải thuật (Algorithm)** và rèn luyện cách chia nhỏ bài toán, xác định điều kiện dừng và xử lý trường hợp biên (*Edge Cases*).
  - Tự đếm số phép toán cơ sở theo kích thước dữ liệu $n$ và hiểu trực quan ký hiệu tiệm cận **Big-O** cho cả **Độ phức tạp thời gian (*Time Complexity*)** và **Độ phức tạp không gian bộ nhớ (*Space Complexity*)**.
  - Tự cài đặt và thực nghiệm so sánh Tìm kiếm tuần tự $O(n)$ với Tìm kiếm nhị phân $O(\log n)$, cũng như Phát hiện trùng lặp ngây thơ $O(n^2)$ với Bảng đánh dấu $O(n)$.
- **Kiến thức tiên quyết (Prerequisites):** [Bài 01 – Kiến trúc Máy tính & Biểu diễn Dữ liệu](01-computer-architecture-cpu-ram-gpu-and-data-representation.md).
- **Thời lượng tự học ước tính:** ~75 phút.

---

## 1. Đặt vấn đề thực tế (Problem Statement)

Giả sử bạn viết một bước tiền xử lý dữ liệu để loại bỏ các câu trùng lặp trước khi huấn luyện mô hình ngôn ngữ. Khi chạy thử trên tệp mẫu nhỏ gồm $1.000$ câu, chương trình chạy xong trong **`0.05 giây`** — bạn tin rằng code đã rất ổn và đẩy lên máy chủ xử lý kho dữ liệu thật gồm $1.000.000$ câu (lớn gấp $1.000$ lần).

Bạn kỳ vọng thời gian chạy sẽ tăng $1.000$ lần, tức khoảng $50$ giây. Thế nhưng máy chủ chạy suốt **14 giờ đồng hồ** vẫn chưa xong!

Tại sao dữ liệu chỉ tăng $1.000$ lần mà thời gian lại phình lên gấp **$1.000.000$ lần** ($0.05\text{ s} \times 10^6 = 50.000\text{ s} \approx 13.9\text{ giờ}$)? Nguyên nhân là đoạn code đã so sánh từng câu với tất cả các câu đứng trước nó. Công cụ toán học giúp bạn dự báo chính xác thảm họa này **trước khi chạy một dòng code nào** chính là phân tích độ phức tạp **Big-O**.

---

## 2. Trực giác & Mô hình tư duy (Intuition)

Hãy nghĩ về bài toán tìm tên một người bạn trong cuốn danh bạ điện thoại dày $1.024$ trang đã được **sắp xếp theo thứ tự bảng chữ cái A → Z**:
- **Cách 1 — Lật từng trang từ trang 1 (*Linear Search*):** Tệ nhất bạn phải đọc cả $1.024$ trang. Nếu cuốn danh bạ dày gấp đôi lên $2.048$ trang, công sức tệ nhất tăng gấp đôi lên $2.048$ trang.
- **Cách 2 — Mở chính giữa cuốn sách (*Binary Search*):** Mở trang $512$. Nếu chữ cái cần tìm đứng sau chữ cái ở trang $512$, bạn **vứt bỏ ngay lập tức nửa đầu $512$ trang** mà không cần nhìn tới chúng! Mỗi lần mở, số trang còn lại giảm đi một nửa:
  $$1024 \rightarrow 512 \rightarrow 256 \rightarrow 128 \rightarrow 64 \rightarrow 32 \rightarrow 16 \rightarrow 8 \rightarrow 4 \rightarrow 2 \rightarrow 1$$
  Chỉ tốn tối đa **10 lần mở**! Và điều kỳ diệu nhất: nếu cuốn danh bạ dày gấp đôi lên $2.048$ trang, bạn chỉ tốn thêm đúng **1 lần mở nữa** (tổng 11 lần)!

```mermaid
flowchart LR
    G1["O(1) — Hằng số<br/>Lấy phần tử mảng theo vị trí a[i]"] --> G2["O(log n) — Logarit<br/>Tìm kiếm nhị phân (chia đôi mỗi bước)"]
    G2 --> G3["O(n) — Tuyến tính<br/>Đọc qua danh sách 1 lượt"]
    G3 --> G4["O(n log n) — Tuyến tính-Log<br/>Sắp xếp hiệu quả (Timsort / MergeSort)"]
    G4 --> G5["O(n^2) — Bậc hai<br/>2 vòng lặp lồng nhau quét mọi cặp"]
    G5 --> G6["O(2^n) — Hàm mũ<br/>Thử vét cạn mọi tập con (bùng nổ tổ hợp)"]
```

---

## 3. Lý thuyết Hệ thống: Giải thuật và Ký hiệu Tiệm cận Big-O

### 3.1. Ba tính chất bắt buộc của một Giải thuật (*Algorithm*) đúng
Một giải thuật là một quy trình gồm các bước xác định để biến **Đầu vào (*Input*)** thành **Đầu ra (*Output*)**, phải thỏa mãn:
1. **Tính rõ ràng (*Definiteness*):** Mỗi bước không mơ hồ (không thể ra lệnh cho máy *"chọn đại một số gần đúng"* mà không định nghĩa quy tắc chọn).
2. **Tính dừng hữu hạn (*Finiteness*):** Luôn kết thúc sau một số hữu hạn bước trên mọi đầu vào hợp lệ (không bị rơi vào vòng lặp vô tận).
3. **Tính đúng đắn kể cả ở trường hợp biên (*Edge-case Correctness*):** Vẫn trả lời đúng khi danh sách rỗng `[]`, danh sách chỉ có 1 phần tử `[42]`, toàn bộ phần tử bằng nhau, hoặc giá trị cần tìm không tồn tại.

### 3.2. Vì sao ta đếm "số bước tăng theo $n$" thay vì bấm đồng hồ đo giây?
Nếu bấm đồng hồ, cùng một thuật toán chạy trên siêu máy tính mất `0.01 giây` nhưng trên laptop cũ mất `0.5 giây`. Để đánh giá **bản thân thuật toán** độc lập với máy mạnh hay yếu, Khoa học máy tính đếm số phép toán cơ sở (so sánh, cộng/nhân, gán biến) theo kích thước dữ liệu đầu vào $n$, rồi giữ lại **bậc tăng trưởng chiếm ưu thế nhất khi $n$ rất lớn**, bỏ qua hằng số nhân và các bậc thấp hơn — ký hiệu là **$O(\cdot)$** (*Big-O Notation*):
- Nếu tổng số bước là $T(n) = 3n^2 + 10n + 50$: khi $n = 10{,}000$, hạng tử $3n^2 = 300{,}000{,}000$ áp đảo hoàn toàn $10n = 100{,}000$ và $50$. Vì vậy tốc độ tăng trưởng thuộc lớp **$O(n^2)$**.

---

## 4. Nền tảng Toán học & Ví dụ Tính tay So sánh Quy mô

*(Giải thích nhanh ký hiệu $\log_2 n$ cho người mới: $\log_2 n$ trả lời câu hỏi **"Phải nhân số 2 với chính nó bao nhiêu lần để được $n$?"**, hay tương đương **"Phải chia đôi $n$ bao nhiêu lần để giảm về $1$?"**. Ví dụ $2^3 = 8 \implies \log_2 8 = 3$; $2^{10} = 1{,}024 \implies \log_2 1{,}024 = 10$; $2^{20} = 1{,}048{,}576 \implies \log_2(10^6) \approx 20$).*

### Bảng đối chiếu số phép toán thực tế khi $n$ tăng lên

Giả sử một nhân CPU thực hiện được khoảng $10^8$ (`100 triệu`) bước lặp đơn giản trong **1 giây**:

| Lớp độ phức tạp | $n = 100$ | $n = 10.000$ | $n = 1.000.000$ ($10^6$) | Ý nghĩa thực tế trong hệ thống AI |
|---|---|---|---|---|
| **$O(1)$** *(Hằng số)* | $1$ bước | $1$ bước | $1$ bước (~0.01 $\mu$s) | Truy cập phần tử mảng theo chỉ số, tra bảng băm trung bình |
| **$O(\log_2 n)$** *(Logarit)* | $\sim 7$ bước | $\sim 14$ bước | **$\sim 20$ bước** (~0.2 $\mu$s) | Tìm kiếm nhị phân trên mảng đã sắp xếp, duyệt cây cân bằng |
| **$O(n)$** *(Tuyến tính)* | $100$ bước | $10^4$ bước | **$10^6$ bước** (~10 ms) | Đọc qua tập dữ liệu 1 lần, tính điểm Cosine 1 câu hỏi với $n$ vector |
| **$O(n \log_2 n)$** | $\sim 665$ bước | $\sim 1.3 \times 10^5$ | **$\sim 2 \times 10^7$ bước** (~0.2 s) | Sắp xếp mảng điểm số để xếp hạng kết quả |
| **$O(n^2)$** *(Bậc hai)* | $10^4$ bước | $10^8$ bước (~1 s) | **$10^{12}$ bước (~2.8 giờ!)** | Self-Attention trên chuỗi dài $n$ token; so sánh vét cạn mọi cặp văn bản |

> **Liên hệ trực tiếp tới LLM hiện đại:** Cơ chế *Self-Attention* của Transformer cho mỗi token trong chuỗi dài $n$ nhìn sang tất cả $n$ token khác nên có độ phức tạp **$O(n^2)$** theo chiều dài ngữ cảnh! Đó chính là lý do tăng cửa sổ ngữ cảnh từ `4.000` token lên `128.000` token (gấp $32\times$) làm khối lượng phép toán Attention pha Prefill tăng gấp $32^2 = \mathbf{1.024\text{ lần}}$!

### Phân biệt Độ phức tạp Thời gian (*Time*) và Không gian Bộ nhớ phụ (*Auxiliary Space*)
- **Time Complexity:** Số bước tính toán tăng như thế nào theo $n$.
- **Auxiliary Space Complexity:** Thuật toán cần **cấp phát thêm bao nhiêu ô nhớ tạm** ngoài dữ liệu đầu vào. Thường tồn tại sự đánh đổi kinh điển **Không gian ↔ Thời gian (*Space–Time Trade-off*)**: chấp nhận tốn thêm $O(n)$ RAM lưu một bảng tra cứu nhanh để hạ thời gian chạy từ $O(n^2)$ xuống $O(n)$!

---

## 5. Cơ chế hoạt động bên trong: Truy vết Từng bước Tìm kiếm Nhị phân

Cho mảng đã sắp xếp tăng dần `arr = [4, 9, 15, 22, 38, 47, 60]` (7 phần tử, chỉ số từ `0` đến `6`), cần tìm vị trí của `target = 47`:
1. Khởi tạo biên trái `left = 0`, biên phải `right = 6`.
2. **Bước 1:** Điểm giữa `mid = (0 + 6) // 2 = 3`. Kiểm tra `arr[3] == 22`. Vì `22 < 47` và mảng tăng dần, mọi phần tử từ chỉ số `0..3` đều nhỏ hơn `47` $\Rightarrow$ dịch biên trái lên **`left = mid + 1 = 4`** (loại bỏ nửa trái).
3. **Bước 2:** `left = 4, right = 6` $\Rightarrow$ `mid = (4 + 6) // 2 = 5`. Kiểm tra `arr[5] == 47 == target` $\Rightarrow$ **Tìm thấy tại chỉ số `5` sau đúng 2 lần so sánh!**
4. Nếu `left > right` mà vẫn chưa khớp: khẳng định chắc chắn phần tử không tồn tại, trả về `-1`.

---

## 6. Triển khai từ đầu (Implementation From Scratch)

Đoạn mã dưới đây cài đặt từ đầu các thuật toán kèm **bộ đếm số bước so sánh thực tế (`steps`)** để bạn kiểm chứng tận mắt bảng toán học ở Mục 4:

```python
from __future__ import annotations
import time


def linear_search_with_steps(sorted_arr: list[int], target: int) -> tuple[int, int]:
    """Tìm kiếm tuần tự O(n) thời gian, O(1) bộ nhớ phụ. Trả về (index, số_bước_so_sánh)."""
    steps = 0
    for idx, value in enumerate(sorted_arr):
        steps += 1
        if value == target:
            return idx, steps
    return -1, steps


def binary_search_with_steps(sorted_arr: list[int], target: int) -> tuple[int, int]:
    """Tìm kiếm nhị phân O(log n) thời gian, O(1) bộ nhớ phụ trên mảng ĐÃ SẮP XẾP TĂNG DẦN."""
    left = 0
    right = len(sorted_arr) - 1
    steps = 0

    while left <= right:
        steps += 1
        # Công thức left + (right - left) // 2 tránh tràn số nguyên ở các ngôn ngữ cố định 32-bit
        mid = left + (right - left) // 2
        mid_val = sorted_arr[mid]
        if mid_val == target:
            return mid, steps
        if mid_val < target:
            left = mid + 1
        else:
            right = mid - 1

    return -1, steps


def has_duplicate_quadratic(items: list[int]) -> tuple[bool, int]:
    """Kiểm tra trùng lặp ngây thơ bằng 2 vòng lặp lồng nhau: O(n^2) thời gian, O(1) bộ nhớ phụ."""
    steps = 0
    n = len(items)
    for i in range(n):
        for j in range(i + 1, n):
            steps += 1
            if items[i] == items[j]:
                return True, steps
    return False, steps


def has_duplicate_linear(items: list[int]) -> tuple[bool, int]:
    """Đánh đổi O(n) bộ nhớ phụ (tập băm `seen`) để hạ thời gian xuống O(n) kỳ vọng!"""
    seen: set[int] = set()
    steps = 0
    for x in items:
        steps += 1
        if x in seen:
            return True, steps
        seen.add(x)
    return False, steps


if __name__ == "__main__":
    # 1. Kiểm tra các trường hợp biên (rỗng, 1 phần tử, đầu, cuối, không tồn tại)
    assert binary_search_with_steps([], 10)[0] == -1
    assert binary_search_with_steps([10], 10)[0] == 0
    assert binary_search_with_steps([4, 9, 15, 22, 38, 47, 60], 47) == (5, 2)

    # 2. Thực nghiệm đếm bước trên N = 1.000.000 phần tử (trường hợp xấu nhất: phần tử lớn hơn cuối mảng)
    big_data = list(range(0, 2_000_000, 2))  # 1.000.000 số chẵn (0 .. 1.999.998)
    idx_lin, steps_lin = linear_search_with_steps(big_data, 2_000_001)
    idx_bin, steps_bin = binary_search_with_steps(big_data, 2_000_001)
    assert idx_lin == -1 and idx_bin == -1
    assert steps_lin == 1_000_000 and steps_bin == 20  # 1.000.000 bước vs tối đa đúng 20 bước!

    # 3. Thực nghiệm O(n^2) vs O(n) trên 4.000 phần tử đôi một khác nhau
    unique_4k = list(range(4_000))
    t0 = time.perf_counter()
    dup_q, steps_q = has_duplicate_quadratic(unique_4k)
    ms_q = (time.perf_counter() - t0) * 1000.0

    t1 = time.perf_counter()
    dup_l, steps_l = has_duplicate_linear(unique_4k)
    ms_l = (time.perf_counter() - t1) * 1000.0

    assert dup_q is False and dup_l is False
    assert steps_q == 4_000 * 3_999 // 2  # 7.998.000 phép so sánh!
    assert steps_l == 4_000               # Chỉ 4.000 bước tra băm!
    print(f"Search 1M items -> Linear: {steps_lin} steps | Binary: {steps_bin} steps")
    print(f"Dedup 4K items  -> O(n^2): {steps_q} steps ({ms_q:.2f} ms) | O(n): {steps_l} steps ({ms_l:.3f} ms)")
```

---

## 7. Đối chiếu với Thư viện Thực tế (`bisect` trong Python Standard Library)

Trong thực tế, bạn không cần viết lại tìm kiếm nhị phân từ đầu mỗi lần mà dùng module chuẩn **`bisect`** (được cài đặt bằng mã C trong CPython):
- `import bisect; pos = bisect.bisect_left(sorted_arr, target)` tìm vị trí chèn trái trong $O(\log n)$, sau đó kiểm tra `pos < len(sorted_arr) and sorted_arr[pos] == target`.
- Module `bisect` chạy vòng lặp chia đôi ở tầng C nên giảm thêm hằng số overhead giải thích bytecode Python khoảng 5–10 lần so với vòng `while` thuần Python, trong khi vẫn giữ cùng bậc thuật toán $O(\log n)$.

---

## 8. Giải thích Mã nguồn & Thiết kế Thực nghiệm

- Trong `binary_search_with_steps`, điều kiện lặp là **`while left <= right:`** (có dấu `=`) để xử lý đúng khi khoảng tìm kiếm thu hẹp còn đúng 1 phần tử duy nhất (`left == right`). Việc cập nhật `left = mid + 1` và `right = mid - 1` đảm bảo kích thước khoảng tìm kiếm `right - left + 1` **giảm nghiêm ngặt ở mọi bước**, chứng minh thuật toán chắc chắn kết thúc (không bao giờ lặp vô tận).
- **Kết quả thực nghiệm đo được trên máy kiểm định:**
  - Trên $1.000.000$ phần tử: Tìm kiếm tuần tự tốn đúng **`1.000.000` bước**, còn Tìm kiếm nhị phân chỉ tốn đúng **`20` bước** ($\lceil \log_2(10^6 + 1) \rceil = 20$).
  - Trên $4.000$ phần tử không trùng: thuật toán $O(n^2)$ thực hiện $\frac{4000 \times 3999}{2} = \mathbf{7.998.000}$ phép so sánh (`~200+ ms`), còn thuật toán $O(n)$ dùng `set` chỉ thực hiện **`4.000` bước** (`~0.2 ms` — nhanh hơn gần **1.000 lần** ngay ở quy mô rất nhỏ $n = 4.000$!).

---

## 9. Các lỗi thường gặp (Common Mistakes)

1. **Gọi Tìm kiếm nhị phân trên mảng CHƯA sắp xếp:** Tìm kiếm nhị phân dựa hoàn toàn vào tiên đề *"nếu `arr[mid] < target` thì mọi phần tử bên trái `mid` cũng nhỏ hơn `target`"*. Nếu mảng lộn xộn, loại bỏ nửa trái sẽ vứt nhầm luôn đáp án mà không báo lỗi! *(Lưu ý: nếu chỉ tìm 1 lần duy nhất trên mảng chưa sắp xếp, tự sắp xếp tốn $O(n \log n)$ còn chậm hơn quét thẳng 1 lượt $O(n)$; chỉ sắp xếp trước hoặc tạo `set` khi cần tra cứu lặp lại nhiều lần).*
2. **Lỗi lệch 1 đơn vị (*Off-by-one*) gây lặp vô hạn:** Nếu viết nhầm `left = mid` thay vì `left = mid + 1` khi `left == 0, right == 1` (`mid = 0`), biên `left` đứng yên tại `0` mãi mãi làm treo cứng tiến trình.
3. **$O(n^2)$ ẩn mình trong một dòng code ngắn:** Viết `[x for x in list_a if x in list_b]` nhìn chỉ có 1 chữ `for`, nhưng vì `x in list_b` trên danh sách `list` là một vòng quét ngầm $O(\lvert B \rvert)$, tổng độ phức tạp thực chất là **$O(\lvert A \rvert \cdot \lvert B \rvert)$**! Chỉ cần đổi `set_b = set(list_b)` trước vòng lặp là hạ ngay về $O(\lvert A \rvert + \lvert B \rvert)$.

---

## 10. Bài tập thực hành & Tự kiểm tra

- Làm bài tập Bài `0.4` – `0.5` tại [exercises/module-00-exercises.md](../exercises/module-00-exercises.md) và đối chiếu [solutions/module-00-solutions.md](../solutions/module-00-solutions.md).
- **Câu hỏi tự kiểm tra:**
  1. Nếu một hàm có 2 vòng lặp nối tiếp nhau (vòng 1 chạy $n$ lần, kết thúc rồi mới đến vòng 2 chạy $n$ lần — **không** lồng nhau), độ phức tạp thời gian là $O(n)$ hay $O(n^2)$? Tại sao?
  2. Vì sao $O(1)$ bộ nhớ phụ được ưa chuộng khi xử lý tệp log hàng trăm GB, nhưng đôi khi ta vẫn chủ động chấp nhận tốn $O(n)$ bộ nhớ phụ?

---

## 11. Tài liệu tham khảo

Xem nguồn chính thức tại [references.md](../references.md) (*Python `bisect` documentation*, *Python Official Wiki – TimeComplexity*).

---
⬅️ [Bài 01 – Kiến trúc Máy tính & Biểu diễn Dữ liệu](01-computer-architecture-cpu-ram-gpu-and-data-representation.md) · ➡️ [Bài 03 – Terminal, Linux, Môi trường ảo & Git](03-terminal-linux-git-and-python-environment.md)
