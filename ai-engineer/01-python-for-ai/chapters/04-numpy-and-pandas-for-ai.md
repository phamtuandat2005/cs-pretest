# Chương 4. NumPy và Pandas chuyên sâu: Bộ nhớ Stride, View vs Copy và Độ chính xác Số học

> **Mục tiêu học thuật & kỹ thuật:** Làm chủ mô hình bộ nhớ tuyến tính và ánh xạ `strides` của `numpy.ndarray` (nền tảng trực tiếp cho PyTorch Tensor ở Module 05); hiểu điều kiện toán học chính xác khi nào `reshape` trên mảng **non-contiguous** vẫn là **Zero-Copy View** và khi nào bắt buộc tạo **Copy**; phân biệt độ phức tạp thuật toán giữa `np.may_share_memory()` và `np.shares_memory()`; thiết kế hàm `cosine_top_k` an toàn số học trước vector `0`, `NaN`, `Inf` và sai số dấu phẩy động; và hiểu cơ chế Copy-on-Write / downcast an toàn trong Pandas.

⬅️ [Chương 3](03-memory-management-and-concurrency.md) · ➡️ [Chương 5](05-production-python-fastapi-and-docker.md)

---

## 1. Bản chất và động cơ hình thành

Một `list[float]` gồm $10^7$ phần tử trong CPython cần một mảng $10^7$ con trỏ 8-byte (`~80 MB`) cộng với $10^7$ đối tượng `PyFloatObject` rời rạc trên Heap (`24 byte` mỗi đối tượng $\Rightarrow$ `~240 MB`, tổng cộng **> 320 MB**), kèm chi phí giải tham chiếu con trỏ và kiểm tra kiểu ở từng phép cộng.

Ngược lại, `numpy.ndarray` tách một mảng đa chiều thành hai phần hoàn toàn độc lập:
1. **Vùng đệm dữ liệu thô (`data buffer`):** Một khối bộ nhớ C phẳng, đồng nhất kiểu (`float32`, `float64`, `int64`...) — $10^7$ số `float32` chỉ chiếm đúng **$40\text{ MB}$** liền kề, nạp thẳng vào thanh ghi vector SIMD (AVX2/AVX-512/NEON) và các hàm BLAS đa luồng nhả GIL.
2. **Siêu dữ liệu mô tả góc nhìn (`PyArrayObject` header):** Gồm con trỏ gốc `data`, kiểu phần tử `dtype`, kích thước các chiều `shape` và bước nhảy byte **`strides`**. Nhờ sự tách biệt này, hàng loạt phép cắt lát, đảo trục, mở rộng chiều và nhiều phép `reshape` chỉ cần tạo một **header mới chỉ vài chục byte** trỏ vào cùng vùng đệm vật lý (**View — $O(1)$ thời gian và bộ nhớ**).

---

## 2. Nền tảng Toán học của `strides`, Contiguity, `reshape` và Broadcasting

### 2.1. Công thức ánh xạ chỉ số đa chiều sang độ dời Byte (`strides`)

Cho mảng $k$ chiều có `shape` $(d_0, d_1, \dots, d_{k-1})$, phần tử kích thước $b = \text{itemsize}$ byte, và bộ bước nhảy `strides` $(s_0, s_1, \dots, s_{k-1})$ (đơn vị: **byte**, có thể dương, bằng `0`, hoặc âm khi lật ngược mảng `a[::-1]`!). Độ dời byte của phần tử $A[i_0, i_1, \dots, i_{k-1}]$ kể từ con trỏ cơ sở của view đó là tổ hợp tuyến tính (affine):

$$\text{byte\_offset}(i_0, \dots, i_{k-1}) = \sum_{j=0}^{k-1} i_j \cdot s_j, \qquad 0 \le i_j < d_j$$

- **Mảng C-contiguous (`flags["C_CONTIGUOUS"] == True`, row-major):** Chiều cuối cùng chạy nhanh nhất và xếp sát nhau trong RAM:
  $$s_{k-1} = b, \qquad s_j = d_{j+1} \cdot s_{j+1} \quad \forall j \in \{0, \dots, k-2\}$$
  *(Chú ý: theo chuẩn NumPy, các trục có kích thước $d_j = 1$ không ảnh hưởng tới tính liên tiếp vì $i_j$ chỉ nhận duy nhất giá trị $0$).*
- **Mảng F-contiguous (`flags["F_CONTIGUOUS"] == True`, column-major / chuẩn Fortran & BLAS):** Chiều đầu tiên chạy nhanh nhất: $s_0 = b,\; s_j = d_{j-1} \cdot s_{j-1}$.

```mermaid
flowchart TB
    subgraph Headers["3 Header PyArrayObject khác nhau trỏ vào CÙNG 1 vùng nhớ 48 Bytes"]
        H0["arr gốc: shape=(3, 4), strides=(16, 4), C_CONTIGUOUS=True"]
        H1["v_even = arr[:, ::2]: shape=(3, 2), strides=(16, 8), C_CONTIGUOUS=False"]
        H2["v_even.reshape(-1): shape=(6,), strides=(8,), C_CONTIGUOUS=False (VẪN LÀ VIEW!)"]
    end

    subgraph RAM["Buffer Vật lý Liên tiếp 12 x float32 = 48 Bytes"]
        B["Byte 0..44: [ 0*(0B) | 1 | 2*(8B) | 3 | 4*(16B) | 5 | 6*(24B) | 7 | 8*(32B) | 9 | 10*(40B) | 11 ]"]
    end

    H0 --> B
    H1 --> B
    H2 --> B
```

### 2.2. Khi nào `reshape` tạo View và khi nào bắt buộc tạo Copy? (Hiệu đính quan trọng)

> **Cảnh báo học thuật (đối chiếu trực tiếp `numpy.reshape` & *Copies and views* trong NumPy Official Docs):**
> Nhận định đơn giản hóa *"Mọi thao tác `reshape` trên mảng non-contiguous đều tạo bản sao (Copy)"* là **SAI**.

Theo nguyên lý ánh xạ tuyến tính của NumPy, `np.reshape(a, newshape)` (theo thứ tự mặc định `'C'`) trả về một **View (zero-copy)** khi và chỉ khi dãy địa chỉ byte của các phần tử trong `a` khi duyệt theo thứ tự hàng **có thể biểu diễn chính xác bằng một bộ hằng số bước nhảy mới $(s'_0, \dots, s'_{m-1})$**; nó chỉ tạo **Copy** khi không tồn tại bất kỳ bộ stride tuyến tính nào thỏa mãn!

Cụ thể:
1. **Chèn/bỏ trục kích thước `1` hoặc tách nhỏ một trục có sẵn (`d_j = p * q`)** trên mảng non-contiguous **LUÔN tạo được View**:
   - Ví dụ: `sub = np.zeros((4, 6), dtype=np.float32)[:, :3]` có `shape = (4, 3)`, `strides = (24, 4)`, `C_CONTIGUOUS = False`. Tách trục `4` thành `(2, 2)` qua `sub.reshape(2, 2, 3)` chỉ cần đặt `strides' = (48, 24, 4)` → **100% là View không sao chép!**
2. **Gộp hai trục kề nhau $(d_j, d_{j+1})$ thành một trục $d_j \cdot d_{j+1}$:** Tạo được View khi và chỉ khi **bước nhảy trục ngoài khớp bội kích thước trục trong**:
   $$s_j = d_{j+1} \cdot s_{j+1}$$
   - **Trường hợp non-contiguous NHƯNG VẪN LÀ VIEW khi trải phẳng `reshape(-1)`:** Xét `arr = np.arange(12, dtype=np.float32).reshape(3, 4)` (`strides = (16, 4)`). Lấy cột chẵn `v_even = arr[:, ::2]` → `shape = (3, 2)`, `strides = (16, 8)`, `C_CONTIGUOUS = False`. Kiểm tra điều kiện gộp trục: $s_0 = 16$ và $d_1 \cdot s_1 = 2 \times 8 = 16 \implies \mathbf{s_0 = d_1 \cdot s_1}$! Toàn bộ 6 phần tử `[0, 2, 4, 6, 8, 10]` nằm cách đều nhau đúng `8 byte` trên toàn buffer, nên **`v_even.reshape(-1)` trả về View 1D có `shape = (6,)`, `strides = (8,)` mà KHÔNG copy 1 byte nào!**
   - **Trường hợp non-contiguous BẮT BUỘC PHẢI COPY khi trải phẳng:** Lấy 3 cột đầu `v_3col = arr[:, :3]` → `shape = (3, 3)`, `strides = (16, 4)`. Lúc này $s_0 = 16 \ne d_1 \cdot s_1 = 3 \times 4 = 12$ (khoảng cách byte giữa các phần tử liên tiếp nhảy không đều: `4, 4, 8, 4, 4, 8...`), không thể tồn tại một hằng số $s'_0$ duy nhất cho mảng 1D `(9,)` → `v_3col.reshape(-1)` **bắt buộc cấp phát mảng mới và copy**!
3. **Kiểm soát tường minh từ NumPy 2.0+:** Tham số `np.reshape(a, newshape, copy=False)` đảm bảo tất định: nếu không tạo được View thì **ném ngay `ValueError`** thay vì âm thầm nhân đôi RAM!

### 2.3. Phân biệt độ phức tạp của `np.may_share_memory()` và `np.shares_memory()`

Không được nhầm lẫn hai hàm kiểm tra chia sẻ bộ nhớ này trong tài liệu chính thức của NumPy:

| Hàm kiểm tra | Thuật toán bên trong | Độ phức tạp thời gian | Độ chính xác & Trường hợp biên |
|---|---|---|---|
| **`np.may_share_memory(a, b)`** | Chỉ tính địa chỉ byte thấp nhất và cao nhất (**bounding box** `[low, high)`) của `a` và `b` rồi kiểm tra hai đoạn có giao nhau không | **$O(\text{ndim})$** *(cực nhanh, coi như $O(1)$ với số chiều cố định)* | **Không bao giờ âm tính giả**, nhưng **CÓ dương tính giả**! Ví dụ `v_even = arr[:, 0::2]` và `v_odd = arr[:, 1::2]` đan xen nhau nên cùng bao phủ đoạn byte `[0, 48)` → hàm trả **`True`** dù hai view không chung một phần tử nào! |
| **`np.shares_memory(a, b, max_work=None)`** | Giải bài toán tồn tại nghiệm nguyên bị chặn của phương trình tuyến tính Diophantine $\text{offset}_a(\mathbf{i}) = \text{offset}_b(\mathbf{j})$ trên hai lưới chỉ số strided | **NP-hard trong trường hợp tổng quát** *(tệ nhất tăng hàm mũ theo số chiều `ndim`!)* | **Chính xác tuyệt đối** (trên cặp `v_even`, `v_odd` phương trình $16i_1 + 8j_1 = 4 + 16i_2 + 8j_2$ vô nghiệm modulo 8 nên trả **`False`**). Nếu bài toán vượt giới hạn `max_work`, NumPy ném `numpy.exceptions.TooHardError` |

### 2.4. Quy tắc Broadcasting không sao chép (`stride = 0`)

Khi thực hiện phép toán phần tử giữa hai mảng khác `shape`, NumPy căn phải hai tuple `shape` (chèn `1` vào bên trái mảng ít chiều hơn). Hai chiều tương thích nếu bằng nhau hoặc một trong hai bằng `1`. Trên trục có kích thước `1` được kéo giãn lên $M$, NumPy chỉ tạo một view trung gian có **`stride = 0`** dọc theo trục đó (mọi chỉ số $0 \le i < M$ đều nhân với $0$ đọc lại cùng một phần tử gốc mà không nhân bản bộ nhớ đầu vào).

---

## 3. Phân tích Số học cho Cosine Similarity & Tìm kiếm Top-$k$ trong RAM

Khi xây dựng bộ truy xuất vector nhanh trong RAM cho vài chục nghìn chunk, một hàm `cosine_top_k` ngây thơ viết `q / (norm(q) + 1e-12)` tiềm ẩn **4 lỗi số học thực tế**:

1. **Đầu vào chứa `NaN` hoặc `±Inf`:** Nếu quá trình tiền xử lý/mạng sinh ra 1 phần tử `NaN` hoặc `Inf` (ví dụ tràn `float16` ở giá trị $> 65504$), phép chuẩn hóa tạo vector toàn `NaN`. Trong NumPy, `NaN` được sắp xếp về cuối mảng tăng dần, và `-NaN` vẫn là `NaN`, làm hỏng âm thầm thứ tự `argpartition` / `argsort` mà không báo lỗi!
2. **Bóp méo vector có biên độ nhỏ hợp lệ bởi mẫu số `+ eps`:** Nếu một vector hợp lệ có độ lớn nhỏ $\mathbf{u} = [10^{-15}, 0]^\top$ ($\lVert \mathbf{u} \rVert_2 = 10^{-15}$), công thức cộng mù quáng $\frac{\mathbf{u}}{\lVert \mathbf{u} \rVert_2 + 10^{-12}}$ biến vector thành $\approx [10^{-3}, 0]^\top$ có chuẩn bằng `0.001` thay vì vector đơn vị `[1.0, 0.0]`! Cách đúng là tính chuẩn ở `float64` (tránh tràn/hụt số của `float16`/`float32`), kiểm tra ngưỡng `norm <= zero_tol` tách riêng, và chỉ chia $\mathbf{u} / \lVert \mathbf{u} \rVert_2$ đúng nguyên bản trên các hàng có `norm > zero_tol`.
3. **Chính sách tường minh với Vector Không ($\lVert \mathbf{v} \rVert_2 = 0$):** Về mặt toán học, góc giữa vector $\mathbf{0}$ và mọi vector đều **không xác định**.
   - Nếu bản thân **`query` là vector không** ($\lVert \mathbf{q} \rVert_2 \le \text{zero\_tol}$): phải ném `ValueError` rõ ràng (tránh trả về $k$ tài liệu bất kỳ với điểm `0.0` như kết quả tìm kiếm thật!).
   - Nếu một hàng **`matrix[i]` là vector không**: không được gán điểm `0.0` mặc định nếu kho có những tài liệu hợp lệ mang điểm Cosine âm (ví dụ `-0.2`), vì khi đó bản ghi rỗng lỗi lại được xếp hạng **cao hơn** tài liệu hợp lệ! Nên gán điểm `-np.inf` (hoặc lọc loại trừ) cho hàng có chuẩn bằng 0.
4. **Vượt biên `[-1.0, 1.0]` do làm tròn dấu phẩy động:** Tích vô hướng của hai vector đơn vị `float32` trùng nhau rất thường ra `1.000000119` (`> 1.0`), gây `ValueError` / `NaN` nếu tầng sau gọi `arccos(score)`. Cần kẹp `np.clip(scores, -1.0, 1.0)` trên các hàng hợp lệ và phá hòa tất định theo chỉ số tăng dần.

---

## 4. Tối ưu Bộ nhớ và Copy-on-Write trong Pandas

Theo tài liệu chính thức của Pandas (*Copy-on-Write (CoW)* và *Scaling to large datasets*):
1. **Copy-on-Write (CoW):** Trong Pandas truyền thống (1.x), việc cắt lát hay gán chuỗi (`df[df["a"] > 0]["b"] = 1`) gây mơ hồ không biết thao tác đang tạo View hay Copy (`SettingWithCopyWarning`). Khi bật `pd.options.mode.copy_on_write = True` trên Pandas 2.x (và trở thành **hành vi mặc định duy nhất trên Pandas 3.0+**), mọi DataFrame/Series dẫn xuất đều hoạt động về mặt ngữ nghĩa như một bản sao độc lập (sửa bản dẫn xuất không bao giờ làm thay đổi ngầm bảng gốc), nhưng bên dưới tầng vật lý vẫn **trì hoãn sao chép vùng đệm (lazy zero-copy sharing)** cho tới đúng khoảnh khắc có thao tác ghi đè! Luôn thực hiện phép gán qua một bước duy nhất `df.loc[mask, col] = val`.
2. **Downcasting kiểu dữ liệu có kiểm chứng biên sai số:**
   - Chuyển cột chuỗi có số giá trị phân biệt thấp (`nunique / len < 0.2`, ví dụ `role`, `status`, `country`) sang kiểu `category` thay thế mảng con trỏ `PyUnicodeObject` bằng mảng mã nguyên 1–2 byte + bảng từ điển gọn nhẹ. *(Ngược lại, áp `category` lên cột khóa chính duy nhất 100% sẽ làm tốn thêm RAM cho bảng từ điển!).*
   - Với cột `float64`: **tuyệt đối không ép mù quáng sang `float32`**! Như đã chứng minh với IEEE 754 (24 bit định trị của `float32` chỉ tương đương ~7.22 chữ số thập phân), một mốc Unix timestamp `1_735_380_000.123` bị làm tròn bước nhảy $\text{ULP} = 2^{30-23} = 128$ giây thành `1_735_379_968.0` (lệch **`32.123 giây`**) dù sai số tương đối chỉ là `1.85e-8`! Do đó hàm kiểm tra downcast bắt buộc phải ràng buộc **đồng thời cả sai số tương đối (`rtol`) lẫn sai số tuyệt đối tối đa (`max_abs_err`)**.

---

## 5. Triển khai & Kiểm chứng Thực nghiệm

> **Trạng thái kiểm thử trung thực theo môi trường:**
> - Toàn bộ các hàm NumPy dưới đây (`verify_reshape_and_sharing_rules`, `cosine_top_k`, `z_score_columns`, `should_downcast_float32`) **đã được chạy thực thi và kiểm chứng trực tiếp** trên **CPython `3.13.6` + NumPy `2.5.5`** (Windows 11 64-bit).
> - Riêng hàm bọc `optimize_dataframe_memory(df)` sử dụng thư viện `pandas`: môi trường hiện tại **chưa cài `pandas`**, nên hàm này sử dụng import lười `import pandas as pd` (hoặc `TYPE_CHECKING`) để không cản trở việc chạy độc lập phần NumPy, và được ghi nhận rõ là **chỉ mới kiểm tra cú pháp tĩnh AST + kiểm thử runtime hàm lõi `should_downcast_float32`, chưa chạy runtime trên đối tượng `pd.DataFrame` thật**.

```python
from __future__ import annotations

from typing import TYPE_CHECKING, Any
import numpy as np

if TYPE_CHECKING:
    import pandas as pd


def verify_reshape_and_sharing_rules() -> dict[str, Any]:
    """Thực nghiệm đối chiếu View/Copy khi reshape mảng non-contiguous và may_share vs shares_memory."""
    arr = np.arange(12, dtype=np.float32).reshape(3, 4)  # strides = (16, 4)

    v_even = arr[:, 0::2]  # shape=(3, 2), strides=(16, 8), C_CONTIGUOUS=False
    v_odd = arr[:, 1::2]   # shape=(3, 2), strides=(16, 8), hoàn toàn rời nhau với v_even!
    v_3col = arr[:, :3]    # shape=(3, 3), strides=(16, 4), C_CONTIGUOUS=False

    # 1. Phản ví dụ 1: v_even non-contiguous nhưng reshape(-1) VẪN LÀ VIEW (vì 16 == 2 * 8)!
    flat_even = np.reshape(v_even, (-1,), copy=False)

    # 2. Phản ví dụ 2: tách trục trên mảng non-contiguous (4, 3) -> (2, 2, 3) VẪN LÀ VIEW!
    grid = np.arange(24, dtype=np.float32).reshape(4, 6)[:, :3]  # strides=(24, 4), non-contiguous
    split_view = np.reshape(grid, (2, 2, 3), copy=False)         # strides=(48, 24, 4)

    # 3. Trường hợp BẮT BUỘC COPY: v_3col có 16 != 3 * 4 = 12 -> copy=False phải ném ValueError!
    copy_required_for_v3col = False
    try:
        np.reshape(v_3col, (-1,), copy=False)
    except ValueError:
        copy_required_for_v3col = True
    flat_3col = v_3col.reshape(-1)  # mặc định tự tạo bản sao

    # 4. Đối chứng O(ndim) bounding-box heuristic vs exact Diophantine solver
    heuristic_overlap = bool(np.may_share_memory(v_even, v_odd))  # True (dương tính giả!)
    exact_overlap = bool(np.shares_memory(v_even, v_odd))         # False (chính xác!)

    return {
        "v_even_contiguous": bool(v_even.flags["C_CONTIGUOUS"]),
        "flat_even_is_view": bool(np.shares_memory(arr, flat_even)),
        "flat_even_strides": flat_even.strides,
        "split_noncontig_is_view": bool(np.shares_memory(grid, split_view)),
        "v_3col_requires_copy": copy_required_for_v3col and not np.shares_memory(arr, flat_3col),
        "even_odd_may_share": heuristic_overlap,
        "even_odd_exact_share": exact_overlap,
    }


def cosine_top_k(
    query: np.ndarray,
    matrix: np.ndarray,
    k: int = 5,
    zero_tol: float = 1e-12,
) -> list[tuple[int, float]]:
    """Tính Cosine Similarity top-k an toàn số học (xử lý NaN/Inf, zero-norm, float rounding & tie-break).

    - Ném `ValueError` nếu đầu vào sai chiều, chứa `NaN`/`Inf`, `k <= 0`, hoặc `query` có chuẩn <= `zero_tol`.
    - Các hàng trong `matrix` có chuẩn <= `zero_tol` được đánh dấu không hợp lệ (`-inf`) và loại khỏi kết quả
      (không bị cộng `eps` làm biến dạng vector nhỏ hợp lệ và không đứng trên các hàng có cosine âm!).
    - Kết quả hợp lệ được kẹp trong `[-1.0, 1.0]` và sắp xếp giảm dần theo điểm (phá hòa theo chỉ số tăng dần).
    """
    if matrix.ndim != 2 or query.ndim != 1 or matrix.shape[1] != query.shape[0]:
        raise ValueError(f"Kích thước không khớp: matrix {matrix.shape} vs query {query.shape}")
    if k <= 0:
        raise ValueError("k phải >= 1")
    if matrix.shape[0] == 0:
        return []
    if not (np.all(np.isfinite(query)) and np.all(np.isfinite(matrix))):
        raise ValueError("query và matrix không được chứa NaN hoặc Inf")

    # Chuẩn hóa ở float64 để tránh tràn/hụt số trên float16/float32 và không bóp méo vector nhỏ bởi +eps
    q64 = query.astype(np.float64, copy=False)
    q_norm = float(np.linalg.norm(q64))
    if q_norm <= zero_tol:
        raise ValueError("query có chuẩn L2 bằng 0 (hoặc <= zero_tol): Cosine Similarity không xác định")
    q_unit = q64 / q_norm

    m64 = matrix.astype(np.float64, copy=False)
    row_norms = np.linalg.norm(m64, axis=1)  # shape: (N,)
    valid_mask = row_norms > zero_tol
    if not np.any(valid_mask):
        return []

    raw_dots = m64 @ q_unit  # BLAS GEMV O(N * d)
    scores = np.full(matrix.shape[0], -np.inf, dtype=np.float64)
    valid_scores = np.divide(raw_dots, row_norms, where=valid_mask, out=np.zeros_like(raw_dots))
    scores[valid_mask] = np.clip(valid_scores[valid_mask], -1.0, 1.0)

    n_valid = int(np.count_nonzero(valid_mask))
    k_eff = min(k, n_valid)

    if k_eff < scores.shape[0]:
        cand_idx = np.argpartition(-scores, k_eff - 1)[:k_eff]
    else:
        cand_idx = np.flatnonzero(valid_mask)

    # lexsort khóa phụ đứng trước, khóa chính đứng sau: ưu tiên -score tăng dần, hòa điểm thì index tăng dần
    order = np.lexsort((cand_idx, -scores[cand_idx]))
    top_idx = cand_idx[order]
    return [(int(i), float(scores[i])) for i in top_idx if np.isfinite(scores[i])]


def z_score_columns(
    X: np.ndarray,
    zero_std_tol: float = 1e-12,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Chuẩn hóa cột Z-score bằng Broadcasting (ddof=0 theo quy ước ML StandardScaler).

    Khác với ước lượng phương sai mẫu không chệch `ddof=1` trong Thống kê suy luận
    (xem ../../../docs/02_Thong_Ke.md), các cột hằng (`std <= zero_std_tol`) được đặt hệ số chia = 1.0
    (kết quả bằng 0.0 chính xác) thay vì cộng `+ eps` vào mọi cột làm sai lệch cột có biên độ nhỏ hợp lệ!
    """
    if X.ndim != 2 or X.shape[0] == 0:
        raise ValueError("X phải là ma trận 2D khác rỗng")
    if not np.all(np.isfinite(X)):
        raise ValueError("X chứa NaN hoặc Inf")

    mean = X.mean(axis=0, keepdims=True)
    std = X.std(axis=0, ddof=0, keepdims=True)
    safe_scale = np.where(std > zero_std_tol, std, 1.0)
    z = np.where(std > zero_std_tol, (X - mean) / safe_scale, 0.0)
    return z, mean, std


def should_downcast_float32(
    values: np.ndarray,
    rtol: float = 1e-5,
    max_abs_err: float = 1e-3,
) -> tuple[bool, np.ndarray]:
    """Kiểm tra mảng float64 có ép sang float32 an toàn cả về sai số tương đối LẪN tuyệt đối không."""
    arr64 = np.asarray(values, dtype=np.float64)
    cand32 = arr64.astype(np.float32)
    finite = np.isfinite(arr64)
    if not np.all(np.isfinite(cand32[finite])):
        return False, cand32
    diff = np.abs(arr64[finite] - cand32[finite].astype(np.float64))
    if diff.size == 0:
        return True, cand32
    abs_ok = bool(np.all(diff <= max_abs_err))
    nz = arr64[finite] != 0.0
    rel_ok = bool(np.all(diff[nz] <= rtol * np.abs(arr64[finite][nz])))
    return (abs_ok and rel_ok), cand32


def optimize_dataframe_memory(
    df: pd.DataFrame,
    downcast_floats: bool = False,
    float_rtol: float = 1e-5,
    float_max_abs_err: float = 1e-3,
    category_max_unique_ratio: float = 0.2,
) -> pd.DataFrame:
    """Tối ưu bộ nhớ DataFrame có kiểm soát độ chính xác (CHƯA kiểm thử runtime do môi trường thiếu pandas)."""
    import pandas as pd  # lazy import để module vẫn chạy độc lập khi chỉ cài NumPy

    out = df.copy()
    for col in out.columns:
        series = out[col]
        if downcast_floats and series.dtype == np.float64:
            ok, cand = should_downcast_float32(
                series.to_numpy(dtype=np.float64, na_value=np.nan),
                rtol=float_rtol,
                max_abs_err=float_max_abs_err,
            )
            if ok:
                out[col] = cand
        elif pd.api.types.is_object_dtype(series.dtype) or pd.api.types.is_string_dtype(series.dtype):
            n_rows = len(out)
            if n_rows > 0 and (series.nunique(dropna=True) / n_rows) < category_max_unique_ratio:
                out[col] = series.astype("category")
    return out


if __name__ == "__main__":
    rules = verify_reshape_and_sharing_rules()
    assert rules["v_even_contiguous"] is False
    assert rules["flat_even_is_view"] is True and rules["flat_even_strides"] == (8,)
    assert rules["split_noncontig_is_view"] is True
    assert rules["v_3col_requires_copy"] is True
    assert rules["even_odd_may_share"] is True and rules["even_odd_exact_share"] is False

    # Kiểm chứng các ca biên số học của cosine_top_k:
    # - Hàng 0: vector biên độ rất nhỏ [1e-10, 0] nhưng CÙNG HƯỚNG 100% -> phải đạt đúng cosine = 1.0!
    # - Hàng 1: vector không [0, 0] -> phải bị loại, KHÔNG được đứng trên Hàng 2 có cosine = -0.5!
    # - Hàng 2: [-0.5, 0.8660254] -> cosine = -0.5
    mat = np.array([[1e-10, 0.0], [0.0, 0.0], [-0.5, 0.8660254]], dtype=np.float64)
    top = cosine_top_k(np.array([2.0, 0.0]), mat, k=5)
    assert len(top) == 2
    assert top[0][0] == 0 and abs(top[0][1] - 1.0) < 1e-12
    assert top[1][0] == 2 and top[1][1] < 0.0

    # Kiểm chứng chặn NaN và zero query
    for bad_q in (np.array([0.0, 0.0]), np.array([np.nan, 1.0]), np.array([np.inf, 1.0])):
        try:
            cosine_top_k(bad_q, mat, k=2)
            raise AssertionError("Phải ném ValueError cho query không hợp lệ")
        except ValueError:
            pass

    print("NumPy verification passed:", rules)
```

---

## 6. Phân tích chi tiết Mã nguồn & Bảng Tổng hợp View vs Copy

### 6.1. Bảng tham chiếu chuẩn View vs Copy trong NumPy 2.x

| Phép toán trên mảng `a` | Kết quả là View hay Copy? | Giải thích dựa trên `strides` & Bộ nhớ |
|---|---|---|
| Cắt lát cơ bản `a[1:10:2, :]` | **Luôn là View** | Chỉ dời con trỏ gốc `data` và nhân hệ số bước vào `strides` ($O(1)$) |
| Chuyển vị `a.T` / `np.swapaxes` | **Luôn là View** | Chỉ hoán đổi thứ tự các phần tử trong `shape` và `strides` ($O(1)$) |
| `np.reshape(a, newshape)` | **View** nếu tồn tại bộ `strides'` tuyến tính hợp lệ (kể cả trên nhiều mảng non-contiguous!); **Copy** nếu không tồn tại | Dùng `copy=False` (NumPy 2.0+) khi muốn ép buộc không sao chép ngầm |
| `a.ravel()` vs `a.flatten()` | `ravel()` trả **View** nếu khả thi (giống `reshape(-1)`); `flatten()` **luôn tạo Copy** | Dùng `ravel()` khi chỉ đọc; dùng `flatten()` khi muốn mảng mới độc lập chắc chắn |
| Fancy indexing `a[[0, 3, 4]]` / Boolean mask `a[a > 0]` | **Luôn tạo Copy** | Tập vị trí phần tử không cách đều tuyến tính nên không biểu diễn được bằng `strides` |

### 6.2. Tại sao cách viết `cosine_top_k` và `z_score_columns` mới vượt trội cách cộng `+ eps` ngây thơ?
- Với vector hợp lệ có biên độ nhỏ `mat[0] = [1e-10, 0.0]`, cách viết cũ `mat / (norm + 1e-8)` làm chuẩn sau chia chỉ đạt `~0.01`, đánh tụt điểm Cosine từ **`1.0` xuống `0.01`**! Cách viết mới dùng mặt nạ `valid_mask = row_norms > zero_tol` và `np.divide(..., where=valid_mask)` bảo toàn điểm Cosine chính xác **`1.0`**, đồng thời loại bỏ hoàn toàn hàng vector rỗng `[0.0, 0.0]` khỏi bảng xếp hạng.
- Sử dụng `np.argpartition(-scores, k_eff - 1)[:k_eff]` giữ độ phức tạp chọn ứng viên ở **$O(N)$** thời gian trung bình (thay vì $O(N \log N)$ khi sort toàn mảng), sau đó chỉ sắp xếp có phá hòa tất định (`np.lexsort`) trên đúng $k_{\text{eff}}$ phần tử ($O(k \log k)$).

---

## 7. Bài tập & Câu hỏi phỏng vấn chuyên sâu

- Thực hành tại [exercises/module-01-exercises.md](../exercises/module-01-exercises.md) và đối chiếu lời giải tại [solutions/module-01-solutions.md](../solutions/module-01-solutions.md).
- **Câu hỏi phỏng vấn 1:** *Cho `arr = np.arange(12, dtype=np.float32).reshape(3, 4)`. Hãy so sánh kết quả và vùng nhớ của `arr[:, ::2].reshape(-1)` với `arr[:, :3].reshape(-1)`. Tại sao cả hai mảng trung gian đều có `C_CONTIGUOUS == False` nhưng một phép tạo View còn phép kia bắt buộc tạo Copy?*
  → `arr` có `strides = (16, 4)`. Ở `arr[:, ::2]` (`shape = (3, 2)`, `strides = (16, 8)`), ta có $16 = 2 \times 8$ nên bước nhảy từ phần tử cuối hàng trên sang phần tử đầu hàng dưới cũng đúng bằng `8 byte` — mảng 1D `(6,)` biểu diễn được bằng `strides = (8,)` (View zero-copy!). Ở `arr[:, :3]` (`shape = (3, 3)`, `strides = (16, 4)`), bước nhảy trong hàng là `4 byte` nhưng bước nhảy qua ranh giới hàng là $16 - 2\times 4 = 8\text{ byte} \ne 4\text{ byte}$ ($16 \ne 3 \times 4$), không tồn tại một hằng số `stride` duy nhất cho mảng 1D `(9,)` nên NumPy bắt buộc cấp phát vùng đệm mới (Copy).
- **Câu hỏi phỏng vấn 2:** *Sự khác biệt về thuật toán và độ phức tạp giữa `np.may_share_memory(a, b)` và `np.shares_memory(a, b)` là gì?*
  → `may_share_memory` chỉ kiểm tra giao nhau của hai đoạn địa chỉ bao ngoài `[min_addr, max_addr)` trong $O(\text{ndim})$ (nhanh nhưng có thể báo `True` giả trên hai lát cắt đan xen chẵn/lẻ). `shares_memory` giải chính xác phương trình Diophantine tuyến tính bị chặn trên lưới stride (bài toán NP-hard theo số chiều trong trường hợp xấu nhất, có giới hạn `max_work`).

---

## 8. Tài liệu tham khảo

Xem danh mục nguồn chính thức đã kiểm chứng tại [references.md](../references.md) (*NumPy Copies and Views*, `numpy.reshape`, `numpy.shares_memory`, `numpy.may_share_memory`, *NumPy Broadcasting*, *Pandas Copy-on-Write* và *Pandas Scaling to Large Datasets*).

---
⬅️ [Chương 3](03-memory-management-and-concurrency.md) · ➡️ [Chương 5](05-production-python-fastapi-and-docker.md)
