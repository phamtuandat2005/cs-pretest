# Chương 4. NumPy và Pandas chuyên sâu cho AI Engineering

> **Tóm tắt chương:** Trước khi hiểu sâu PyTorch Tensor (Module 05), bạn phải làm chủ **cơ chế lưu trữ mảng liên tiếp (`buffer` + `strides` + `View vs Copy`)** và **Broadcasting** trong NumPy, cùng cách tối ưu bộ nhớ & tránh bẫy *silent copy* trong Pandas.

⬅️ [Chương 3](03-memory-management-and-concurrency.md) · ➡️ [Chương 5](05-production-python-fastapi-and-docker.md)

---

## 1. Bản chất và động cơ hình thành

Tại sao một vòng lặp Python cộng hai mảng 10 triệu số mất ~1.2 giây, còn NumPy làm trong ~8 mili-giây (**nhanh hơn ~150×**)?

1. **Vấn đề boxing & gián tiếp (indirection):** `list` Python chứa con trỏ đến từng `PyFloatObject` nằm rải rác trên Heap → mỗi phép cộng phải đọc con trỏ, kiểm tra kiểu runtime, unbox ra C `double`, cộng, rồi cấp phát `PyFloatObject` mới.
2. **Lời giải của NumPy (`ndarray`):** Lưu toàn bộ số cùng kiểu (`float32`, `float64`, `int64`...) trong **một khối bộ nhớ C liên tiếp duy nhất**, đẩy vòng lặp vào mã C/BLAS/SIMD (AVX2/AVX-512) chạy trực tiếp trên thanh ghi CPU.
3. **Vai trò của Pandas:** Xây trên NumPy (và tùy chọn **PyArrow** từ Pandas 2.x/3.x) để xử lý dữ liệu bảng có nhãn cột, missing value, `groupby`, `merge`, chuỗi thời gian — là công cụ chuẩn cho EDA & Feature Engineering trước khi đưa tensor vào mô hình.

---

## 2. Nền tảng toán học: Stride, Broadcasting và Vectorization

### 2.1. Ánh xạ chỉ số đa chiều sang địa chỉ 1D (Strides)

Mọi mảng NumPy thực chất là một buffer 1D tuyến tính. Với mảng `shape` $(d_0, d_1, \dots, d_{k-1})$ và `strides` $(s_0, s_1, \dots, s_{k-1})$ (tính bằng **byte**), vị trí byte của phần tử `A[i_0, i_1, ..., i_{k-1}]` là:

$$\text{offset}(i_0, \dots, i_{k-1}) = \sum_{j=0}^{k-1} i_j \cdot s_j$$

Với mảng **C-contiguous (row-major)** có phần tử kích thước $b$ byte (vd `float32` có $b = 4$):
$$s_{k-1} = b,\qquad s_j = s_{j+1} \cdot d_{j+1}$$

### 2.2. Quy tắc Broadcasting

Để thực hiện phép toán phần tử giữa hai mảng có `shape` khác nhau, NumPy **căn phải** hai `shape` và so từng cặp chiều: hai chiều tương thích nếu **bằng nhau** hoặc **một trong hai bằng 1**. Chiều bằng 1 được mở rộng **ảo** với `stride = 0` (**không sao chép dữ liệu trong RAM!**).

### 2.3. Cosine Similarity dạng ma trận

Thay vì dùng vòng lặp tính từng cặp:
$$\mathbf{s} = \frac{M \mathbf{q}}{\lVert \mathbf{q} \rVert_2 + \varepsilon} \quad \text{sau khi chuẩn hóa từng hàng } M_i \leftarrow \frac{M_i}{\lVert M_i \rVert_2 + \varepsilon}$$
độ phức tạp $O(N \cdot d)$ chạy trực tiếp qua BLAS GEMV (tận dụng SIMD & cache L1/L2).

---

## 3. Memory Management: View vs Copy và Tối ưu Pandas

### 3.1. View vs Copy trong NumPy

| Thao tác | View hay Copy? | Hệ quả thực tế |
|---|---|---|
| Basic slicing `a[1:5, ::2]` | **View** (chia sẻ buffer, `v.base is a`) | Siêu nhanh, tốn $O(1)$ RAM; **sửa `v` làm thay đổi `a`!** |
| Transpose `a.T` | **View** (chỉ đảo thứ tự `strides`!) | $O(1)$ thời gian & RAM, nhưng trở thành **non-contiguous** |
| `a.reshape(...)` | Thường là **View**; nếu non-contiguous sẽ **Copy** | Luôn kiểm tra `b.base is not None` (hoặc `np.shares_memory(a, b)`) nếu cần chắc chắn |
| Fancy indexing `a[[0, 2, 5]]` | **Copy** | Cấp phát buffer mới tốn RAM |
| Boolean masking `a[a > 0]` | **Copy** | Kích thước kết quả không cố định nên không tạo view được |
| `a.flatten()` vs `a.ravel()` | `flatten()` luôn **Copy**; `ravel()` ưu tiên **View** | Dùng `ravel()` khi không cần tách vùng nhớ |

### 3.2. Tính toán bộ nhớ cụ thể (Ví dụ)

Cho ma trận `A` kiểu `float32` ($b = 4$ byte), `shape = (2, 3)`, C-contiguous:
- Tổng byte: $2 \times 3 \times 4 = 24$ bytes.
- `strides`: `(3 × 4, 1 × 4) = (12, 4)` bytes.
- Địa chỉ byte của `A[1, 2]`: $1 \times 12 + 2 \times 4 = 20$ byte kể từ đầu buffer.
- Sau `B = A.T`: `shape = (3, 2)`, **`strides = (4, 12)`** — **không copy 1 byte nào**, chỉ hoán đổi 2 số trong metadata!
- **Bài học Embedding DB:** Lưu `1.000.000` vector `1024` chiều:
  - `float64`: $10^6 \times 1024 \times 8\text{ B} = \mathbf{8.19\text{ GB}}$
  - `float32`: $10^6 \times 1024 \times 4\text{ B} = \mathbf{4.10\text{ GB}}$
  - `float16`: $10^6 \times 1024 \times 2\text{ B} = \mathbf{2.05\text{ GB}}$
  *(Chỉ đổi dtype đã tiết kiệm 50–75% RAM!)*

### 3.3. Tối ưu bộ nhớ trong Pandas

1. **Downcasting kiểu số:** Mặc định Pandas đọc số thành `int64`/`float64`; chuyển sang `int32`/`float32` giảm ngay 50% RAM.
2. **Dùng `category` cho cột chuỗi lặp lại nhiều** (ví dụ `country`, `label`, `user_role`): lưu mảng mã số nhỏ + bảng từ điển duy nhất → giảm **80–95% RAM**.
3. **Tránh `SettingWithCopyWarning` & luôn dùng `df.loc[mask, col] = val`**: từ Pandas 2.x (tùy chọn `pd.options.mode.copy_on_write = True`) và mặc định từ Pandas 3.0, Copy-on-Write loại bỏ hoàn toàn hành vi mơ hồ giữa chained view/copy.
4. **Không bao giờ dùng `df.iterrows()` trên bảng lớn:** dùng phép toán vector hóa cột, `map`/`merge`, hoặc `df.itertuples()` nếu bắt buộc lặp.

---

## 4. Triển khai (Implementation)

```python
from __future__ import annotations

import numpy as np
import pandas as pd


def inspect_view_vs_copy() -> dict[str, bool | tuple[int, ...]]:
    a = np.arange(6, dtype=np.float32).reshape(2, 3)
    sliced = a[:, 1:]          # View
    transposed = a.T           # View (chỉ đổi strides)
    masked = a[a >= 3]         # Copy

    return {
        "a_strides": a.strides,
        "transposed_strides": transposed.strides,
        "slice_shares_memory": bool(np.shares_memory(a, sliced)),
        "transpose_shares_memory": bool(np.shares_memory(a, transposed)),
        "mask_shares_memory": bool(np.shares_memory(a, masked)),
    }


def cosine_top_k(query: np.ndarray, matrix: np.ndarray, k: int = 5) -> list[tuple[int, float]]:
    """Vectorized cosine similarity + argpartition O(N) cho tìm kiếm top-k trong RAM."""
    if matrix.ndim != 2 or query.ndim != 1 or matrix.shape[1] != query.shape[0]:
        raise ValueError("Chiều không hợp lệ: matrix (N, d), query (d,)")
    if matrix.shape[0] == 0 or k <= 0:
        return []

    q_norm = query / (np.linalg.norm(query) + 1e-12)
    m_norms = matrix / (np.linalg.norm(matrix, axis=1, keepdims=True) + 1e-12)
    scores = m_norms @ q_norm  # shape: (N,)

    k = min(k, scores.shape[0])
    top_idx = np.argpartition(-scores, k - 1)[:k]
    top_idx = top_idx[np.argsort(-scores[top_idx])]
    return [(int(i), float(scores[i])) for i in top_idx]


def z_score_columns(X: np.ndarray, eps: float = 1e-8) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Chuẩn hóa cột bằng Broadcasting (0 vòng lặp, không nhân bản mean/std)."""
    mean = X.mean(axis=0, keepdims=True)       # shape: (1, d)
    std = X.std(axis=0, keepdims=True)         # shape: (1, d)
    return (X - mean) / (std + eps), mean, std


def optimize_dataframe_memory(df: pd.DataFrame) -> pd.DataFrame:
    """Giảm RAM an toàn bằng category cho chuỗi độ lặp cao và float32 cho float64."""
    out = df.copy()
    for col in out.columns:
        dtype = out[col].dtype
        if dtype == np.float64:
            out[col] = out[col].astype(np.float32)
        elif dtype == object:
            n_unique = out[col].nunique(dropna=True)
            if len(out) > 0 and n_unique / len(out) < 0.2:
                out[col] = out[col].astype("category")
    return out
```

---

## 5. Phân tích chi tiết code (Code Analysis)

| Hàm / Biểu thức | Shape / Kiểu dữ liệu | Độ phức tạp | Ghi chú quan trọng |
|---|---|---|---|
| `np.shares_memory(a, b)` | 2 `ndarray` → `bool` | $O(1)$ | Cách chuẩn xác nhất để kiểm chứng hai mảng có dùng chung buffer nhớ hay không |
| `np.linalg.norm(matrix, axis=1, keepdims=True)` | `(N, d)` → `(N, 1)` | $O(N \cdot d)$ | **`keepdims=True`** bắt buộc để broadcast `(N, d) / (N, 1)` đúng theo hàng; thiếu nó sẽ gây lỗi shape hoặc chia sai theo cột nếu $N = d$! |
| `np.argpartition(-scores, k - 1)[:k]` | `(N,)` → `(k,)` | **$O(N)$** | Tìm top `k` nhanh hơn `np.argsort` ($O(N \log N)$), sau đó chỉ sort đúng `k` phần tử ($O(k \log k)$) |
| `X - mean` | `(N, d) - (1, d)` → `(N, d)` | $O(N \cdot d)$ | Broadcasting ảo `mean` với `stride = (0, b)` |
| `optimize_dataframe_memory(df)` | `DataFrame` → `DataFrame` mới | $O(N \cdot d)$ | Tránh chuyển cột ID duy nhất (như `user_id` mỗi dòng 1 giá trị) sang `category` vì khi đó `category` còn tốn **nhiều RAM hơn** `object` |

---

## 6. So sánh: Python `list` vs NumPy `ndarray` vs Pandas `DataFrame` vs Polars

| Tiêu chí | Python `list` | NumPy `ndarray` | Pandas `DataFrame` | Polars (tham khảo hiện đại) |
|---|---|---|---|---|
| Kiểu dữ liệu | Hỗn hợp | Đồng nhất (số/bool) | Theo cột (bảng có nhãn) | Theo cột (Apache Arrow gốc) |
| Lưu trữ RAM | Kém nhất | **Gọn nhất** | Tốt (nếu optimize dtype) | Rất gọn + đa luồng Rust |
| Sẵn sàng đưa vào PyTorch | Không | **Có (`torch.from_numpy` 0-copy!)** | Cần `.to_numpy()` | Qua `.to_numpy()` / Arrow |
| Phù hợp nhất | Control flow, tập nhỏ | Vector/ma trận, embedding | EDA, feature engineering | ETL bảng lớn hàng GB |

---

## 7. Ứng dụng thực tế, Bài tập & Phỏng vấn

- **Ứng dụng thực tế:** Tìm kiếm top-k embedding nhanh trong RAM (< 100k vector không cần Vector DB ngoài), tiền xử lý ảnh `(H, W, C)`, chuẩn hóa feature tabular chống **data leakage** (fit `mean/std` chỉ trên tập train!).
- **Bài tập:** Xem [exercises/module-01-exercises.md](../exercises/module-01-exercises.md) (Bài 1.9–1.10) và [solutions/module-01-solutions.md](../solutions/module-01-solutions.md).
- **Phỏng vấn Q1:** *Điều gì xảy ra nếu bạn quên `keepdims=True` khi chuẩn hóa hàng của ma trận vuông `(100, 100)`?*
  → `norm` có shape `(100,)`. Khi broadcasting `matrix / norm`, NumPy căn phải thành `(100, 100) / (1, 100)` → nó **chia theo cột thay vì chia theo hàng** mà **không báo bất kỳ lỗi nào** (bug âm thầm cực kỳ nguy hiểm!).
- **Phỏng vấn Q2:** *Tại sao `torch.from_numpy(arr)` không tốn RAM nhân đôi nhưng sửa tensor sẽ sửa luôn `arr`?*
  → Vì chúng dùng chung bộ nhớ CPU RAM vật lý (zero-copy view).

---

## 8. Tài liệu tham khảo

Xem danh mục nguồn chính thống tại [references.md](../references.md).

---
⬅️ [Chương 3](03-memory-management-and-concurrency.md) · ➡️ [Chương 5](05-production-python-fastapi-and-docker.md)
