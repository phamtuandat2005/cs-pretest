# Bài 02. Ma trận, Tensor Đa chiều, Nhân Ma trận và Độ ổn định Hệ Tuyến tính

> **Một câu tóm tắt cốt lõi:** Mỗi tầng trong một mạng nơ-ron sâu hay mô hình ngôn ngữ lớn thực chất là một phép biến đổi không gian thông qua **Nhân Ma trận**, và 80% lỗi lập trình Deep Learning đều giải quyết được ngay khi bạn thành thạo quy tắc khớp kích thước (`shape`) của Ma trận và Tensor.

- **Mục tiêu học tập (Learning Objectives):**
  - Hiểu ma trận đồng thời dưới 2 bản chất: **bảng dữ liệu 2 chiều** và **ánh xạ biến đổi hình học không gian** (co giãn, xoay, chiếu).
  - Thành thạo 3 góc nhìn của phép **Nhân Ma trận ($C = AB$)**, theo dõi chuẩn xác kích thước (`shape`) của Tensor 3D/4D trong NLP `(B, T, D)` và Thị giác máy tính `(B, C, H, W)`.
  - Hiểu **Hạng ma trận (*Rank*)**, **Nghịch đảo (*Inverse*)**, **Số điều kiện (*Condition Number*)** và lý do kỹ thuật số học vì sao **luôn dùng `np.linalg.solve(A, b)` thay vì `np.linalg.inv(A) @ b`**.
- **Kiến thức tiên quyết (Prerequisites):** [Bài 01 – Vector, Chuẩn & Tích vô hướng](01-vectors-norms-inner-products-and-geometric-intuition.md) và [Module 01 Chương 04 – Bộ nhớ NumPy Strides](../../01-python-for-ai/chapters/04-numpy-and-pandas-for-ai.md).
- **Thời lượng tự học ước tính:** ~80 phút.

---

## 1. Đặt vấn đề thực tế (Problem Statement)

Khi bạn ghép $B = 32$ câu hỏi của người dùng thành một lô (*mini-batch*) đưa qua tầng tuyến tính của mô hình Transformer, thư viện PyTorch ném ra lỗi quen thuộc nhất trong sự nghiệp AI Engineer:
`RuntimeError: mat1 and mat2 shapes cannot be multiplied (640x768 and 512x768)`!

Hoặc nguy hiểm hơn: trong bài toán Hồi quy tuyến tính tìm bộ trọng số $\mathbf{w}$ từ công thức sách giáo khoa $\mathbf{w} = (X^\top X)^{-1} X^\top \mathbf{y}$, bạn dịch nguyên xi chữ $(\cdot)^{-1}$ sang code `np.linalg.inv(X.T @ X) @ X.T @ y`. Khi có hai cột đặc trưng gần tương quan tuyến tính với nhau, ma trận $X^\top X$ suýt suy biến làm kết quả trọng số $\mathbf{w}$ nổ lên hàng tỷ đơn vị với sai số khổng lồ! Hiểu bản chất đại số và số học của ma trận giúp bạn nhìn thấu cả hai vấn đề trên trong chớp mắt.

---

## 2. Trực giác: Ma trận là Máy Biến đổi Hình học & Bảng Qui ước Tensor

1. **Ma trận như Máy Biến hình Không gian:** Một ma trận $A \in \mathbb{R}^{m \times n}$ ($m$ hàng ngang, $n$ cột dọc) nhận đầu vào là một vector $\mathbf{x} \in \mathbb{R}^n$ và trả ra vector mới $A\mathbf{x} \in \mathbb{R}^m$. Các cột của $A$ chính là **vị trí mới của các trục tọa độ đơn vị ban đầu** sau khi bị biến đổi!
2. **Từ Vô hướng đến Tensor $k$ chiều trong AI:**

| Bậc (*Order / ndim*) | Tên toán học | Shape quy ước chuẩn trong Deep Learning | Ý nghĩa thực tế |
|---|---|---|---|
| Bậc 0 | Vô hướng (*Scalar*) | `()` | Giá trị hàm mất mát đơn lẻ `loss = 0.42` |
| Bậc 1 | Vector | `(D,)` | Vector nhúng của 1 token (`D = 768`) hoặc vector độ lệch `bias` |
| Bậc 2 | Ma trận (*Matrix*) | `(N, D)` hoặc `(D_out, D_in)` | Lô `N` mẫu dữ liệu bảng, hoặc ma trận trọng số của 1 lớp `Linear` |
| Bậc 3 | Tensor 3D | **`(B, T, D)`** | Lô `B` câu văn, mỗi câu dài `T` token, mỗi token là vector `D` chiều (NLP / LLM) |
| Bậc 4 | Tensor 4D | **`(B, C, H, W)`** *(PyTorch)* hoặc `(B, H, W, C)` | Lô `B` bức ảnh, `C` kênh màu (RGB=3), cao `H` điểm ảnh, rộng `W` điểm ảnh |

---

## 3. Nền tảng Toán học & Ba Góc nhìn của Phép Nhân Ma trận

Cho ma trận $A \in \mathbb{R}^{m \times k}$ và $B \in \mathbb{R}^{k \times n}$. Phép nhân $C = AB$ **chỉ hợp lệ khi số cột của $A$ bằng đúng số hàng của $B$** (chiều ở giữa $k$ triệt tiêu nhau), tạo ra ma trận $C \in \mathbb{R}^{m \times n}$:

$$\underbrace{A}_{(m \times k)} \cdot \underbrace{B}_{(k \times n)} = \underbrace{C}_{(m \times n)}, \qquad C_{ij} = \sum_{r=1}^{k} A_{ir} B_{rj}$$

```mermaid
flowchart TB
    V1["Góc nhìn 1 (Phần tử): C_ij = Hàng i của A · Cột j của B<br/>(Dùng để tính tay từng ô)"]
    V2["Góc nhìn 2 (Tổ hợp cột): A · x = x_1*(Cột 1 của A) + ... + x_k*(Cột k của A)<br/>(Giải thích không gian đầu ra của lớp mạng nơ-ron!)"]
    V3["Góc nhìn 3 (Tổng các tích ngoài — Outer Products): AB = sum_{r=1}^k (Cột r của A)(Hàng r của B)<br/>(Giải thích trực tiếp tại sao ma trận hạng thấp B·A trong LoRA xấp xỉ được cập nhật trọng số!)"]
    V1 --- V2 --- V3
```

### Các Tính chất Đại số Sống còn (Và Cạm bẫy Không Giao hoán!)
- **KHÔNG có tính giao hoán:** Nhìn chung $AB \ne BA$ (thậm chí $AB$ tồn tại nhưng $BA$ báo lỗi lệch chiều!).
- **Có tính kết hợp — Cực kỳ quan trọng cho hiệu năng!** $(AB)\mathbf{x} = A(B\mathbf{x})$:
  - *Ứng dụng tối ưu độ phức tạp:* Giả sử $A \in \mathbb{R}^{4096 \times 16}$, $B \in \mathbb{R}^{16 \times 4096}$ (hai ma trận hạng thấp `r=16` của LoRA!) và vector đầu vào $\mathbf{x} \in \mathbb{R}^{4096 \times 1}$:
    - Nếu tính $(AB)\mathbf{x}$ trước: nhân $AB$ tốn $4096 \times 16 \times 4096 \approx \mathbf{2.68 \times 10^8}$ phép nhân cộng và tạo ma trận khổng lồ `4096 × 4096`!
    - Nếu gom ngoặc $A(B\mathbf{x})$: nhân $\mathbf{h} = B\mathbf{x}$ (`16 × 1`) tốn $16 \times 4096 = 65.536$ phép toán, rồi nhân $A\mathbf{h}$ tốn thêm $4096 \times 16 = 65.536$ phép toán $\Rightarrow$ tổng cộng chỉ **`131.072` phép toán — nhanh hơn `2.048 lần`** mà kết quả toán học giống hệt!
- **Chuyển vị của một tích (Đảo ngược thứ tự!):** $(AB)^\top = B^\top A^\top$.

### Ví dụ Tính tay Nhân Ma trận
Cho $A = \begin{bmatrix} 1 & 2 & -1 \\ 3 & 0 & 4 \end{bmatrix} \in \mathbb{R}^{2 \times 3}$ và $B = \begin{bmatrix} 2 & 1 \\ -1 & 3 \\ 5 & 0 \end{bmatrix} \in \mathbb{R}^{3 \times 2}$. Chiều khớp $(2 \times \mathbf{3}) \cdot (\mathbf{3} \times 2) \rightarrow (2 \times 2)$:
- $C_{11} = 1(2) + 2(-1) + (-1)(5) = 2 - 2 - 5 = \mathbf{-5}$.
- $C_{12} = 1(1) + 2(3) + (-1)(0) = 1 + 6 + 0 = \mathbf{7}$.
- $C_{21} = 3(2) + 0(-1) + 4(5) = 6 + 0 + 20 = \mathbf{26}$.
- $C_{22} = 3(1) + 0(3) + 4(0) = 3 + 0 + 0 = \mathbf{3}$.
$\Rightarrow C = \begin{bmatrix} -5 & 7 \\ 26 & 3 \end{bmatrix}$.

---

## 4. Hạng (*Rank*), Ma trận Nghịch đảo và Số Điều kiện (*Condition Number*)

- **Hạng của ma trận ($\text{rank}(A)$):** Số lượng cột (hoặc hàng) độc lập tuyến tính tối đa của $A$, luôn thỏa $\text{rank}(A) \le \min(m, n)$. Một ma trận vuông $A \in \mathbb{R}^{n \times n}$ khả nghịch (tồn tại $A^{-1}$ sao cho $A^{-1}A = AA^{-1} = I_n$) **khi và chỉ khi** $\text{rank}(A) = n$ ($\det(A) \ne 0$).
- **Tại sao trong Lập trình Khoa học TUYỆT ĐỐI tránh `inv(A) @ b` mà dùng `solve(A, b)`?**
  1. **Chi phí tính toán:** Tính tường minh $A^{-1}$ tốn khoảng $2n^3$ FLOPs, trong khi giải trực tiếp $A\mathbf{x} = \mathbf{b}$ bằng phân rã LU có chọn chốt (*partial pivoting*) chỉ tốn $\frac{2}{3}n^3$ FLOPs (**nhanh hơn ~3 lần**).
  2. **Độ nhạy sai số và Số điều kiện $\kappa(A) = \lVert A \rVert \cdot \lVert A^{-1} \rVert \ge 1$:** Khi $\kappa(A)$ rất lớn (ví dụ $10^{12}$ — gọi là ma trận **xấu điều kiện / ill-conditioned**, xảy ra khi hai cột đặc trưng gần trùng nhau), một nhiễu làm tròn `1e-16` ở đầu vào bị khuếch đại lên $10^{12} \times 10^{-16} = 10^{-4}$ (mất 12 chữ số chính xác!), và nhân qua `inv(A)` thường tích lũy sai số lớn hơn nhiều so với bộ giải trực tiếp hoặc phân rã QR/SVD (`np.linalg.lstsq`).

---

## 5. Cơ chế Bộ nhớ: Thứ tự Vòng lặp Nhân Ma trận & Thân thiện Cache CPU

Trong bộ nhớ C-contiguous (row-major), các phần tử trên **cùng một hàng** nằm sát nhau trong cùng một dòng bộ nhớ đệm CPU (*Cache Line* 64 bytes).
- Nếu viết 3 vòng lặp theo thứ tự kinh điển `i -> j -> r` (`C[i][j] += A[i][r] * B[r][j]`), vòng trong cùng tăng `r` nên nhảy qua từng **hàng khác nhau** của `B` (`B[0][j], B[1][j], B[2][j]...` cách nhau $n \times 8$ bytes) gây trượt bộ nhớ đệm (*cache miss*) liên tục!
- Chỉ cần đổi thứ tự vòng lặp thành **`i -> r -> j`** (cố định `a_ir = A[i][r]`, quét ngang hàng `B[r][j]` và cộng dồn ngang vào `C[i][j]`), cả `B` và `C` đều được đọc/ghi **tuần tự liền kề 100%**!

---

## 6. Triển khai Từ Đầu & Thực nghiệm Đối chiếu

```python
from __future__ import annotations
import time
import numpy as np


def matmul_cache_friendly(A: list[list[float]], B: list[list[float]]) -> list[list[float]]:
    """Nhân ma trận từ đầu theo thứ tự vòng lặp i -> r -> j tối ưu tính cục bộ không gian (cache locality)."""
    if not A or not A[0] or not B or not B[0]:
        raise ValueError("Ma trận không được rỗng")
    m, k = len(A), len(A[0])
    k_b, n = len(B), len(B[0])
    if k != k_b:
        raise ValueError(f"Không khớp chiều nhân ma trận: ({m}, {k}) không nhân được với ({k_b}, {n})")

    C = [[0.0] * n for _ in range(m)]
    for i in range(m):
        row_a = A[i]
        row_c = C[i]
        for r in range(k):
            a_ir = row_a[r]
            if a_ir == 0.0:
                continue
            row_b = B[r]
            for j in range(n):
                row_c[j] += a_ir * row_b[j]
    return C


def solve_2x2_from_scratch(A: list[list[float]], b: list[float], tol: float = 1e-12) -> list[float]:
    """Giải hệ 2x2 Ax = b từ đầu bằng khử Gauss có chọn phần tử chốt lớn nhất (Partial Pivoting)."""
    a00, a01 = float(A[0][0]), float(A[0][1])
    a10, a11 = float(A[1][0]), float(A[1][1])
    b0, b1 = float(b[0]), float(b[1])

    # Chọn hàng có trị tuyệt đối cột đầu lớn hơn làm chốt để tránh chia cho số cực nhỏ!
    if abs(a10) > abs(a00):
        a00, a01, a10, a11 = a10, a11, a00, a01
        b0, b1 = b1, b0

    if abs(a00) <= tol:
        raise ValueError("Ma trận suy biến (hạng < 2), hệ không có nghiệm duy nhất")

    factor = a10 / a00
    u11 = a11 - factor * a01
    rhs1 = b1 - factor * b0
    if abs(u11) <= tol:
        raise ValueError("Ma trận suy biến (cột 2 phụ thuộc tuyến tính cột 1)")

    x1 = rhs1 / u11
    x0 = (b0 - a01 * x1) / a00
    return [x0, x1]


def experiment_associativity_and_ill_conditioned() -> dict[str, float]:
    # 1. Kiểm chứng ví dụ tính tay 2x3 @ 3x2
    A = [[1.0, 2.0, -1.0], [3.0, 0.0, 4.0]]
    B = [[2.0, 1.0], [-1.0, 3.0], [5.0, 0.0]]
    C = matmul_cache_friendly(A, B)
    assert C == [[-5.0, 7.0], [26.0, 3.0]]
    assert np.allclose(C, np.array(A) @ np.array(B))

    # 2. Thực nghiệm sức mạnh tính kết hợp: (U @ V) @ x vs U @ (V @ x) với hạng thấp r = 8
    rng = np.random.default_rng(42)
    U = rng.normal(0.0, 1.0, size=(1024, 8))
    V = rng.normal(0.0, 1.0, size=(8, 1024))
    x = rng.normal(0.0, 1.0, size=(1024, 1))

    t0 = time.perf_counter()
    res_slow = (U @ V) @ x
    ms_slow = (time.perf_counter() - t0) * 1000.0

    t1 = time.perf_counter()
    res_fast = U @ (V @ x)
    ms_fast = (time.perf_counter() - t1) * 1000.0
    assert np.allclose(res_slow, res_fast, atol=1e-10)

    # 3. Thực nghiệm ma trận xấu điều kiện (ill-conditioned): 2 cột lệch nhau đúng 1e-10
    eps = 1e-10
    A_ill = np.array([[1.0, 1.0], [1.0, 1.0 + eps]], dtype=np.float64)
    x_true = np.array([1.0, 1.0], dtype=np.float64)
    b_vec = A_ill @ x_true

    cond_num = float(np.linalg.cond(A_ill))
    x_via_solve = solve_2x2_from_scratch(A_ill.tolist(), b_vec.tolist(), tol=1e-15)
    x_via_inv = (np.linalg.inv(A_ill) @ b_vec).tolist()

    err_solve = float(np.linalg.norm(np.array(x_via_solve) - x_true))
    err_inv = float(np.linalg.norm(np.array(x_via_inv) - x_true))
    return {
        "ms_slow_uv_first": round(ms_slow, 3),
        "ms_fast_vx_first": round(ms_fast, 4),
        "condition_number": cond_num,
        "err_solve": err_solve,
        "err_inv": err_inv,
    }


if __name__ == "__main__":
    stats = experiment_associativity_and_ill_conditioned()
    assert stats["condition_number"] > 1e9
    print("Lesson 02 Matrix experiment:", stats)
```

---

## 7. Giải thích Mã nguồn & Các lỗi thường gặp

- **Theo dõi kích thước Tensor 3D trong LLM (`Batched Matmul`):** Trong NumPy / PyTorch, khi nhân một Tensor lô trạng thái ẩn `X` có `shape = (B, T, D_in)` với ma trận trọng số `W_T` có `shape = (D_in, D_out)`, phép toán `X @ W_T` tự động áp dụng phép nhân ma trận `(T, D_in) @ (D_in, D_out)` song song cho từng câu trong `B` câu, trả ra kết quả có `shape = (B, T, D_out)`!
- **Lỗi thường gặp:**
  1. **Quên chuyển vị `W.T` khi quy ước lưu trọng số là `(D_out, D_in)`:** Trong `torch.nn.Linear(in_features=512, out_features=768)`, thuộc tính `.weight` có `shape = (768, 512)`, nên công thức tính là `X @ W.T + b` (chứ không phải `X @ W`!).
  2. **Khởi tạo ma trận 2D trong Python bằng `[[0.0] * n] * m`:** Như đã cảnh báo ở Module 01, cách viết này làm cả $m$ hàng trỏ chung vào 1 danh sách duy nhất; bắt buộc viết `[[0.0] * n for _ in range(m)]` như trong `matmul_cache_friendly`.

---

## 8. Bài tập & Tài liệu tham khảo

- Làm Bài `2.2` tại [exercises/module-02-exercises.md](../exercises/module-02-exercises.md) và đối chiếu [solutions/module-02-solutions.md](../solutions/module-02-solutions.md).
- Tham khảo MIT 18.06 (Prof. Gilbert Strang) và *Mathematics for Machine Learning* tại [references.md](../references.md).

---
⬅️ [Bài 01 – Vector, Chuẩn & Hình học Không gian](01-vectors-norms-inner-products-and-geometric-intuition.md) · ➡️ [Bài 03 – Trị riêng, Vector riêng & Phân rã SVD từ Đầu](03-eigenvalues-eigenvectors-and-svd-from-scratch.md)
