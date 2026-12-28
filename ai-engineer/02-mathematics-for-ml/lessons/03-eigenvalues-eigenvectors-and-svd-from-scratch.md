# Bài 03. Trị riêng, Vector riêng và Phân rã Giá trị Kỳ dị (SVD) từ Đầu

> **Một câu tóm tắt cốt lõi:** Giữa một đám mây dữ liệu hàng nghìn chiều rối rắm, Trị riêng và Phân rã Giá trị Kỳ dị (**SVD**) tìm ra chính xác những "trục xương sống" trực giao mang nhiều thông tin nhất — đặt nền móng toán học trực tiếp cho Giảm chiều dữ liệu (**PCA**), Nén ảnh/trọng số và Tinh chỉnh hạng thấp (**LoRA**).

- **Mục tiêu học tập (Learning Objectives):**
  - Hiểu trực giác hình học của **Vector riêng (*Eigenvector*)** và **Trị riêng (*Eigenvalue*)**; tự giải tay được phương trình đặc trưng $\det(A - \lambda I) = 0$ cho ma trận $2 \times 2$ và nắm vững **Định lý Phổ (*Spectral Theorem*)** cho ma trận đối xứng thực.
  - Tự cài đặt thuật toán **Lặp Lũy thừa (*Power Iteration*)** kèm bước khử thành phần (*Deflation*) từ đầu để tìm trị riêng/vector riêng trội mà không cần giải đa thức bậc cao.
  - Hiểu bản chất của **Phân rã Giá trị Kỳ dị (*Singular Value Decomposition — SVD*)** $A = U \Sigma V^\top$ cho ma trận chữ nhật bất kỳ và **Định lý Eckart–Young** về xấp xỉ ma trận hạng thấp tối ưu.
- **Kiến thức tiên quyết (Prerequisites):** [Bài 01 – Vector & Chuẩn](01-vectors-norms-inner-products-and-geometric-intuition.md), [Bài 02 – Ma trận & Hạng](02-matrices-tensors-multiplication-and-memory-layout.md).
- **Thời lượng tự học ước tính:** ~85 phút.

---

## 1. Đặt vấn đề thực tế (Problem Statement)

Hãy xét hai bài toán cốt lõi của AI hiện đại:
1. **Nén đặc trưng & Khám phá cấu trúc ẩn:** Một bảng dữ liệu y sinh hoặc tài chính có $2.000$ cột đặc trưng, nhưng thực chất chỉ có khoảng $15$ yếu tố ngầm điều khiển sự biến thiên, phần còn lại là nhiễu đo lường. Làm sao chiếu dữ liệu từ $2.000$ chiều xuống $15$ chiều mà **bảo toàn được nhiều năng lượng thông tin (phương sai) nhất**?
2. **Nén và Tinh chỉnh Mô hình Ngôn ngữ Lớn:** Một lớp tuyến tính của LLM có ma trận trọng số $W \in \mathbb{R}^{4096 \times 4096}$ ($16.7$ triệu con số). Làm sao xấp xỉ một ma trận cập nhật $\Delta W$ bằng tích của hai ma trận gầy $B \in \mathbb{R}^{4096 \times r}$ và $A \in \mathbb{R}^{r \times 4096}$ với $r = 16$ (chỉ $131$ nghìn con số — nhẹ hơn $128$ lần!) sao cho sai số xấp xỉ nhỏ nhất có thể?

Cả hai bài toán trên đều có cùng một lời giải toán học duy nhất và tối ưu tuyệt đối: **Phân rã Giá trị Kỳ dị (SVD)**.

---

## 2. Trực giác Hình học: Những Phương Không Bị Xoay và Phân rã "Xoay – Kéo giãn – Xoay"

1. **Vector riêng (*Eigenvector*) là gì?** Khi nhân một ma trận vuông $A$ với hầu hết các vector $\mathbf{x}$, mũi tên $A\mathbf{x}$ vừa bị đổi độ dài **vừa bị bẻ lệch hướng**. Tuy nhiên, có những hướng đặc biệt $\mathbf{v} \ne \mathbf{0}$ mà sau khi đi qua máy biến đổi $A$, mũi tên **vẫn nằm nguyên trên đường thẳng cũ**, chỉ bị kéo giãn hoặc co lại $\lambda$ lần:
   $$A\mathbf{v} = \lambda \mathbf{v}$$
   Mũi tên $\mathbf{v}$ gọi là **Vector riêng**, còn hệ số co giãn $\lambda$ gọi là **Trị riêng**.
2. **Trực giác của SVD cho MỌI ma trận chữ nhật $A \in \mathbb{R}^{m \times n}$:** Trị riêng chỉ định nghĩa cho ma trận vuông ($m = n$). Với ma trận chữ nhật bất kỳ, SVD phát biểu một sự thật hình học tuyệt đẹp: **Mọi phép biến đổi tuyến tính phức tạp đến đâu cũng tách được thành đúng 3 bước đơn giản liên tiếp:**
   - **Bước 1 ($V^\top$):** Xoay (hoặc phản xạ) hệ trục không gian đầu vào $\mathbb{R}^n$ sang các trục vuông góc chuẩn.
   - **Bước 2 ($\Sigma$):** Chỉ **kéo giãn thuần túy** dọc theo từng trục với các hệ số không âm $\sigma_1 \ge \sigma_2 \ge \dots \ge \sigma_r > 0$ (**Giá trị kỳ dị — *Singular Values***).
   - **Bước 3 ($U$):** Xoay sang hệ trục vuông góc của không gian đầu ra $\mathbb{R}^m$.

```mermaid
flowchart LR
    X["Vector đầu vào x (R^n)"] -->|"1. Xoay trục vào: V^T x"| S1["Tọa độ trên hệ trục trực chuẩn V"]
    S1 -->|"2. Co giãn từng trục: Sigma * (...)"| S2["Nhân với sigma_1 >= sigma_2 >= ... >= 0<br/>(Các trục có sigma nhỏ là nhiễu / ít thông tin!)"]
    S2 -->|"3. Xoay ra không gian đích: U * (...)"| Y["Vector đầu ra A x = U Sigma V^T x (R^m)"]
```

---

## 3. Nền tảng Toán học & Ví dụ Tính tay Từng bước

### 3.1. Phương trình Đặc trưng & Định lý Phổ (*Spectral Theorem*)
Từ $A\mathbf{v} = \lambda \mathbf{v} \iff (A - \lambda I)\mathbf{v} = \mathbf{0}$ (với $\mathbf{v} \ne \mathbf{0}$), ma trận $(A - \lambda I)$ bắt buộc phải suy biến, tức định thức bằng $0$:
$$\det(A - \lambda I) = 0$$
Với ma trận $2 \times 2$ dạng $M = \begin{bmatrix} a & b \\ c & d \end{bmatrix}$, định thức là $\det(M) = ad - bc$.

- **Định lý Phổ cho Ma trận Đối xứng Thực ($S = S^\top \in \mathbb{R}^{d \times d}$, ví dụ Ma trận Hiệp phương sai và Ma trận Hessian!):**
  1. **Mọi trị riêng $\lambda_1, \dots, \lambda_d$ của ma trận đối xứng thực đều là SỐ THỰC 100%** (không bao giờ xuất hiện số phức!).
  2. Tồn tại một hệ cơ sở các vector riêng đơn vị **đôi một vuông góc với nhau** $Q = [\mathbf{q}_1, \dots, \mathbf{q}_d]$ ($Q^\top Q = Q Q^\top = I_d$) sao cho:
     $$S = Q \Lambda Q^\top = \sum_{i=1}^{d} \lambda_i \mathbf{q}_i \mathbf{q}_i^\top$$

### 3.2. Ví dụ Tính tay Trị riêng & Vector riêng ($2 \times 2$)
Cho ma trận đối xứng $S = \begin{bmatrix} 4 & 2 \\ 2 & 1 \end{bmatrix}$:
1. Lập phương trình đặc trưng:
   $$\det(S - \lambda I) = \det\begin{bmatrix} 4 - \lambda & 2 \\ 2 & 1 - \lambda \end{bmatrix} = (4 - \lambda)(1 - \lambda) - (2)(2) = \lambda^2 - 5\lambda + 4 - 4 = \lambda(\lambda - 5) = 0$$
   $\Rightarrow$ Hai trị riêng là $\mathbf{\lambda_1 = 5}$ và $\mathbf{\lambda_2 = 0}$ *(lưu ý kiểm tra nhanh: tổng các trị riêng $\lambda_1 + \lambda_2 = 5$ luôn bằng **Vết ma trận — Trace** $\text{Tr}(S) = 4 + 1 = 5$, và tích $\lambda_1 \lambda_2 = 0$ luôn bằng $\det(S) = 4\cdot 1 - 2\cdot 2 = 0$!)*.
2. Tìm vector riêng đơn vị ứng với $\lambda_1 = 5$:
   $$(S - 5I)\mathbf{v} = \begin{bmatrix} -1 & 2 \\ 2 & -4 \end{bmatrix}\begin{bmatrix} v_1 \\ v_2 \end{bmatrix} = \begin{bmatrix} 0 \\ 0 \end{bmatrix} \implies v_1 = 2v_2$$
   Chọn $[2, 1]^\top$, chia cho chuẩn $\sqrt{2^2 + 1^2} = \sqrt{5} \implies \mathbf{q}_1 = \left[\frac{2}{\sqrt{5}},\; \frac{1}{\sqrt{5}}\right]^\top \approx [0.8944,\; 0.4472]^\top$.
3. Tương tự với $\lambda_2 = 0$: $4v_1 + 2v_2 = 0 \implies v_2 = -2v_1 \implies \mathbf{q}_2 = \left[\frac{1}{\sqrt{5}},\; -\frac{2}{\sqrt{5}}\right]^\top$. Kiểm tra vuông góc: $\mathbf{q}_1^\top \mathbf{q}_2 = \frac{2 - 2}{5} = 0$!

### 3.3. Phân rã SVD & Định lý Xấp xỉ Hạng thấp Eckart–Young–Mirsky
Mọi ma trận $A \in \mathbb{R}^{m \times n}$ đều phân rã được thành tổng các ma trận hạng 1 theo thứ tự năng lượng giảm dần:

$$A = U \Sigma V^\top = \sum_{i=1}^{\min(m, n)} \sigma_i \mathbf{u}_i \mathbf{v}_i^\top, \qquad \sigma_1 \ge \sigma_2 \ge \dots \ge 0$$

trong đó các cột $\mathbf{u}_i$ trực chuẩn, các cột $\mathbf{v}_i$ trực chuẩn (chính là vector riêng của $A^\top A$ với $\sigma_i = \sqrt{\lambda_i(A^\top A)}$!).
- **Định lý Eckart–Young:** Nếu bạn muốn xấp xỉ $A$ bằng một ma trận $A_k$ có hạng không quá $k < \text{rank}(A)$ sao cho sai số bình phương toàn phần $\lVert A - A_k \rVert_F^2 = \sum_{i,j} (A_{ij} - (A_k)_{ij})^2$ nhỏ nhất, nghiệm tối ưu toàn cục chính là **giữ lại đúng $k$ thành phần kỳ dị lớn nhất** và cắt bỏ phần đuôi:
  $$A_k = \sum_{i=1}^{k} \sigma_i \mathbf{u}_i \mathbf{v}_i^\top, \qquad \text{Tỉ lệ năng lượng giữ lại} = \frac{\sum_{i=1}^{k} \sigma_i^2}{\sum_{j=1}^{r} \sigma_j^2}$$
  Và bằng cách đặt $B = [\sqrt{\sigma_1}\mathbf{u}_1, \dots, \sqrt{\sigma_k}\mathbf{u}_k] \in \mathbb{R}^{m \times k}$, $A_{\text{low}} = [\sqrt{\sigma_1}\mathbf{v}_1, \dots, \sqrt{\sigma_k}\mathbf{v}_k]^\top \in \mathbb{R}^{k \times n}$, ta lưu $A_k = B \cdot A_{\text{low}}$ chỉ với **$k(m + n)$ con số** thay vì $m \cdot n$ con số!

---

## 4. Cơ chế Thuật toán Bên trong: Power Iteration Tìm Vector Riêng Trội

Với ma trận $1.000 \times 1.000$, không ai giải phương trình đa thức bậc $1.000$ (theo Định lý Abel–Ruffini, đa thức tổng quát bậc $\ge 5$ thậm chí không có công thức nghiệm căn thức!). Máy tính dùng phương pháp lặp. Ý tưởng của **Power Iteration** cực kỳ trực quan:
- Bắt đầu từ một vector đơn vị ngẫu nhiên $\mathbf{b}_0 = c_1 \mathbf{q}_1 + c_2 \mathbf{q}_2 + \dots + c_d \mathbf{q}_d$.
- Mỗi lần nhân với $S$ rồi chuẩn hóa lại độ dài: thành phần dọc theo trục có trị riêng lớn nhất $\lvert \lambda_1 \rvert > \lvert \lambda_2 \rvert$ được phóng đại gấp $\left(\frac{\lambda_1}{\lambda_2}\right)^t$ lần so với mọi trục khác! Chỉ sau vài chục bước nhân ma trận–vector, mọi phương phụ tắt lịm về $0$, để lại đúng vector riêng trội $\mathbf{q}_1$ và trị riêng $\lambda_1 = \mathbf{q}_1^\top S \mathbf{q}_1$ (*Thương số Rayleigh*)!
- Sau khi tìm được $(\lambda_1, \mathbf{q}_1)$, ta khử đóng góp của nó khỏi ma trận (**Deflation**: $S_{\text{mới}} = S - \lambda_1 \mathbf{q}_1 \mathbf{q}_1^\top$) rồi lặp lại để lấy $(\lambda_2, \mathbf{q}_2)$!

---

## 5. Triển khai Từ Đầu (Power Iteration + SVD Hạng thấp) & Đối chiếu NumPy

```python
from __future__ import annotations
import math
import numpy as np


def power_iteration_symmetric(
    S: np.ndarray,
    max_iters: int = 500,
    tol: float = 1e-11,
    seed: int = 0,
) -> tuple[float, np.ndarray]:
    """Tìm cặp (trị riêng trội theo độ lớn, vector riêng đơn vị) của ma trận đối xứng từ đầu."""
    if S.ndim != 2 or S.shape[0] != S.shape[1]:
        raise ValueError("S phải là ma trận vuông")
    rng = np.random.default_rng(seed)
    v = rng.normal(0.0, 1.0, size=S.shape[0])
    v = v / np.linalg.norm(v)

    for _ in range(max_iters):
        Sv = S @ v
        norm_Sv = float(np.linalg.norm(Sv))
        if norm_Sv <= 1e-15:
            # Ma trận không (trị riêng bằng 0)
            return 0.0, v
        v_next = Sv / norm_Sv
        # Đồng bộ dấu với v trước khi đo chuẩn hiệu L2 (tránh mất nửa chữ số có nghĩa của 1 - cos(theta)!)
        if float(v_next @ v) < 0.0:
            v_next = -v_next
        if float(np.linalg.norm(v_next - v)) <= tol:
            v = v_next
            break
        v = v_next

    eigenvalue = float(v @ (S @ v))  # Rayleigh quotient
    return eigenvalue, v


def top_k_svd_from_scratch(A: np.ndarray, k: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Tính xấp xỉ SVD hạng k (U_k, s_k, Vt_k) từ đầu qua Power Iteration + Deflation trên A^T A.

    (Minh họa bản chất toán học; trong thực tế thư viện LAPACK dùng biến đổi Householder bidiagonal QR
    để không phải nhân trực tiếp A^T A giúp giữ độ chính xác số học cao hơn cho các sigma rất nhỏ.)
    """
    m, n = A.shape
    if not (1 <= k <= min(m, n)):
        raise ValueError("k phải nằm trong [1, min(m, n)]")

    AtA = (A.T @ A).astype(np.float64)
    U_cols: list[np.ndarray] = []
    sigmas: list[float] = []
    V_rows: list[np.ndarray] = []

    work = AtA.copy()
    for step in range(k):
        lam, v = power_iteration_symmetric(work, seed=step + 7)
        lam = max(lam, 0.0)
        sigma = math.sqrt(lam)
        if sigma > 1e-12:
            u = (A @ v) / sigma
        else:
            u = np.zeros(m, dtype=np.float64)
        U_cols.append(u)
        sigmas.append(sigma)
        V_rows.append(v)
        # Deflation: khử thành phần hạng 1 vừa tìm được
        work = work - lam * np.outer(v, v)

    return np.column_stack(U_cols), np.array(sigmas), np.vstack(V_rows)


def experiment_low_rank_compression() -> dict[str, float]:
    # 1. Kiểm chứng ví dụ tính tay S = [[4, 2], [2, 1]] -> lambda_1 = 5.0
    S_hand = np.array([[4.0, 2.0], [2.0, 1.0]])
    lam1, q1 = power_iteration_symmetric(S_hand)
    assert math.isclose(lam1, 5.0, rel_tol=1e-10)
    assert abs(abs(float(q1[0])) - 2.0 / math.sqrt(5.0)) < 1e-8

    # 2. Tạo ma trận tín hiệu 80x60 có cấu trúc hạng thấp thật sự + nhiễu nhỏ, nén xuống hạng k = 4
    rng = np.random.default_rng(123)
    true_signal = rng.normal(0, 1.0, (80, 4)) @ rng.normal(0, 1.0, (4, 60))
    A = true_signal + rng.normal(0, 0.05, (80, 60))

    # So sánh bản tự cài từ đầu với np.linalg.svd (LAPACK dgesdd)
    Uk_my, sk_my, Vtk_my = top_k_svd_from_scratch(A, k=4)
    A_approx_my = (Uk_my * sk_my) @ Vtk_my

    U_np, s_np, Vt_np = np.linalg.svd(A, full_matrices=False)
    A_approx_np = (U_np[:, :4] * s_np[:4]) @ Vt_np[:4, :]

    assert np.allclose(sk_my, s_np[:4], rtol=1e-6)
    assert np.allclose(A_approx_my, A_approx_np, atol=1e-5)

    retained_energy = float(np.sum(s_np[:4] ** 2) / np.sum(s_np ** 2))
    compression_ratio = (80 * 60) / (4 * (80 + 60 + 1))
    return {
        "retained_energy_pct": round(retained_energy * 100.0, 2),
        "param_compression_ratio": round(compression_ratio, 2),
    }


if __name__ == "__main__":
    res = experiment_low_rank_compression()
    assert res["retained_energy_pct"] > 98.0
    print("Lesson 03 Eigen & SVD experiment:", res)
```

---

## 6. Đối chiếu Bản Tự Cài vs Thư viện Thực tế (`np.linalg.eigh` & `np.linalg.svd`)

| Khía cạnh | Bản tự cài (`top_k_svd_from_scratch`) | Thư viện chuẩn `np.linalg.svd` / `scipy.sparse.linalg.svds` |
|---|---|---|
| Thuật toán cốt lõi | Nhân tường minh $A^\top A$ rồi chạy Power Iteration + Deflation | Dùng phép phản xạ **Householder** đưa thẳng $A$ về dạng hai đường chéo (*bidiagonal*) rồi giải bằng chia để trị (**Divide-and-Conquer LAPACK `dgesdd`**) |
| Độ ổn định số học | Nhân $A^\top A$ làm **bình phương số điều kiện** $\kappa(A^\top A) = \kappa(A)^2$, nên các giá trị kỳ dị rất nhỏ $\sigma_i \ll \sigma_1$ dễ mất chữ số có nghĩa | **Không nhân $A^\top A$**, bảo toàn độ chính xác tới sát giới hạn máy (`~1e-15`) cho cả các $\sigma_i$ nhỏ |
| Khi nào dùng hàm nào trong NumPy | Dùng để thấu hiểu cơ chế hội tụ lũy thừa và khử hạng | Với ma trận **đối xứng** (như ma trận hiệp phương sai): luôn dùng **`np.linalg.eigh`** (nhanh hơn và đảm bảo nghiệm thực thay vì `eig` tổng quát!). Với ma trận bất kỳ: dùng **`np.linalg.svd(..., full_matrices=False)`** |

---

## 7. Các lỗi thường gặp (Common Mistakes)

1. **Gọi `np.linalg.eig` thay vì `np.linalg.eigh` cho ma trận đối xứng:** `eig` dùng thuật toán tổng quát không khai thác tính đối xứng nên vừa chậm hơn vừa có thể trả ra phần ảo nhiễu số học `0.00000000001j` kiểu `complex128` làm sập các bước tính thực phía sau!
2. **Quên gọi `full_matrices=False` trong `np.linalg.svd(A)`:** Nếu $A$ có kích thước `50.000 × 64` mà gọi `svd(A)` mặc định (`full_matrices=True`), NumPy sẽ cố cấp phát ma trận vuông khổng lồ $U$ kích thước **`50.000 × 50.000` (`~20 GB RAM`)** gây tràn bộ nhớ ngay lập tức, trong khi `full_matrices=False` (*thin SVD*) chỉ cấp phát $U$ kích thước `50.000 × 64` (`~25 MB`)!

---

## 8. Bài tập & Tài liệu tham khảo

- Làm Bài `2.3` tại [exercises/module-02-exercises.md](../exercises/module-02-exercises.md) và xem lời giải tại [solutions/module-02-solutions.md](../solutions/module-02-solutions.md).
- Nguồn tham khảo tại [references.md](../references.md) (*MIT 18.06*, *Mathematics for Machine Learning* Chương 4).

---
⬅️ [Bài 02 – Ma trận, Tensor & Hệ Tuyến tính](02-matrices-tensors-multiplication-and-memory-layout.md) · ➡️ [Bài 04 – Giải tích Đa biến: Gradient, Chain Rule, Jacobian & Hessian](04-calculus-partial-derivatives-chain-rule-jacobian-and-hessian.md)
