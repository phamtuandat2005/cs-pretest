# Bài 01. Vector, Chuẩn ($L_1, L_2, L_\infty$), Tích vô hướng và Hình học Không gian Đặc trưng

> **Một câu tóm tắt cốt lõi:** Máy tính không hiểu trực tiếp một căn nhà, một bức ảnh hay câu chữ — AI biến mọi thực thể thành một điểm tọa độ (**Vector**) trong không gian nhiều chiều, nơi "sự giống nhau về ý nghĩa" trở thành "khoảng cách hoặc góc hình học giữa hai mũi tên".

- **Mục tiêu học tập (Learning Objectives):**
  - Hiểu cách biểu diễn dữ liệu thực tế thành vector trong $\mathbb{R}^d$; nắm rõ tổ hợp tuyến tính (*Linear Combination*) và độc lập tuyến tính (*Linear Independence*).
  - Tính tay và giải thích trực giác hình học của các chuẩn đo độ dài (**Norms**: $L_1$, $L_2$, $L_\infty$), **Tích vô hướng (*Dot / Inner Product*)**, bất đẳng thức Cauchy–Schwarz, **Độ tương đồng Cosine (*Cosine Similarity*)** và **Hình chiếu vuông góc (*Orthogonal Projection*)**.
  - Tự cài đặt các phép toán vector từ đầu bằng Python thuần, sau đó đối chiếu hiệu năng và độ ổn định số học với `numpy`.
- **Kiến thức tiên quyết (Prerequisites):** [Module 00 Bài 01](../../00-cs-and-dev-foundations/lessons/01-computer-architecture-cpu-ram-gpu-and-data-representation.md) (số thực IEEE 754) và [Module 01 Chương 00a–00b](../../01-python-for-ai/chapters/00a-python-programming-basics-variables-control-flow-and-functions.md).
- **Thời lượng tự học ước tính:** ~75 phút.

---

## 1. Đặt vấn đề thực tế (Problem Statement)

Giả sử bạn xây dựng hệ thống gợi ý bài báo hoặc tìm kiếm tài liệu RAG:
- Người dùng gõ câu hỏi: *"Cách phòng tránh tràn bộ nhớ GPU khi huấn luyện"*.
- Kho tài liệu có 100.000 đoạn văn. Làm thế nào máy tính đo được đoạn văn nào "gần nghĩa" nhất với câu hỏi?

Mô hình ngôn ngữ nhúng (*Embedding Model*) sẽ biến câu hỏi và mỗi đoạn văn thành một dãy gồm $d = 768$ hoặc $1.024$ con số thực — gọi là một **Vector đặc trưng (*Feature / Embedding Vector*)**. Nhưng ngay khi có hai dãy số trong tay, kỹ sư AI phải đối mặt với câu hỏi quyết định chất lượng hệ thống: *Nên đo độ gần nhau bằng hiệu tọa độ ($L_1 / L_2$), nhân từng cặp tọa độ cộng lại (Dot Product), hay đo góc giữa chúng (Cosine Similarity)? Nếu một đặc trưng có đơn vị là triệu đồng còn đặc trưng kia là số tuổi từ 20 đến 60, chuyện gì xảy ra với khoảng cách hình học?*

---

## 2. Trực giác & Mô hình tư duy (Intuition)

Một **Vô hướng (*Scalar*)** chỉ là một con số đơn lẻ (như nhiệt độ $28^\circ\text{C}$). Một **Vector** $\mathbf{x} \in \mathbb{R}^d$ là một danh sách có thứ tự gồm $d$ con số thực, đồng thời mang **hai hình ảnh trực quan song hành**:
1. **Góc nhìn Khoa học dữ liệu:** $\mathbf{x}$ là một hồ sơ gồm $d$ thuộc tính của một đối tượng (ví dụ căn nhà $\mathbf{x} = [80,\; 3,\; 15]^\top$ có diện tích $80\text{ m}^2$, $3$ phòng ngủ, cách trung tâm $15\text{ km}$).
2. **Góc nhìn Hình học:** $\mathbf{x}$ là một **mũi tên có hướng và độ dài** đi từ gốc tọa độ $\mathbf{0} = [0, \dots, 0]^\top$ tới điểm $(x_1, \dots, x_d)$ trong không gian $d$ chiều. Dù mắt người không vẽ được không gian $1.024$ chiều, mọi công thức tính độ dài, góc và hình chiếu trong mặt phẳng 2 chiều trên trang giấy đều mở rộng nguyên vẹn lên $1.024$ chiều!

```mermaid
flowchart LR
    OBJ["Đối tượng thực tế<br/>(Văn bản / Ảnh / Hồ sơ khách hàng)"] -->|"Trích xuất đặc trưng / Embedding"| VEC["Vector x trong không gian R^d<br/>x = [x_1, x_2, ..., x_d]^T"]
    VEC --> LEN["Độ lớn (Norm ||x||)<br/>Mũi tên dài bao nhiêu?<br/>(Ứng dụng: Phạt trọng số L1/L2 Regularization)"]
    VEC --> ANG["Góc & Tích vô hướng (x · y)<br/>Hai mũi tên cùng hướng hay ngược hướng?<br/>(Ứng dụng: Attention Q·K, Semantic Search)"]
```

---

## 3. Lý thuyết Hệ thống: Không gian Vector và Độc lập Tuyến tính

- **Quy ước ký hiệu:** Ta ký hiệu chữ thường in đậm $\mathbf{x} \in \mathbb{R}^d$ là một **vector cột** gồm $d$ số thực (ký hiệu $(\cdot)^\top$ gọi là *chuyển vị — transpose*, xoay một hàng ngang thành một cột dọc để tiết kiệm dòng khi viết):
  $$\mathbf{x} = \begin{bmatrix} x_1 \\ x_2 \\ \vdots \\ x_d \end{bmatrix} = [x_1, x_2, \dots, x_d]^\top$$
- **Cộng hai vector và Nhân với số vô hướng $c \in \mathbb{R}$:** Thực hiện trên từng tọa độ tương ứng:
  $$\mathbf{x} + \mathbf{y} = [x_1 + y_1, \dots, x_d + y_d]^\top, \qquad c\mathbf{x} = [c x_1, \dots, c x_d]^\top$$
  *(Nhân $c = 2$ kéo dài mũi tên gấp đôi giữ nguyên hướng; nhân $c = -1$ đảo ngược chiều mũi tên $180^\circ$).*
- **Tổ hợp tuyến tính (*Linear Combination*) & Không gian sinh (*Span*):** Với $k$ vector $\mathbf{v}_1, \dots, \mathbf{v}_k$, mọi biểu thức dạng $c_1 \mathbf{v}_1 + \dots + c_k \mathbf{v}_k$ gọi là một tổ hợp tuyến tính. Tập hợp tất cả các điểm vươn tới được bằng mọi cách chọn hệ số $(c_1, \dots, c_k)$ gọi là **Span** của hệ vector đó.
- **Độc lập tuyến tính (*Linear Independence*) & Ý nghĩa thực tế trong ML:** Hệ vector gọi là **phụ thuộc tuyến tính (dư thừa)** nếu có ít nhất một vector biểu diễn được hoàn toàn từ các vector còn lại.
  - *Ví dụ dữ liệu:* Trong bảng dữ liệu nhà đất, Cột 1 lưu diện tích tính bằng $\text{m}^2$, Cột 2 lưu diện tích tính bằng $\text{feet}^2$ ($\text{Cột}_2 = 10.7639 \times \text{Cột}_1$). Cột 2 **không mang thêm bất kỳ thông tin mới nào** nhưng làm ma trận đặc trưng bị suy biến (*đa cộng tuyến — multicollinearity*), khiến nghiệm hồi quy tuyến tính không còn duy nhất và bất ổn số học nghiêm trọng!

---

## 4. Nền tảng Toán học & Ví dụ Tính tay Từng bước

### 4.1. Ba Chuẩn Đo Độ dài Vector (*Vector Norms*) Phổ biến Nhất
Chuẩn $\lVert \mathbf{x} \rVert$ là hàm đo "độ lớn" không âm của vector ($\lVert \mathbf{x} \rVert = 0 \iff \mathbf{x} = \mathbf{0}$):

1. **Chuẩn $L_1$ (*Manhattan Norm* — đi dọc theo các con phố vuông góc):**
   $$\lVert \mathbf{x} \rVert_1 = \sum_{i=1}^{d} \lvert x_i \rvert$$
   *(Trong Machine Learning, phạt chuẩn $L_1$ — gọi là **Lasso** — có tính chất hình học tạo góc nhọn trên các trục tọa độ, ép các trọng số thừa về **đúng số `0`** giúp chọn lọc đặc trưng thưa!).*
2. **Chuẩn $L_2$ (*Euclidean Norm* — đường chim bay định lý Pythagoras):**
   $$\lVert \mathbf{x} \rVert_2 = \sqrt{\sum_{i=1}^{d} x_i^2}$$
   Khoảng cách Euclid giữa hai điểm $\mathbf{x}, \mathbf{y}$ chính là chuẩn $L_2$ của hiệu: $d_2(\mathbf{x}, \mathbf{y}) = \lVert \mathbf{x} - \mathbf{y} \rVert_2 = \sqrt{\sum_{i=1}^d (x_i - y_i)^2}$.
3. **Chuẩn $L_\infty$ (*Max / Infinity Norm* — thành phần có độ lớn cực đại):**
   $$\lVert \mathbf{x} \rVert_\infty = \max_{1 \le i \le d} \lvert x_i \rvert$$
   *(Dùng trực tiếp trong lượng tử hóa Absmax INT8/NF4 để tìm hệ số co giãn $c = \lVert \mathbf{w} \rVert_\infty$ đưa mọi trọng số về đoạn $[-1, 1]$!).*

### 4.2. Tích Vô hướng (*Dot Product*), Góc Cosine và Hình chiếu Vuông góc
Cho hai vector $\mathbf{x}, \mathbf{y} \in \mathbb{R}^d$ khác $\mathbf{0}$ hợp với nhau một góc $\theta \in [0, \pi]$:

$$\mathbf{x} \cdot \mathbf{y} = \mathbf{x}^\top \mathbf{y} = \sum_{i=1}^{d} x_i y_i = \lVert \mathbf{x} \rVert_2 \, \lVert \mathbf{y} \rVert_2 \cos\theta$$

Từ định lý cosin và **Bất đẳng thức Cauchy–Schwarz** ($\lvert \mathbf{x}^\top \mathbf{y} \rvert \le \lVert \mathbf{x} \rVert_2 \lVert \mathbf{y} \rVert_2$), suy ra **Độ tương đồng Cosine**:

$$\cos(\mathbf{x}, \mathbf{y}) = \frac{\mathbf{x}^\top \mathbf{y}}{\lVert \mathbf{x} \rVert_2 \, \lVert \mathbf{y} \rVert_2} \;\in\; [-1,\; 1]$$

- $\cos\theta = 1$ ($\theta = 0^\circ$): Hai vector chỉ cùng một hướng hoàn toàn (tỉ lệ thuận dương $\mathbf{y} = c\mathbf{x}, c > 0$).
- $\cos\theta = 0$ ($\theta = 90^\circ \iff \mathbf{x}^\top \mathbf{y} = 0$): Hai vector **trực giao (vuông góc)** — không có thành phần chung theo hướng tuyến tính.
- $\cos\theta = -1$ ($\theta = 180^\circ$): Hai vector ngược hướng hoàn toàn.
- **Hình chiếu vuông góc của $\mathbf{y}$ lên phương của $\mathbf{x}$ ($\mathbf{x} \ne \mathbf{0}$):**
  $$\text{proj}_{\mathbf{x}}(\mathbf{y}) = \left(\frac{\mathbf{x}^\top \mathbf{y}}{\mathbf{x}^\top \mathbf{x}}\right) \mathbf{x} = \left(\frac{\mathbf{x}^\top \mathbf{y}}{\lVert \mathbf{x} \rVert_2^2}\right) \mathbf{x}$$
  Phần dư $\mathbf{r} = \mathbf{y} - \text{proj}_{\mathbf{x}}(\mathbf{y})$ luôn **vuông góc chính xác** với $\mathbf{x}$ ($\mathbf{x}^\top \mathbf{r} = 0$ — đây là bước khử thành phần song song cốt lõi của trực giao hóa Gram–Schmidt và cả đạo hàm chuẩn hóa cột trong DoRA!).

### 4.3. Ví dụ Tính tay Từng bước
Cho $\mathbf{x} = [3,\; -4,\; 0]^\top$ và $\mathbf{y} = [6,\; 0,\; 8]^\top$:
1. **Các chuẩn của $\mathbf{x}$:**
   - $\lVert \mathbf{x} \rVert_1 = \lvert 3 \rvert + \lvert -4 \rvert + \lvert 0 \rvert = \mathbf{7}$.
   - $\lVert \mathbf{x} \rVert_2 = \sqrt{3^2 + (-4)^2 + 0^2} = \sqrt{9 + 16} = \mathbf{5}$.
   - $\lVert \mathbf{x} \rVert_\infty = \max(3, 4, 0) = \mathbf{4}$.
2. **Chuẩn $L_2$ của $\mathbf{y}$:** $\lVert \mathbf{y} \rVert_2 = \sqrt{6^2 + 0^2 + 8^2} = \sqrt{36 + 64} = \mathbf{10}$.
3. **Tích vô hướng & Cosine Similarity:**
   - $\mathbf{x}^\top \mathbf{y} = 3\cdot 6 + (-4)\cdot 0 + 0\cdot 8 = \mathbf{18}$.
   - $\cos(\mathbf{x}, \mathbf{y}) = \frac{18}{5 \times 10} = \frac{18}{50} = \mathbf{0.36}$.
4. **Hình chiếu $\mathbf{y}$ lên $\mathbf{x}$:**
   - $\text{proj}_{\mathbf{x}}(\mathbf{y}) = \frac{18}{5^2} [3, -4, 0]^\top = 0.72 \times [3, -4, 0]^\top = \mathbf{[2.16,\; -2.88,\; 0.0]^\top}$.
   - Kiểm tra trực giao phần dư $\mathbf{r} = \mathbf{y} - \text{proj}_{\mathbf{x}}(\mathbf{y}) = [3.84,\; 2.88,\; 8.0]^\top$:
     $$\mathbf{x}^\top \mathbf{r} = 3(3.84) + (-4)(2.88) + 0(8.0) = 11.52 - 11.52 + 0 = \mathbf{0} \quad (\text{Chính xác!})$$

---

## 5. Cơ chế Hoạt động Bên trong & Triển khai Từ Đầu vs NumPy

Trong bộ nhớ, một vector $d$ chiều trong Python thuần `list[float]` là mảng $d$ con trỏ 8-byte trỏ rải rác tới $d$ đối tượng `PyFloatObject`, còn trong NumPy `np.ndarray` là một dãy $d$ số thực nằm sát nhau liên tiếp (xem lại Module 01 Chương 04), cho phép bộ xử lý nhân cộng đồng thời 4–8 số thực trong 1 chu kỳ xung nhịp bằng lệnh phần cứng SIMD FMA (*Fused Multiply-Add*).

```python
from __future__ import annotations
import math
import numpy as np


# ==================== 1. TRIỂN KHAI TỪ ĐẦU BẰNG PYTHON THUẦN ====================
def dot_from_scratch(x: list[float], y: list[float]) -> float:
    if len(x) != len(y) or len(x) == 0:
        raise ValueError("Hai vector phải khác rỗng và có cùng số chiều")
    total = 0.0
    for xi, yi in zip(x, y):
        total += xi * yi
    return total


def norms_from_scratch(x: list[float]) -> tuple[float, float, float]:
    """Trả về bộ 3 chuẩn (L1, L2, L_inf) của vector x."""
    if not x:
        raise ValueError("Vector không được rỗng")
    l1 = sum(abs(xi) for xi in x)
    # Chống tràn số (overflow) khi xi rất lớn cỡ 1e200 bằng cách rút thừa số lớn nhất l_inf ra ngoài căn!
    l_inf = max(abs(xi) for xi in x)
    if l_inf == 0.0:
        return 0.0, 0.0, 0.0
    l2 = l_inf * math.sqrt(sum((xi / l_inf) ** 2 for xi in x))
    return l1, l2, l_inf


def cosine_and_projection_from_scratch(
    x: list[float],
    y: list[float],
    eps: float = 1e-12,
) -> tuple[float, list[float]]:
    """Tính (cosine_similarity, proj_x(y)) có kiểm tra vector không và kẹp sai số [-1, 1]."""
    _, norm_x, _ = norms_from_scratch(x)
    _, norm_y, _ = norms_from_scratch(y)
    if norm_x <= eps or norm_y <= eps:
        raise ValueError("Không thể tính góc Cosine hoặc hình chiếu lên vector không")
    xy = dot_from_scratch(x, y)
    cos_val = max(-1.0, min(1.0, xy / (norm_x * norm_y)))
    scale = xy / (norm_x * norm_x)
    proj = [scale * xi for xi in x]
    return cos_val, proj


# ==================== 2. ĐỐI CHIẾU VỚI THƯ VIỆN NUMPY ====================
def verify_against_numpy() -> None:
    x_py = [3.0, -4.0, 0.0]
    y_py = [6.0, 0.0, 8.0]

    l1, l2, linf = norms_from_scratch(x_py)
    cos_py, proj_py = cosine_and_projection_from_scratch(x_py, y_py)

    x_np = np.array(x_py, dtype=np.float64)
    y_np = np.array(y_py, dtype=np.float64)

    assert math.isclose(l1, float(np.linalg.norm(x_np, ord=1)))
    assert math.isclose(l2, float(np.linalg.norm(x_np, ord=2)))
    assert math.isclose(linf, float(np.linalg.norm(x_np, ord=np.inf)))
    assert math.isclose(cos_py, 0.36, rel_tol=1e-12)

    proj_np = (float(x_np @ y_np) / float(x_np @ x_np)) * x_np
    assert np.allclose(proj_py, [2.16, -2.88, 0.0])
    assert np.allclose(proj_py, proj_np)

    # Kiểm chứng trực giao: x^T (y - proj_x(y)) == 0
    residual = y_np - proj_np
    assert abs(float(x_np @ residual)) < 1e-12

    # Kiểm chứng kỹ thuật rút l_inf chống tràn số ở giá trị cực lớn 1e200 (nếu bình phương trực tiếp sẽ tràn inf!)
    huge = [3e200, 4e200]
    _, l2_huge, _ = norms_from_scratch(huge)
    assert math.isclose(l2_huge, 5e200, rel_tol=1e-12)


if __name__ == "__main__":
    verify_against_numpy()
    print("Lesson 01 Vector verification passed!")
```

---

## 6. Giải thích Mã nguồn & Thực nghiệm Đáng chú ý

- **Kỹ thuật ổn định số học khi tính $\lVert \mathbf{x} \rVert_2$ (`norms_from_scratch`):** Nếu một phần tử có giá trị $x_1 = 3 \times 10^{200}$ (hoàn toàn hợp lệ trong `float64` vốn chứa được tới $1.8 \times 10^{308}$), phép tính ngây thơ `x1 ** 2` tạo ra $9 \times 10^{400} > 1.8 \times 10^{308}$ gây nổ `OverflowError` / `inf` ngay lập tức! Bằng cách rút $M = \lVert \mathbf{x} \rVert_\infty$ ra ngoài dấu căn: $\sqrt{\sum x_i^2} = M \sqrt{\sum (x_i / M)^2}$, mọi tỉ số $(x_i / M) \in [-1, 1]$ nên bình phương không bao giờ tràn số! Chính hàm `np.linalg.norm` (qua hàm BLAS `dnrm2`) bên trong thư viện chuẩn cũng dùng đúng nguyên lý tỉ lệ này.
- **Thực nghiệm ảnh hưởng của đơn vị đo lên Khoảng cách Euclid:** Xét 3 khách hàng biểu diễn bởi `[Thu_nhập_VNĐ, Tuổi]`: $A = [15{,}000{,}000,\; 25]$, $B = [15{,}001{,}000,\; 65]$ (lệch 40 tuổi, thu nhập lệch 1.000đ) và $C = [15{,}020{,}000,\; 25]$ (cùng tuổi, thu nhập chỉ lệch 20.000đ). Khoảng cách Euclid chưa chuẩn hóa cho $d_2(A, B) = \sqrt{1000^2 + 40^2} \approx 1{,}000.8 < d_2(A, C) = 20{,}000$ — thuật toán kết luận người 25 tuổi giống người 65 tuổi hơn người cùng 25 tuổi chỉ vì đơn vị VNĐ có con số hàng triệu lấn át hoàn toàn con số tuổi! Đây là lý do bắt buộc phải **chuẩn hóa thang đo đặc trưng (*Feature Scaling*)** trước khi dùng các thuật toán dựa trên khoảng cách.

---

## 7. Các lỗi thường gặp (Common Mistakes)

1. **Dùng Dot Product thay cho Cosine trên các vector chưa chuẩn hóa độ dài:** Một văn bản dài lặp từ nhiều lần thường có chuẩn $\lVert \mathbf{v} \rVert_2$ lớn hơn văn bản ngắn, khiến tích vô hướng $\mathbf{q}^\top \mathbf{v}$ thiên vị văn bản dài dù góc ngữ nghĩa lệch hơn.
2. **Nhầm phép nhân từng phần tử `x * y` với tích vô hướng `x @ y` trong NumPy:** Trong NumPy, `x * y` là nhân Hadamard từng tọa độ trả về mảng `(d,)`, còn tích vô hướng trả về số vô hướng phải viết **`x @ y`** hoặc `np.dot(x, y)`.

---

## 8. Bài tập & Tài liệu tham khảo

- Làm Bài `2.1` tại [exercises/module-02-exercises.md](../exercises/module-02-exercises.md) và xem lời giải tại [solutions/module-02-solutions.md](../solutions/module-02-solutions.md).
- Tham khảo Chương 2 & Chương 3 cuốn *Mathematics for Machine Learning* (Deisenroth et al.) tại [references.md](../references.md).

---
⬅️ [Mục lục Module 02](../README.md) · ➡️ [Bài 02 – Ma trận, Tensor Đa chiều & Độ ổn định Hệ Tuyến tính](02-matrices-tensors-multiplication-and-memory-layout.md)
