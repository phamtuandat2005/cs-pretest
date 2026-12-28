# Bài 04. Giải tích Đa biến: Đạo hàm riêng, Quy tắc Dây chuyền, Gradient, Jacobian & Hessian

> **Một câu tóm tắt cốt lõi:** Nếu Đại số tuyến tính là bộ khung biểu diễn dữ liệu và tham số, thì Giải tích đa biến chính là **la bàn chỉ hướng cập nhật tham số** — giúp mạng nơ-ron hàng chục tỷ trọng số tính chính xác độ nhạy của hàm mất mát đối với từng trọng số chỉ trong **một lượt truyền ngược duy nhất**.

- **Mục tiêu học tập (Learning Objectives):**
  - Hiểu bản chất của **Đạo hàm riêng (*Partial Derivative*)** và **Vector Gradient ($\nabla f$)** như phép xấp xỉ tuyến tính cục bộ; tự chứng minh được bằng bất đẳng thức Cauchy–Schwarz vì sao $-\nabla f(\mathbf{x})$ là hướng giảm nhanh nhất.
  - Vận dụng thành thạo **Quy tắc Dây chuyền (*Chain Rule*)** trên đồ thị tính toán (*Computational Graph*), phân biệt rõ **Tích Jacobian–Vector (JVP, truyền xuôi)** với **Tích Vector–Jacobian (VJP, truyền ngược / Backpropagation)**.
  - Xây dựng và tính tay được **Ma trận Jacobian ($m \times n$)** (đặc biệt là Jacobian của hàm **Softmax**) và **Ma trận Hessian ($n \times n$)** để phân loại điểm cực tiểu, cực đại và **điểm yên ngựa (*Saddle Point*)**.
  - Tự cài đặt kiểm chứng đạo hàm số học (*Central Finite Difference*) từ đầu, giải thích được đường cong đánh đổi giữa **sai số cắt cụt $O(h^2)$** và **sai số triệt tiêu dấu phẩy động $O(\epsilon_{\text{mach}}/h)$**.
- **Kiến thức tiên quyết (Prerequisites):** [Bài 01 – Vector, Chuẩn & Tích vô hướng](01-vectors-norms-inner-products-and-geometric-intuition.md), [Bài 02 – Ma trận & Nhân ma trận](02-matrices-tensors-multiplication-and-memory-layout.md), [Bài 03 – Trị riêng & Ma trận đối xứng](03-eigenvalues-eigenvectors-and-svd-from-scratch.md).
- **Thời lượng tự học ước tính:** ~90 phút.

---

## 1. Đặt vấn đề thực tế (Problem Statement)

Giả sử bạn đang huấn luyện một mô hình AI có $N = 1.000.000$ tham số $\boldsymbol{\theta} = [\theta_1, \theta_2, \dots, \theta_N]^\top$ và một hàm mất mát vô hướng $\mathcal{L}(\boldsymbol{\theta}) \in \mathbb{R}$ đo độ sai lệch dự đoán của mô hình. Để cải thiện mô hình, bạn cần biết: *"Nếu tôi nhích nhẹ từng tham số $\theta_i$ lên một lượng rất nhỏ, sai số $\mathcal{L}$ sẽ tăng hay giảm, và mạnh đến mức nào?"*

Nếu dùng cách thử-và-sai ngây thơ (nhích từng $\theta_i$ thêm $h = 10^{-5}$ rồi chạy lại mô hình để đo $\mathcal{L}$), bạn phải chạy mô hình **$1.000.001$ lần** chỉ để thực hiện **một bước cập nhật duy nhất**! Với một mô hình ngôn ngữ 7 tỷ tham số ($7 \times 10^9$), một bước cập nhật như vậy sẽ mất nhiều năm tính toán.

Giải tích đa biến — cụ thể là **Gradient**, **Ma trận Jacobian** và **Quy tắc dây chuyền truyền ngược (Reverse-mode Chain Rule / VJP)** — giải quyết triệt để nút thắt này: nó cho phép tính toàn bộ $N$ đạo hàm riêng chính xác tới giới hạn máy chỉ với chi phí xấp xỉ **2–3 lần một lượt chạy xuôi**, bất kể $N$ là một trăm hay một trăm tỷ!

---

## 2. Trực giác & Mô hình tư duy (Intuition)

1. **Xấp xỉ tuyến tính cục bộ (Phóng đại bề mặt cong thành mặt phẳng):** Mọi mặt địa hình đồi núi mượt mà, khi bạn phóng to đủ gần quanh chỗ đang đứng $\mathbf{x}$, đều trông phẳng như một tấm ván nghiêng. Đạo hàm riêng theo trục Đông–Tây ($\frac{\partial f}{\partial x_1}$) là độ dốc tấm ván nếu bạn bước thẳng về hướng Đông mientras giữ nguyên tọa độ Bắc–Nam; đạo hàm riêng theo trục Bắc–Nam ($\frac{\partial f}{\partial x_2}$) là độ dốc nếu bạn bước thẳng về hướng Bắc.
2. **Gradient $\nabla f(\mathbf{x})$ là mũi tên la bàn trên bản đồ:** Gom tất cả độ dốc theo từng trục lại thành một vector duy nhất $\nabla f(\mathbf{x}) = \left[\frac{\partial f}{\partial x_1}, \dots, \frac{\partial f}{\partial x_n}\right]^\top$, mũi tên này **luôn vuông góc với đường đồng mức (*contour line*)** và chỉ thẳng lên hướng dốc đứng nhất của ngọn đồi. Muốn xuống thung lũng nhanh nhất trong phạm vi một bước chân rất nhỏ, ta bước ngược lại theo hướng $-\nabla f(\mathbf{x})$.
3. **Quy tắc dây chuyền (Hiệu ứng bánh răng / Domino):** Nếu xoay núm điều chỉnh $w$ làm dịch chuyển thanh truyền $z$ gấp $3$ lần ($\frac{\partial z}{\partial w} = 3$), việc dịch chuyển $z$ làm quay kim đồng hồ $\hat{y}$ gấp $0.25$ lần ($\frac{\partial \hat{y}}{\partial z} = 0.25$), và kim $\hat{y}$ làm thay đổi chi phí $L$ gấp $-0.5$ lần ($\frac{\partial L}{\partial \hat{y}} = -0.5$), thì độ nhạy tổng hợp từ núm $w$ tới chi phí $L$ đơn giản là tích các tỉ số truyền dọc theo chuỗi: $(-0.5) \times 0.25 \times 3 = -0.375$.

```mermaid
flowchart LR
    subgraph Forward["1. Lượt Truyền Xuôi (Forward Pass: Tính giá trị)"]
        W["w_1 = 0.5"] --> Z["z = w_1*x_1 + w_2*x_2 + b = 0.0"]
        Z --> Yhat["y_hat = sigmoid(z) = 0.5"]
        Yhat --> L["L = 0.5 * (y_hat - y)^2 = 0.125"]
    end
    subgraph Backward["2. Lượt Truyền Ngược (Backward Pass: Nhân dây chuyền đạo hàm từ phải sang trái)"]
        dL["dL/dL = 1.0"] -->|"dL/dy_hat = y_hat - y = -0.5"| dY["dL/dy_hat = -0.5"]
        dY -->|"dy_hat/dz = y_hat*(1-y_hat) = 0.25"| dZ["dL/dz = -0.5 * 0.25 = -0.125"]
        dZ -->|"dz/dw_1 = x_1 = 2.0"| dW["dL/dw_1 = -0.125 * 2.0 = -0.25"]
    end
```

---

## 3. Lý thuyết Hệ thống & 4 Đối tượng Đạo hàm trong AI

Trong kỹ thuật AI, một hàm số có thể nhận đầu vào là số vô hướng hoặc vector, và trả ra số vô hướng hoặc vector. Bảng phân loại dưới đây giúp bạn không bao giờ nhầm lẫn kích thước (`shape`):

| Hàm số | Đầu vào | Đầu ra | Đối tượng đạo hàm | Kích thước (`shape`) | Ví dụ điển hình trong AI |
|---|---|---|---|---|---|
| $f(x)$ | Vô hướng $x \in \mathbb{R}$ | Vô hướng $y \in \mathbb{R}$ | Đạo hàm thường $f'(x)$ | Vô hướng `(1,)` | Hàm kích hoạt đơn lẻ $\sigma(z)$, $\text{ReLU}(z)$ |
| $f(\mathbf{x})$ | Vector $\mathbf{x} \in \mathbb{R}^n$ | Vô hướng $L \in \mathbb{R}$ | **Vector Gradient** $\nabla f(\mathbf{x})$ | Vector cột `(n,)` cùng chiều với $\mathbf{x}$ | Hàm mất mát $\mathcal{L}(\boldsymbol{\theta})$ theo vector tham số $\boldsymbol{\theta}$ |
| $\mathbf{F}(\mathbf{x})$ | Vector $\mathbf{x} \in \mathbb{R}^n$ | Vector $\mathbf{y} \in \mathbb{R}^m$ | **Ma trận Jacobian** $J_{\mathbf{F}}(\mathbf{x})$ | Ma trận `(m, n)` (hàng = ra, cột = vào) | Lớp Tuyến tính $\mathbf{y} = W\mathbf{x}$, lớp **Softmax** $\mathbf{p} = \text{softmax}(\mathbf{z})$ |
| $f(\mathbf{x})$ (bậc 2) | Vector $\mathbf{x} \in \mathbb{R}^n$ | Vô hướng $L \in \mathbb{R}$ | **Ma trận Hessian** $H_f(\mathbf{x})$ | Ma trận vuông đối xứng `(n, n)` | Phân tích độ cong bề mặt mất mát, thuật toán Newton / L-BFGS |

---

## 4. Nền tảng Toán học & Ví dụ Tính tay Từng bước

### 4.1. Đạo hàm riêng, Khai triển Taylor Bậc nhất & Chứng minh Hướng Dốc nhất

Cho hàm khả vi $f: \mathbb{R}^n \to \mathbb{R}$. Đạo hàm riêng theo biến thứ $i$ giữ cố định mọi biến $x_j$ ($j \ne i$):

$$\frac{\partial f}{\partial x_i}(\mathbf{x}) = \lim_{h \to 0} \frac{f(x_1, \dots, x_i + h, \dots, x_n) - f(x_1, \dots, x_i, \dots, x_n)}{h}$$

Gom $n$ đạo hàm riêng thành vector cột **Gradient** $\nabla f(\mathbf{x}) = \left[\frac{\partial f}{\partial x_1}(\mathbf{x}), \dots, \frac{\partial f}{\partial x_n}(\mathbf{x})\right]^\top \in \mathbb{R}^n$. Khi dịch chuyển một bước nhỏ $\Delta \mathbf{x} = \epsilon \mathbf{u}$ theo hướng vector đơn vị bất kỳ $\mathbf{u}$ ($\lVert \mathbf{u} \rVert_2 = 1$, $\epsilon > 0$ rất nhỏ), khai triển Taylor bậc nhất cho ta:

$$f(\mathbf{x} + \epsilon \mathbf{u}) \approx f(\mathbf{x}) + \epsilon \, \nabla f(\mathbf{x})^\top \mathbf{u}$$

Vì sao $-\nabla f(\mathbf{x})$ là hướng làm giảm $f$ mạnh nhất? Áp dụng công thức tích vô hướng từ [Bài 01](01-vectors-norms-inner-products-and-geometric-intuition.md):

$$\nabla f(\mathbf{x})^\top \mathbf{u} = \lVert \nabla f(\mathbf{x}) \rVert_2 \underbrace{\lVert \mathbf{u} \rVert_2}_{=1} \cos\theta = \lVert \nabla f(\mathbf{x}) \rVert_2 \cos\theta$$

- Đại lượng này đạt **cực đại** ($+\lVert \nabla f(\mathbf{x}) \rVert_2$) khi $\cos\theta = +1 \iff \theta = 0^\circ$ ($\mathbf{u}$ cùng hướng $\nabla f(\mathbf{x})$).
- Đại lượng này đạt **cực tiểu âm nhất** ($-\lVert \nabla f(\mathbf{x}) \rVert_2$) khi $\cos\theta = -1 \iff \theta = 180^\circ$, tức là $\mathbf{u} = -\frac{\nabla f(\mathbf{x})}{\lVert \nabla f(\mathbf{x}) \rVert_2}$!
- Khi $\theta = 90^\circ$ ($\nabla f(\mathbf{x})^\top \mathbf{u} = 0$), độ biến thiên bậc nhất bằng $0$ — bạn đang đi ngang dọc theo đường đồng mức, nên $\nabla f(\mathbf{x})$ luôn vuông góc với tiếp tuyến đường đồng mức!

### 4.2. Ma trận Jacobian & Quy tắc Dây chuyền Dạng Vector (VJP)

Cho ánh xạ vector khả vi $\mathbf{g}: \mathbb{R}^n \to \mathbb{R}^m$, $\mathbf{y} = \mathbf{g}(\mathbf{x})$. **Ma trận Jacobian** $J_{\mathbf{g}}(\mathbf{x}) \in \mathbb{R}^{m \times n}$ chứa đạo hàm riêng của đầu ra thứ $i$ theo đầu vào thứ $j$ ở hàng $i$, cột $j$:

$$\left(J_{\mathbf{g}}(\mathbf{x})\right)_{ij} = \frac{\partial y_i}{\partial x_j}, \qquad J_{\mathbf{g}}(\mathbf{x}) = \begin{bmatrix} \frac{\partial y_1}{\partial x_1} & \cdots & \frac{\partial y_1}{\partial x_n} \\ \vdots & \ddots & \vdots \\ \frac{\partial y_m}{\partial x_1} & \cdots & \frac{\partial y_m}{\partial x_n} \end{bmatrix}$$

Giả sử hàm mất mát vô hướng $L = h(\mathbf{y}) \in \mathbb{R}$ phụ thuộc vào $\mathbf{y} = \mathbf{g}(\mathbf{x})$. Theo quy tắc dây chuyền đa biến, với từng tọa độ $x_j$ ($j = 1, \dots, n$), sự thay đổi của $x_j$ truyền qua **tất cả $m$ kênh trung gian $y_1, \dots, y_m$**:

$$\frac{\partial L}{\partial x_j} = \sum_{i=1}^{m} \frac{\partial L}{\partial y_i} \frac{\partial y_i}{\partial x_j} = \sum_{i=1}^{m} \left(J_{\mathbf{g}}(\mathbf{x})\right)_{ij} \left(\nabla_{\mathbf{y}} L\right)_i$$

Viết gọn dưới dạng nhân ma trận–vector cột (quy ước vector gradient là vector cột cùng chiều biến):

$$\nabla_{\mathbf{x}} L = J_{\mathbf{g}}(\mathbf{x})^\top \nabla_{\mathbf{y}} L$$

Phép toán $J_{\mathbf{g}}(\mathbf{x})^\top \mathbf{v}$ (với $\mathbf{v} = \nabla_{\mathbf{y}} L \in \mathbb{R}^m$) được gọi là **Vector–Jacobian Product (VJP)** — đây chính là viên gạch nguyên tử của mọi hệ thống **Autograd / Backpropagation** hiện đại!

#### Suy dẫn quan trọng: Jacobian của hàm Softmax
Cho vector điểm số thô (*logits*) $\mathbf{z} \in \mathbb{R}^C$, hàm Softmax biến $\mathbf{z}$ thành phân phối xác suất $\mathbf{p} \in \mathbb{R}^C$ với $p_i = \frac{e^{z_i}}{\sum_{k=1}^{C} e^{z_k}} = \frac{e^{z_i}}{S}$. Tính $\frac{\partial p_i}{\partial z_j}$ bằng quy tắc đạo hàm thương $(u/v)' = (u'v - uv')/v^2$:
- **Trường hợp $i = j$ (trên đường chéo):**
  $$\frac{\partial p_i}{\partial z_i} = \frac{e^{z_i} S - e^{z_i} e^{z_i}}{S^2} = \frac{e^{z_i}}{S} - \left(\frac{e^{z_i}}{S}\right)^2 = p_i - p_i^2 = p_i(1 - p_i)$$
- **Trường hợp $i \ne j$ (ngoài đường chéo):** Tử số $e^{z_i}$ không chứa $z_j$ nên $(e^{z_i})'_{z_j} = 0$, còn mẫu số $S$ có đạo hàm theo $z_j$ bằng $e^{z_j}$:
  $$\frac{\partial p_i}{\partial z_j} = \frac{0 \cdot S - e^{z_i} e^{z_j}}{S^2} = -p_i p_j$$

Gộp cả hai trường hợp bằng ký hiệu Kronecker $\delta_{ij}$ ($\delta_{ij}=1$ nếu $i=j$, $0$ nếu $i \ne j$):

$$\frac{\partial p_i}{\partial z_j} = p_i(\delta_{ij} - p_j) \implies J_{\text{softmax}}(\mathbf{z}) = \operatorname{diag}(\mathbf{p}) - \mathbf{p}\mathbf{p}^\top$$

### 4.3. Ma trận Hessian & Phân loại Điểm Dừng (Cực tiểu vs Điểm Yên ngựa)

Nếu hàm $f: \mathbb{R}^n \to \mathbb{R}$ khả vi hai lần liên tục (định lý Schwarz đảm bảo đạo hàm hỗn hợp đối xứng $\frac{\partial^2 f}{\partial x_i \partial x_j} = \frac{\partial^2 f}{\partial x_j \partial x_i}$), **Ma trận Hessian** $H_f(\mathbf{x}) \in \mathbb{R}^{n \times n}$ là ma trận đối xứng thực chứa toàn bộ đạo hàm bậc hai:

$$\left(H_f(\mathbf{x})\right)_{ij} = \frac{\partial^2 f}{\partial x_i \partial x_j}(\mathbf{x}), \qquad f(\mathbf{x} + \Delta \mathbf{x}) \approx f(\mathbf{x}) + \nabla f(\mathbf{x})^\top \Delta \mathbf{x} + \frac{1}{2} \Delta \mathbf{x}^\top H_f(\mathbf{x}) \Delta \mathbf{x}$$

Tại một **điểm dừng (*critical point*)** $\mathbf{x}^*$ nơi $\nabla f(\mathbf{x}^*) = \mathbf{0}$, số hạng bậc nhất biến mất nên hình dạng bề mặt quyết định hoàn toàn bởi các trị riêng thực $\lambda_1, \dots, \lambda_n$ của ma trận đối xứng $H_f(\mathbf{x}^*)$ (nhớ Định lý Phổ ở [Bài 03](03-eigenvalues-eigenvectors-and-svd-from-scratch.md)!):
1. **Mọi $\lambda_i > 0$ ($H$ xác định dương — Positive Definite):** Bề mặt cong lên ở mọi hướng như lòng chảo $\implies \mathbf{x}^*$ là **Cực tiểu địa phương chặt (*Strict Local Minimum*)**.
2. **Mọi $\lambda_i < 0$ ($H$ xác định âm — Negative Definite):** Bề mặt úp xuống ở mọi hướng $\implies \mathbf{x}^*$ là **Cực đại địa phương chặt (*Strict Local Maximum*)**.
3. **Có cả $\lambda_i > 0$ lẫn $\lambda_j < 0$ ($H$ không xác định dấu — Indefinite):** Bề mặt cong lên theo một trục nhưng võng xuống theo trục khác giống yên ngựa (ví dụ $f(x_1, x_2) = x_1^2 - x_2^2$ tại $(0,0)$ có $H = \operatorname{diag}(2, -2)$) $\implies \mathbf{x}^*$ là **Điểm yên ngựa (*Saddle Point*)**! Trong mạng nơ-ron nhiều chiều ($n = 10^6$), xác suất mọi trị riêng cùng dương tại một điểm dừng ngẫu nhiên là cực nhỏ, nên **điểm yên ngựa phổ biến gấp bội lần cực tiểu địa phương xấu**!

### 4.4. Ví dụ Tính tay Từng bước

**Ví dụ 1 (Lan truyền ngược qua 1 Nơ-ron Sigmoid):**
Cho đầu vào $x_1 = 2, x_2 = -1$, nhãn thực $y = 1$, tham số hiện tại $w_1 = 0.5, w_2 = 1.0, b = 0.0$. Xét chuỗi phép tính:
$$z = w_1 x_1 + w_2 x_2 + b, \qquad \hat{y} = \sigma(z) = \frac{1}{1 + e^{-z}}, \qquad L = \frac{1}{2}(\hat{y} - y)^2$$
- **Bước 1 — Lượt truyền xuôi (*Forward*):**
  - $z = (0.5)(2) + (1.0)(-1) + 0.0 = 1.0 - 1.0 = 0.0$.
  - $\hat{y} = \sigma(0.0) = \frac{1}{1 + e^0} = \frac{1}{2} = 0.5$.
  - $L = \frac{1}{2}(0.5 - 1.0)^2 = \frac{1}{2}(-0.5)^2 = 0.125$.
- **Bước 2 — Lượt truyền ngược (*Backward* từ $L$ về $w_1, w_2, b$):**
  - $\frac{\partial L}{\partial \hat{y}} = \hat{y} - y = 0.5 - 1.0 = -0.5$.
  - Vì đạo hàm của Sigmoid thỏa tính chất $\sigma'(z) = \sigma(z)(1 - \sigma(z)) = \hat{y}(1 - \hat{y}) = 0.5 \times 0.5 = 0.25$:
    $$\frac{\partial L}{\partial z} = \frac{\partial L}{\partial \hat{y}} \cdot \frac{\partial \hat{y}}{\partial z} = (-0.5) \times 0.25 = -0.125$$
  - Cuối cùng, nhân với đạo hàm cục bộ của $z$ theo từng tham số ($\frac{\partial z}{\partial w_1} = x_1 = 2$, $\frac{\partial z}{\partial w_2} = x_2 = -1$, $\frac{\partial z}{\partial b} = 1$):
    $$\frac{\partial L}{\partial w_1} = (-0.125)(2) = \mathbf{-0.25}, \qquad \frac{\partial L}{\partial w_2} = (-0.125)(-1) = \mathbf{+0.125}, \qquad \frac{\partial L}{\partial b} = (-0.125)(1) = \mathbf{-0.125}$$
  - *Kiểm tra trực giác:* $\frac{\partial L}{\partial w_1} = -0.25 < 0$ nghĩa là nếu **tăng** $w_1$ (vốn nhân với $x_1 = +2 > 0$), $z$ sẽ tăng, kéo $\hat{y}$ từ $0.5$ tiến gần nhãn $y = 1.0$, làm sai số $L$ **giảm** — hoàn toàn khớp!

**Ví dụ 2 (Tính tay Jacobian của Softmax):**
Cho $\mathbf{z} = [0, \ln 3]^\top$. Ta có $e^{z_1} = 1, e^{z_2} = 3 \implies S = 4 \implies \mathbf{p} = [0.25, 0.75]^\top$.
- $J_{11} = p_1(1 - p_1) = 0.25 \times 0.75 = 0.1875$; $J_{22} = p_2(1 - p_2) = 0.75 \times 0.25 = 0.1875$.
- $J_{12} = J_{21} = -p_1 p_2 = -0.25 \times 0.75 = -0.1875$.
- Vậy $J_{\text{softmax}}(\mathbf{z}) = \begin{bmatrix} 0.1875 & -0.1875 \\ -0.1875 & 0.1875 \end{bmatrix}$. Chú ý tổng mỗi hàng và mỗi cột đều bằng $0$: nếu cộng cùng một hằng số $c$ vào mọi tọa độ của $\mathbf{z}$ ($\Delta \mathbf{z} = [c, c]^\top$), xác suất Softmax hoàn toàn không đổi ($J \Delta \mathbf{z} = \mathbf{0}$)!

---

## 5. Cơ chế Hoạt động Bên trong: Bộ nhớ VJP & Sai số Dấu phẩy Động

### 5.1. Tại sao Không Bao giờ Cấp phát Ma trận Jacobian Đầy đủ cho Lớp Lớn?
Trong một Mô hình Ngôn ngữ Lớn (LLM), lớp đầu ra có kích thước từ vựng $V = 128.000$ token. Nếu bạn viết code cấp phát tường minh ma trận Jacobian Softmax kích thước $V \times V = 128.000 \times 128.000$ ở kiểu `float32` (4 byte/số):

$$\text{Dung lượng RAM/VRAM} = 128.000^2 \times 4\text{ B} = 65.536.000.000\text{ B} \approx \mathbf{61.04\text{ GiB}}$$

Chỉ riêng một ma trận trung gian của 1 token đã làm nổ tung card GPU `24 GiB`! Nhưng hãy nhìn biểu thức **VJP** $\mathbf{g}_{\mathbf{z}} = J_{\text{softmax}}^\top \mathbf{v}$ (với $J = J^\top = \operatorname{diag}(\mathbf{p}) - \mathbf{p}\mathbf{p}^\top$):

$$J_{\text{softmax}} \mathbf{v} = \left(\operatorname{diag}(\mathbf{p}) - \mathbf{p}\mathbf{p}^\top\right)\mathbf{v} = \mathbf{p} \odot \mathbf{v} - \mathbf{p}(\mathbf{p}^\top \mathbf{v}) = \mathbf{p} \odot \left(\mathbf{v} - (\mathbf{p}^\top \mathbf{v})\mathbf{1}\right)$$

Bằng phép biến đổi đại số này, ta tính VJP chỉ bằng **1 tích vô hướng và 2 phép toán từng phần tử trên vector dài $V$**: tốn **`O(V)` thời gian và chỉ `0.5 MB` bộ nhớ** thay vì `61 GiB`!

### 5.2. Sai số Cắt cụt vs Sai số Triệt tiêu Số học trong Kiểm tra Đạo hàm Số
Khi tự viết hàm đạo hàm giải tích (analytic gradient), kỹ sư AI luôn kiểm tra chéo với **Sai phân trung tâm (*Central Finite Difference*)**:

$$\frac{f(x + h) - f(x - h)}{2h} = f'(x) + \underbrace{O(h^2)}_{\text{Sai số cắt cụt Taylor}}$$

Nhiều người mới tưởng rằng chọn $h$ càng nhỏ (như $h = 10^{-15}$) thì càng chính xác. **Sai lầm nghiêm trọng!** Trong số thực dấu phẩy động `float64` (IEEE 754 có độ chính xác tương đối $\epsilon_{\text{mach}} \approx 2.22 \times 10^{-16}$, xem lại [Module 00 – Bài 01](../../00-cs-and-dev-foundations/lessons/01-computer-architecture-cpu-ram-gpu-and-data-representation.md)), khi $h = 10^{-15}$, hai số $f(x+h)$ và $f(x-h)$ giống hệt nhau tới 15 chữ số đầu; phép trừ làm mất sạch chữ số có nghĩa (*subtractive cancellation*), khiến sai số làm tròn tỷ lệ với $\frac{\epsilon_{\text{mach}}}{h} \approx 0.22$! Tổng sai số là $E(h) \approx c_1 h^2 + \frac{c_2 \epsilon_{\text{mach}}}{h}$, đạt cực tiểu khi đạo hàm theo $h$ bằng $0 \implies h^* \propto \epsilon_{\text{mach}}^{1/3} \approx \mathbf{10^{-5}}$ (với `float64`).

---

## 6. Triển khai Từ Đầu (Implementation From Scratch)

```python
from __future__ import annotations
import math
from typing import Callable
import numpy as np


def sigmoid(z: float) -> float:
    """Hàm sigmoid ổn định số học cho cả z âm lớn và dương lớn."""
    if z >= 0.0:
        return 1.0 / (1.0 + math.exp(-z))
    exp_z = math.exp(z)
    return exp_z / (1.0 + exp_z)


def single_neuron_forward_backward(
    x1: float, x2: float, y: float, w1: float, w2: float, b: float
) -> tuple[float, np.ndarray]:
    """Tính giá trị mất mát L và gradient giải tích [dL/dw1, dL/dw2, dL/db] từ đầu."""
    # 1. Forward pass (lưu các biến trung gian cần cho backward: x1, x2, y_hat)
    z = w1 * x1 + w2 * x2 + b
    y_hat = sigmoid(z)
    loss = 0.5 * (y_hat - y) ** 2

    # 2. Backward pass (Chain Rule từ phải sang trái)
    dL_dyhat = y_hat - y
    dyhat_dz = y_hat * (1.0 - y_hat)
    dL_dz = dL_dyhat * dyhat_dz

    grad = np.array([dL_dz * x1, dL_dz * x2, dL_dz * 1.0], dtype=np.float64)
    return loss, grad


def central_diff_gradient(
    func: Callable[[np.ndarray], float],
    x: np.ndarray,
    h: float = 1e-5,
) -> np.ndarray:
    """Xấp xỉ vector Gradient nabla f(x) bằng sai phân trung tâm O(h^2)."""
    x_arr = np.asarray(x, dtype=np.float64)
    grad = np.zeros_like(x_arr)
    for i in range(x_arr.size):
        step = np.zeros_like(x_arr)
        step.flat[i] = h
        f_plus = func(x_arr + step)
        f_minus = func(x_arr - step)
        grad.flat[i] = (f_plus - f_minus) / (2.0 * h)
    return grad


def central_diff_hessian(
    func: Callable[[np.ndarray], float],
    x: np.ndarray,
    h: float = 1e-4,
) -> np.ndarray:
    """Xấp xỉ ma trận Hessian bậc hai H_f(x) kích thước (n, n) từ đầu."""
    x_arr = np.asarray(x, dtype=np.float64)
    n = x_arr.size
    H = np.zeros((n, n), dtype=np.float64)
    f0 = func(x_arr)
    for i in range(n):
        ei = np.zeros(n, dtype=np.float64)
        ei[i] = h
        # Phần tử đường chéo: (f(x+h*e_i) - 2*f(x) + f(x-h*e_i)) / h^2
        H[i, i] = (func(x_arr + ei) - 2.0 * f0 + func(x_arr - ei)) / (h * h)
        for j in range(i + 1, n):
            ej = np.zeros(n, dtype=np.float64)
            ej[j] = h
            val = (
                func(x_arr + ei + ej)
                - func(x_arr + ei - ej)
                - func(x_arr - ei + ej)
                + func(x_arr - ei - ej)
            ) / (4.0 * h * h)
            H[i, j] = val
            H[j, i] = val
    return H


def softmax_and_vjp_fast(z: np.ndarray, upstream_grad: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Tính Softmax ổn định và VJP J_softmax^T @ upstream_grad trong O(C) bộ nhớ (KHÔNG tạo ma trận CxC)."""
    z_shifted = z - np.max(z)
    exp_z = np.exp(z_shifted)
    p = exp_z / np.sum(exp_z)
    dot_pv = float(np.dot(p, upstream_grad))
    grad_z = p * (upstream_grad - dot_pv)
    return p, grad_z


def classify_critical_point(H: np.ndarray, tol: float = 1e-8) -> str:
    """Phân loại điểm dừng dựa trên phổ trị riêng thực của ma trận đối xứng Hessian."""
    eigvals = np.linalg.eigvalsh(H)
    if np.all(eigvals > tol):
        return "strict_local_minimum"
    if np.all(eigvals < -tol):
        return "strict_local_maximum"
    if np.any(eigvals > tol) and np.any(eigvals < -tol):
        return "saddle_point"
    return "degenerate_or_flat"


def run_calculus_experiments() -> dict[str, float | str]:
    # 1. Kiểm chứng ví dụ tính tay nơ-ron sigmoid
    loss, grad_analytic = single_neuron_forward_backward(
        x1=2.0, x2=-1.0, y=1.0, w1=0.5, w2=1.0, b=0.0
    )
    assert math.isclose(loss, 0.125, rel_tol=1e-12)
    assert np.allclose(grad_analytic, [-0.25, 0.125, -0.125], atol=1e-12)

    grad_num = central_diff_gradient(
        lambda params: single_neuron_forward_backward(2.0, -1.0, 1.0, params[0], params[1], params[2])[0],
        np.array([0.5, 1.0, 0.0]),
        h=1e-6,
    )
    assert np.allclose(grad_analytic, grad_num, atol=1e-10)

    # 2. Kiểm chứng Softmax VJP O(C) khớp tuyệt đối với nhân ma trận Jacobian đầy đủ
    z = np.array([0.0, math.log(3.0), -1.0], dtype=np.float64)
    v = np.array([1.2, -0.5, 0.3], dtype=np.float64)
    p, grad_fast = softmax_and_vjp_fast(z, v)
    J_full = np.diag(p) - np.outer(p, p)
    assert np.allclose(grad_fast, J_full.T @ v, atol=1e-14)

    # 3. Kiểm chứng phân loại điểm yên ngựa f(x1, x2) = x1^2 - x2^2 tại (0, 0)
    H_saddle = central_diff_hessian(lambda u: float(u[0] ** 2 - u[1] ** 2), np.array([0.0, 0.0]))
    point_type = classify_critical_point(H_saddle)
    assert point_type == "saddle_point"

    # 4. Thí nghiệm đường cong hình chữ U của bước h trong sai phân số float64 cho f(x) = exp(x) tại x = 1.0
    exact = math.e
    err_h_1e_1 = abs((math.exp(1.0 + 1e-1) - math.exp(1.0 - 1e-1)) / (2e-1) - exact)
    err_h_1e_5 = abs((math.exp(1.0 + 1e-5) - math.exp(1.0 - 1e-5)) / (2e-5) - exact)
    err_h_1e_15 = abs((math.exp(1.0 + 1e-15) - math.exp(1.0 - 1e-15)) / (2e-15) - exact)
    assert err_h_1e_5 < 1e-10 < err_h_1e_15  # h=1e-5 chính xác hơn h=1e-15 hàng triệu lần!

    return {
        "hand_calc_loss": loss,
        "err_h_1e-1": round(err_h_1e_1, 6),
        "err_h_1e-5": float(f"{err_h_1e_5:.2e}"),
        "err_h_1e-15": round(err_h_1e_15, 4),
        "saddle_check": point_type,
    }


if __name__ == "__main__":
    summary = run_calculus_experiments()
    print("Lesson 04 Calculus verification:", summary)
```

---

## 7. Triển khai Thực tế với Thư viện (`scipy.optimize.approx_fprime` & PyTorch Autograd)

Trong thực tế, ta không dùng sai phân số để huấn luyện mạng lớn (vì tốn $O(N)$ lượt chạy xuôi), mà dùng **Vi phân tự động (*Automatic Differentiation — Autograd*)** trong PyTorch / JAX, và chỉ dùng sai phân số để viết unit test kiểm tra đạo hàm tùy chỉnh:

```python
from __future__ import annotations
import numpy as np
from scipy.optimize import approx_fprime

# Kiểm chứng với hàm sai phân tiến chuẩn của SciPy (chạy thực tế với scipy 1.18+):
f_quad = lambda w: float(0.5 * (w[0] ** 2 + 10.0 * w[1] ** 2))
w0 = np.array([3.0, -2.0], dtype=np.float64)
grad_scipy = approx_fprime(w0, f_quad, epsilon=1e-8)
assert np.allclose(grad_scipy, np.array([3.0, -20.0]), atol=1e-6)
```

| Phương pháp tính đạo hàm | Độ phức tạp cho $N$ tham số | Độ chính xác | Ứng dụng thực tế trong AI Engineering |
|---|---|---|---|
| **Sai phân hữu hạn (Numerical Diff)** | $2N$ lượt chạy xuôi ($O(N)$) | Xấp xỉ (`~1e-10` ở `float64`, chỉ `~1e-3` ở `float32`!) | **Chỉ dùng trong Unit Test (`gradcheck`)** để kiểm tra layer tự viết |
| **Đạo hàm hình thức (Symbolic Diff)** | Biểu thức có thể phình kích thước theo hàm mũ | Chính xác toán học | Phần mềm đại số máy tính (SymPy, Mathematica) cho công thức ngắn |
| **Vi phân tự động Truyền ngược (Reverse-mode Autodiff / Backprop)** | **1 lượt xuôi + 1 lượt ngược ($O(1)$ lượt!)**; cần RAM lưu biến trung gian | **Chính xác tới giới hạn máy (`~1e-15`)** | **Tiêu chuẩn cốt lõi** của PyTorch (`loss.backward()`), TensorFlow, JAX |

---

## 8. Giải thích Mã nguồn & Thiết kế Thực nghiệm (Code Explanation & Experiment)

1. **Hàm `softmax_and_vjp_fast(z, upstream_grad)`:**
   - **Input:** `z` có `shape = (C,)` (`logits`), `upstream_grad` ($\nabla_{\mathbf{p}} L$) có `shape = (C,)`.
   - **Luồng xử lý:** Dòng `z - np.max(z)` dịch đỉnh về $0$ để `np.exp` không bao giờ tràn lên `inf` (nhờ tính chất bất biến dịch hằng số mà ta vừa chứng minh qua $J \cdot [c,\dots,c]^\top = \mathbf{0}$!). Sau đó `dot_pv = np.dot(p, upstream_grad)` tính số vô hướng $\mathbf{p}^\top \mathbf{v}$ trong $O(C)$, rồi nhân từng phần tử `p * (upstream_grad - dot_pv)` trả ra $\nabla_{\mathbf{z}} L$ kích thước `(C,)`.
   - **Độ phức tạp:** Thời gian $O(C)$, bộ nhớ phụ $O(C)$ (thay vì $O(C^2)$ của `J_full`).
2. **Phân tích kết quả thực nghiệm bước $h$ (U-Curve):**
   - Ở $h = 10^{-1}$: sai số cắt cụt Taylor bậc ba chiếm ưu thế (`err ≈ 0.0045`).
   - Ở $h = 10^{-5}$: đạt điểm ngọt tối ưu (`err ≈ 5.27e-12`).
   - Ở $h = 10^{-15}$: hiện tượng triệt tiêu chữ số dấu phẩy động phá hỏng phép chia, đẩy sai số vọt ngược lên `~0.33` (sai hơn $10^9$ lần so với $h = 10^{-5}$!).

---

## 9. Các lỗi thường gặp (Common Mistakes)

| Triệu chứng lỗi | Nguyên nhân gốc rễ | Cách khắc phục chuẩn kỹ thuật |
|---|---|---|
| Vector cập nhật `w = w - lr * grad` đột nhiên biến hình từ `(d,)` thành ma trận `(d, d)`! | Nhầm `shape` giữa vector cột `(d, 1)` và vector mảng 1 chiều `(d,)` khiến NumPy kích hoạt **Broadcasting** `(d, 1) - (1, d) -> (d, d)`! | Luôn thêm `assert grad.shape == w.shape` ngay trước bước cập nhật tham số. |
| Kiểm tra `gradcheck` bằng kiểu `float32` luôn báo lệch `1e-2` dù công thức đạo hàm đúng | `float32` chỉ có ~7 chữ số thập phân ($\epsilon_{\text{mach}} \approx 1.19 \times 10^{-7}$), nên sai phân số mất sạch độ chính xác | **Luôn ép kiểu sang `float64` (`double`)** với $h \approx 10^{-5} \dots 10^{-6}$ khi chạy `gradient_check`! |
| Cho rằng $\nabla f(\mathbf{x}^*) = \mathbf{0}$ chứng tỏ đã tìm thấy cực tiểu | Điểm có đạo hàm bằng $\mathbf{0}$ trong không gian nhiều chiều rất dễ là **Điểm yên ngựa (*Saddle Point*)** | Kiểm tra dấu các trị riêng của Hessian (hoặc quan sát nhiễu mini-batch SGD giúp thoát khỏi điểm yên ngựa ở Bài 06). |

---

## 10. Bài tập thực hành & Tự kiểm tra kiến thức (Exercises & Knowledge Check)

- **Bài tập lập trình & suy dẫn:** Làm **Bài 2.4** (chứng minh tay công thức kỳ diệu $\nabla_{\mathbf{z}} \mathcal{L}_{\text{CE}}(\text{softmax}(\mathbf{z}), \mathbf{y}) = \mathbf{p} - \mathbf{y}$) và **Bài 2.8** (cài đặt `numerical_gradient_check` trên khung Starter Code) tại [exercises/module-02-exercises.md](../exercises/module-02-exercises.md).
- **Câu hỏi tự kiểm tra nhanh:**
  1. Một lớp mạng nơ-ron biến vector đầu vào $\mathbf{x} \in \mathbb{R}^{512}$ thành vector đầu ra $\mathbf{y} \in \mathbb{R}^{128}$, sau đó đi vào hàm mất mát vô hướng $L \in \mathbb{R}$. Hỏi $\nabla_{\mathbf{x}} L$, $\nabla_{\mathbf{y}} L$ và ma trận Jacobian $J_{\mathbf{y}}(\mathbf{x})$ có `shape` lần lượt là bao nhiêu?
  2. Tại sao phương pháp truyền ngược (Reverse-mode Autodiff) lại tốn nhiều RAM/VRAM hơn một lượt chạy xuôi chỉ dùng để dự đoán (*Inference*)? *(Gợi ý: nhìn lại biểu thức `dL_dz * x1` và `y_hat * (1 - y_hat)` trong hàm `single_neuron_forward_backward`)*.

---

## 11. Tài liệu tham khảo (References)

Xem danh mục nguồn chính thức đã kiểm chứng tại [references.md](../references.md) (đặc biệt *Mathematics for Machine Learning* Chương 5 — Vector Calculus, và bài khảo sát kinh điển *Automatic Differentiation in Machine Learning: a Survey* của Baydin et al., JMLR 2018).

---
⬅️ [Bài 03 – Trị riêng, Vector riêng & SVD](03-eigenvalues-eigenvectors-and-svd-from-scratch.md) · ➡️ [Bài 05 – Xác suất, Thống kê, Bayes, MLE & Cross-Entropy](05-probability-statistics-and-bayes-for-ai.md)
