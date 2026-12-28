# Bài 06. Tối ưu hóa Liên tục: Hàm Lồi, Mặt phẳng Mất mát và Gradient Descent từ Đầu

> **Một câu tóm tắt cốt lõi:** Tối ưu hóa liên tục là động cơ khép kín vòng lặp học máy — kết hợp hình học độ cong của Đại số tuyến tính (số điều kiện $\kappa$ của Hessian), hàm mục tiêu xác suất (NLL) và mũi tên chỉ đường của Giải tích ($-\nabla \mathcal{L}$) để dẫn dắt tham số mô hình hội tụ an toàn về vùng mất mát thấp.

- **Mục tiêu học tập (Learning Objectives):**
  - Phân biệt chính xác bài toán tối ưu **Hàm lồi (*Convex*)** (mọi cực tiểu địa phương đều là cực tiểu toàn cục) với bề mặt **Phi lồi (*Non-convex*)** của mạng nơ-ron sâu.
  - Suy dẫn được bằng toán học điều kiện hội tụ chặt $\mathbf{0 < \eta < \frac{2}{\lambda_{\max}}}$ của Gradient Descent trên hàm bậc hai, và giải thích được vì sao **Số điều kiện $\kappa = \frac{\lambda_{\max}}{\lambda_{\min}}$ lớn** gây ra hiện tượng dao động dích dắc (*zig-zagging*) trong hẻm núi hẹp.
  - Tự tính tay và cài đặt từ đầu **Batch Gradient Descent**, **Mini-batch Stochastic Gradient Descent (SGD)**, **Polyak Momentum** và **Cắt chuẩn Gradient (*Gradient Clipping*)**.
  - Đối chiếu ưu/nhược điểm và chi phí bộ nhớ giữa tối ưu bậc nhất ($O(d)$ — SGD/Momentum/Adam) với tối ưu giả bậc hai ($O(d^2)$ — `scipy.optimize.minimize` BFGS).
- **Kiến thức tiên quyết (Prerequisites):** [Bài 02 – Số điều kiện](02-matrices-tensors-multiplication-and-memory-layout.md), [Bài 03 – Trị riêng](03-eigenvalues-eigenvectors-and-svd-from-scratch.md), [Bài 04 – Gradient & Hessian](04-calculus-partial-derivatives-chain-rule-jacobian-and-hessian.md), [Bài 05 – Hàm mất mát MLE](05-probability-statistics-and-bayes-for-ai.md).
- **Thời lượng tự học ước tính:** ~90 phút.

---

## 1. Đặt vấn đề thực tế (Problem Statement)

Bạn đã có đủ công thức biểu diễn mô hình, hàm mất mát $\mathcal{L}(\boldsymbol{\theta})$ và vector đạo hàm $\nabla_{\boldsymbol{\theta}} \mathcal{L}(\boldsymbol{\theta})$. Quy tắc cập nhật trông có vẻ chỉ tốn đúng một dòng lệnh:

$$\boldsymbol{\theta}^{(t+1)} = \boldsymbol{\theta}^{(t)} - \eta \, \nabla_{\boldsymbol{\theta}} \mathcal{L}(\boldsymbol{\theta}^{(t)})$$

Thế nhưng khi bắt tay huấn luyện mô hình thực tế, ba hiện tượng "khó hiểu" liên tục xảy ra:
1. Chỉ cần tăng tốc độ học (*learning rate*) $\eta$ từ `0.18` lên `0.22`, hàm mất mát vốn đang giảm mượt mà bỗng **vọt ngược lên $10^{30}$ rồi nổ thành `NaN`** chỉ sau 15 bước lặp! Ngưỡng giới hạn bí ẩn `0.20` nằm ở đâu ra?
2. Khi giảm $\eta$ xuống `0.01` để khỏi nổ, mô hình chạy cả nghìn bước mà loss gần như dậm chân tại chỗ — vẽ quỹ đạo ra mới thấy vector tham số **đập qua đập lại dích dắc giữa hai vách hẻm núi** trong khi nhích dọc đáy thung lũng chậm như sên!
3. Nếu tập dữ liệu có $10.000.000$ bản ghi, tính đạo hàm trung bình trên toàn bộ $10$ triệu mẫu cho mỗi bước cập nhật quá chậm và tốn RAM; ngược lại lấy từng mẫu đơn lẻ ($B = 1$) thì gradient nhảy loạn xạ và không tận dụng được các nhân song song trên GPU.

Bài học cuối cùng của Module 02 giải mã toàn bộ cơ học đằng sau quá trình huấn luyện này.

---

## 2. Trực giác & Mô hình tư duy (Intuition)

1. **Hàm lồi (Chiếc bát úp ngửa) vs Hàm phi lồi (Dãy núi trùng điệp):** Trên một chiếc bát lồi hoàn hảo, dù bạn thả viên bi từ bất kỳ vị trí nào trên miệng bát, nó đều lăn về đúng một đáy thấp nhất duy nhất. Trên dãy núi phi lồi (mạng nơ-ron sâu), có nhiều thung lũng, đèo yên ngựa (*saddle points*) và cao nguyên phẳng.
2. **Tại sao hẻm núi hẹp (số điều kiện $\kappa \gg 1$) làm hại Gradient Descent thuần túy?** Hãy tưởng tượng một máng trượt dài hướng Đông–Tây rất thoai thoải (độ dốc bằng `1`), nhưng hai vách Bắc–Nam lại dựng đứng (độ dốc bằng `50`). Vì mũi tên Gradient vuông góc với đường đồng mức, nó gần như **chỉ thẳng vào vách Bắc–Nam** chứ không chỉ dọc theo lòng máng Đông–Tây! Nếu bạn bước dài ($\eta$ lớn), bạn nhảy vọt qua bên kia vách núi cao hơn chỗ cũ (phân kỳ!). Nếu bạn buộc phải bước ngắn ($\eta$ nhỏ) để không văng khỏi vách, tốc độ trôi dọc lòng máng Đông–Tây sẽ chậm đi gấp 50 lần!
3. **Momentum (Quán tính viên bi sắt nặng):** Thay vì một người mù bước từng bước rời rạc, hãy thả một **viên bi sắt nặng** có đà vận tốc $\mathbf{v}^{(t)}$. Các lực kéo qua lại Bắc–Nam ngược dấu nhau ở mỗi bước sẽ **tự triệt tiêu lẫn nhau**, trong khi lực đẩy nhỏ nhưng cùng chiều dọc theo lòng máng Đông–Tây được **tích lũy cộng dồn**, giúp viên bi lướt êm và nhanh gấp nhiều lần về đích!

```mermaid
flowchart LR
    Grad["Gradient hiện tại g_t = nabla L(theta_t)"] -->|"GD thuần túy:<br/>Không có trí nhớ quá khứ"| ZigZag["Dao động mạnh ngang vách hẻm<br/>Tiến dọc đáy thung lũng cực chậm"]
    Grad -->|"Polyak Momentum:<br/>v_{t+1} = beta * v_t + g_t"| Cancel["Triệt tiêu thành phần đổi dấu (ngang vách)<br/>Cộng dồn thành phần cùng dấu (dọc đáy)!"]
    Cancel --> Fast["Hội tụ nhanh & vượt qua đèo yên ngựa / nhiễu nhỏ"]
```

---

## 3. Lý thuyết Hệ thống: Hàm Lồi, Mini-batch SGD & Momentum

### 3.1. Tập Lồi và Hàm Lồi (*Convex Functions*)
Một hàm $f: \mathbb{R}^d \to \mathbb{R}$ xác định trên tập lồi được gọi là **hàm lồi** nếu đoạn thẳng nối hai điểm bất kỳ trên đồ thị luôn nằm phía trên hoặc trùng với đồ thị:

$$f\big(\alpha \mathbf{x} + (1 - \alpha)\mathbf{y}\big) \le \alpha f(\mathbf{x}) + (1 - \alpha) f(\mathbf{y}), \qquad \forall \mathbf{x}, \mathbf{y} \in \mathbb{R}^d,\; \forall \alpha \in [0, 1]$$

- **Điều kiện tương đương bậc hai:** Nếu $f$ khả vi hai lần, $f$ lồi $\iff$ ma trận Hessian $H_f(\mathbf{x})$ **bán xác định dương** ($\lambda_i(H_f(\mathbf{x})) \ge 0$) tại mọi $\mathbf{x}$; $f$ **lồi chặt (*strictly convex*)** nếu $H_f(\mathbf{x})$ xác định dương ($\lambda_i > 0$), khi đó cực tiểu toàn cục (nếu tồn tại) là **duy nhất**! *(Ví dụ hàm lồi kinh điển: Hồi quy Tuyến tính MSE, Hồi quy Logistic Cross-Entropy, SVM tuyến tính — sẽ cài đặt ở Module 03).*

### 3.2. Ba Chế độ Tính Gradient trên Tập Dữ liệu Lớn $N$ Mẫu
Với $\mathcal{L}(\boldsymbol{\theta}) = \frac{1}{N}\sum_{i=1}^{N} \ell_i(\boldsymbol{\theta})$:
1. **Batch Gradient Descent ($B = N$):** Tính chính xác $\nabla \mathcal{L}$ trên toàn bộ $N$ mẫu. Quỹ đạo mượt nhưng tốn $O(N)$ phép tính cho **mỗi** bước cập nhật, không khả thi khi $N = 10^7$.
2. **Pure Stochastic GD ($B = 1$):** Lấy ngẫu nhiên 1 mẫu $\mathbf{g}_t = \nabla \ell_{i_t}(\boldsymbol{\theta}_t)$. Đây là **ước lượng không chệch** ($\mathbb{E}[\mathbf{g}_t] = \nabla \mathcal{L}(\boldsymbol{\theta}_t)$), cập nhật tức thì nhưng phương sai nhiễu rất lớn và lãng phí băng thông song song SIMD/GPU.
3. **Mini-batch SGD ($1 < B \ll N$, thường $B \in \{32, 64, 128, 256, \dots\}$):** Lấy trung bình trên lô nhỏ $B$ mẫu xáo trộn ngẫu nhiên:
   $$\bar{\mathbf{g}}_B = \frac{1}{B}\sum_{k \in \mathcal{B}_t} \nabla \ell_k(\boldsymbol{\theta}_t), \qquad \mathbb{E}[\bar{\mathbf{g}}_B] = \nabla \mathcal{L}(\boldsymbol{\theta}_t), \qquad \operatorname{Var}(\bar{\mathbf{g}}_B) = \frac{\operatorname{Var}(\mathbf{g}_1)}{B}$$
   Phương sai nhiễu giảm đi $B$ lần, tận dụng trọn vẹn phép nhân ma trận theo lô `(B, D)` trên CPU/GPU, và một lượng nhiễu vừa phải còn giúp mô hình thoát khỏi các điểm yên ngựa nông!

---

## 4. Nền tảng Toán học: Chứng minh Ngưỡng Hội tụ $\eta < \frac{2}{\lambda_{\max}}$ & Ví dụ Tính tay

### 4.1. Phân tích Hội tụ Chính xác trên Mặt Bậc hai Dị hướng
Xét hàm mất mát bậc hai quanh điểm cực tiểu $\mathbf{w}^* = \mathbf{0}$:

$$f(\mathbf{w}) = \frac{1}{2} \mathbf{w}^\top H \mathbf{w}, \qquad \nabla f(\mathbf{w}) = H\mathbf{w}$$

trong đó $H \in \mathbb{R}^{d \times d}$ là ma trận đối xứng xác định dương có các trị riêng $0 < \lambda_{\min} = \lambda_1 \le \lambda_2 \le \dots \le \lambda_d = \lambda_{\max}$ và hệ cơ sở vector riêng trực chuẩn $Q = [\mathbf{q}_1, \dots, \mathbf{q}_d]$ ($H = Q \Lambda Q^\top$).
Đổi sang tọa độ trên hệ trục riêng $\mathbf{z}^{(t)} = Q^\top \mathbf{w}^{(t)}$. Bước cập nhật $\mathbf{w}^{(t+1)} = \mathbf{w}^{(t)} - \eta H \mathbf{w}^{(t)}$ tách hoàn toàn thành $d$ phương trình vô hướng độc lập dọc theo từng trục riêng $i$:

$$z_i^{(t+1)} = (1 - \eta \lambda_i) z_i^{(t)} \implies z_i^{(t)} = (1 - \eta \lambda_i)^t z_i^{(0)}$$

Để $z_i^{(t)} \to 0$ khi $t \to \infty$ trên **mọi** trục $i = 1, \dots, d$, hệ số nhân phải có trị tuyệt đối nhỏ hơn $1$:

$$\lvert 1 - \eta \lambda_i \rvert < 1 \iff -1 < 1 - \eta \lambda_i < 1 \iff 0 < \eta \lambda_i < 2 \quad (\forall i)$$

Trục khắt khe nhất chính là trục có độ cong lớn nhất $\lambda_{\max}$! Từ đó suy ra **điều kiện cần và đủ để Gradient Descent hội tụ**:

$$0 < \eta < \frac{2}{\lambda_{\max}}$$

- **Điều gì xảy ra nếu chọn $\eta$ tối ưu cho GD cố định?** Tốc độ hội tụ bị kìm hãm bởi $\max(\lvert 1 - \eta\lambda_{\min}\rvert, \lvert 1 - \eta\lambda_{\max}\rvert)$, đạt cực tiểu khi $1 - \eta^* \lambda_{\min} = -(1 - \eta^* \lambda_{\max}) \implies \eta^* = \frac{2}{\lambda_{\min} + \lambda_{\max}}$. Khi đó mỗi bước sai số chỉ co lại theo hệ số:
  $$\rho_{\text{GD}} = \frac{\lambda_{\max} - \lambda_{\min}}{\lambda_{\max} + \lambda_{\min}} = \frac{\kappa - 1}{\kappa + 1}, \qquad \text{với số điều kiện } \kappa = \frac{\lambda_{\max}}{\lambda_{\min}}$$
  Nếu dữ liệu chưa được chuẩn hóa thang đo (ví dụ cột 1 là diện tích nhà `0..200`, cột 2 là tỷ lệ lãi suất `0.01..0.08`) khiến $\kappa = 1.000$, thì $\rho_{\text{GD}} = \frac{999}{1001} \approx 0.998$ — phải mất hơn **$3.450$ bước lặp** chỉ để giảm sai số đi $1.000$ lần! Đây là lý do toán học sâu xa vì sao ở Module 03 & 04 ta luôn phải **Chuẩn hóa đặc trưng (*Standardization / LayerNorm*)** và dùng **Momentum / Adam** (vốn giảm phụ thuộc từ $\kappa$ xuống $\sqrt{\kappa}$!).

### 4.2. Ví dụ Tính tay Từng bước: GD vs Momentum trên Hẻm núi $\kappa = 10$
Cho hàm $f(w_1, w_2) = \frac{1}{2}(w_1^2 + 10 w_2^2)$. Ta có $\nabla f(\mathbf{w}) = [w_1,\; 10 w_2]^\top$, $H = \operatorname{diag}(1, 10) \implies \lambda_{\min} = 1, \lambda_{\max} = 10$ ($\kappa = 10$).
- **Ngưỡng ổn định:** $\eta < \frac{2}{10} = \mathbf{0.20}$ (nếu lấy $\eta = 0.22$, hệ số trục 2 là $1 - 0.22 \times 10 = -1.2 \implies \lvert -1.2 \rvert^t \to \infty$, nổ ngay!).
- Xuất phát tại $\mathbf{w}^{(0)} = [4.0,\; 2.0]^\top$ ($f(\mathbf{w}^{(0)}) = \frac{1}{2}(16 + 40) = 28.0$), chọn $\eta = 0.15$:
  - **Với GD thuần túy:**
    - Bước 1: $\mathbf{g}^{(0)} = [4.0,\; 20.0]^\top \implies \mathbf{w}^{(1)} = [4.0, 2.0]^\top - 0.15[4.0, 20.0]^\top = [\mathbf{3.4},\; \mathbf{-1.0}]^\top$ *(chú ý $w_2$ nhảy vọt từ $+2.0$ sang $-1.0$ đổi dấu qua bên kia vách hẻm!)*.
    - Bước 2: $\mathbf{g}^{(1)} = [3.4,\; -10.0]^\top \implies \mathbf{w}^{(2)} = [3.4, -1.0]^\top - 0.15[3.4, -10.0]^\top = [\mathbf{2.89},\; \mathbf{+0.5}]^\top$ *(lại bật ngược sang $+0.5$!)*.
  - **Với Polyak Momentum ($\mathbf{v}^{(t+1)} = \beta \mathbf{v}^{(t)} + \mathbf{g}^{(t)}$, $\mathbf{w}^{(t+1)} = \mathbf{w}^{(t)} - \eta \mathbf{v}^{(t+1)}$) tại $\beta = 0.5, \mathbf{v}^{(0)} = [0, 0]^\top$:**
    - Bước 1: $\mathbf{v}^{(1)} = [4.0, 20.0]^\top \implies \mathbf{w}^{(1)} = [\mathbf{3.4},\; \mathbf{-1.0}]^\top$.
    - Bước 2: $\mathbf{g}^{(1)} = [3.4, -10.0]^\top \implies \mathbf{v}^{(2)} = 0.5[4.0, 20.0]^\top + [3.4, -10.0]^\top = [\mathbf{5.4},\; \mathbf{0.0}]^\top$!
      Nhìn kỳ tích ở vector vận tốc $\mathbf{v}^{(2)}$: dọc trục thoải $w_1$, vận tốc được **tăng tốc** từ $3.4$ lên $5.4$ ($\implies w_1^{(2)} = 3.4 - 0.15 \times 5.4 = \mathbf{2.59}$, tiến sát đích nhanh hơn $2.89$ của GD!), trong khi dọc vách dốc $w_2$, hai dao động ngược chiều $+10$ và $-10$ **triệt tiêu nhau về đúng $0.0$**!

---

## 5. Cơ chế Bộ nhớ & Thuật toán Bên trong

1. **Chi phí Bộ nhớ Trạng thái Bộ tối ưu (*Optimizer State Memory*):**
   - **SGD thuần túy:** Chỉ giữ tham số `w` (`1×`) và buffer `grad` (`1×`) $\implies$ tổng `2×` dung lượng mô hình.
   - **SGD + Momentum:** Phải cấp phát thêm một mảng vận tốc `v` cùng `shape` và `dtype` với `w` tồn tại xuyên suốt quá trình train $\implies$ tổng `3×`. *(Ở Module 04 & 08, thuật toán **AdamW** lưu cả trung bình bậc nhất `m` lẫn bậc hai `v` ở `float32`, tiêu tốn gấp đôi bộ nhớ trạng thái của Momentum — lý do chính khiến fine-tune LLM 7B toàn phần không vừa GPU 24 GB!)*.
2. **Cắt chuẩn Gradient Toàn cục (*Global $L_2$ Norm Clipping*):** Trên mặt phi lồi có vách dựng đứng (đặc biệt trong RNN và Transformer), một mini-batch bất thường có thể tạo ra $\lVert \mathbf{g} \rVert_2 = 10^4$ bắn tham số văng ra vùng `NaN`. Quy tắc cắt chuẩn bảo toàn nguyên vẹn **hướng** của $\mathbf{g}$ nhưng kẹp độ dài không vượt quá trần $c$:
   $$\tilde{\mathbf{g}} = \begin{cases} \mathbf{g} & \text{nếu } \lVert \mathbf{g} \rVert_2 \le c \\ \dfrac{c}{\lVert \mathbf{g} \rVert_2} \mathbf{g} & \text{nếu } \lVert \mathbf{g} \rVert_2 > c \end{cases}$$

---

## 6. Triển khai Từ Đầu & Đối chiếu `scipy.optimize.minimize`

```python
from __future__ import annotations
import math
from typing import Callable
import numpy as np
from scipy.optimize import minimize as scipy_minimize


def clip_grad_norm(grad: np.ndarray, max_norm: float) -> np.ndarray:
    """Cắt chuẩn L2 toàn cục của vector/tensor gradient mà vẫn giữ nguyên hướng."""
    if max_norm <= 0.0:
        raise ValueError("max_norm phải dương")
    norm = float(np.linalg.norm(grad))
    if norm > max_norm:
        return grad * (max_norm / (norm + 1e-12))
    return grad


def optimize_ravine_from_scratch(
    w_init: np.ndarray,
    scales: np.ndarray,
    lr: float,
    beta: float,
    steps: int,
) -> tuple[np.ndarray, list[float]]:
    """Tối ưu hàm bậc hai dị hướng f(w) = 0.5 * sum(scales_i * w_i^2) bằng GD (beta=0) hoặc Momentum."""
    w = np.array(w_init, dtype=np.float64, copy=True)
    v = np.zeros_like(w)
    history: list[float] = []

    for _ in range(steps):
        loss = 0.5 * float(np.sum(scales * (w ** 2)))
        history.append(loss)
        grad = scales * w
        v = beta * v + grad
        w = w - lr * v

    history.append(0.5 * float(np.sum(scales * (w ** 2))))
    return w, history


def minibatch_sgd_linear_regression(
    X: np.ndarray,
    y: np.ndarray,
    lr: float = 0.05,
    batch_size: int = 32,
    epochs: int = 40,
    beta: float = 0.9,
    max_grad_norm: float = 5.0,
    seed: int = 42,
) -> tuple[np.ndarray, float]:
    """Khớp mô hình tuyến tính y_hat = X_aug @ theta từ đầu bằng Mini-batch SGD + Momentum + Grad Clip."""
    n_samples, n_features = X.shape
    # Ghép thêm cột toàn số 1 để gộp hệ số chệch (bias) vào chung một vector theta dài (d + 1)
    X_aug = np.column_stack([X, np.ones(n_samples, dtype=np.float64)])
    rng = np.random.default_rng(seed)

    theta = np.zeros(n_features + 1, dtype=np.float64)
    velocity = np.zeros_like(theta)

    for _ in range(epochs):
        perm = rng.permutation(n_samples)
        for start in range(0, n_samples, batch_size):
            idx = perm[start : start + batch_size]
            Xb = X_aug[idx]
            yb = y[idx]
            # L = (1 / 2B) * ||Xb @ theta - yb||_2^2  =>  grad = (1 / B) * Xb^T @ (Xb @ theta - yb)
            residual = (Xb @ theta) - yb
            grad = (Xb.T @ residual) / len(idx)
            grad = clip_grad_norm(grad, max_grad_norm)
            velocity = beta * velocity + grad
            theta = theta - lr * velocity

    final_mse = float(np.mean(((X_aug @ theta) - y) ** 2))
    return theta, final_mse


def run_optimization_experiments() -> dict[str, float]:
    scales = np.array([1.0, 10.0], dtype=np.float64)
    w0 = np.array([4.0, 2.0], dtype=np.float64)

    # 1. Kiểm chứng ví dụ tính tay 2 bước đầu tại lr=0.15
    w_gd2, _ = optimize_ravine_from_scratch(w0, scales, lr=0.15, beta=0.0, steps=2)
    w_mom2, _ = optimize_ravine_from_scratch(w0, scales, lr=0.15, beta=0.5, steps=2)
    assert np.allclose(w_gd2, [2.89, 0.5], atol=1e-12)
    assert np.allclose(w_mom2, [2.59, -1.0], atol=1e-12)

    # 2. Kiểm chứng điều kiện nổ khi vượt ngưỡng 2 / lambda_max = 2 / 10 = 0.20
    _, hist_diverge = optimize_ravine_from_scratch(w0, scales, lr=0.22, beta=0.0, steps=25)
    assert hist_diverge[-1] > hist_diverge[0] * 100.0  # Phân kỳ theo cấp số nhân!

    # 3. So sánh tốc độ hội tụ trên hẻm núi hẹp kappa = 100 sau 80 bước ở cùng lr an toàn 0.015
    steep_scales = np.array([1.0, 100.0], dtype=np.float64)
    _, hist_gd_steep = optimize_ravine_from_scratch(w0, steep_scales, lr=0.015, beta=0.0, steps=80)
    _, hist_mom_steep = optimize_ravine_from_scratch(w0, steep_scales, lr=0.015, beta=0.85, steps=80)
    assert hist_mom_steep[-1] < hist_gd_steep[-1] * 1e-3  # Momentum giảm loss sâu hơn hàng nghìn lần!

    # 4. Kiểm chứng Mini-batch SGD khớp dữ liệu nhiễu và đối chiếu với bộ giải giả bậc hai BFGS của SciPy
    rng = np.random.default_rng(2025)
    X = rng.normal(0.0, 1.0, size=(400, 3))
    true_theta = np.array([2.5, -1.5, 0.8, 1.2])  # 3 trọng số + 1 bias
    y = X @ true_theta[:3] + true_theta[3] + rng.normal(0.0, 0.05, size=400)

    theta_sgd, mse_sgd = minibatch_sgd_linear_regression(X, y, lr=0.03, epochs=50, beta=0.85)
    X_aug = np.column_stack([X, np.ones(len(X))])
    res_bfgs = scipy_minimize(
        fun=lambda th: 0.5 * float(np.mean((X_aug @ th - y) ** 2)),
        x0=np.zeros(4),
        jac=lambda th: (X_aug.T @ (X_aug @ th - y)) / len(X),
        method="BFGS",
    )
    assert np.allclose(theta_sgd, res_bfgs.x, atol=1e-2)

    return {
        "loss_diverge_lr022": round(hist_diverge[-1], 2),
        "kappa100_gd_loss_80steps": round(hist_gd_steep[-1], 5),
        "kappa100_momentum_loss_80steps": float(f"{hist_mom_steep[-1]:.2e}"),
        "minibatch_sgd_mse": round(mse_sgd, 6),
    }


if __name__ == "__main__":
    metrics = run_optimization_experiments()
    print("Lesson 06 Optimization verification:", metrics)
```

---

## 7. Đối chiếu Tối ưu Bậc nhất (SGD / Momentum) vs Giả Bậc hai (`scipy` BFGS / L-BFGS)

| Tiêu chí | Mini-batch SGD / Momentum / Adam | BFGS / Newton (`scipy.optimize.minimize`) |
|---|---|---|
| Thông tin sử dụng | Chỉ dùng đạo hàm bậc nhất $\nabla \mathcal{L}$ trên mini-batch | Xấp xỉ nghịch đảo ma trận độ cong bậc hai $H^{-1} \in \mathbb{R}^{d \times d}$ trên toàn bộ tập dữ liệu |
| Chi phí bộ nhớ theo số tham số $d$ | **Tuyến tính $O(d)$** (`12–16 B/tham số`) | **Bậc hai $O(d^2)$** cho BFGS (với $d = 10^6$, ma trận $d \times d$ cần `8 TB RAM` — bất khả thi!) |
| Độ nhạy với nhiễu mini-batch | Chịu nhiễu rất tốt, chạy mượt trên dữ liệu hàng tỷ mẫu streaming | Rất nhạy với nhiễu ngẫu nhiên (đòi hỏi hàm mục tiêu tất định mượt) |
| Khi nào dùng trong thực tế? | **Mọi mạng Deep Learning, LLM và bài toán dữ liệu lớn** | Cực kỳ nhanh và chính xác (chỉ vài chục bước lặp) cho **mô hình cổ điển kích thước vừa** (Logistic Regression, hiệu chỉnh nhiệt độ *Temperature Scaling*) |

---

## 8. Các lỗi thường gặp (Common Mistakes)

1. **Không xáo trộn dữ liệu (`rng.permutation`) trước mỗi Epoch trong Mini-batch SGD:** Nếu tập dữ liệu gốc đang xếp toàn bộ mẫu lớp `0` ở nửa đầu và toàn bộ mẫu lớp `1` ở nửa cuối, mô hình sẽ học lệch hẳn về lớp `0` trong 500 batch đầu rồi xóa sạch để học lệch sang lớp `1` ở 500 batch sau, không bao giờ hội tụ ổn định!
2. **Đưa đặc trưng chưa chuẩn hóa thang đo vào Gradient Descent:** Một cột tính bằng `VNĐ` ($10^8$) đi kèm một cột tính bằng `số phòng ngủ` ($1..5$) tạo ra Hessian có $\kappa \approx 10^{16}$, ép bạn phải đặt $\eta \approx 10^{-17}$ khiến cột `số phòng ngủ` hoàn toàn bị đóng băng không học được gì.
3. **Cắt từng tọa độ gradient (`np.clip(grad, -c, c)`) thay vì cắt theo chuẩn $L_2$ toàn cục (`clip_grad_norm`):** Cắt từng tọa độ riêng lẻ làm **bẻ lệch góc hướng đi** của mũi tên Gradient (ví dụ vector `[100, 10]` bị bóp thành `[1, 1]` lệch góc $39^\circ$!), trong khi cắt theo chuẩn $L_2$ giữ nguyên hướng giảm dốc nhất.

---

## 9. Bài tập thực hành & Tổng kết Module 02

- Hoàn thiện toàn bộ bộ bài tập tổng hợp tại **[exercises/module-02-exercises.md](../exercises/module-02-exercises.md)** (chạy `run_automated_tests()` đạt 100%) trước khi đối chiếu với **[solutions/module-02-solutions.md](../solutions/module-02-solutions.md)**.
- Bạn vừa hoàn tất nền tảng Toán học tự chứa từ gốc rễ! Ở **[Module 03 – Kỹ thuật Dữ liệu & Machine Learning Cổ điển](../../03-advanced-machine-learning/README.md)**, toàn bộ Vector, SVD, MLE, Cross-Entropy và Gradient Descent của Module 02 sẽ kết tinh trực tiếp thành 10 thuật toán học máy kinh điển chạy trên dữ liệu thực.

---

## 10. Tài liệu tham khảo (References)

Xem danh mục nguồn chính thức tại [references.md](../references.md) (*Convex Optimization* của Boyd & Vandenberghe; *Mathematics for Machine Learning* Chương 7 — Continuous Optimization; Bài báo gốc về Momentum của B. T. Polyak 1964 & khảo sát của Sutskever et al., ICML 2013).

---
⬅️ [Bài 05 – Xác suất, Thống kê, Bayes, MLE & Cross-Entropy](05-probability-statistics-and-bayes-for-ai.md) · 📝 [Làm Bài tập Thực hành Module 02](../exercises/module-02-exercises.md)
