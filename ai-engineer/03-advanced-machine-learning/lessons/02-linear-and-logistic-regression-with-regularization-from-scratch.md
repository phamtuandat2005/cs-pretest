# Bài 02. Hồi quy Tuyến tính, Hồi quy Logistic và Chính quy hóa ($L_2$ Ridge, $L_1$ Lasso) từ Đầu

> **Một câu tóm tắt cốt lõi:** Các mô hình tuyến tính không chỉ là đường cơ sở (*baseline*) nhanh, dễ giải thích và lồi toàn cục cho dữ liệu bảng, mà bản thân một lớp `Linear + Sigmoid / Softmax` chính là **một tầng nơ-ron hoàn chỉnh** — nắm trọn bài học này đồng nghĩa bạn đã hiểu trọn vẹn tầng đầu ra của mọi mạng Deep Learning và LLM.

- **Mục tiêu học tập (Learning Objectives):**
  - Hiểu và suy dẫn trọn vẹn **Hồi quy Tuyến tính (*Linear Regression*)** cùng **Hồi quy Ridge ($L_2$)** qua cả nghiệm hệ phương trình tuyến tính lẫn Gradient Descent, giải thích được vì sao $+\lambda I$ khử suy biến cho ma trận $X^\top X$.
  - Hiểu bản chất hình học kim cương của **Hồi quy Lasso ($L_1$)** và tự cài đặt thuật toán **Hạ Tọa độ (*Coordinate Descent*)** với toán tử **Co ngưỡng Mềm (*Soft-Thresholding*)** ép các đặc trưng nhiễu về đúng số `0.0`.
  - Suy dẫn **Hồi quy Logistic Nhị phân & Đa lớp (*Softmax Regression*)**, chứng minh hàm mất mát lồi toàn cục qua ma trận Hessian bán xác định dương và hiểu ý nghĩa xác suất có hiệu chuẩn (*calibrated probability*) của tỷ số cược loga (*log-odds*).
- **Kiến thức tiên quyết (Prerequisites):** [Module 02 – Bài 02 (Hệ tuyến tính)](../../02-mathematics-for-ml/lessons/02-matrices-tensors-multiplication-and-memory-layout.md), [Bài 04 (Gradient & Hessian)](../../02-mathematics-for-ml/lessons/04-calculus-partial-derivatives-chain-rule-jacobian-and-hessian.md), [Bài 05 (MLE & MAP)](../../02-mathematics-for-ml/lessons/05-probability-statistics-and-bayes-for-ai.md), [Bài 06 (Gradient Descent)](../../02-mathematics-for-ml/lessons/06-optimization-and-gradient-descent-from-scratch.md).
- **Thời lượng tự học ước tính:** ~90 phút.

---

## 1. Đặt vấn đề thực tế (Problem Statement)

Trong học có giám sát (*Supervised Learning*), ta có tập dữ liệu $\mathcal{D} = \{(\mathbf{x}_i, y_i)\}_{i=1}^N$ với vector đặc trưng $\mathbf{x}_i \in \mathbb{R}^d$ và hai bài toán nền tảng:
1. **Bài toán Hồi quy (*Regression* — $y_i \in \mathbb{R}$ liên tục):** Dự đoán doanh thu cửa hàng, điện năng tiêu thụ hoặc thời gian giao hàng. Nhưng nếu bảng dữ liệu có $d = 500$ cột đặc trưng mà trong đó $480$ cột chỉ là nhiễu dư thừa hoặc cộng tuyến mạnh (ví dụ một cột tính bằng `mét vuông`, một cột tính bằng `feet vuông`), nghiệm bình phương tối thiểu thông thường sẽ sinh ra các trọng số đối dấu khổng lồ (`+10^8` và `-0.3048 * 10^8`), dự đoán cực tệ trên dữ liệu mới!
2. **Bài toán Phân loại (*Classification* — $y_i \in \{0, 1\}$ hoặc $\{0, \dots, C-1\}$):** Dự đoán một khách hàng có rời bỏ dịch vụ (*churn*) không. Tại sao ta không dùng luôn Hồi quy Tuyến tính $\hat{y} = \mathbf{w}^\top \mathbf{x} + b$ rồi cắt ngưỡng `0.5`? Bởi đường thẳng tuyến tính không bị chặn (có thể xuất ra xác suất vô nghĩa `-3.4` hoặc `+8.2`) và một khách hàng cực kỳ trung thành nằm xa về một phía sẽ kéo văng mặt phẳng phân cách làm hỏng ranh giới ở vùng giáp ranh `0.5`!

---

## 2. Trực giác Hình học: Viên Kim cương $L_1$ vs Quả Cầu $L_2$ & Đường Cong Sigmoid

1. **Tại sao Lasso ($L_1$) triệt tiêu trọng số về đúng `0.0` còn Ridge ($L_2$) chỉ co nhỏ trọng số?**
   Hãy hình dung các đường đồng mức elip của hàm mất mát MSE mở rộng dần từ tâm nghiệm tự do $\hat{\mathbf{w}}_{\text{OLS}}$ cho tới khi chạm vào miền ràng buộc ngân sách trọng số quanh gốc tọa độ:
   - Miền chuẩn $L_2$ ($w_1^2 + w_2^2 \le R^2$) là một **hình tròn trơn nhẵn**: đường elip hầu như luôn tiếp xúc tại một điểm nằm lơ lửng ngoài các trục tọa độ ($w_1 \ne 0, w_2 \ne 0$).
   - Miền chuẩn $L_1$ ($\lvert w_1 \rvert + \lvert w_2 \rvert \le R$) là một **viên kim cương có các mũi nhọn nằm đúng trên các trục tọa độ** (nơi $w_2 = 0$ hoặc $w_1 = 0$)! Đường elip rất dễ va trúng ngay đầu nhọn trên trục, ép thẳng các đặc trưng yếu về **`0.0` tuyệt đối** (tự động chọn lọc đặc trưng — *Feature Selection*!).
2. **Logistic Regression = Tuyến tính trên miền Tỷ số Cược Loga (*Log-Odds*):** Thay vì ép đường thẳng dự đoán trực tiếp xác suất $p \in (0, 1)$, Logistic Regression dùng đường thẳng để dự đoán $\ln\frac{p}{1 - p} = \mathbf{w}^\top \mathbf{x} + b \in (-\infty, +\infty)$, rồi nén mượt qua hàm $\sigma(z) = \frac{1}{1 + e^{-z}} \in (0, 1)$.

```mermaid
flowchart LR
    X["Đặc trưng x (R^d)"] -->|"Tổ hợp tuyến tính:<br/>z = w^T x + b"| Z["Điểm số Logit / Log-Odds z"]
    Z -->|"Bài toán Hồi quy (y liên tục)"| Reg["y_hat = z<br/>Tối ưu MSE + Phạt L2 (Ridge) hoặc L1 (Lasso)"]
    Z -->|"Phân loại Nhị phân (y in {0,1})"| Bin["p_hat = sigmoid(z)<br/>Tối ưu Binary Cross-Entropy"]
    Z -->|"Phân loại Đa lớp (y in {0..C-1})"| Multi["p_hat = softmax(Z)<br/>Tối ưu Categorical Cross-Entropy"]
```

---

## 3. Nền tảng Toán học & Ví dụ Tính tay Từng bước

### 3.1. Hồi quy Tuyến tính & Hồi quy Ridge ($L_2$) — Nghiệm Hệ Chuẩn
Gộp hệ số chệch $b$ (không bị phạt chính quy hóa!) và vector trọng số $\mathbf{w} \in \mathbb{R}^d$: để viết gọn, giả sử ta đã trừ trung bình $X$ và $y$ trên tập Train ($b^* = \bar{y} - \bar{\mathbf{x}}^\top \mathbf{w}^*$). Hàm mục tiêu **Ridge Regression** ($\lambda \ge 0$):

$$\mathcal{L}_{\text{Ridge}}(\mathbf{w}) = \frac{1}{2N} \lVert X\mathbf{w} - \mathbf{y} \rVert_2^2 + \frac{\lambda}{2} \lVert \mathbf{w} \rVert_2^2$$

Lấy Gradient theo $\mathbf{w}$ và cho bằng $\mathbf{0}$:

$$\nabla_{\mathbf{w}} \mathcal{L}_{\text{Ridge}} = \frac{1}{N} X^\top (X\mathbf{w} - \mathbf{y}) + \lambda \mathbf{w} = \mathbf{0} \iff \left(X^\top X + N\lambda I_d\right)\mathbf{w}^* = X^\top \mathbf{y}$$

- **Vì sao cộng $N\lambda I_d$ ($\lambda > 0$) thần kỳ về mặt đại số tuyến tính?** Ma trận $X^\top X$ bán xác định dương nên các trị riêng $\mu_i \ge 0$ (có thể bằng $0$ nếu $d > N$ hoặc hai cột trùng nhau!). Khi cộng thêm $N\lambda I_d$, mọi trị riêng dịch lên $\mu_i + N\lambda \ge N\lambda > 0$, biến vế trái thành **xác định dương nghiêm ngặt (khả nghịch 100%)** và hạ số điều kiện từ $\infty$ xuống $\frac{\mu_{\max} + N\lambda}{\mu_{\min} + N\lambda}$ hữu hạn! *(Nhớ quy tắc Bài 02 Module 02: giải hệ này bằng `np.linalg.solve`, không dùng `inv`!)*.

### 3.2. Hồi quy Lasso ($L_1$) & Toán tử Co ngưỡng Mềm (*Soft-Thresholding*)
Hàm mục tiêu $\mathcal{L}_{\text{Lasso}}(\mathbf{w}) = \frac{1}{2N}\lVert X\mathbf{w} - \mathbf{y} \rVert_2^2 + \lambda \lVert \mathbf{w} \rVert_1$ không khả vi tại $w_j = 0$ (vì $\lvert w_j \rvert$ có góc nhọn) nên không có nghiệm đóng ma trận. Ta giải bằng **Hạ Tọa độ (*Coordinate Descent*)**: lần lượt tối ưu từng tọa độ $w_j$ khi giữ cố định các $w_{k \ne j}$.
Đặt phần dư không tính cột $j$ là $\mathbf{r}^{(-j)} = \mathbf{y} - \sum_{k \ne j} \mathbf{x}_{:, k} w_k$, tương quan riêng $\rho_j = \frac{1}{N} \mathbf{x}_{:, j}^\top \mathbf{r}^{(-j)}$ và chuẩn bình phương cột $z_j = \frac{1}{N}\lVert \mathbf{x}_{:, j} \rVert_2^2$. Nghiệm cực tiểu dưới vi phân (*subdifferential*) theo $w_j$ có dạng đóng tuyệt đẹp qua hàm **Soft-Thresholding** $S(\rho_j, \lambda)$:

$$w_j^* = \frac{1}{z_j} S(\rho_j, \lambda) = \frac{1}{z_j} \begin{cases} \rho_j - \lambda & \text{nếu } \rho_j > \lambda \\ \mathbf{0} & \text{nếu } \lvert \rho_j \rvert \le \lambda \\ \rho_j + \lambda & \text{nếu } \rho_j < -\lambda \end{cases}$$

Nhìn vùng giữa $\lvert \rho_j \rvert \le \lambda$: **bất kỳ đặc trưng nào có độ tương quan với phần dư yếu hơn ngưỡng phạt $\lambda$ đều bị cắt thẳng về đúng số `0.0`**!

### 3.3. Hồi quy Logistic & Chứng minh Tính Lồi Toàn cục qua Hessian
Với nhãn nhị phân $y_i \in \{0, 1\}$, xác suất dự đoán $\hat{p}_i = \sigma(\mathbf{w}^\top \mathbf{x}_i + b) = \frac{1}{1 + e^{-(\mathbf{w}^\top \mathbf{x}_i + b)}}$. Từ suy dẫn MLE Bernoulli ở Module 02 Bài 05 + phạt $L_2$:

$$\mathcal{L}_{\text{Logistic}}(\mathbf{w}, b) = -\frac{1}{N}\sum_{i=1}^{N} \Big[y_i \ln \hat{p}_i + (1 - y_i)\ln(1 - \hat{p}_i)\Big] + \frac{\lambda}{2}\lVert \mathbf{w} \rVert_2^2$$

- **Gradient cực gọn:** Áp dụng quy tắc dây chuyền ($\sigma'(z) = \hat{p}(1-\hat{p})$ triệt tiêu gọn mẫu số $\hat{p}(1-\hat{p})$ của đạo hàm loga!):
  $$\nabla_{\mathbf{w}} \mathcal{L} = \frac{1}{N} X^\top (\hat{\mathbf{p}} - \mathbf{y}) + \lambda \mathbf{w}, \qquad \frac{\partial \mathcal{L}}{\partial b} = \frac{1}{N}\sum_{i=1}^{N} (\hat{p}_i - y_i)$$
- **Chứng minh tính lồi toàn cục:** Lấy đạo hàm lần nữa theo $\mathbf{w}$ được ma trận Hessian:
  $$H = \frac{1}{N} X^\top D X + \lambda I_d, \qquad D = \operatorname{diag}\big(\hat{p}_1(1-\hat{p}_1), \dots, \hat{p}_N(1-\hat{p}_N)\big)$$
  Vì $\hat{p}_i \in (0, 1)$ nên $d_i = \hat{p}_i(1-\hat{p}_i) > 0$. Với mọi vector $\mathbf{u} \ne \mathbf{0}$: $\mathbf{u}^\top H \mathbf{u} = \frac{1}{N}\sum_{i=1}^N d_i (X\mathbf{u})_i^2 + \lambda \lVert \mathbf{u} \rVert_2^2 \ge \lambda \lVert \mathbf{u} \rVert_2^2 > 0$ (khi $\lambda > 0$)! Vậy $H$ xác định dương tại mọi nơi $\implies$ **Hồi quy Logistic không có cực tiểu địa phương giả hay điểm yên ngựa; Gradient Descent luôn hội tụ về nghiệm tối ưu toàn cục duy nhất!**

### 3.4. Ví dụ Tính tay Từng bước: Toán tử Soft-Thresholding & Ranh giới Logistic
1. **Tính tay Lasso Soft-Thresholding:** Giả sử cột đã chuẩn hóa $z_j = 1.0$, ngưỡng phạt $\lambda = 0.25$.
   - Đặc trưng mạnh 1 có tương quan $\rho_1 = +0.85 > 0.25 \implies w_1^* = 0.85 - 0.25 = \mathbf{+0.60}$.
   - Đặc trưng nhiễu 2 có tương quan $\rho_2 = -0.18$ ($\lvert -0.18 \rvert \le 0.25$) $\implies w_2^* = \mathbf{0.0}$ (bị loại bỏ hoàn toàn!).
2. **Tính tay Ranh giới Quyết định Logistic:** Sau khi huấn luyện mô hình duyệt vay vốn với $x_1$ (thu nhập chuẩn hóa), $x_2$ (tỷ lệ nợ chuẩn hóa), ta thu được $w_1 = 2.0, w_2 = -3.0, b = -0.5$.
   - Ngưỡng xác suất $\hat{p} \ge 0.5 \iff \sigma(z) \ge 0.5 \iff z = 2.0 x_1 - 3.0 x_2 - 0.5 \ge 0$ (một siêu phẳng tuyến tính!).
   - Với hồ sơ khách hàng $\mathbf{x} = [1.5, 0.5]^\top$: $z = 2(1.5) - 3(0.5) - 0.5 = 3.0 - 1.5 - 0.5 = +1.0$ (*tỷ số cược $e^{1.0} \approx 2.718$ lần nghiêng về trả nợ tốt*), xác suất $\hat{p} = \frac{1}{1 + e^{-1}} \approx \mathbf{0.7311}$ ($73.11\%$).

---

## 4. Triển khai Từ Đầu: Ridge, Lasso (Coordinate Descent) & Logistic Regression

```python
from __future__ import annotations
import math
import numpy as np


class RidgeRegressionScratch:
    """Hồi quy Ridge (L2) giải chính xác bằng hệ tuyến tính đối xứng (không phạt hệ số chệch bias)."""

    def __init__(self, lam: float = 1e-2) -> None:
        if lam < 0.0:
            raise ValueError("lam phải không âm")
        self.lam = lam
        self.w_: np.ndarray | None = None
        self.b_: float = 0.0

    def fit(self, X: np.ndarray, y: np.ndarray) -> RidgeRegressionScratch:
        n_samples, n_features = X.shape
        x_mean = np.mean(X, axis=0)
        y_mean = float(np.mean(y))
        Xc = X - x_mean
        yc = y - y_mean

        A = (Xc.T @ Xc) + (n_samples * self.lam) * np.eye(n_features, dtype=np.float64)
        rhs = Xc.T @ yc
        self.w_ = np.linalg.solve(A, rhs)
        self.b_ = y_mean - float(x_mean @ self.w_)
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        assert self.w_ is not None
        return X @ self.w_ + self.b_


def soft_threshold(rho: float, lam: float) -> float:
    if rho > lam:
        return rho - lam
    if rho < -lam:
        return rho + lam
    return 0.0


class LassoCoordinateDescentScratch:
    """Hồi quy Lasso (L1) bằng Hạ Tọa độ Chu kỳ + Cập nhật Phần dư Nhanh O(N) mỗi tọa độ."""

    def __init__(self, lam: float = 0.1, max_iters: int = 300, tol: float = 1e-7) -> None:
        self.lam = lam
        self.max_iters = max_iters
        self.tol = tol
        self.w_: np.ndarray | None = None
        self.b_: float = 0.0

    def fit(self, X: np.ndarray, y: np.ndarray) -> LassoCoordinateDescentScratch:
        n_samples, n_features = X.shape
        x_mean = np.mean(X, axis=0)
        y_mean = float(np.mean(y))
        Xc = (X - x_mean).astype(np.float64)
        yc = (y - y_mean).astype(np.float64)

        col_sq = np.mean(Xc ** 2, axis=0)
        w = np.zeros(n_features, dtype=np.float64)
        # Duy trì vector phần dư r = yc - Xc @ w để không phải nhân lại toàn ma trận ở mỗi cột j!
        residual = yc.copy()

        for _ in range(self.max_iters):
            max_delta = 0.0
            for j in range(n_features):
                if col_sq[j] <= 1e-15:
                    continue
                old_wj = w[j]
                # Khôi phục đóng góp của cột j vào phần dư r^{(-j)} = residual + Xc[:, j] * old_wj
                rho_j = float(np.dot(Xc[:, j], residual) / n_samples) + col_sq[j] * old_wj
                new_wj = soft_threshold(rho_j, self.lam) / float(col_sq[j])
                if new_wj != old_wj:
                    residual -= Xc[:, j] * (new_wj - old_wj)
                    w[j] = new_wj
                    max_delta = max(max_delta, abs(new_wj - old_wj))
            if max_delta <= self.tol:
                break

        self.w_ = w
        self.b_ = y_mean - float(x_mean @ w)
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        assert self.w_ is not None
        return X @ self.w_ + self.b_


class LogisticRegressionScratch:
    """Hồi quy Logistic Nhị phân ổn định số học (kèm phạt chuẩn L2 trên w, không phạt bias b)."""

    def __init__(self, lr: float = 0.2, lam: float = 1e-3, steps: int = 800) -> None:
        self.lr = lr
        self.lam = lam
        self.steps = steps
        self.w_: np.ndarray | None = None
        self.b_: float = 0.0

    @staticmethod
    def _stable_sigmoid(z: np.ndarray) -> np.ndarray:
        # Tách miền dấu của z để exp(...) không bao giờ nhận đối số dương > 0 gây OverflowError!
        out = np.empty_like(z, dtype=np.float64)
        pos = z >= 0.0
        out[pos] = 1.0 / (1.0 + np.exp(-z[pos]))
        exp_neg = np.exp(z[~pos])
        out[~pos] = exp_neg / (1.0 + exp_neg)
        return out

    def fit(self, X: np.ndarray, y: np.ndarray) -> LogisticRegressionScratch:
        n_samples, n_features = X.shape
        w = np.zeros(n_features, dtype=np.float64)
        b = 0.0

        for _ in range(self.steps):
            logits = X @ w + b
            probs = self._stable_sigmoid(logits)
            err = probs - y
            grad_w = (X.T @ err) / n_samples + self.lam * w
            grad_b = float(np.mean(err))
            w -= self.lr * grad_w
            b -= self.lr * grad_b

        self.w_ = w
        self.b_ = b
        return self

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        assert self.w_ is not None
        return self._stable_sigmoid(X @ self.w_ + self.b_)

    def predict(self, X: np.ndarray, threshold: float = 0.5) -> np.ndarray:
        return (self.predict_proba(X) >= threshold).astype(np.int64)


def run_linear_logistic_experiments() -> dict[str, int | float]:
    rng = np.random.default_rng(2026)

    # 1. Thí nghiệm Sparsity: 30 đặc trưng nhưng CHỈ 3 đặc trưng đầu có tín hiệu thật [3.0, -2.0, 1.5], 27 cột còn lại là nhiễu 0!
    X_reg = rng.normal(0.0, 1.0, size=(300, 30))
    true_w = np.zeros(30)
    true_w[:3] = [3.0, -2.0, 1.5]
    y_reg = X_reg @ true_w + 0.75 + rng.normal(0.0, 0.2, size=300)

    ridge = RidgeRegressionScratch(lam=0.1).fit(X_reg, y_reg)
    lasso = LassoCoordinateDescentScratch(lam=0.08).fit(X_reg, y_reg)

    ridge_exact_zeros = int(np.sum(np.abs(ridge.w_) == 0.0))
    lasso_exact_zeros = int(np.sum(np.abs(lasso.w_) == 0.0))
    # Ridge giữ cả 30 trọng số khác 0, trong khi Lasso tự động cắt hầu hết 27 cột nhiễu về ĐÚNG 0.0!
    assert ridge_exact_zeros == 0 and lasso_exact_zeros >= 24
    assert np.all(np.abs(lasso.w_[:3]) > 1.0)

    # 2. Thí nghiệm Phân loại Logistic trên hai đám mây Gaussian 2 chiều
    X_pos = rng.normal(loc=[1.5, 1.5], scale=0.9, size=(150, 2))
    X_neg = rng.normal(loc=[-1.5, -1.5], scale=0.9, size=(150, 2))
    X_clf = np.vstack([X_pos, X_neg])
    y_clf = np.concatenate([np.ones(150), np.zeros(150)])

    clf = LogisticRegressionScratch(lr=0.3, lam=1e-3, steps=500).fit(X_clf, y_clf)
    acc = float(np.mean(clf.predict(X_clf) == y_clf))
    assert acc > 0.94

    return {
        "ridge_exact_zero_weights": ridge_exact_zeros,
        "lasso_exact_zero_weights_out_of_27_noise": lasso_exact_zeros,
        "logistic_accuracy": round(acc, 4),
    }


if __name__ == "__main__":
    stats = run_linear_logistic_experiments()
    print("Lesson 02 Linear/Ridge/Lasso/Logistic verification:", stats)
```

---

## 5. Đối chiếu Bản Tự Cài vs `scikit-learn` (`Ridge`, `Lasso`, `LogisticRegression`)

| Khía cạnh | Bản tự cài (`Scratch`) | Thư viện chuẩn `scikit-learn` |
|---|---|---|
| Bộ giải `Ridge` | `np.linalg.solve` trên hệ chuẩn $d \times d$ | Tự chọn giữa phân rã Cholesky, SVD hoặc thuật toán lặp **Conjugate Gradient / LSQR** cho ma trận thưa hàng triệu chiều |
| Bộ giải `Lasso` | Coordinate Descent vòng lặp Python `O(iters * N * d)` | Cùng thuật toán Coordinate Descent nhưng viết bằng **Cython/C** biên dịch mã máy, nhanh hơn vòng lặp Python ~50–100 lần |
| Tham số chính quy hóa của `LogisticRegression` | Dùng hệ số phạt thuận $\lambda$ ($\lambda$ càng lớn phạt càng mạnh) | Dùng tham số nghịch đảo **`C = 1 / λ`** (`C` càng **nhỏ** phạt chính quy hóa càng **mạnh** — điểm rất dễ nhầm khi phỏng vấn & tinh chỉnh!) |

---

## 6. Các lỗi thường gặp (Common Mistakes)

1. **Phạt chính quy hóa lên cả hệ số chệch `b` (*intercept/bias*):** Nếu cộng $\lambda b^2$ vào hàm mất mát khi giá trị trung bình của nhãn $y$ là `1.000.000 VNĐ`, mô hình bị kéo lệch có hệ thống về `0`! Phải luôn tách riêng `b` khỏi phép phạt (hoặc dịch tâm dữ liệu về `0` như trong `RidgeRegressionScratch` ở trên).
2. **Áp dụng Ridge / Lasso mà quên Chuẩn hóa thang đo (`StandardScaler`) trước:** Vì $\lambda \sum_j w_j^2$ phạt mọi $w_j$ với cùng một hệ số $\lambda$, một cột đo bằng `km` (trọng số lớn) sẽ bị phạt nặng gấp $1.000.000$ lần so với chính cột đó đổi đơn vị sang `mét` (trọng số nhỏ đi $1.000$ lần)!
3. **Diễn giải trị tuyệt đối $\lvert w_j \rvert$ làm "độ quan trọng đặc trưng" khi các cột có cộng tuyến cao:** Nếu hai cột $x_1 \approx x_2$, mô hình tuyến tính có thể chia đôi trọng số hoặc gán đối dấu tùy ý; muốn đọc ý nghĩa hệ số phải kiểm tra cộng tuyến và chuẩn hóa thang đo trước.

---

## 7. Bài tập & Tài liệu tham khảo

- Làm **Bài 3.2** và **Bài 3.8** tại [exercises/module-03-exercises.md](../exercises/module-03-exercises.md).
- Nguồn tham khảo tại [references.md](../references.md) (*Scikit-learn Linear Models User Guide*, *Elements of Statistical Learning* Chương 3 & 4).

---
⬅️ [Bài 01 – Kỹ thuật Dữ liệu, SQL & Feature Pipeline](01-data-engineering-cleaning-feature-pipelines-and-sql.md) · ➡️ [Bài 03 – KNN, Naive Bayes & Máy Vector Hỗ trợ (SVM) từ Đầu](03-knn-naive-bayes-and-support-vector-machines-from-scratch.md)
