# Bài 03. K-Láng giềng Gần nhất (KNN), Naive Bayes và Máy Vector Hỗ trợ (SVM) từ Đầu

> **Một câu tóm tắt cốt lõi:** Ba thuật toán kinh điển này đại diện cho ba trường phái tư duy hoàn toàn khác biệt của Trí tuệ Nhân tạo: **KNN** suy luận theo độ tương đồng hình học cục bộ (tiền thân trực tiếp của Vector Search/RAG), **Naive Bayes** suy luận theo mô hình sinh xác suất Bayes, và **SVM** tối ưu hóa khoảng lề an toàn cực đại (*Maximum Margin*).

- **Mục tiêu học tập (Learning Objectives):**
  - Tự cài đặt **KNN** không dùng vòng lặp bằng đẳng thức ma trận khoảng cách bình phương, đồng thời chứng minh được bằng toán học **Lời nguyền Số chiều (*Curse of Dimensionality*)**.
  - Suy dẫn và cài đặt **Multinomial Naive Bayes** trên miền loga kèm **Làm trơn Laplace (*Additive Smoothing*)** để không bao giờ bị một từ mới nhân xác suất thành `0.0`.
  - Suy dẫn công thức độ rộng lề hình học $\frac{2}{\lVert \mathbf{w} \rVert_2}$ của **Support Vector Machine (SVM)**, tự cài đặt bộ phân loại SVM Lề mềm (*Soft-Margin Hinge Loss*) và giải thích được bản chất cùng chi phí bộ nhớ $O(N^2)$ của **Thủ thuật Nhân (*Kernel Trick* — RBF)**.
- **Kiến thức tiên quyết (Prerequisites):** [Module 02 – Bài 01 (Chuẩn & Khoảng cách)](../../02-mathematics-for-ml/lessons/01-vectors-norms-inner-products-and-geometric-intuition.md), [Bài 04 (Đạo hàm dưới vi phân)](../../02-mathematics-for-ml/lessons/04-calculus-partial-derivatives-chain-rule-jacobian-and-hessian.md), [Bài 05 (Định lý Bayes)](../../02-mathematics-for-ml/lessons/05-probability-statistics-and-bayes-for-ai.md).
- **Thời lượng tự học ước tính:** ~90 phút.

---

## 1. Đặt vấn đề thực tế (Problem Statement)

Mỗi bài toán thực tế đặt ra những ràng buộc rất khác nhau mà một đường thẳng Logistic đơn thuần không đáp ứng hết:
1. **Ranh giới phi tuyến cục bộ phức tạp:** Trên bản đồ tọa độ địa lý (kinh độ, vĩ độ) dự đoán giá thuê mặt bằng hay vùng phủ sóng, giá trị phụ thuộc trực tiếp vào vài căn nhà lân cận nhất quanh con phố đó (**KNN**). Nhưng tại sao cùng thuật toán KNN chạy tuyệt vời ở 3 chiều lại thất bại thảm hại khi đưa vào bảng dữ liệu 500 chiều có nhiều cột nhiễu?
2. **Phân loại văn bản siêu nhanh với rất ít dữ liệu nhãn:** Bạn chỉ có 200 email mẫu để lọc thư rác trên từ vựng 20.000 từ ($d \gg N$). Mô hình phức tạp sẽ học vẹt ngay lập tức, trong khi **Multinomial Naive Bayes** huấn luyện xong trong vài mili-giây chỉ bằng một lượt đếm tần suất và hoạt động làm baseline cực kỳ đáng gờm!
3. **Tìm mặt phẳng phân cách có biên độ chịu nhiễu lớn nhất:** Giữa hai đám dữ liệu tách rời nhau, có vô số đường thẳng chia đúng 100% tập Train, nhưng đường thẳng nằm sát rạt một điểm dữ liệu sẽ đoán sai ngay khi điểm kiểm tra hơi rung nhẹ bởi nhiễu đo lường. Làm sao tìm được đường phân cách nằm **chính giữa với hành lang trống hai bên rộng nhất có thể** (**SVM**)?

---

## 2. Trực giác & Nền tảng Toán học ( kèm Ví dụ Tính tay Từng bước)

### 2.1. K-Nearest Neighbors (KNN) & Chứng minh Lời nguyền Số chiều
KNN là thuật toán **Học lười (*Lazy / Instance-based Learning*)**: pha `fit` chỉ lưu nguyên tập dữ liệu $(X_{\text{train}}, \mathbf{y}_{\text{train}})$ tốn $O(1)$ tính toán nhưng giữ $O(Nd)$ bộ nhớ; pha `predict` tìm $k$ điểm gần mẫu truy vấn $\mathbf{z}$ nhất rồi bỏ phiếu đa số (phân loại) hoặc lấy trung bình (hồi quy).

- **Thủ thuật vector hóa Ma trận Khoảng cách Lô ($M$ truy vấn $\times N$ mẫu Train):** Không dùng 2 vòng `for` Python! Khai triển hằng đẳng thức tích vô hướng cho $Z \in \mathbb{R}^{M \times d}$ và $X \in \mathbb{R}^{N \times d}$:
  $$D_{ij}^2 = \lVert \mathbf{z}_i - \mathbf{x}_j \rVert_2^2 = \lVert \mathbf{z}_i \rVert_2^2 + \lVert \mathbf{x}_j \rVert_2^2 - 2 \mathbf{z}_i^\top \mathbf{x}_j$$
  *(Lưu ý kỹ thuật dấu phẩy động: khi $\mathbf{z}_i = \mathbf{x}_j$, sai số làm tròn IEEE 754 có thể cho ra `-1e-15`, nên luôn phải kẹp `np.maximum(D_sq, 0.0)` trước khi lấy căn!)*.
- **Chứng minh toán học Lời nguyền Số chiều (*Curse of Dimensionality*):** Xét khối lập phương đơn vị $[0, 1]^d$ có dữ liệu phân bố đều. Muốn một hình hộp con quanh điểm truy vấn gom được tỷ lệ $r = 10\%$ dữ liệu ($r = 0.10$), chiều dài mỗi cạnh hộp con phải là $\ell = r^{1/d}$:
  - Ở $d = 2$ chiều: $\ell = 0.10^{1/2} \approx 0.316$ (vẫn là vùng lân cận cục bộ).
  - Ở $d = 100$ chiều: $\ell = 0.10^{1/100} \approx \mathbf{0.9772}$ — muốn gom đủ 10% điểm, chiếc hộp phải trải dài tới **97.7% toàn bộ chiều rộng trên MỌI trục**! Khái niệm "láng giềng gần cục bộ" hoàn toàn tan biến vì mọi điểm trong không gian nhiều chiều đều nằm dạt ra vỏ ngoài và cách xa nhau xấp xỉ như nhau! *(Tại sao Vector Search cho LLM ở `d = 1536` vẫn chạy tốt? Vì văn bản ngôn ngữ tự nhiên nằm trên một **đa tạp nội tại — intrinsic manifold** số chiều thấp hơn rất nhiều chứ không phải nhiễu đều trên $[0, 1]^{1536}$!)*.

### 2.2. Naive Bayes (Mô hình Sinh & Làm trơn Laplace trên Miền Loga)
Ngược với Logistic Regression học trực tiếp $P(y \mid \mathbf{x})$ (*mô hình phân biệt — Discriminative*), Naive Bayes mô hình hóa cách từng lớp $c$ sinh ra đặc trưng $P(\mathbf{x} \mid y = c)$ (*mô hình sinh — Generative*) rồi lật ngược bằng Định lý Bayes. Giả định "ngây thơ" (*Naive*) coi các đặc trưng $x_1, \dots, x_d$ **độc lập có điều kiện khi đã biết nhãn $y = c$**:

$$P(y = c \mid \mathbf{x}) \propto P(y = c) \prod_{j=1}^{d} P(x_j \mid y = c) \iff \hat{c} = \arg\max_{c} \left[\ln P(y = c) + \sum_{j=1}^{d} \ln P(x_j \mid y = c)\right]$$

- **Làm trơn Laplace (*Additive Smoothing $\alpha > 0$*) cho Văn bản (Multinomial NB):** Nếu từ `"trúng_thưởng"` chưa từng xuất hiện trong các email sạch của tập Train ($N_{c, j} = 0$), ước lượng tần suất thô $P(w_j \mid c) = 0$ sẽ kéo tích bằng `0` (hoặc $\ln 0 = -\infty$) xóa sạch mọi bằng chứng khác! Cộng $\alpha$ lượt đếm ảo (thường $\alpha = 1$) cho toàn bộ từ vựng kích thước $V$:
  $$\hat{\theta}_{c, j} = \frac{N_{c, j} + \alpha}{\sum_{v=1}^{V} N_{c, v} + \alpha V}$$

- **Ví dụ Tính tay Naive Bayes Lọc Spam:** Tập từ vựng $V = 3$ từ `{0: "họp", 1: "báo_cáo", 2: "km_sốc"}`. Tiên nghiệm $P(\text{Spam}) = 0.5, P(\text{Ham}) = 0.5$. Tổng từ trong lớp Spam là $4$ (`[0, 1, 3]`), tổng từ trong lớp Ham là $4$ (`[2, 2, 0]`). Dùng $\alpha = 1$ (mẫu số $= 4 + 1\times 3 = 7$):
  - Xác suất từ trong Spam: $\boldsymbol{\theta}_{\text{Spam}} = \left[\frac{1}{7}, \frac{2}{7}, \frac{4}{7}\right]$; trong Ham: $\boldsymbol{\theta}_{\text{Ham}} = \left[\frac{3}{7}, \frac{3}{7}, \frac{1}{7}\right]$.
  - Email mới có nội dung `"báo_cáo km_sốc"` ($\mathbf{x} = [0, 1, 1]$):
    - Điểm Spam: $\ln(0.5) + 1\ln\frac{2}{7} + 1\ln\frac{4}{7} = \ln(0.5 \times \frac{8}{49}) = \ln\frac{4}{49}$.
    - Điểm Ham: $\ln(0.5) + 1\ln\frac{3}{7} + 1\ln\frac{1}{7} = \ln(0.5 \times \frac{3}{49}) = \ln\frac{1.5}{49}$.
    - Hậu nghiệm chuẩn hóa: $P(\text{Spam} \mid \mathbf{x}) = \frac{4}{4 + 1.5} = \frac{4}{5.5} = \mathbf{\frac{8}{11} \approx 72.73\%} \implies$ Phân loại là **Spam** (nhờ làm trơn Laplace, lớp Ham không bị chết về `0%` dù từ `"km_sốc"` có lượt đếm gốc bằng `0`!).

### 2.3. Support Vector Machine (SVM): Cực đại hóa Lề & Hinge Loss
Quy ước nhãn nhị phân $y_i \in \{-1, +1\}$. Siêu phẳng phân cách $\mathbf{w}^\top \mathbf{x} + b = 0$ được co giãn chuẩn hóa sao cho hai biên lề hỗ trợ đi qua các điểm gần nhất (*Support Vectors*) có phương trình $\mathbf{w}^\top \mathbf{x}_+ + b = +1$ và $\mathbf{w}^\top \mathbf{x}_- + b = -1$.
- **Độ rộng hành lang lề (*Geometric Margin*):** Trừ hai phương trình ta có $\mathbf{w}^\top (\mathbf{x}_+ - \mathbf{x}_-) = 2$. Chiếu đoạn nối $(\mathbf{x}_+ - \mathbf{x}_-)$ lên vector pháp tuyến đơn vị $\frac{\mathbf{w}}{\lVert \mathbf{w} \rVert_2}$, khoảng cách vuông góc giữa hai biên lề chính là:
  $$\gamma = \frac{\mathbf{w}^\top (\mathbf{x}_+ - \mathbf{x}_-)}{\lVert \mathbf{w} \rVert_2} = \frac{2}{\lVert \mathbf{w} \rVert_2}$$
  **Cực đại hóa độ rộng lề $\frac{2}{\lVert \mathbf{w} \rVert_2}$ hoàn toàn tương đương với cực tiểu hóa $\frac{1}{2}\lVert \mathbf{w} \rVert_2^2$!**
- **SVM Lề mềm (*Soft-Margin*) & Hàm mất mát Bản lề (*Hinge Loss*):** Khi dữ liệu thực tế có nhiễu chồng lấn không tách tuyến tính tuyệt đối, ta phạt các điểm lấn vào trong hành lang lề ($y_i(\mathbf{w}^\top \mathbf{x}_i + b) < 1$) bằng hàm Hinge Loss lồi:
  $$\mathcal{L}_{\text{SVM}}(\mathbf{w}, b) = \frac{\lambda}{2}\lVert \mathbf{w} \rVert_2^2 + \frac{1}{N}\sum_{i=1}^{N} \max\big(0,\; 1 - y_i(\mathbf{w}^\top \mathbf{x}_i + b)\big)$$
  Chú ý tính thưa của đạo hàm dưới vi phân (*subgradient*): **mọi điểm đã nằm đúng phía và cách xa lề ($y_i(\mathbf{w}^\top \mathbf{x}_i + b) > 1$) đều có loss = $0$ và gradient = $\mathbf{0}$** — nghĩa là nghiệm của SVM chỉ phụ thuộc duy nhất vào các **Support Vectors** nằm trên hoặc lấn vào biên lề!
- **Thủ thuật Nhân (*Kernel Trick* — RBF $K(\mathbf{x}, \mathbf{z}) = \exp(-\gamma \lVert \mathbf{x} - \mathbf{z} \rVert_2^2)$):** Ở dạng đối ngẫu Lagrange, dữ liệu chỉ xuất hiện dưới dạng tích vô hướng $\mathbf{x}_i^\top \mathbf{x}_j$. Thay tích vô hướng bằng hàm nhân xác định dương $K(\mathbf{x}_i, \mathbf{x}_j) = \langle \phi(\mathbf{x}_i), \phi(\mathbf{x}_j) \rangle$ tương đương chiếu ngầm dữ liệu lên không gian vô hạn chiều để cắt tuyến tính dữ liệu đồng tâm hình tròn mà không cần tính $\phi(\mathbf{x})$! **Giới hạn kỹ thuật:** Ma trận Gram $K \in \mathbb{R}^{N \times N}$ tốn **$O(N^2)$ bộ nhớ và $O(N^2 \dots N^3)$ thời gian** — với $N = 200.000$ mẫu, riêng ma trận $K$ `float64` đã tốn `320 GB RAM`, nên Kernel SVM chỉ phù hợp dữ liệu vừa ($N \lesssim 30.000$), còn dữ liệu lớn dùng GBDT hoặc Mạng nơ-ron!

```mermaid
flowchart LR
    SV["Support Vectors (y_i*(w^T x_i + b) <= 1)<br/>Các điểm nằm trên hoặc lấn vào lề"] -->|"Đóng góp Subgradient != 0"| Plane["Siêu phẳng Cực đại Lề w^T x + b = 0<br/>Độ rộng hành lang = 2 / ||w||_2"]
    Far["Các điểm ở xa an toàn (y_i*(w^T x_i + b) > 1)"] -->|"Hinge Loss = 0, Gradient = 0"| Ignore["Không làm xê dịch siêu phẳng!<br/>(Kháng các điểm xa biên hơn bình phương sai số)"]
```

---

## 3. Triển khai Từ Đầu: Vectorized KNN, Multinomial Naive Bayes & Soft-Margin SVM

```python
from __future__ import annotations
import math
import numpy as np


class KNNClassifierScratch:
    """Bộ phân loại KNN tính khoảng cách Euclid theo lô không vòng lặp kép Python."""

    def __init__(self, k: int = 5) -> None:
        if k < 1:
            raise ValueError("k phải >= 1")
        self.k = k
        self.X_train_: np.ndarray | None = None
        self.y_train_: np.ndarray | None = None
        self.n_classes_: int = 0

    def fit(self, X: np.ndarray, y: np.ndarray) -> KNNClassifierScratch:
        self.X_train_ = np.asarray(X, dtype=np.float64)
        self.y_train_ = np.asarray(y, dtype=np.int64)
        self.n_classes_ = int(np.max(self.y_train_)) + 1
        return self

    def predict(self, X_query: np.ndarray) -> np.ndarray:
        assert self.X_train_ is not None and self.y_train_ is not None
        Z = np.asarray(X_query, dtype=np.float64)
        # ||z_i - x_j||^2 = ||z_i||^2 + ||x_j||^2 - 2 z_i . x_j
        z_sq = np.sum(Z ** 2, axis=1, keepdims=True)         # (M, 1)
        x_sq = np.sum(self.X_train_ ** 2, axis=1)[None, :]   # (1, N)
        dists_sq = np.maximum(z_sq + x_sq - 2.0 * (Z @ self.X_train_.T), 0.0)

        # argpartition tìm top-k trong O(N) thay vì argsort toàn mảng O(N log N)!
        nn_idx = np.argpartition(dists_sq, kth=self.k - 1, axis=1)[:, : self.k]
        nn_labels = self.y_train_[nn_idx]  # (M, k)

        preds = np.empty(len(Z), dtype=np.int64)
        for i in range(len(Z)):
            preds[i] = int(np.argmax(np.bincount(nn_labels[i], minlength=self.n_classes_)))
        return preds


class MultinomialNaiveBayesScratch:
    """Bộ phân loại văn bản Multinomial Naive Bayes trên miền Loga kèm làm trơn Laplace."""

    def __init__(self, alpha: float = 1.0) -> None:
        if alpha <= 0.0:
            raise ValueError("Hệ số làm trơn alpha phải > 0")
        self.alpha = alpha
        self.class_log_prior_: np.ndarray | None = None
        self.feature_log_prob_: np.ndarray | None = None

    def fit(self, X_counts: np.ndarray, y: np.ndarray) -> MultinomialNaiveBayesScratch:
        n_samples, vocab_size = X_counts.shape
        n_classes = int(np.max(y)) + 1
        class_counts = np.zeros(n_classes, dtype=np.float64)
        smoothed_word_counts = np.full((n_classes, vocab_size), self.alpha, dtype=np.float64)

        for c in range(n_classes):
            mask = y == c
            class_counts[c] = float(np.sum(mask))
            smoothed_word_counts[c] += np.sum(X_counts[mask], axis=0)

        self.class_log_prior_ = np.log(class_counts / n_samples)
        self.feature_log_prob_ = np.log(
            smoothed_word_counts / np.sum(smoothed_word_counts, axis=1, keepdims=True)
        )
        return self

    def predict_proba(self, X_counts: np.ndarray) -> np.ndarray:
        assert self.class_log_prior_ is not None and self.feature_log_prob_ is not None
        # log P(c) + sum_j x_ij * log P(w_j | c) = prior + X @ log_prob^T
        joint_log_likelihood = X_counts @ self.feature_log_prob_.T + self.class_log_prior_
        m = np.max(joint_log_likelihood, axis=1, keepdims=True)
        exp_shifted = np.exp(joint_log_likelihood - m)
        return exp_shifted / np.sum(exp_shifted, axis=1, keepdims=True)


class LinearSVMScratch:
    """Bộ phân loại Soft-Margin Linear SVM tối ưu Hinge Loss bằng Mini-batch Subgradient Descent."""

    def __init__(self, lam: float = 1e-2, lr: float = 0.05, epochs: int = 200, seed: int = 0) -> None:
        self.lam = lam
        self.lr = lr
        self.epochs = epochs
        self.seed = seed
        self.w_: np.ndarray | None = None
        self.b_: float = 0.0

    def fit(self, X: np.ndarray, y_binary: np.ndarray) -> LinearSVMScratch:
        # Chuẩn hóa nhãn {0, 1} hoặc {-1, +1} về {-1.0, +1.0}
        y = np.where(y_binary > 0, 1.0, -1.0)
        n_samples, n_features = X.shape
        rng = np.random.default_rng(self.seed)
        w = np.zeros(n_features, dtype=np.float64)
        b = 0.0
        batch_size = min(32, n_samples)

        for epoch in range(1, self.epochs + 1):
            step_lr = self.lr / (1.0 + 0.01 * epoch)
            perm = rng.permutation(n_samples)
            for start in range(0, n_samples, batch_size):
                idx = perm[start : start + batch_size]
                Xb, yb = X[idx], y[idx]
                margins = yb * (Xb @ w + b)
                violated = margins < 1.0  # Chỉ các Support Vector lấn lề mới sinh đạo hàm Hinge!
                if np.any(violated):
                    grad_w = self.lam * w - (Xb[violated].T @ yb[violated]) / len(idx)
                    grad_b = -float(np.sum(yb[violated])) / len(idx)
                else:
                    grad_w = self.lam * w
                    grad_b = 0.0
                w -= step_lr * grad_w
                b -= step_lr * grad_b

        self.w_ = w
        self.b_ = b
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        assert self.w_ is not None
        return ((X @ self.w_ + self.b_) >= 0.0).astype(np.int64)


def run_knn_nb_svm_experiments() -> dict[str, float]:
    # 1. Kiểm chứng ví dụ tính tay Naive Bayes Lọc Spam -> P(Spam | x) = 8 / 11 ≈ 0.727273
    X_words = np.array([[2, 2, 0], [0, 1, 3]], dtype=np.float64)  # Lớp 0 = Ham, Lớp 1 = Spam
    y_words = np.array([0, 1], dtype=np.int64)
    nb = MultinomialNaiveBayesScratch(alpha=1.0).fit(X_words, y_words)
    prob_spam = float(nb.predict_proba(np.array([[0.0, 1.0, 1.0]]))[0, 1])
    assert math.isclose(prob_spam, 8.0 / 11.0, rel_tol=1e-12)

    # 2. Thực nghiệm Lời nguyền số chiều trên KNN:
    # Nhãn thật CHỈ phụ thuộc 2 tọa độ đầu; khi ghép thêm 200 tọa độ nhiễu Gaussian chuẩn, KNN bị nhiễu khoảng cách đánh gục!
    rng = np.random.default_rng(99)
    X_core = rng.normal(0.0, 1.0, size=(400, 2))
    y_core = ((X_core[:, 0] + X_core[:, 1]) > 0.0).astype(np.int64)
    X_high_dim = np.hstack([X_core, rng.normal(0.0, 1.0, size=(400, 200))])

    knn_2d = KNNClassifierScratch(k=5).fit(X_core[:300], y_core[:300])
    knn_202d = KNNClassifierScratch(k=5).fit(X_high_dim[:300], y_core[:300])
    svm_202d = LinearSVMScratch(lam=0.05, lr=0.05, epochs=250).fit(X_high_dim[:300], y_core[:300])

    acc_knn_2d = float(np.mean(knn_2d.predict(X_core[300:]) == y_core[300:]))
    acc_knn_202d = float(np.mean(knn_202d.predict(X_high_dim[300:]) == y_core[300:]))
    acc_svm_202d = float(np.mean(svm_202d.predict(X_high_dim[300:]) == y_core[300:]))

    assert acc_knn_2d > 0.92 and acc_knn_202d < 0.70 and acc_svm_202d > acc_knn_202d + 0.12
    return {
        "hand_calc_spam_prob": round(prob_spam, 4),
        "knn_acc_2d": round(acc_knn_2d, 3),
        "knn_acc_202d_curse": round(acc_knn_202d, 3),
        "linear_svm_acc_202d": round(acc_svm_202d, 3),
    }


if __name__ == "__main__":
    res = run_knn_nb_svm_experiments()
    print("Lesson 03 KNN / Naive Bayes / SVM verification:", res)
```

---

## 4. So sánh Toàn diện 3 Thuật toán & Đối chiếu `scikit-learn`

| Thuật toán | Tốc độ Train / Tốc độ Suy luận | Khả năng chịu chiều cao ($d$ lớn) | Điểm mạnh & Điểm yếu thực tế | Lớp chuẩn trong `scikit-learn` |
|---|---|---|---|---|
| **KNN** | Train $O(1)$ / Suy luận chậm **$O(Nd)$** mỗi truy vấn! | **Kém** khi có nhiều cột nhiễu (*Curse of Dimensionality*) | Rất trực quan cho không gian nhúng sạch thấp/trung chiều; muốn nhanh trên hàng triệu điểm phải dùng chỉ mục gần đúng **ANN / HNSW** (Module 09) | `KNeighborsClassifier` (hỗ trợ `KDTree` / `BallTree` cho $d \lesssim 20$) |
| **Multinomial Naive Bayes** | Train **$O(Nd)$** (1 lượt đếm) / Suy luận **$O(Cd)$** cực nhanh | **Rất tốt** trên ma trận đếm văn bản thưa hàng chục nghìn từ | Baseline tốc độ tia chớp; nhưng xác suất đầu ra thường bị đẩy sát `0` hoặc `1` (*kém hiệu chuẩn — poorly calibrated*) do giả định độc lập | `MultinomialNB`, `GaussianNB` |
| **SVM (Linear / RBF)** | Linear: **$O(Nd)$** (`LinearSVC`); Kernel RBF: **$O(N^2 d \dots N^3)$** | **Rất tốt** nhờ chính quy hóa cực đại lề $\lVert \mathbf{w} \rVert_2^2$ | Chống học vẹt tốt khi $d > N$; nhưng **không xuất trực tiếp xác suất** (phải khớp thêm hiệu chỉnh Platt Scaling tốn kém) và Kernel RBF không mở rộng được quá vài chục nghìn mẫu | `LinearSVC` (nhanh cho tuyến tính) vs `SVC(kernel="rbf")` (dùng `libsvm`) |

---

## 5. Các lỗi thường gặp (Common Mistakes)

1. **Dùng `SVC(kernel="rbf")` mặc định của `scikit-learn` trên bảng dữ liệu $N = 500.000$ dòng:** Tiến trình treo cứng hàng giờ vì `libsvm` giải bài toán quy hoạch bậc hai đối ngẫu bậc siêu tuyến tính theo $N$. Với dữ liệu lớn cần tuyến tính hãy dùng `LinearSVC` hoặc `SGDClassifier(loss="hinge")`; nếu cần phi tuyến hãy dùng GBDT (Bài 04)!
2. **Chọn $k$ chẵn cho KNN phân loại nhị phân hoặc chọn $k = 1$ trên dữ liệu nhiễu:** $k = 1$ tạo ranh giới Voronoi lởm chởm học vẹt từng hạt nhiễu (phương sai cực đại); $k$ chẵn dễ dẫn tới hòa phiếu `50–50`.
3. **Tin vào giá trị xác suất tuyệt đối `predict_proba` của Naive Bayes để ra quyết định tài chính:** Vì một từ xuất hiện lặp lại được nhân lũy thừa độc lập, Naive Bayes rất hay báo tự tin `0.9999` dù xác suất thực chỉ `0.70`.

---

## 6. Bài tập & Tài liệu tham khảo

- Làm **Bài 3.3** và **Bài 3.8** tại [exercises/module-03-exercises.md](../exercises/module-03-exercises.md).
- Nguồn tham khảo tại [references.md](../references.md) (*Scikit-learn SVM & Naive Bayes User Guide*, bài báo gốc *Support-Vector Networks* của Cortes & Vapnik, 1995).

---
⬅️ [Bài 02 – Hồi quy Tuyến tính, Logistic & Regularization](02-linear-and-logistic-regression-with-regularization-from-scratch.md) · ➡️ [Bài 04 – Cây Quyết định, Random Forest & Gradient Boosting / XGBoost từ Đầu](04-decision-trees-random-forest-and-gradient-boosting-from-scratch.md)
