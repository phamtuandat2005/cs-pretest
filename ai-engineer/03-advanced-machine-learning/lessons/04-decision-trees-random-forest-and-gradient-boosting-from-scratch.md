# Bài 04. Cây Quyết định (CART), Random Forest và Gradient Boosting / Nguyên lý XGBoost từ Đầu

> **Một câu tóm tắt cốt lõi:** Một cây quyết định sâu đơn lẻ rất dễ học vẹt nhiễu, nhưng khi kết hợp hàng trăm cây qua hai chiến lược đối lập — **Random Forest** trồng nhiều cây độc lập song song để **giảm phương sai**, hoặc **Gradient Boosting (XGBoost/LightGBM)** trồng nối tiếp từng cây nông sửa sai đạo hàm bậc nhất/bậc hai của cây trước để **giảm độ chệch** — bạn có trong tay vũ khí thống trị tuyệt đối mảng dữ liệu dạng bảng (*Tabular AI*).

- **Mục tiêu học tập (Learning Objectives):**
  - Tự tính tay độ vẩn **Gini Impurity**, **Shannon Entropy**, độ giảm phương sai và tự cài đặt thuật toán dựng cây nhị phân tham lam **CART (*Classification and Regression Trees*)** từ đầu.
  - Chứng minh công thức phương sai tổ hợp $\operatorname{Var}(\bar{f}) = \rho\sigma^2 + \frac{1 - \rho}{B}\sigma^2$ để hiểu vì sao **Random Forest** phải lấy mẫu ngẫu nhiên **cả dòng (Bootstrap)** lẫn **cột (`max_features`)** nhằm bẻ gãy hệ số tương quan $\rho$ giữa các cây.
  - Hiểu sâu bản chất của **Gradient Boosted Decision Trees (GBDT)** là *"Gradient Descent trong không gian hàm số"*, tự cài đặt GBDT từ đầu và suy dẫn công thức khai triển Taylor bậc hai $(G, H)$ của **XGBoost**.
- **Kiến thức tiên quyết (Prerequisites):** [Module 02 – Bài 04 (Khai triển Taylor & Hessian)](../../02-mathematics-for-ml/lessons/04-calculus-partial-derivatives-chain-rule-jacobian-and-hessian.md), [Bài 05 (Phương sai & Entropy)](../../02-mathematics-for-ml/lessons/05-probability-statistics-and-bayes-for-ai.md).
- **Thời lượng tự học ước tính:** ~95 phút.

---

## 1. Đặt vấn đề thực tế (Problem Statement)

Trên dữ liệu bảng thực tế (chấm điểm tín dụng ngân hàng, dự báo nhu cầu chuỗi cung ứng, ước tính tỷ lệ nhấp quảng cáo CTR), các đặc trưng hỗn tạp có tương tác phi tuyến kiểu ngưỡng rất sắc: *"Nếu `tuổi < 23` **VÀ** `số_lần_trễ_hạn >= 2` thì rủi ro tăng vọt, ngược lại nếu `có_tài_sản_đảm_bảo = 1` thì an toàn"*.
- Mô hình tuyến tính / Logistic không tự học được phép giao logic `AND / XOR` nếu bạn không ngồi ghép tay từng cặp biến.
- Một **Cây Quyết định (CART)** tự động chia cắt không gian bằng các nhát cắt song song trục để bắt gọn mọi tương tác phi tuyến và bất biến hoàn toàn với thang đo dữ liệu! Thế nhưng nếu để cây mọc tự do tới khi mỗi lá chỉ chứa 1 mẫu, cây sẽ đạt `100%` trên tập Train nhưng đoán sai be bét khi dữ liệu hơi xê dịch (phương sai cực cao).

Làm thế nào biến những "cây quyết định không ổn định" này thành cỗ máy dự đoán mạnh mẽ nhất trên dữ liệu bảng? Câu trả lời nằm ở **Ensemble Learning**: **Bagging (Random Forest)** và **Boosting (GBDT / XGBoost)**.

---

## 2. Trực giác & Sơ đồ Đối chiếu: Bagging Song song vs Boosting Nối tiếp

```mermaid
flowchart TD
    subgraph RF["1. Random Forest (Bagging + Subspace: GIẢM PHƯƠNG SAI)"]
        D1["Tập Train gốc"] --> B1["Bootstrap 1 + Cột ngẫu nhiên -> Cây SÂU T_1"]
        D1 --> B2["Bootstrap 2 + Cột ngẫu nhiên -> Cây SÂU T_2"]
        D1 --> B3["Bootstrap B + Cột ngẫu nhiên -> Cây SÂU T_B"]
        B1 & B2 & B3 --> Avg["Lấy Trung bình / Bỏ phiếu Đa số<br/>(Các cây trồng SONG SONG độc lập; tăng B không gây overfit!)"]
    end
    subgraph GBDT["2. Gradient Boosting / XGBoost (Boosting: GIẢM ĐỘ CHỆCH)"]
        F0["Dự đoán gốc F_0(x) = hằng số"] -->|"Tính giả phần dư r_1 = -dL / dF_0"| T1["Cây NÔNG h_1(x) học khớp lỗi r_1"]
        T1 -->|"Cập nhật F_1 = F_0 + nu * h_1"| R2["Tính lỗi còn sót r_2 = -dL / dF_1"]
        R2 --> T2["Cây NÔNG h_2(x) sửa lỗi của F_1...<br/>(Trồng NỐI TIẾP; tăng quá nhiều cây không kiểm soát CÓ THỂ overfit!)"]
    end
```

---

## 3. Nền tảng Toán học & Ví dụ Tính tay Từng bước

### 3.1. Tiêu chuẩn Chia Nhánh Tham lam của Cây CART
Tại một nút chứa tập mẫu $S$ kích thước $N_S$, thuật toán quét qua từng đặc trưng $j$ và ngưỡng cắt $t$ chia $S$ thành nhánh trái $S_L = \{\mathbf{x} \in S : x_j \le t\}$ và nhánh phải $S_R = \{\mathbf{x} \in S : x_j > t\}$ sao cho **độ bất thuần khiết trung bình có trọng số sau khi chia là nhỏ nhất**:

$$\operatorname{Gain}(S, j, t) = I(S) - \left(\frac{N_L}{N_S} I(S_L) + \frac{N_R}{N_S} I(S_R)\right)$$

Trong đó hàm đo độ vẩn $I(S)$ là:
- **Cho Phân loại ($p_c$ là tỷ lệ lớp $c$ trong nút $S$):**
  - **Gini Impurity:** $I_{\text{Gini}}(S) = 1 - \sum_{c=1}^{C} p_c^2$ (bằng $0$ khi nút thuần nhất 100% một lớp; đạt đỉnh $0.5$ ở nhị phân `50–50`; không tốn phép tính `log`!).
  - **Entropy:** $I_{\text{Ent}}(S) = -\sum_{c=1}^{C} p_c \ln p_c$.
- **Cho Hồi quy:** $I_{\text{MSE}}(S) = \frac{1}{N_S}\sum_{i \in S} (y_i - \bar{y}_S)^2$ (phương sai nhãn trong nút, với giá trị dự đoán tại lá là trung bình $\bar{y}_S$).

#### Ví dụ Tính tay Chọn Ngưỡng Cắt Gini
Nút gốc có $6$ hồ sơ vay: $3$ Tốt (`+`), $3$ Xấu (`-`) $\implies p_+ = 0.5, p_- = 0.5 \implies I_{\text{Gini}}(S) = 1 - (0.5^2 + 0.5^2) = \mathbf{0.50}$.
Xét nhát cắt `thu_nhập <= 15 triệu` chia thành:
- Nhánh trái $S_L$ ($4$ mẫu): $1$ Tốt, $3$ Xấu $\implies I_{\text{Gini}}(S_L) = 1 - \left((\frac{1}{4})^2 + (\frac{3}{4})^2\right) = 1 - \frac{10}{16} = 0.375$.
- Nhánh phải $S_R$ ($2$ mẫu): $2$ Tốt, $0$ Xấu (thuần nhất tuyệt đối!) $\implies I_{\text{Gini}}(S_R) = 1 - (1^2 + 0^2) = 0.0$.
- Độ lợi thông tin Gini: $\operatorname{Gain} = 0.50 - \left(\frac{4}{6}\times 0.375 + \frac{2}{6}\times 0.0\right) = 0.50 - 0.25 = \mathbf{0.25}$!

### 3.2. Toán học của Random Forest: Bootstrap Out-of-Bag & Công thức Tương quan $\rho$
1. **Xác suất Mẫu Ngoài Bao (*Out-of-Bag — OOB*):** Khi rút ngẫu nhiên $N$ lần **có hoàn lại** từ $N$ mẫu để trồng 1 cây, xác suất một mẫu cụ thể không được bốc trúng lần nào là $\left(1 - \frac{1}{N}\right)^N \xrightarrow{N \to \infty} e^{-1} \approx \mathbf{36.8\%}$. Nhờ đó mỗi cây nhìn thấy ~`63.2%` mẫu riêng biệt và có sẵn `36.8%` mẫu OOB để kiểm định chéo miễn phí!
2. **Tại sao chỉ Bootstrap dòng vẫn chưa đủ mà phải lấy ngẫu nhiên tập con cột (`max_features = int(sqrt(d))`)?**
   Giả sử ta lấy trung bình dự đoán của $B$ cây $\bar{f} = \frac{1}{B}\sum_{b=1}^{B} T_b(\mathbf{x})$, mỗi cây có phương sai $\sigma^2$ và hệ số tương quan đôi một giữa hai cây bất kỳ là $\rho \in [0, 1]$. Tính phương sai của trung bình:
   $$\operatorname{Var}(\bar{f}) = \frac{1}{B^2}\left(\sum_{b=1}^{B} \sigma^2 + \sum_{b \ne k} \rho \sigma^2\right) = \frac{B\sigma^2 + B(B-1)\rho\sigma^2}{B^2} = \underbrace{\rho \sigma^2}_{\text{KHÔNG GIẢM khi } B \to \infty!} + \frac{1 - \rho}{B}\sigma^2$$
   Nếu có 1 cột đặc trưng quá nổi trội, mọi cây Bootstrap đều chọn đúng cột đó ngay ở đỉnh gốc khiến các cây giống hệt nhau ($\rho \approx 0.9$), nên dù trồng $B = 10.000$ cây phương sai vẫn kẹt ở $0.9\sigma^2$! Bằng cách tại **mỗi nút cắt chỉ cho phép xét ngẫu nhiên $m \approx \sqrt{d}$ cột**, Random Forest ép các cây phải khai thác các góc nhìn khác nhau, kéo $\rho$ giảm mạnh xuống gần $0$!

### 3.3. Toán học của Gradient Boosting & Khai triển Bậc hai của XGBoost
Xây dựng mô hình cộng dồn $F_M(\mathbf{x}) = F_0(\mathbf{x}) + \sum_{m=1}^{M} \nu \, h_m(\mathbf{x})$ (với hệ số co *learning rate / shrinkage* $\nu \in (0, 1]$, thường `0.03..0.1`).
- **GBDT cổ điển (Friedman, 2001 — Bậc nhất):** Tại bước $m$, coi vector dự đoán tại $N$ điểm dữ liệu $\mathbf{F}_{m-1} = [F_{m-1}(\mathbf{x}_1), \dots, F_{m-1}(\mathbf{x}_N)]^\top$ như biến số, hướng giảm hàm mất mát $\sum_{i=1}^N \ell(y_i, F(\mathbf{x}_i))$ chính là đạo hàm âm (**giả phần dư — *pseudo-residuals***):
  $$r_{im} = -\left[\frac{\partial \ell(y_i, F)}{\partial F}\right]_{F = F_{m-1}(\mathbf{x}_i)}$$
  *(Với hồi quy bình phương $\ell = \frac{1}{2}(y - F)^2$, $r_{im} = y_i - F_{m-1}(\mathbf{x}_i)$ đúng bằng phần dư thực tế; với phân loại nhị phân Log-Loss $\ell = -y\ln\sigma(F) - (1-y)\ln(1-\sigma(F))$, $r_{im} = y_i - \sigma(F_{m-1}(\mathbf{x}_i))$!)*. Sau đó ta khớp một cây hồi quy nông $h_m(\mathbf{x})$ (độ sâu `3..6`) để dự đoán $r_{im}$!
- **Bước đột phá của XGBoost (Chen & Guestrin, KDD 2016 — Taylor Bậc hai + Chính quy hóa Cây):**
  Khai triển Taylor bậc hai hàm mục tiêu tại bước $m$ kèm phạt số lá $T$ và chuẩn $L_2$ của trọng số lá $w_j$:
  $$\tilde{\mathcal{L}}^{(m)} = \sum_{i=1}^{N} \left[g_i h_m(\mathbf{x}_i) + \frac{1}{2} h_i \big(h_m(\mathbf{x}_i)\big)^2\right] + \gamma T + \frac{1}{2}\lambda \sum_{j=1}^{T} w_j^2$$
  với $g_i = \partial_{\hat{y}} \ell(y_i, \hat{y}^{(m-1)})$ và $h_i = \partial^2_{\hat{y}} \ell(y_i, \hat{y}^{(m-1)})$. Gom theo từng lá $I_j$ (đặt $G_j = \sum_{i \in I_j} g_i$, $H_j = \sum_{i \in I_j} h_i$), đây là một parabol đơn giản theo $w_j$, cho ra nghiệm trọng số lá tối ưu và độ lợi cắt nhánh chính xác:
  $$w_j^* = -\frac{G_j}{H_j + \lambda}, \qquad \operatorname{Gain}_{\text{XGB}} = \frac{1}{2}\left[\frac{G_L^2}{H_L + \lambda} + \frac{G_R^2}{H_R + \lambda} - \frac{(G_L + G_R)^2}{H_L + H_R + \lambda}\right] - \gamma$$
  Nếu $\operatorname{Gain}_{\text{XGB}} \le 0$ (độ giảm sai số không bù đắp nổi chi phí mở thêm lá $\gamma$), XGBoost tự động cắt tỉa nhánh!

---

## 4. Triển khai Từ Đầu: CART Tree, Random Forest & Gradient Boosting bằng NumPy

```python
from __future__ import annotations
from dataclasses import dataclass
import numpy as np


@dataclass
class _TreeNode:
    feature_idx: int = -1
    threshold: float = 0.0
    left: _TreeNode | None = None
    right: _TreeNode | None = None
    leaf_value: float = 0.0

    @property
    def is_leaf(self) -> bool:
        return self.left is None and self.right is None


class DecisionTreeRegressorScratch:
    """Cây hồi quy CART tự cài từ đầu (hỗ trợ lấy tập con cột ngẫu nhiên `max_features` cho Random Forest)."""

    def __init__(
        self,
        max_depth: int = 4,
        min_samples_split: int = 4,
        max_features: int | None = None,
        seed: int = 0,
    ) -> None:
        self.max_depth = max_depth
        self.min_samples_split = min_samples_split
        self.max_features = max_features
        self.rng = np.random.default_rng(seed)
        self.root_: _TreeNode | None = None

    def fit(self, X: np.ndarray, y: np.ndarray) -> DecisionTreeRegressorScratch:
        self.root_ = self._build(np.asarray(X, dtype=np.float64), np.asarray(y, dtype=np.float64), depth=0)
        return self

    def _build(self, X: np.ndarray, y: np.ndarray, depth: int) -> _TreeNode:
        n_samples, n_features = X.shape
        mean_val = float(np.mean(y))
        if depth >= self.max_depth or n_samples < self.min_samples_split or np.allclose(y, mean_val):
            return _TreeNode(leaf_value=mean_val)

        parent_sse = float(np.sum((y - mean_val) ** 2))
        best_gain = 0.0
        best_feat = -1
        best_thresh = 0.0

        k_feats = n_features if self.max_features is None else min(self.max_features, n_features)
        feat_candidates = self.rng.choice(n_features, size=k_feats, replace=False)

        for j in feat_candidates:
            col = X[:, j]
            order = np.argsort(col)
            col_sorted = col[order]
            y_sorted = y[order]

            # Tính tổng tích lũy O(N) để duyệt mọi điểm cắt ứng viên chỉ trong 1 lượt quét!
            prefix_sum = np.cumsum(y_sorted)[:-1]
            total_sum = float(np.sum(y_sorted))
            total_sq = float(np.sum(y_sorted ** 2))
            n_left = np.arange(1, n_samples, dtype=np.float64)
            n_right = n_samples - n_left

            valid_cut = col_sorted[:-1] < col_sorted[1:]
            if not np.any(valid_cut):
                continue

            right_sum = total_sum - prefix_sum
            # SSE_L + SSE_R = sum(y^2) - (S_L^2 / n_L + S_R^2 / n_R)
            child_sse = total_sq - (prefix_sum ** 2) / n_left - (right_sum ** 2) / n_right
            gains = np.where(valid_cut, parent_sse - child_sse, -1.0)
            idx = int(np.argmax(gains))
            if gains[idx] > best_gain:
                best_gain = float(gains[idx])
                best_feat = int(j)
                best_thresh = 0.5 * float(col_sorted[idx] + col_sorted[idx + 1])

        if best_feat == -1 or best_gain <= 1e-12:
            return _TreeNode(leaf_value=mean_val)

        left_mask = X[:, best_feat] <= best_thresh
        return _TreeNode(
            feature_idx=best_feat,
            threshold=best_thresh,
            left=self._build(X[left_mask], y[left_mask], depth + 1),
            right=self._build(X[~left_mask], y[~left_mask], depth + 1),
        )

    def _predict_one(self, node: _TreeNode, x: np.ndarray) -> float:
        while not node.is_leaf:
            node = node.left if x[node.feature_idx] <= node.threshold else node.right  # type: ignore[assignment]
        return node.leaf_value

    def predict(self, X: np.ndarray) -> np.ndarray:
        assert self.root_ is not None
        return np.array([self._predict_one(self.root_, row) for row in X], dtype=np.float64)


class RandomForestRegressorScratch:
    """Random Forest: Bootstrap dòng + lấy ngẫu nhiên tập con cột tại mỗi nút để khử tương quan rho."""

    def __init__(self, n_estimators: int = 25, max_depth: int = 7, max_features: int | None = None, seed: int = 42) -> None:
        self.n_estimators = n_estimators
        self.max_depth = max_depth
        self.max_features = max_features
        self.seed = seed
        self.trees_: list[DecisionTreeRegressorScratch] = []

    def fit(self, X: np.ndarray, y: np.ndarray) -> RandomForestRegressorScratch:
        n_samples, n_features = X.shape
        m_feats = self.max_features or max(1, int(np.sqrt(n_features)))
        rng = np.random.default_rng(self.seed)
        self.trees_ = []
        for b in range(self.n_estimators):
            boot_idx = rng.integers(0, n_samples, size=n_samples)
            tree = DecisionTreeRegressorScratch(
                max_depth=self.max_depth,
                max_features=m_feats,
                seed=self.seed + b + 1,
            ).fit(X[boot_idx], y[boot_idx])
            self.trees_.append(tree)
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        all_preds = np.column_stack([t.predict(X) for t in self.trees_])
        return np.mean(all_preds, axis=1)


class GradientBoostingBinaryClassifierScratch:
    """GBDT Phân loại Nhị phân từ đầu: trồng nối tiếp các cây nông khớp đạo hàm âm Log-Loss (y - p)."""

    def __init__(self, n_estimators: int = 40, learning_rate: float = 0.15, max_depth: int = 3) -> None:
        self.n_estimators = n_estimators
        self.learning_rate = learning_rate
        self.max_depth = max_depth
        self.init_logit_: float = 0.0
        self.trees_: list[DecisionTreeRegressorScratch] = []

    @staticmethod
    def _sigmoid(z: np.ndarray) -> np.ndarray:
        return np.where(z >= 0, 1.0 / (1.0 + np.exp(-z)), np.exp(z) / (1.0 + np.exp(z)))

    def fit(self, X: np.ndarray, y: np.ndarray) -> GradientBoostingBinaryClassifierScratch:
        p_pos = float(np.clip(np.mean(y), 1e-6, 1.0 - 1e-6))
        self.init_logit_ = float(np.log(p_pos / (1.0 - p_pos)))
        F = np.full(len(y), self.init_logit_, dtype=np.float64)
        self.trees_ = []

        for m in range(self.n_estimators):
            probs = self._sigmoid(F)
            pseudo_residuals = y - probs  # -d(BCE)/dF = y - sigmoid(F)
            tree = DecisionTreeRegressorScratch(max_depth=self.max_depth, seed=m).fit(X, pseudo_residuals)
            # Bước xấp xỉ Newton trên từng lá (h_i = p_i*(1-p_i)) hoặc cập nhật gradient co nu:
            F += self.learning_rate * tree.predict(X)
            self.trees_.append(tree)
        return self

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        F = np.full(len(X), self.init_logit_, dtype=np.float64)
        for tree in self.trees_:
            F += self.learning_rate * tree.predict(X)
        return self._sigmoid(F)


def run_tree_ensemble_experiments() -> dict[str, float]:
    rng = np.random.default_rng(2026)

    # 1. Hồi quy sóng sin nhiễu: 1 cây sâu (max_depth=12) bị overfit hạt nhiễu so với Random Forest 25 cây!
    X_tr = rng.uniform(-3.0, 3.0, size=(220, 4))
    y_tr = np.sin(2.0 * X_tr[:, 0]) + 0.5 * (X_tr[:, 1] ** 2) + rng.normal(0.0, 0.25, size=220)
    X_te = rng.uniform(-3.0, 3.0, size=(200, 4))
    y_te_clean = np.sin(2.0 * X_te[:, 0]) + 0.5 * (X_te[:, 1] ** 2)

    single_deep = DecisionTreeRegressorScratch(max_depth=12, min_samples_split=2).fit(X_tr, y_tr)
    rf = RandomForestRegressorScratch(n_estimators=30, max_depth=8, max_features=3).fit(X_tr, y_tr)

    mse_single = float(np.mean((single_deep.predict(X_te) - y_te_clean) ** 2))
    mse_rf = float(np.mean((rf.predict(X_te) - y_te_clean) ** 2))
    assert mse_rf < mse_single  # Random Forest giảm mạnh sai số phương sai so với 1 cây sâu!

    # 2. Bài toán XOR phi tuyến (không một mô hình tuyến tính nào tách nổi quá ~50%!) -> GBDT giải quyết gọn >95%!
    X_xor = rng.uniform(-1.0, 1.0, size=(320, 2))
    y_xor = ((X_xor[:, 0] * X_xor[:, 1]) > 0.0).astype(np.float64)
    gbdt = GradientBoostingBinaryClassifierScratch(n_estimators=45, learning_rate=0.2, max_depth=3).fit(
        X_xor[:240], y_xor[:240]
    )
    xor_acc = float(np.mean((gbdt.predict_proba(X_xor[240:]) >= 0.5) == y_xor[240:]))
    assert xor_acc > 0.92

    return {
        "single_deep_tree_test_mse": round(mse_single, 4),
        "random_forest_test_mse": round(mse_rf, 4),
        "gbdt_nonlinear_xor_acc": round(xor_acc, 4),
    }


if __name__ == "__main__":
    out = run_tree_ensemble_experiments()
    print("Lesson 04 CART / Random Forest / GBDT verification:", out)
```

---

## 5. Đối chiếu Bản Tự Cài vs Thư viện Thực tế (`HistGradientBoosting`, `XGBoost`, `LightGBM`)

1. **Tại sao `XGBoost` / `LightGBM` / `sklearn.ensemble.HistGradientBoostingClassifier` chạy trên 1 triệu dòng nhanh gấp hàng trăm lần thuật toán quét `argsort` chính xác?**
   Trong hàm `_build` ở trên, việc sắp xếp chính xác từng cột liên tục tốn $O(N \log N)$. Các thư viện GBDT công nghiệp hiện đại gom trước mỗi cột số thực vào **$256$ thùng lượng tử hóa (*Histogram Binning `uint8`*)** một lần duy nhất lúc đầu, giảm chi phí tìm điểm cắt tại mọi nút xuống chỉ còn **$O(256)$ phép cộng biểu đồ tần suất** (và còn dùng phép trừ histogram `Hist(Parent) - Hist(Left) = Hist(Right)` giảm một nửa thời gian)!
2. **Xử lý `NaN` bản địa (*Sparsity-aware Split Finding*):** XGBoost và LightGBM không bắt bạn phải điền khuyết thủ công mà tự thử đưa toàn bộ các dòng `NaN` sang nhánh Trái hoặc nhánh Phải lúc huấn luyện rồi học luôn **hướng rẽ mặc định (*default direction*)** tối ưu cho giá trị khuyết!

---

## 6. Các lỗi thường gặp (Common Mistakes)

1. **Dùng cây quyết định / Random Forest / XGBoost để ngoại suy xu hướng tăng tuyến tính ra ngoài miền dữ liệu huấn luyện (*Extrapolation*):** Vì mỗi lá cây chỉ trả ra một **hằng số trung bình** nằm trong phạm vi nhãn đã gặp lúc train, nếu giá nhà tập Train nằm trong `[1 tỷ .. 10 tỷ]` mà năm sau lạm phát đẩy đặc trưng vượt trần cũ, cây quyết định **bị chặn cứng tối đa ở `10 tỷ`** (không thể dự đoán `12 tỷ` nếu không trừ xu hướng *detrending* trước!).
2. **Tăng `max_depth = 15` cho Gradient Boosting giống như Random Forest:** Random Forest cần cây sâu (độ chệch thấp, phương sai cao) để trung bình hóa; ngược lại GBDT cần các **cây nông yếu (`max_depth = 3..6`)** kết hợp `learning_rate` nhỏ (`0.03..0.1`) và dừng sớm (*Early Stopping* trên tập Validation), nếu dùng cây sâu `15` GBDT sẽ học vẹt chỉ sau vài cây!

---

## 7. Bài tập & Tài liệu tham khảo

- Làm **Bài 3.4** (tính tay trọng số lá & độ lợi cắt nhánh bậc hai của XGBoost) tại [exercises/module-03-exercises.md](../exercises/module-03-exercises.md).
- Nguồn tham khảo tại [references.md](../references.md) (Bài báo *Random Forests* của Leo Breiman 2001; *Greedy Function Approximation: A Gradient Boosting Machine* của Friedman 2001; *XGBoost* của Chen & Guestrin, KDD 2016).

---
⬅️ [Bài 03 – KNN, Naive Bayes & SVM](03-knn-naive-bayes-and-support-vector-machines-from-scratch.md) · ➡️ [Bài 05 – Học Không Giám sát: K-Means, DBSCAN & Giảm chiều PCA từ Đầu](05-unsupervised-learning-kmeans-and-pca-from-scratch.md)
