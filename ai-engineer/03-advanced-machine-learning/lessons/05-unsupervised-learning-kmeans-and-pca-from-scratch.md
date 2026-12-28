# Bài 05. Học Không Giám sát: Phân cụm K-Means / K-Means++, Trực giác DBSCAN & Giảm chiều PCA từ Đầu

> **Một câu tóm tắt cốt lõi:** Phần lớn dữ liệu thô trên thế giới không hề có nhãn gán sẵn; Học không giám sát (*Unsupervised Learning*) giúp AI tự khám phá cấu trúc tiềm ẩn bên trong dữ liệu — gom nhóm các thực thể tương đồng bằng **K-Means++ / DBSCAN** và chắt lọc những trục thông tin cốt lõi bằng **Phân tích Thành phần Chính (PCA)**.

- **Mục tiêu học tập (Learning Objectives):**
  - Giải thích bản chất tối ưu hóa xen kẽ hai pha của **K-Means**, chứng minh hàm méo dạng (*Distortion / Inertia*) luôn giảm đơn điệu nhưng dễ kẹt ở cực tiểu địa phương xấu, và tự cài đặt thuật toán khởi tạo xác suất **K-Means++**.
  - Nhận diện giới hạn hình học "cụm hình cầu lồi" của K-Means và đối chiếu với phân cụm dựa trên mật độ **DBSCAN** (phát hiện cụm hình trăng khuyết và tự động tách điểm nhiễu ngoại lai!).
  - Suy dẫn trọn vẹn **PCA (*Principal Component Analysis*)** từ cả góc độ cực đại hóa phương sai chiếu lẫn cực tiểu hóa sai số tái tạo SVD, tự cài đặt PCA qua Thin SVD với giao thức `fit(X_train)` / `transform(X_test)` chống rò rỉ dữ liệu.
- **Kiến thức tiên quyết (Prerequisites):** [Module 02 – Bài 03 (Trị riêng & SVD Eckart–Young)](../../02-mathematics-for-ml/lessons/03-eigenvalues-eigenvectors-and-svd-from-scratch.md), [Bài 05 (Ma trận Hiệp phương sai)](../../02-mathematics-for-ml/lessons/05-probability-statistics-and-bayes-for-ai.md), [Module 03 – Bài 01 (Chuẩn hóa Z-Score)](01-data-engineering-cleaning-feature-pipelines-and-sql.md).
- **Thời lượng tự học ước tính:** ~85 phút.

---

## 1. Đặt vấn đề thực tế (Problem Statement)

Trong hệ thống thực tế, việc thuê chuyên gia gán nhãn từng bản ghi rất đắt đỏ, trong khi log hành vi người dùng hay vector nhúng tài liệu lại sinh ra hàng triệu dòng miễn phí mỗi ngày:
1. **Phân khúc khách hàng & Gom nhóm chủ đề tài liệu:** Bạn có $500.000$ hồ sơ hành vi người dùng hoặc $100.000$ đoạn ticket hỗ trợ kỹ thuật chưa phân loại. Làm sao tự động gom chúng thành các cụm có hành vi/nội dung giống nhau để thiết kế chính sách chăm sóc riêng hoặc xây dựng chỉ mục tìm kiếm phân vùng (**IVF — Inverted File Index** cho Vector DB ở Module 09 chính là K-Means trên hàng triệu vector!)?
2. ** Trực quan hóa, Khử nhiễu & Nén đặc trưng:** Một bộ cảm biến công nghiệp ghi nhận $120$ kênh tín hiệu có tương quan chồng chéo cao. Làm sao nén $120$ kênh xuống còn $8$ thành phần độc lập trực giao giữ được `>95%` phương sai thông tin để tăng tốc huấn luyện, loại bỏ nhiễu đo lường và vẽ biểu đồ kiểm tra 2D/3D?

---

## 2. Trực giác & Nền tảng Toán học (Kèm Ví dụ Tính tay Từng bước)

### 2.1. Phân cụm K-Means & Thuật toán Khởi tạo K-Means++
Cho $N$ điểm dữ liệu $\{\mathbf{x}_1, \dots, \mathbf{x}_N\} \subset \mathbb{R}^d$ và số cụm định trước $K$. K-Means tìm $K$ tâm cụm $\{\boldsymbol{\mu}_1, \dots, \boldsymbol{\mu}_K\}$ và phép gán nhãn cụm $c_i \in \{1, \dots, K\}$ nhằm cực tiểu hóa **Tổng Bình phương Khoảng cách Nội cụm (*Inertia / Distortion*)**:

$$J(\mathbf{c}, \boldsymbol{\mu}) = \sum_{i=1}^{N} \lVert \mathbf{x}_i - \boldsymbol{\mu}_{c_i} \rVert_2^2$$

Bài toán gộp chung $(\mathbf{c}, \boldsymbol{\mu})$ là **NP-khó và phi lồi**, nhưng thuật toán Lloyd giải bằng **Hạ tọa độ xen kẽ 2 bước** đảm bảo $J$ **không bao giờ tăng** sau mỗi bước:
1. **Bước Gán cụm (*Assignment* — cố định $\boldsymbol{\mu}$, tối ưu $\mathbf{c}$):** Gán mỗi điểm $\mathbf{x}_i$ về tâm gần nó nhất: $c_i^{(t)} = \arg\min_{k \in \{1..K\}} \lVert \mathbf{x}_i - \boldsymbol{\mu}_k^{(t-1)} \rVert_2^2$.
2. **Bước Cập nhật tâm (*Update* — cố định $\mathbf{c}$, tối ưu $\boldsymbol{\mu}$):** Đạo hàm $\sum_{i: c_i = k} \lVert \mathbf{x}_i - \boldsymbol{\mu}_k \rVert_2^2$ theo $\boldsymbol{\mu}_k$ bằng $\mathbf{0}$ cho nghiệm duy nhất chính là **trọng tâm trung bình cộng**: $\boldsymbol{\mu}_k^{(t)} = \frac{1}{\lvert S_k \rvert}\sum_{i \in S_k} \mathbf{x}_i$.

- **Tại sao khởi tạo ngẫu nhiên thuần túy dễ thất bại và K-Means++ (Arthur & Vassilvitskii, 2007) khắc phục thế nào?**
  Nếu vô tình bốc trúng 2 tâm ban đầu nằm chụm trong cùng 1 đám mây dữ liệu, một đám mây xa khác sẽ không có tâm nào và hai đám bị gộp làm một (kẹt ở cực tiểu địa phương tệ!). **K-Means++** chọn tâm đầu tiên ngẫu nhiên đều, sau đó ở mỗi bước tiếp theo tính khoảng cách ngắn nhất từ mỗi điểm $\mathbf{x}_i$ tới các tâm đã chọn $D(\mathbf{x}_i) = \min_{m} \lVert \mathbf{x}_i - \boldsymbol{\mu}_m \rVert_2$, rồi **bốc thăm tâm mới theo xác suất tỷ lệ với bình phương khoảng cách**:
  $$P(\text{chọn }\mathbf{x}_i) = \frac{D(\mathbf{x}_i)^2}{\sum_{j=1}^{N} D(\mathbf{x}_j)^2}$$
  Các cụm ở xa chưa có đại diện có $D(\mathbf{x})^2$ rất lớn nên gần như chắc chắn được chọn làm tâm tiếp theo, giúp K-Means++ đạt bảo chứng lý thuyết $O(\log K)$-competitive và hội tụ nhanh hơn hẳn!

- **Giới hạn của K-Means vs Phân cụm Mật độ DBSCAN:** K-Means chia không gian bằng các đa diện lồi Voronoi dựa trên khoảng cách tới tâm nên **chỉ tách tốt các cụm hình cầu kích thước tương đương** và buộc mọi điểm ngoại lai phải thuộc về một cụm. Ngược lại, **DBSCAN** (*Density-Based Spatial Clustering of Applications with Noise*, tham số bán kính `eps` và mật độ tối thiểu `min_samples`) nối chuỗi các **điểm lõi (*core points*)** có $\ge \text{min\_samples}$ láng giềng trong bán kính `eps` — nhờ đó bắt trọn các **cụm hình vành khuyên / trăng khuyết phi lồi**, không cần biết trước $K$, và tự động đánh dấu các điểm cô lập là **nhiễu (`label = -1`)**!

```mermaid
flowchart LR
    Data["Dữ liệu chưa gán nhãn X (N x d)"] -->|"Cần chia K vùng cầu nhanh (Vector Quantization / IVF)"| KM["K-Means++<br/>O(iters * N * K * d)"]
    Data -->|"Cụm hình dạng bất kỳ + Lọc điểm dị thường (Noise = -1)"| DB["DBSCAN<br/>Nối vùng mật độ đặc (eps, min_samples)"]
    Data -->|"Nén từ d chiều xuống k << d trục trực giao tối ưu"| PCA["PCA (qua Thin SVD trên X đã trừ tâm)<br/>Giữ k trục có sigma_i^2 lớn nhất"]
```

### 2.2. Phân tích Thành phần Chính (PCA) — Kết nối Trực tiếp với SVD
Cho dữ liệu đã trừ trung bình từng cột $\tilde{X} = X - \mathbf{1}\bar{\mathbf{x}}^\top \in \mathbb{R}^{N \times d}$ (và thường đã chuẩn hóa Z-Score nếu các cột khác đơn vị đo!). Ta muốn tìm hướng chiếu đơn vị $\mathbf{w}_1 \in \mathbb{R}^d$ ($\lVert \mathbf{w}_1 \rVert_2 = 1$) sao cho phương sai của tọa độ chiếu $z_i = \tilde{\mathbf{x}}_i^\top \mathbf{w}_1$ đạt cực đại:

$$\operatorname{Var}(\mathbf{z}) = \frac{1}{N - 1} (\tilde{X}\mathbf{w}_1)^\top (\tilde{X}\mathbf{w}_1) = \mathbf{w}_1^\top \Sigma \mathbf{w}_1$$

Bằng nhân tử Lagrange $\mathcal{J}(\mathbf{w}_1) = \mathbf{w}_1^\top \Sigma \mathbf{w}_1 - \lambda(\mathbf{w}_1^\top \mathbf{w}_1 - 1)$, lấy đạo hàm bằng $\mathbf{0}$ ta được $\Sigma \mathbf{w}_1 = \lambda \mathbf{w}_1 \implies \mathbf{w}_1$ chính là **vector riêng đơn vị ứng với trị riêng lớn nhất $\lambda_1$ của ma trận hiệp phương sai $\Sigma = \frac{1}{N-1}\tilde{X}^\top \tilde{X}$**!
- **Tại sao cài đặt PCA thực tế dùng Thin SVD trên $\tilde{X}$ chứ không nhân $\tilde{X}^\top \tilde{X}$?**
  Nhớ lại [Module 02 – Bài 03](../../02-mathematics-for-ml/lessons/03-eigenvalues-eigenvectors-and-svd-from-scratch.md): phân rã Thin SVD $\tilde{X} = U S V^\top$ cho ngay các hàng của $V^\top$ chính là các trục thành phần chính $\mathbf{w}_1, \dots, \mathbf{w}_d$, và trị riêng phương sai tương ứng là:
  $$\lambda_i = \frac{\sigma_i^2}{N - 1}, \qquad \text{Tỉ lệ phương sai giải thích trục } i = \frac{\sigma_i^2}{\sum_{j=1}^{\min(N, d)} \sigma_j^2}$$
  mà không làm bình phương số điều kiện $\kappa(\tilde{X})^2$! Phép chiếu giảm chiều xuống $k$ chiều là $Z = \tilde{X} V_k \in \mathbb{R}^{N \times k}$, và phép khôi phục xấp xỉ về không gian gốc là $\hat{X} = Z V_k^\top + \mathbf{1}\bar{\mathbf{x}}^\top$.

#### Ví dụ Tính tay PCA 2D $\to$ 1D
Cho 4 điểm đã có tâm tại $(0, 0)$: $\tilde{X} = \begin{bmatrix} 2 & 2 \\ 1 & 1 \\ -1 & -1 \\ -2 & -2 \end{bmatrix}$.
- Hiệp phương sai mẫu ($N - 1 = 3$): $\Sigma = \frac{1}{3}\begin{bmatrix} 10 & 10 \\ 10 & 10 \end{bmatrix}$.
- Trị riêng của $\begin{bmatrix} 10 & 10 \\ 10 & 10 \end{bmatrix}$ là $20$ và $0 \implies \lambda_1 = \frac{20}{3}, \lambda_2 = 0$.
- Trục thành phần chính thứ nhất $\mathbf{v}_1 = \left[\frac{1}{\sqrt{2}}, \frac{1}{\sqrt{2}}\right]^\top$ giải thích **$\frac{20/3}{20/3 + 0} = 100\%$ phương sai**! Tọa độ nén 1D của 4 điểm là $Z = \tilde{X}\mathbf{v}_1 = [2\sqrt{2},\; \sqrt{2},\; -\sqrt{2},\; -2\sqrt{2}]^\top$ — nén từ 2 cột xuống 1 cột mà không mất một bit thông tin nào!

---

## 3. Triển khai Từ Đầu: K-Means++, DBSCAN & PCA (qua Thin SVD)

```python
from __future__ import annotations
import math
import numpy as np


class KMeansPlusPlusScratch:
    """Phân cụm K-Means với khởi tạo xác suất K-Means++ O(log K)-competitive từ đầu."""

    def __init__(self, n_clusters: int = 3, max_iters: int = 100, tol: float = 1e-6, seed: int = 42) -> None:
        if n_clusters < 1:
            raise ValueError("n_clusters phải >= 1")
        self.n_clusters = n_clusters
        self.max_iters = max_iters
        self.tol = tol
        self.seed = seed
        self.centroids_: np.ndarray | None = None
        self.inertia_: float = 0.0

    def _init_kmeans_plusplus(self, X: np.ndarray, rng: np.random.Generator) -> np.ndarray:
        n_samples, n_features = X.shape
        centroids = np.empty((self.n_clusters, n_features), dtype=np.float64)
        first_idx = int(rng.integers(0, n_samples))
        centroids[0] = X[first_idx]

        # Duy trì bình phương khoảng cách ngắn nhất từ mỗi điểm tới các tâm đã chọn
        closest_dist_sq = np.sum((X - centroids[0]) ** 2, axis=1)
        for c in range(1, self.n_clusters):
            total_sq = float(np.sum(closest_dist_sq))
            if total_sq <= 1e-15:
                centroids[c] = X[int(rng.integers(0, n_samples))]
                continue
            probs = closest_dist_sq / total_sq
            chosen_idx = int(rng.choice(n_samples, p=probs))
            centroids[c] = X[chosen_idx]
            new_dist_sq = np.sum((X - centroids[c]) ** 2, axis=1)
            closest_dist_sq = np.minimum(closest_dist_sq, new_dist_sq)
        return centroids

    def fit(self, X: np.ndarray) -> KMeansPlusPlusScratch:
        X_arr = np.asarray(X, dtype=np.float64)
        rng = np.random.default_rng(self.seed)
        centroids = self._init_kmeans_plusplus(X_arr, rng)

        for _ in range(self.max_iters):
            # Tính khoảng cách từ N điểm tới K tâm: (N, 1) + (1, K) - 2*(N, K)
            x_sq = np.sum(X_arr ** 2, axis=1, keepdims=True)
            c_sq = np.sum(centroids ** 2, axis=1)[None, :]
            dists_sq = np.maximum(x_sq + c_sq - 2.0 * (X_arr @ centroids.T), 0.0)
            labels = np.argmin(dists_sq, axis=1)

            new_centroids = np.empty_like(centroids)
            for k in range(self.n_clusters):
                members = X_arr[labels == k]
                # Xử lý an toàn trường hợp biên cụm rỗng: đặt lại về điểm xa tâm nhất hiện tại
                new_centroids[k] = (
                    np.mean(members, axis=0)
                    if len(members) > 0
                    else X_arr[int(np.argmax(np.min(dists_sq, axis=1)))]
                )

            shift = float(np.linalg.norm(new_centroids - centroids))
            centroids = new_centroids
            if shift <= self.tol:
                break

        self.centroids_ = centroids
        final_dists_sq = np.sum((X_arr - centroids[self.predict(X_arr)]) ** 2, axis=1)
        self.inertia_ = float(np.sum(final_dists_sq))
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        assert self.centroids_ is not None
        X_arr = np.asarray(X, dtype=np.float64)
        dists_sq = np.sum((X_arr[:, None, :] - self.centroids_[None, :, :]) ** 2, axis=2)
        return np.argmin(dists_sq, axis=1)


def dbscan_from_scratch(X: np.ndarray, eps: float, min_samples: int) -> np.ndarray:
    """Phân cụm mật độ DBSCAN từ đầu: trả về mảng nhãn cụm (0, 1, ...), điểm nhiễu mang nhãn -1."""
    n = len(X)
    dists = np.sqrt(np.maximum(
        np.sum(X ** 2, axis=1, keepdims=True) + np.sum(X ** 2, axis=1)[None, :] - 2.0 * (X @ X.T),
        0.0,
    ))
    neighbors = [np.where(dists[i] <= eps)[0].tolist() for i in range(n)]
    labels = np.full(n, -2, dtype=np.int64)  # -2: chưa thăm, -1: nhiễu (noise)
    cluster_id = 0

    for i in range(n):
        if labels[i] != -2:
            continue
        if len(neighbors[i]) < min_samples:
            labels[i] = -1
            continue
        # Điểm lõi mới -> mở rộng cụm theo chiều rộng (BFS)
        labels[i] = cluster_id
        queue = list(neighbors[i])
        head = 0
        while head < len(queue):
            q = queue[head]
            head += 1
            if labels[q] == -1:
                labels[q] = cluster_id  # Điểm biên (border point) được thu nạp vào cụm
            if labels[q] != -2:
                continue
            labels[q] = cluster_id
            if len(neighbors[q]) >= min_samples:
                queue.extend(neighbors[q])
        cluster_id += 1
    return labels


class PCAScratch:
    """Giảm chiều PCA ổn định số học qua Thin SVD (fit chỉ trên Train để chống rò rỉ!)."""

    def __init__(self, n_components: int) -> None:
        self.n_components = n_components
        self.mean_: np.ndarray | None = None
        self.components_: np.ndarray | None = None  # shape (k, d)
        self.explained_variance_ratio_: np.ndarray | None = None

    def fit(self, X: np.ndarray) -> PCAScratch:
        X_arr = np.asarray(X, dtype=np.float64)
        n_samples, n_features = X_arr.shape
        if not (1 <= self.n_components <= min(n_samples, n_features)):
            raise ValueError("n_components vượt giới hạn min(n_samples, n_features)")
        self.mean_ = np.mean(X_arr, axis=0)
        X_centered = X_arr - self.mean_
        _, s, Vt = np.linalg.svd(X_centered, full_matrices=False)
        self.components_ = Vt[: self.n_components]
        total_var_energy = float(np.sum(s ** 2))
        self.explained_variance_ratio_ = (s[: self.n_components] ** 2) / max(total_var_energy, 1e-15)
        return self

    def transform(self, X: np.ndarray) -> np.ndarray:
        assert self.mean_ is not None and self.components_ is not None
        return (np.asarray(X, dtype=np.float64) - self.mean_) @ self.components_.T

    def inverse_transform(self, Z: np.ndarray) -> np.ndarray:
        assert self.mean_ is not None and self.components_ is not None
        return np.asarray(Z, dtype=np.float64) @ self.components_ + self.mean_


def run_unsupervised_experiments() -> dict[str, float | int]:
    rng = np.random.default_rng(77)

    # 1. Kiểm chứng K-Means++ trên 3 đám mây cụm cầu + DBSCAN bắt gọn điểm ngoại lai xa [50.0, 50.0]
    blobs = np.vstack([
        rng.normal(loc=[-5.0, 0.0], scale=0.5, size=(60, 2)),
        rng.normal(loc=[5.0, 0.0], scale=0.5, size=(60, 2)),
        rng.normal(loc=[0.0, 6.0], scale=0.5, size=(60, 2)),
    ])
    km = KMeansPlusPlusScratch(n_clusters=3, seed=1).fit(blobs)
    assert km.inertia_ < 120.0

    with_outliers = np.vstack([blobs, np.array([[40.0, 40.0], [-35.0, -35.0]])])
    db_labels = dbscan_from_scratch(with_outliers, eps=1.3, min_samples=5)
    assert int(np.sum(db_labels == -1)) == 2  # Phát hiện đúng 2 điểm ngoại lai = -1!
    assert len(set(db_labels) - {-1}) == 3    # Tự tìm ra đúng 3 cụm mà không cần truyền K=3!

    # 2. Kiểm chứng ví dụ tính tay PCA 2D -> 1D (giữ đúng 100% phương sai!) và dữ liệu 20D ẩn 3 trục
    X_hand = np.array([[2.0, 2.0], [1.0, 1.0], [-1.0, -1.0], [-2.0, -2.0]])
    pca_hand = PCAScratch(n_components=1).fit(X_hand)
    assert math.isclose(float(pca_hand.explained_variance_ratio_[0]), 1.0, rel_tol=1e-12)
    assert np.allclose(pca_hand.inverse_transform(pca_hand.transform(X_hand)), X_hand, atol=1e-12)

    latent = rng.normal(0.0, 1.0, size=(300, 3))
    proj_mat = rng.normal(0.0, 1.0, size=(3, 20))
    X_20d = latent @ proj_mat + rng.normal(0.0, 0.05, size=(300, 20))
    pca_3 = PCAScratch(n_components=3).fit(X_20d)
    retained = float(np.sum(pca_3.explained_variance_ratio_))
    assert retained > 0.99

    return {
        "kmeans_inertia_3blobs": round(km.inertia_, 2),
        "dbscan_detected_outliers": int(np.sum(db_labels == -1)),
        "pca_20d_to_3d_variance_pct": round(retained * 100.0, 2),
    }


if __name__ == "__main__":
    summary = run_unsupervised_experiments()
    print("Lesson 05 K-Means++ / DBSCAN / PCA verification:", summary)
```

---

## 4. Các lỗi thường gặp (Common Mistakes)

1. **Chạy PCA hoặc K-Means mà quên chuẩn hóa `StandardScaler` trước trên dữ liệu đa đơn vị:** Nếu cột 1 là `Lương (triệu VNĐ: phương sai 400)` và cột 2 là `Điểm đánh giá (1..5: phương sai 0.8)`, trục thành phần chính đầu tiên `PC1` của PCA sẽ chỉ trỏ dọc theo cột `Lương` gần như `100%` chỉ vì con số của nó to hơn!
2. **Dùng biểu đồ khuỷu tay (*Elbow Method* trên `inertia_`) một cách mù quáng:** `inertia_` luôn giảm đơn điệu về `0` khi $K \to N$ (mỗi điểm tự làm 1 cụm!). Phải kết hợp đánh giá độ tách biệt cụm qua hệ số **Silhouette Score** (Bài 06) và ý nghĩa nghiệp vụ thực tế.
3. **Diễn giải các thành phần chính của PCA là "những cột đặc trưng gốc quan trọng nhất":** Mỗi trục PCA là một **tổ hợp tuyến tính đặc** của *tất cả* các cột gốc ($z_1 = 0.41 x_1 - 0.38 x_2 + \dots$), không làm giảm số cột dữ liệu thô cần thu thập ở đầu vào!

---

## 5. Bài tập & Tài liệu tham khảo

- Làm **Bài 3.5** và **Bài 3.8** tại [exercises/module-03-exercises.md](../exercises/module-03-exercises.md).
- Nguồn tham khảo tại [references.md](../references.md) (Bài báo gốc *k-means++: The Advantages of Careful Seeding* của Arthur & Vassilvitskii, SODA 2007; *Scikit-learn Clustering & Decomposition User Guide*).

---
⬅️ [Bài 04 – Cây Quyết định, Random Forest & Gradient Boosting](04-decision-trees-random-forest-and-gradient-boosting-from-scratch.md) · ➡️ [Bài 06 – Đánh giá Mô hình, Data Leakage, Bias–Variance & Tối ưu Siêu tham số](06-model-evaluation-data-leakage-bias-variance-and-hyperparameter-tuning.md)
