# Chương 4. MACHINE LEARNING

> **Phạm vi đề thi:** (1) Supervised Learning · (2) Unsupervised Learning · (3) Reinforcement Learning.
> **Bổ sung thực hành:** Tiền xử lý & chống Data Leakage · Kỹ nghệ đặc trưng · Kinh nghiệm train, debug, chọn mô hình & tinh chỉnh siêu tham số.
>
> ⬅️ [Chương 3 – Nhận dạng mẫu](03_Nhan_Dang_Mau.md) · 🏠 [Mục lục](../README.md) · ➡️ [Chương 5 – Deep Learning](05_Deep_Learning.md)

---

## Mục lục chương

- [4.0. Tổng quan về Machine Learning](#40-tổng-quan-về-machine-learning)
- [4.1. Các khái niệm chung & Tiền xử lý dữ liệu](#41-các-khái-niệm-chung--tiền-xử-lý-dữ-liệu)
- [4.2. Học có giám sát (Supervised Learning)](#42-học-có-giám-sát-supervised-learning)
- [4.3. Học không giám sát (Unsupervised Learning)](#43-học-không-giám-sát-unsupervised-learning)
- [4.4. Học tăng cường (Reinforcement Learning)](#44-học-tăng-cường-reinforcement-learning)
- [4.5. Kinh nghiệm thực hành, Debug & Checklist huấn luyện ML](#45-kinh-nghiệm-thực-hành-debug--checklist-huấn-luyện-ml)
- [4.6. Câu hỏi trắc nghiệm ôn tập](#46-câu-hỏi-trắc-nghiệm-ôn-tập)

---

## 4.0. Tổng quan về Machine Learning

**Định nghĩa (Tom Mitchell, 1997):** *Một chương trình được gọi là học từ kinh nghiệm **E** đối với lớp tác vụ **T** và độ đo hiệu năng **P**, nếu hiệu năng của nó trên T (đo bằng P) cải thiện theo E.*

> Ví dụ lọc thư rác: T = phân loại thư spam/không spam; E = tập thư đã gán nhãn; P = tỉ lệ phân loại đúng (hoặc F1-score).

![Các loại học máy](../images/ml_types.png)

| | Supervised | Unsupervised | Reinforcement |
|---|---|---|---|
| Dữ liệu | Cặp $(\mathbf x, y)$ có nhãn | Chỉ có $\mathbf x$ | Tương tác: trạng thái, hành động, phần thưởng |
| Mục tiêu | Học ánh xạ $f:\mathbf x\to y$ | Tìm cấu trúc ẩn | Học chính sách tối đa phần thưởng tích lũy |
| Phản hồi | Nhãn đúng cho từng mẫu | Không có | Phần thưởng (thường trễ, thưa) |
| Bài toán | Phân lớp, hồi quy | Phân cụm, giảm chiều, ước lượng mật độ, luật kết hợp, phát hiện bất thường | Điều khiển, chơi game, robot |
| Ví dụ | Dự đoán giá nhà, nhận dạng chữ số | Phân khúc khách hàng | AlphaGo, xe tự lái |

Các dạng lai:
- **Semi-supervised Learning:** ít dữ liệu có nhãn + rất nhiều dữ liệu chưa nhãn (pseudo-labeling, consistency regularization).
- **Self-supervised Learning:** tự tạo nhãn từ cấu trúc nội tại của dữ liệu (ví dụ che từ trong BERT, dự đoán từ tiếp theo trong GPT, contrastive learning cho ảnh).
- **Active Learning:** mô hình chủ động chọn những mẫu "khó / bất định nhất" để nhờ con người gán nhãn nhằm tiết kiệm chi phí.
- **Transfer Learning:** tận dụng tri thức đã học từ bài toán nguồn sang bài toán đích.
- **Online / Incremental Learning:** cập nhật mô hình liên tục khi dữ liệu mới chảy về từng mẫu/từng lô nhỏ.

---

## 4.1. Các khái niệm chung & Tiền xử lý dữ liệu

### 4.1.1. Quy trình xây dựng mô hình & Tiền xử lý

```mermaid
flowchart LR
    A[Thu thập dữ liệu] --> B[Khám phá EDA & làm sạch]
    B --> C[Chia train / val / test]
    C --> D[Tiền xử lý & kỹ nghệ đặc trưng]
    D --> E[Huấn luyện mô hình]
    E --> F[Đánh giá & tinh chỉnh siêu tham số]
    F -->|chưa tốt| D
    F --> G[Kiểm tra trên test & triển khai]
```

> ⚠️ **Lưu ý thứ tự sống còn:** Bước **chia train / val / test** phải nằm **trước** khi fit bất kỳ bộ chuẩn hóa, điền khuyết, chọn đặc trưng hay oversampling nào!

**Các kỹ thuật tiền xử lý cốt lõi:**

| Nhóm | Kỹ thuật | Khi nào dùng & Lưu ý thực hành |
|---|---|---|
| **Giá trị thiếu (Missing)** | Xóa hàng/cột; điền Mean/Median/Mode; KNNImputer; thêm cột cờ `is_missing` | Nếu dữ liệu lệch (skewed) → dùng **Median** thay vì Mean. Với cây quyết định hiện đại (XGBoost/LightGBM/CatBoost), có thể để nguyên `NaN` vì cây tự học nhánh đi cho `NaN`. Đôi khi bản thân việc "bị thiếu" lại mang tín hiệu → thêm cột nhị phân `was_missing`. |
| **Chuẩn hóa (Scaling)** | **StandardScaler** (z-score: $\frac{x-\mu}{\sigma}$), **MinMaxScaler** ($\frac{x-\min}{\max-\min}$), **RobustScaler** (dùng median & IQR) | **Bắt buộc** với k-NN, SVM, Logistic/Linear (có regularization), PCA, K-Means, Neural Net. **Không cần** với Decision Tree, Random Forest, Gradient Boosting. Có nhiều ngoại lai → dùng **RobustScaler**. |
| **Biến phân loại (Categorical)** | **One-Hot** (không thứ tự, ít giá trị), **Ordinal** (có thứ tự: thấp < vừa < cao), **Target Encoding** (thay bằng trung bình $y$ của nhóm), **Frequency Encoding** | One-hot dễ gây bùng nổ số chiều khi cột có hàng nghìn giá trị (high cardinality) → dùng Target Encoding (có smoothing & tính **out-of-fold** để tránh data leakage!) hoặc để CatBoost/LightGBM xử lý trực tiếp. |
| **Biến lệch & Ngoại lai** | $\log(1+x)$, Box-Cox, Yeo-Johnson, Winsorizing (cắt ngưỡng phân vị 1%–99%) | Biến có phân phối đuôi dài (thu nhập, giá nhà, lượt xem) nên biến đổi log để mô hình tuyến tính/NN học tốt hơn. |
| **Mất cân bằng lớp (Imbalanced)** | `class_weight='balanced'`, Oversampling (**SMOTE**), Undersampling, chỉnh ngưỡng quyết định (Threshold tuning) | **Không bao giờ** dùng SMOTE trước khi chia train/val (gây leakage nghiêm trọng làm val score ảo!). Ưu tiên thử `class_weight` + tinh chỉnh ngưỡng trước khi sinh dữ liệu giả bằng SMOTE. |

### 4.1.2. Kỹ nghệ đặc trưng & Chọn đặc trưng (Feature Engineering & Selection)

*"Dữ liệu tốt + đặc trưng tốt thường thắng mô hình phức tạp."*

- **Feature Engineering:** tạo đặc trưng tương tác ($x_1\cdot x_2$, $x_1/x_2$), tách thời gian (giờ, thứ, cuối tuần, mã hóa chu kỳ $\sin/\cos$), tổng hợp theo nhóm (group-by mean/std/count), TF-IDF cho văn bản.
- **Feature Selection** (loại đặc trưng nhiễu/thừa để giảm overfit và tăng tốc):
  1. **Filter:** độc lập mô hình — lọc theo phương sai gần 0, hệ số tương quan, $\chi^2$, ANOVA F-test, **Mutual Information** (bắt được cả quan hệ phi tuyến).
  2. **Wrapper:** dùng chính mô hình để đánh giá tập con đặc trưng — Forward/Backward selection, **RFE** (Recursive Feature Elimination). Chính xác hơn nhưng tốn thời gian.
  3. **Embedded:** chọn đặc trưng ngay trong lúc huấn luyện — **Lasso (L1)** đưa trọng số về 0, hoặc **Feature Importance** của cây quyết định / Random Forest / LightGBM.

### 4.1.3. Rò rỉ dữ liệu (Data Leakage) — Sai lầm phổ biến nhất thực tế ⚠️

**Data leakage** xảy ra khi thông tin từ tập test hoặc từ tương lai vô tình lọt vào quá trình huấn luyện → điểm trên validation rất cao (ví dụ 99%) nhưng ra thực tế sụp đổ.

| Dạng leakage | Ví dụ kinh điển | Cách phòng tránh |
|---|---|---|
| **Preprocessing leakage** | Tính `mean/std`, điền khuyết, chạy PCA hoặc SMOTE trên **toàn bộ** dữ liệu rồi mới chia train/test | Luôn đóng gói vào **`Pipeline`** (fit chỉ trên train, transform trên val/test) |
| **Target leakage** | Dự đoán khách có hủy dịch vụ không, nhưng đưa cột "ngày gửi email xác nhận hủy" vào làm đặc trưng | Chỉ dùng đặc trưng **chắc chắn có sẵn tại thời điểm dự đoán** |
| **Group leakage** | Cùng 1 bệnh nhân có 10 ảnh X-quang, chia ngẫu nhiên làm ảnh của cùng người nằm ở cả train và test | Dùng **`GroupKFold`** theo ID bệnh nhân/người dùng |
| **Time-series leakage** | Dùng dữ liệu tương lai (ví dụ trung bình cả tháng) để dự đoán ngày hôm nay, hoặc xáo trộn ngẫu nhiên chuỗi thời gian | Dùng **`TimeSeriesSplit`** (quá khứ train → tương lai test) |

### 4.1.4. Hàm mất mát, rủi ro thực nghiệm

- Mô hình $f_\theta$, hàm mất mát $L(y,\hat y)$.
- **Rủi ro kỳ vọng (expected risk):** $R(\theta)=E_{(\mathbf x,y)\sim p}[L(y,f_\theta(\mathbf x))]$ — không tính được vì không biết phân phối thật $p$.
- **Rủi ro thực nghiệm (empirical risk):** $\hat R(\theta)=\frac1n\sum_i L(y_i,f_\theta(\mathbf x_i))$. Nguyên lý **ERM**: cực tiểu $\hat R(\theta) + \lambda\Omega(\theta)$ (SRM – Structural Risk Minimization).

| Hàm mất mát | Công thức | Dùng cho & Đặc tính |
|---|---|---|
| Squared (MSE / L2) | $(y-\hat y)^2$ | Hồi quy; trơn, khả vi, nhưng **rất nhạy ngoại lai** (bình phương sai số lớn) |
| Absolute (MAE / L1) | $\lvert y-\hat y\rvert$ | Hồi quy; **bền vững với ngoại lai**, không khả vi tại 0 (dự đoán trung vị) |
| **Huber / Smooth L1** | $\frac12 e^2$ khi $\lvert e\rvert\le\delta$; $\delta(\lvert e\rvert-\frac12\delta)$ khi $\lvert e\rvert>\delta$ | Kết hợp ưu điểm MSE (trơn gần 0) và MAE (bền với ngoại lai) |
| 0–1 | $\mathbf{1}[y\ne\hat y]$ | Phân lớp lý tưởng nhưng **không lồi, không khả vi** (đạo hàm = 0 hầu khắp nơi) |
| Cross-entropy / log loss | $-[y\ln p+(1-y)\ln(1-p)]$ | Logistic, mạng nơ-ron; phạt rất nặng dự đoán **tự tin nhưng sai** |
| Hinge | $\max(0,1-y\,f(\mathbf x))$, $y\in\{-1,1\}$ | SVM; chỉ phạt các mẫu nằm trong lề hoặc sai phía |

### 4.1.5. Tổng quát hóa, Overfitting và Underfitting ⭐

![Underfitting vs Overfitting](../images/ml_fitting.png)

| | Underfitting | Overfitting |
|---|---|---|
| Dấu hiệu | Lỗi train **cao**, lỗi val/test cao (hai đường gần nhau nhưng đều kém) | Lỗi train **rất thấp**, lỗi val/test **cao** (khoảng cách giữa train và val lớn) |
| Nguyên nhân | Mô hình quá đơn giản, đặc trưng yếu, chính quy hóa quá mạnh, chưa đủ số vòng lặp | Mô hình quá phức tạp so với lượng dữ liệu, dữ liệu ít/nhiều nhiễu, train quá lâu |
| Bias / Variance | **High bias** | **High variance** |
| Khắc phục | Mô hình phức tạp hơn, thêm đặc trưng (feature engineering), giảm $\lambda$, train lâu hơn | Thêm dữ liệu, data augmentation, chính quy hóa (L1/L2, dropout), giảm đặc trưng, early stopping, cross-validation, ensemble (bagging), pruning |

![Lỗi train vs test](../images/ml_train_test_error.png)

### 4.1.6. Phân rã Bias – Variance

Với $y=f(\mathbf x)+\varepsilon$, $\mathrm{Var}(\varepsilon)=\sigma^2$:
$$E\big[(y-\hat f(\mathbf x))^2\big]=\underbrace{\big(E[\hat f(\mathbf x)]-f(\mathbf x)\big)^2}_{\text{Bias}^2}+\underbrace{\mathrm{Var}\big(\hat f(\mathbf x)\big)}_{\text{Variance}}+\underbrace{\sigma^2}_{\text{nhiễu không giảm được}}$$

![Đánh đổi bias-variance](../images/ml_bias_variance.png)

- **Bias:** sai lệch hệ thống do giả định mô hình quá đơn giản (ví dụ dùng đường thẳng khớp dữ liệu cong).
- **Variance:** độ nhạy của mô hình khi thay đổi tập huấn luyện (ví dụ đa thức bậc 15 thay đổi dữ dội khi đổi vài điểm).
- **Nhiễu bất khả kháng $\sigma^2$:** giới hạn dưới của lỗi, không mô hình nào vượt qua được nếu không có thêm thông tin/đặc trưng mới.

### 4.1.7. Chia dữ liệu và Cross-validation

- **Train** (học tham số) / **Validation** (chọn mô hình & siêu tham số) / **Test** (đánh giá cuối cùng, giữ kín như "két sắt", chỉ mở một lần). Tỉ lệ thường 60/20/20 hoặc 70/15/15 (với dữ liệu rất lớn hàng triệu mẫu có thể 98/1/1).
- **k-fold CV:** chia $k$ phần (thường $k=5$ hoặc $10$), lần lượt mỗi phần làm validation; lỗi CV = trung bình.
- **Stratified k-fold:** giữ nguyên tỉ lệ lớp ở mỗi fold — **mặc định nên dùng cho phân lớp**.
- **Group k-fold:** đảm bảo các mẫu cùng nhóm không bị tách sang cả train và val.
- **Nested CV:** vòng ngoài đánh giá mô hình, vòng trong chọn siêu tham số → ước lượng hiệu năng không bị lạc quan quá mức.
- **Leave-one-out (LOOCV):** $k=n$ (dữ liệu cực ít; ít bias nhưng variance cao và tốn công tính).
- **Time-series split:** mở rộng cửa sổ trượt theo thời gian (expanding / rolling window).

![k-fold](../images/ml_kfold.png)

**Tham số vs Siêu tham số:**
- **Tham số (parameters):** học tự động từ dữ liệu ($\mathbf w, b$, ngưỡng chia của cây).
- **Siêu tham số (hyperparameters):** do người thiết lập trước khi train ($\lambda$, $k$ trong k-NN, learning rate, độ sâu cây, $C,\gamma$ của SVM).
- **Cách tìm siêu tham số:**
  - *Grid Search:* thử mọi tổ hợp (chậm, kém hiệu quả khi có tham số ít ảnh hưởng).
  - *Random Search:* lấy mẫu ngẫu nhiên (thường **tốt hơn Grid Search** với cùng ngân sách thử nghiệm vì khám phá được nhiều giá trị hơn trên các chiều quan trọng).
  - *Bayesian Optimization (Optuna, Hyperopt):* dùng mô hình xác suất (TPE/GP) dự đoán vùng siêu tham số hứa hẹn — **hiệu quả nhất thực tế**.
  - *Mẹo:* luôn tìm kiếm theo **thang logarit** cho các siêu tham số tỉ lệ như learning rate ($10^{-5}..10^{-1}$), $\lambda$, $C$, $\gamma$.

### 4.1.8. Độ đo đánh giá

**Phân lớp:**

![Confusion matrix và ROC](../images/ml_confusion_roc.png)

| Độ đo | Công thức | Ý nghĩa & Lưu ý |
|---|---|---|
| Accuracy | $\frac{TP+TN}{TP+TN+FP+FN}$ | Dễ gây hiểu lầm khi lớp mất cân bằng (ví dụ 99% âm → đoán toàn âm vẫn đạt 99%!) |
| **Precision** | $\frac{TP}{TP+FP}$ | Trong các dự đoán dương, bao nhiêu đúng (quan trọng khi chi phí FP cao: lọc spam, gợi ý mua hàng) |
| **Recall** (Sensitivity, TPR) | $\frac{TP}{TP+FN}$ | Trong các mẫu dương thật, tìm được bao nhiêu (quan trọng khi chi phí FN cao: phát hiện ung thư, gian lận) |
| Specificity (TNR) | $\frac{TN}{TN+FP}$ | Tỉ lệ nhận diện đúng lớp âm |
| FPR | $\frac{FP}{FP+TN}=1-\text{Specificity}$ | Tỉ lệ báo động giả |
| **F1-score** | $\frac{2PR}{P+R}$ (trung bình điều hòa) | Cân bằng P và R; tổng quát $F_\beta=(1+\beta^2)\frac{PR}{\beta^2 P+R}$ ($\beta>1$ ưu tiên Recall) |
| **MCC** (Matthews Correlation) | $\frac{TP\cdot TN - FP\cdot FN}{\sqrt{(TP+FP)(TP+FN)(TN+FP)(TN+FN)}}$ | ∈ [−1, 1], cực tốt cho dữ liệu mất cân bằng vì dùng cả 4 ô ma trận nhầm lẫn |
| **ROC-AUC** | Diện tích dưới đường TPR–FPR | 0.5 = ngẫu nhiên, 1 = hoàn hảo; xác suất mô hình chấm điểm 1 mẫu dương ngẫu nhiên cao hơn 1 mẫu âm ngẫu nhiên |
| **PR-AUC** | Diện tích dưới đường Precision–Recall | **Tốt hơn ROC-AUC** khi lớp dương rất hiếm (vì không bị TN cực lớn làm đẹp FPR) |
| Macro / Micro / Weighted | Gộp nhiều lớp | **Macro**: trung bình đều các lớp (quan tâm lớp hiếm); **Micro**: gộp toàn bộ TP/FP/FN (với single-label thì Micro-F1 = Accuracy) |

> **Ví dụ.** TP=40, FP=10, FN=20, TN=930. Accuracy = 970/1000 = 0.97; Precision = 0.8; Recall = 40/60 ≈ 0.667; F1 = 2(0.8)(0.667)/(1.467) ≈ 0.727.

Đánh đổi ngưỡng quyết định: tăng ngưỡng phân lớp ⇒ Precision ↑, Recall ↓. Ngưỡng mặc định 0.5 **không phải lúc nào cũng tối ưu** — hãy chọn ngưỡng trên tập validation để tối ưu F1 hoặc chi phí nghiệp vụ!

**Hồi quy:** MSE, RMSE (cùng đơn vị với $y$), MAE (bền với ngoại lai), $R^2$, MAPE ($\frac1n\sum\left|\frac{y_i-\hat y_i}{y_i}\right|$ — tránh dùng khi $y_i$ có thể gần 0).

### 4.1.9. Tối ưu: Gradient Descent

$$\boldsymbol\theta\leftarrow\boldsymbol\theta-\eta\,\nabla_{\boldsymbol\theta}J(\boldsymbol\theta)$$

| Biến thể | Gradient tính trên | Đặc điểm |
|---|---|---|
| Batch GD | Toàn bộ dữ liệu | Ổn định, chậm với dữ liệu lớn |
| **Stochastic GD (SGD)** | 1 mẫu | Nhanh, nhiễu (giúp thoát cực tiểu địa phương/điểm yên ngựa) |
| **Mini-batch GD** | Một lô (32–512) | Cân bằng, tận dụng vector hóa/GPU — phổ biến nhất |

![Gradient descent và learning rate](../images/ml_gradient_descent.png)

Learning rate $\eta$ quá nhỏ ⇒ hội tụ chậm; quá lớn ⇒ dao động/phân kỳ. Hàm lồi ⇒ GD ($\eta$ phù hợp) hội tụ về cực tiểu toàn cục. (Các optimizer nâng cao: Momentum, RMSProp, Adam — xem [Chương 5](05_Deep_Learning.md#516-thuật-toán-tối-ưu).)

### 4.1.10. Các khái niệm lý thuyết khác

- **No Free Lunch theorem:** không có thuật toán nào tốt nhất cho mọi bài toán trên mọi phân phối dữ liệu.
- **Occam's razor:** ưu tiên mô hình đơn giản hơn nếu hiệu năng tương đương.
- **Curse of dimensionality:** khi số chiều $d$ tăng, thể tích không gian tăng theo hàm mũ → dữ liệu thưa thớt, khoảng cách giữa các điểm gần như bằng nhau.
- **VC dimension:** đo năng lực (capacity) của lớp giả thuyết — số điểm lớn nhất mà lớp mô hình có thể phân tách theo mọi cách gán nhãn có thể (shatter); bộ phân lớp tuyến tính trong $\mathbb R^d$ có VC-dim $=d+1$.
- **Parametric** (số tham số cố định: Linear/Logistic, Naive Bayes) vs **Non-parametric** (độ phức tạp tăng theo dữ liệu: k-NN, Decision Tree, Kernel SVM).
- **Generative** (học phân phối hợp $p(\mathbf x,y)$ rồi suy ra $p(y\mid\mathbf x)$: Naive Bayes, LDA/QDA, GMM, HMM — sinh được dữ liệu mới, hoạt động tốt hơn khi dữ liệu ít) vs **Discriminative** (học trực tiếp $p(y\mid\mathbf x)$ hoặc biên quyết định: Logistic Regression, SVM, Random Forest, Neural Net — thường chính xác hơn khi có nhiều dữ liệu).
- **Eager learning** (học mô hình trước) vs **Lazy learning** (k-NN — lưu dữ liệu, chỉ tính khi dự đoán).
- **Data Drift vs Concept Drift** (khi vận hành thực tế): *Covariate shift / Data drift* là $P(X)$ đổi nhưng $P(Y\mid X)$ giữ nguyên; *Concept drift* là bản thân quy luật $P(Y\mid X)$ thay đổi theo thời gian (ví dụ hành vi gian lận thay đổi) ⇒ cần giám sát và huấn luyện lại định kỳ.

---

## 4.2. Học có giám sát (Supervised Learning)

Dữ liệu $\mathcal D=\{(\mathbf x_i,y_i)\}_{i=1}^n$. **Phân lớp** ($y$ rời rạc) và **Hồi quy** ($y$ liên tục).

### 4.2.1. Hồi quy tuyến tính (Linear Regression)

$\hat y=\mathbf w^\top\mathbf x+b$. Hàm mất mát MSE $J(\mathbf w)=\frac{1}{2n}\sum(\hat y_i-y_i)^2$.
- Nghiệm đóng: $\mathbf w=(X^\top X)^{-1}X^\top\mathbf y$ — chi phí $O(d^3)$ (chậm khi $d > 10^4$, khi đó dùng SGD).
- Gradient descent: $\nabla J=\frac1n X^\top(X\mathbf w-\mathbf y)$.
- Hồi quy đa thức / basis functions: $\hat y=\mathbf w^\top\boldsymbol\phi(\mathbf x)$.
- *Thực hành:* Nếu $X^\top X$ gần suy biến (đa cộng tuyến), luôn dùng Ridge (L2) hoặc SVD/pseudoinverse thay vì nghịch đảo trực tiếp. (Chi tiết thống kê xem [Chương 2](02_Thong_Ke.md#23-hồi-qui-tuyến-tính).)

### 4.2.2. Hồi quy Logistic (Logistic Regression) ⭐

Mô hình **phân lớp** nhị phân (dù tên có "hồi quy"):
$$P(y=1\mid\mathbf x)=\sigma(\mathbf w^\top\mathbf x+b)=\frac{1}{1+e^{-(\mathbf w^\top\mathbf x+b)}}$$

- **Log-odds** tuyến tính: $\ln\frac{p}{1-p}=\mathbf w^\top\mathbf x+b$ ⇒ biên quyết định ($p=0.5$) là **siêu phẳng** $\mathbf w^\top\mathbf x+b=0$.
- Hàm mất mát **binary cross-entropy** (= NLL của Bernoulli, MLE):
$J(\mathbf w)=-\frac1n\sum\big[y_i\ln\hat p_i+(1-y_i)\ln(1-\hat p_i)\big]$ — **lồi chặt**, không có nghiệm đóng ⇒ dùng GD / L-BFGS / Newton–Raphson.
- Gradient: $\nabla J=\frac1n\sum(\hat p_i-y_i)\mathbf x_i$ (cùng dạng với hồi quy tuyến tính!).
- $\sigma'(z)=\sigma(z)(1-\sigma(z))$.
- Nhiều lớp: **Softmax regression** $P(y=k\mid\mathbf x)=\frac{e^{\mathbf w_k^\top\mathbf x}}{\sum_j e^{\mathbf w_j^\top\mathbf x}}$ với categorical cross-entropy; hoặc One-vs-Rest.
- Diễn giải: $e^{w_j}$ là **odds ratio** khi $x_j$ tăng 1 đơn vị.
- *Thực hành:* Nếu dữ liệu khả tách hoàn toàn mà không có regularization, trọng số $\|\mathbf w\|\to\infty$ ⇒ hầu hết thư viện (scikit-learn) bật mặc định L2 regularization (`C=1.0`). Luôn chuẩn hóa đặc trưng trước khi chạy để hội tụ nhanh và regularization công bằng giữa các biến.

![Sigmoid và cross-entropy](../images/ml_logistic.png)

### 4.2.3. Perceptron

$\hat y=\text{sign}(\mathbf w^\top\mathbf x+b)$. Cập nhật khi phân lớp sai: $\mathbf w\leftarrow\mathbf w+\eta\,y_i\mathbf x_i$.
- **Hội tụ** sau hữu hạn bước nếu dữ liệu **khả tách tuyến tính** (định lý hội tụ Perceptron); không hội tụ nếu không khả tách (ví dụ **XOR**). Không tối ưu lề như SVM.

### 4.2.4. k-Nearest Neighbors (k-NN)

Phân lớp theo bỏ phiếu đa số $k$ láng giềng; hồi quy theo trung bình. Lazy, phi tham số. Chi tiết xem [Chương 3 – mục 3.5.4](03_Nhan_Dang_Mau.md#354-phân-lớp-k-nn).
- *Thực hành:* Bắt buộc chuẩn hóa đặc trưng; chọn $k$ lẻ cho 2 lớp; dùng trọng số `weights='distance'` nếu ranh giới nhiễu; tránh dùng k-NN khi số chiều cao ($d>20$–$30$) mà chưa giảm chiều.

### 4.2.5. Naive Bayes

$$\hat y=\arg\max_c P(c)\prod_{j=1}^d P(x_j\mid c)$$
- Giả định **các đặc trưng độc lập có điều kiện khi biết lớp** ("ngây thơ").
- Biến thể: **Gaussian NB** (đặc trưng liên tục), **Multinomial NB** (đếm từ / TF-IDF – phân loại văn bản), **Bernoulli NB** (đặc trưng nhị phân).
- **Laplace smoothing**: $P(x_j=v\mid c)=\frac{\text{count}+\alpha}{N_c+\alpha|V|}$ (với $\alpha=1$ là add-one) tránh xác suất bằng 0 khi gặp từ chưa từng thấy.
- *Thực hành:* Luôn tính trong **miền log** ($\ln P(c)+\sum\ln P(x_j\mid c)$) để tránh tràn số dưới (underflow). Naive Bayes phân lớp khá tốt dù giả định độc lập bị vi phạm, nhưng **xác suất đầu ra thường bị đẩy sát về 0 hoặc 1** (kém hiệu chỉnh).

> **Ví dụ.** Spam: P(spam)=0.4; P("free"|spam)=0.3, P("free"|ham)=0.05; P("win"|spam)=0.2, P("win"|ham)=0.02. Email có "free","win":
> spam: 0.4×0.3×0.2=0.024; ham: 0.6×0.05×0.02=0.0006 ⇒ **spam** ($P\approx0.976$).

### 4.2.6. Cây quyết định (Decision Tree)

Chia không gian đặc trưng theo chiến lược tham lam (top-down) bằng các câu hỏi if–else theo từng đặc trưng (biên song song với trục).

```mermaid
flowchart TD
    A{"Thời tiết?"} -->|Nắng| B{"Độ ẩm > 70%?"}
    A -->|U ám| C["Chơi ✔"]
    A -->|Mưa| D{"Gió mạnh?"}
    B -->|Có| E["Không chơi ✘"]
    B -->|Không| F["Chơi ✔"]
    D -->|Có| G["Không chơi ✘"]
    D -->|Không| H["Chơi ✔"]
```

**Tiêu chí chia (độ tạp chất – impurity):**

| Độ đo | Công thức | Thuật toán |
|---|---|---|
| **Entropy** | $H(S)=-\sum_k p_k\log_2p_k$ | ID3, C4.5 |
| **Information Gain** | $IG(S,A)=H(S)-\sum_v\frac{\lvert S_v\rvert}{\lvert S\rvert}H(S_v)$ | ID3 (thiên về thuộc tính nhiều giá trị như ID!) |
| Gain Ratio | $IG/\text{SplitInfo}$ | C4.5 (khắc phục thiên lệch của ID3) |
| **Gini** | $G(S)=1-\sum_k p_k^2$ | CART (nhanh hơn Entropy vì không tính log) |
| Variance / MSE | Giảm tổng phương sai ở hai nhánh con | Cây hồi quy (CART) |

![Impurity](../images/ml_impurity.png)

> **Ví dụ.** S có 9 (+), 5 (−): $H=-\frac9{14}\log_2\frac9{14}-\frac5{14}\log_2\frac5{14}\approx0.940$. Gini $=1-(9/14)^2-(5/14)^2\approx0.459$. Entropy cực đại = 1 (2 lớp cân bằng), Gini cực đại = 0.5.

- Chống overfit: **pre-pruning** (`max_depth`, `min_samples_split`, `min_samples_leaf`, `max_leaf_nodes`), **post-pruning** (cost-complexity pruning `ccp_alpha`).
- Ưu: dễ diễn giải, **không cần chuẩn hóa**, xử lý được quan hệ phi tuyến & biến định tính. Nhược: dễ overfit, variance rất cao, **không ngoại suy** được ngoài khoảng giá trị $y$ của tập train (trong hồi quy).

### 4.2.7. Học kết hợp (Ensemble Learning) ⭐

| Phương pháp | Ý tưởng | Giảm | Chi tiết & Đại diện |
|---|---|---|---|
| **Bagging** (Bootstrap Aggregating) | Huấn luyện **song song** nhiều mô hình mạnh (cây sâu) trên các mẫu bootstrap (lấy mẫu có hoàn lại), bỏ phiếu/trung bình | **Variance** | Random Forest, ExtraTrees |
| **Random Forest** | Bagging cây + mỗi nút chia chỉ xét **ngẫu nhiên một tập con đặc trưng** ($\sqrt d$ cho phân lớp, $d/3$ cho hồi quy) ⇒ phá tương quan giữa các cây | **Variance** | Đánh giá miễn phí bằng **Out-of-Bag (OOB)** error (~36.8% mẫu không được chọn vào mỗi bootstrap) |
| **Boosting** | Huấn luyện **tuần tự** các bộ học yếu (cây nông `max_depth` 3–8), mô hình sau tập trung sửa lỗi của mô hình trước | **Bias** (và variance) | AdaBoost, Gradient Boosting, XGBoost, LightGBM, CatBoost |
| **Stacking** | Dùng mô hình meta (thường Logistic/Ridge) học cách kết hợp dự đoán **out-of-fold** của nhiều loại mô hình khác nhau (ví dụ LightGBM + NN + SVM) | Cả hai | Rất mạnh trong các cuộc thi Kaggle |

**Chi tiết hai họ Boosting kinh điển:**
1. **AdaBoost:** gán trọng số cho từng mẫu $w_i$. Sau vòng $t$, lỗi có trọng số $\epsilon_t$; trọng số bộ phân lớp $\alpha_t=\frac12\ln\frac{1-\epsilon_t}{\epsilon_t}$; tăng trọng số các mẫu đoán sai ($w_i\leftarrow w_i e^{\alpha_t}$), giảm mẫu đoán đúng. Nhạy với ngoại lai/nhãn nhiễu.
2. **Gradient Boosting (GBDT):** ở vòng $m$, huấn luyện cây mới $h_m(\mathbf x)$ để khớp **gradient âm (pseudo-residual)** $r_{im}=-\left[\frac{\partial L(y_i,F(\mathbf x_i))}{\partial F(\mathbf x_i)}\right]_{F=F_{m-1}}$, rồi cập nhật $F_m(\mathbf x)=F_{m-1}(\mathbf x)+\nu\,h_m(\mathbf x)$ ($\nu$ là learning rate / shrinkage, thường $0.01$–$0.1$).

**So sánh 3 thư viện GBDT thực chiến (vua dữ liệu bảng – tabular):**
- **XGBoost:** phát triển cây theo tầng (*level-wise*), có sẵn L1/L2 trên trọng số lá, dùng đạo hàm bậc 2 (Hessian), rất ổn định.
- **LightGBM:** phát triển cây theo lá (*leaf-wise*), chia thùng histogram + GOSS/EFB → **cực nhanh** trên dữ liệu lớn, nhưng dễ overfit trên dữ liệu nhỏ (cần chỉnh `num_leaves`, `min_child_samples`).
- **CatBoost:** dùng cây đối xứng (*oblivious trees*), xử lý **biến phân loại tự động** cực tốt bằng Ordered Target Statistics, ít cần tinh chỉnh siêu tham số.

### 4.2.8. Chính quy hóa (Regularization)

$$J(\mathbf w)=\text{Loss}(\mathbf w)+\lambda\,\Omega(\mathbf w)$$

| | Ridge (L2) | Lasso (L1) | Elastic Net |
|---|---|---|---|
| $\Omega(\mathbf w)$ | $\lVert\mathbf w\rVert_2^2=\sum w_j^2$ | $\lVert\mathbf w\rVert_1=\sum\lvert w_j\rvert$ | $\alpha\lVert\mathbf w\rVert_1+(1-\alpha)\lVert\mathbf w\rVert_2^2$ |
| Hiệu ứng | Co nhỏ đều các trọng số, không về 0; xử lý tốt đa cộng tuyến | **Đưa nhiều trọng số về đúng 0** ⇒ chọn đặc trưng (sparse) | Kết hợp cả hai (khi có nhóm biến tương quan mạnh) |
| Nghiệm đóng | $(X^\top X+\lambda I)^{-1}X^\top y$ | Không (dùng coordinate descent / LARS) | Không |
| Góc nhìn Bayes | Prior Gauss (MAP) | Prior Laplace (MAP) | |

$\lambda$ lớn ⇒ mô hình đơn giản hơn (bias ↑, variance ↓); $\lambda=0$ ⇒ không chính quy hóa. **Không** chính quy hóa hệ số chặn $b$.

![L1 vs L2](../images/ml_regularization.png)

### 4.2.9. Support Vector Machine (SVM) ⭐

Tìm siêu phẳng $\mathbf w^\top\mathbf x+b=0$ có **lề (margin) lớn nhất** $=\frac{2}{\|\mathbf w\|}$.

**Hard-margin (dữ liệu khả tách):**
$$\min_{\mathbf w,b}\ \tfrac12\|\mathbf w\|^2\quad\text{s.t.}\quad y_i(\mathbf w^\top\mathbf x_i+b)\ge1\ \ \forall i$$

**Soft-margin** (cho phép vi phạm với biến lỏng $\xi_i$):
$$\min\ \tfrac12\|\mathbf w\|^2+C\sum_i\xi_i\quad\text{s.t.}\quad y_i(\mathbf w^\top\mathbf x_i+b)\ge1-\xi_i,\ \xi_i\ge0$$
⇔ cực tiểu **hinge loss** + L2. **$C$ lớn** ⇒ phạt vi phạm nặng (lề hẹp, dễ **overfit**); **$C$ nhỏ** ⇒ lề rộng, chấp nhận vi phạm (dễ **underfit**).

![SVM](../images/ml_svm.png)

- **Support vectors:** các điểm nằm trên lề hoặc vi phạm lề ($\alpha_i>0$); **chỉ chúng quyết định siêu phẳng** (bỏ các điểm khác không làm đổi nghiệm).
- **Bài toán đối ngẫu:** $\max_\alpha\sum\alpha_i-\frac12\sum_{i,j}\alpha_i\alpha_jy_iy_j\,\mathbf x_i^\top\mathbf x_j$, $0\le\alpha_i\le C$, $\sum\alpha_iy_i=0$. Dự đoán $f(\mathbf x)=\text{sign}(\sum\alpha_iy_iK(\mathbf x_i,\mathbf x)+b)$.
- **Kernel trick:** thay tích vô hướng bằng $K(\mathbf x,\mathbf z)=\phi(\mathbf x)^\top\phi(\mathbf z)$ để phân lớp phi tuyến mà không cần tính $\phi$ tường minh:
  - Linear: $\mathbf x^\top\mathbf z$ (nhanh, dùng khi số chiều lớn như văn bản TF-IDF).
  - Polynomial: $(\mathbf x^\top\mathbf z+c)^p$.
  - **RBF/Gauss:** $\exp(-\gamma\|\mathbf x-\mathbf z\|^2)$ — **$\gamma$ lớn** ⇒ tầm ảnh hưởng mỗi điểm hẹp, biên ngoằn ngoèo (**overfit**); **$\gamma$ nhỏ** ⇒ biên trơn (**underfit**).
  - Kernel hợp lệ phải thỏa **định lý Mercer** (ma trận Gram nửa xác định dương).
- Đa lớp: One-vs-One (mặc định trong `SVC`), One-vs-Rest. Hồi quy: **SVR** ($\varepsilon$-insensitive loss).
- *Thực hành:* Bắt buộc **chuẩn hóa đặc trưng** trước khi chạy SVM! Độ phức tạp huấn luyện Kernel SVM là $O(n^2)$–$O(n^3)$ → chỉ phù hợp khi $n \lesssim 50{,}000$; nếu $n$ lớn hơn, dùng `LinearSVC` hoặc SGD với hinge loss. Tinh chỉnh $(C, \gamma)$ theo lưới logarit.

### 4.2.10. Linear Discriminant Analysis (LDA), Hiệu chỉnh xác suất & Giải thích mô hình

- **LDA (Bayes):** các lớp Gauss có chung $\Sigma$ ⇒ biên tuyến tính; **QDA:** $\Sigma$ riêng ⇒ biên bậc hai ([Chương 3](03_Nhan_Dang_Mau.md#315-hàm-phân-biệt-cho-phân-phối-chuẩn-)).
- **Fisher LDA** (giảm chiều có giám sát): tìm hướng $\mathbf w$ cực đại $J(\mathbf w)=\frac{\mathbf w^\top S_B\mathbf w}{\mathbf w^\top S_W\mathbf w}$ (phương sai giữa các lớp / trong lớp). Nghiệm 2 lớp: $\mathbf w\propto S_W^{-1}(\mathbf m_1-\mathbf m_2)$. Tối đa $c-1$ chiều.
- **Hiệu chỉnh xác suất (Probability Calibration):** Khi cần xác suất dự đoán tin cậy (không chỉ thứ hạng), ví dụ từ SVM/Naive Bayes/Random Forest, áp dụng **Platt Scaling** (khớp hàm sigmoid, tốt khi dữ liệu ít) hoặc **Isotonic Regression** (phi tham số, cần dữ liệu đủ lớn). Đánh giá bằng **Brier Score** hoặc Calibration curve.
- **Giải thích mô hình (Explainability / XAI):**
  - **Permutation Importance:** xáo trộn ngẫu nhiên 1 cột đặc trưng trên tập validation và đo mức sụt giảm hiệu năng (đáng tin cậy hơn Gini importance mặc định của cây).
  - **SHAP (SHapley Additive exPlanations):** dựa trên lý thuyết trò chơi, phân bổ đóng góp công bằng của từng đặc trưng vào dự đoán cho **từng mẫu cụ thể** (local) lẫn toàn cục (global).
  - **LIME:** xấp xỉ mô hình phức tạp bằng mô hình tuyến tính đơn giản trong vùng lân cận một mẫu.

### 4.2.11. Bảng tóm tắt thuật toán có giám sát

| Thuật toán | Loại | Biên quyết định | Cần scale? | Ưu điểm | Nhược điểm |
|---|---|---|---|---|---|
| Linear Regression | Hồi quy | — | Khi có L1/L2 | Đơn giản, diễn giải tốt | Chỉ quan hệ tuyến tính |
| Logistic Regression | Phân lớp | Tuyến tính | Có | Xác suất hiệu chỉnh tốt, nhanh, baseline chuẩn | Biên tuyến tính |
| k-NN | Cả hai | Phi tuyến tùy ý | **Bắt buộc** | Không cần huấn luyện | Dự đoán chậm, yếu ở chiều cao |
| Naive Bayes | Phân lớp | Tuyến tính/bậc hai | Không | Cực nhanh, tốt với văn bản & dữ liệu ít | Giả định độc lập, xác suất kém chuẩn |
| Decision Tree | Cả hai | Song song trục | Không | Rất dễ giải thích | Overfit, không ổn định |
| Random Forest | Cả hai | Phức tạp | Không | Mạnh, ít overfit, ít cần tune | Nặng bộ nhớ, khó giải thích |
| GBDT (XGB/LGBM/Cat) | Cả hai | Phức tạp | Không | **Mạnh nhất cho dữ liệu bảng** | Nhạy siêu tham số, dễ overfit nếu dữ liệu ít |
| SVM (RBF) | Cả hai | Tuyến tính / kernel | **Bắt buộc** | Tốt với chiều cao, dữ liệu nhỏ–vừa | Chậm khi $n$ lớn, không ra xác suất tự nhiên |
| Neural Network | Cả hai | Phi tuyến tùy ý | **Bắt buộc** | Mạnh nhất cho ảnh, âm thanh, văn bản | Cần nhiều dữ liệu & tài nguyên |

---

## 4.3. Học không giám sát (Unsupervised Learning)

### 4.3.1. Phân cụm K-Means ⭐

**Mục tiêu:** cực tiểu tổng bình phương khoảng cách trong cụm (WCSS / inertia):
$$J=\sum_{k=1}^{K}\sum_{\mathbf x_i\in C_k}\|\mathbf x_i-\boldsymbol\mu_k\|^2$$

**Thuật toán Lloyd:**
1. Khởi tạo $K$ tâm (ngẫu nhiên hoặc **k-means++**: chọn tâm mới với xác suất $\propto$ khoảng cách bình phương đến tâm gần nhất đã chọn → giảm mạnh khả năng kẹt cực tiểu xấu).
2. **Bước gán (Assignment):** gán mỗi điểm vào tâm gần nhất.
3. **Bước cập nhật (Update):** tâm mới = trung bình các điểm trong cụm.
4. Lặp 2–3 đến khi hội tụ (tâm không đổi).

![K-means](../images/ml_kmeans.png)

- Luôn **hội tụ** ($J$ giảm đơn điệu) nhưng chỉ đến **cực tiểu địa phương** ⇒ chạy nhiều lần (`n_init=10..20`) chọn kết quả có $J$ nhỏ nhất.
- Độ phức tạp mỗi vòng $O(nKd)$.
- Hạn chế: phải chọn $K$ trước; giả định cụm **hình cầu, phương sai & kích thước tương đương**; nhạy ngoại lai và thang đo (bắt buộc **chuẩn hóa** trước!); không xử lý cụm hình dạng phức tạp (hình lưỡi liềm, vòng tròn đồng tâm).
- **Chọn K:** phương pháp **Elbow** (khuỷu tay trên đồ thị $J$ theo $K$), **Silhouette** $s=\frac{b-a}{\max(a,b)}\in[-1,1]$ ($a$: khoảng cách trung bình trong cụm, $b$: đến cụm gần nhất — càng gần 1 càng tốt), Gap statistic.
- Biến thể: **K-medoids** (tâm là điểm dữ liệu thật, bền với ngoại lai), Mini-batch K-means (cho dữ liệu rất lớn), K-prototypes (dữ liệu hỗn hợp số + phân loại). K-means là trường hợp giới hạn của EM cho GMM (gán cứng, $\Sigma_k=\sigma^2 I$).

### 4.3.2. Phân cụm phân cấp (Hierarchical clustering)

- **Agglomerative (bottom-up):** mỗi điểm là một cụm → lần lượt gộp hai cụm gần nhất. **Divisive (top-down):** ngược lại.
- **Linkage** (khoảng cách giữa hai cụm): *single* (min – dễ tạo hiệu ứng "chuỗi" dài), *complete* (max – cụm chặt, nhạy ngoại lai), *average*, *Ward* (gộp hai cụm sao cho tổng phương sai tăng ít nhất – thường cho cụm đều đẹp nhất).
- Kết quả là **dendrogram**; cắt ở độ cao mong muốn để có số cụm. Không cần chọn $K$ trước; chi phí $O(n^2)$–$O(n^3)$ → chỉ phù hợp khi $n$ không quá lớn.

### 4.3.3. DBSCAN (Density-based)

- Tham số: bán kính $\varepsilon$, số điểm tối thiểu `MinPts` (mẹo thực hành: `MinPts` $\ge d+1$ hoặc $2d$; chọn $\varepsilon$ bằng đồ thị **k-distance** tại điểm "khuỷu tay").
- Phân loại điểm: **core** ($\ge$ MinPts lân cận trong $\varepsilon$), **border** (nằm trong $\varepsilon$ của 1 điểm core nhưng tự nó không đủ MinPts), **noise** (ngoại lai, gán nhãn −1).
- Ưu: tìm cụm **hình dạng bất kỳ**, tự xác định số cụm, tự phát hiện nhiễu. Nhược: khó khi các cụm có **mật độ khác nhau** (khắc phục bằng **HDBSCAN**), nhạy $\varepsilon$, yếu ở số chiều cao.

### 4.3.4. Gaussian Mixture Model (GMM) & thuật toán EM

$$p(\mathbf x)=\sum_{k=1}^K\pi_k\,\mathcal N(\mathbf x\mid\boldsymbol\mu_k,\Sigma_k),\quad\sum\pi_k=1$$

**EM (Expectation–Maximization):**
- **E-step:** tính "trách nhiệm" (responsibility) $\gamma_{ik}=\dfrac{\pi_k\mathcal N(\mathbf x_i\mid\boldsymbol\mu_k,\Sigma_k)}{\sum_j\pi_j\mathcal N(\mathbf x_i\mid\boldsymbol\mu_j,\Sigma_j)}$ (gán **mềm**).
- **M-step:** $N_k=\sum_i\gamma_{ik}$; $\pi_k=N_k/n$; $\boldsymbol\mu_k=\frac{1}{N_k}\sum_i\gamma_{ik}\mathbf x_i$; $\Sigma_k=\frac1{N_k}\sum_i\gamma_{ik}(\mathbf x_i-\boldsymbol\mu_k)(\mathbf x_i-\boldsymbol\mu_k)^\top$.
- Log-likelihood **không giảm** qua mỗi vòng; hội tụ cực đại địa phương. Chọn $K$ bằng **AIC / BIC** (phạt số tham số).
- So với K-means: gán mềm (xác suất thuộc từng cụm), cụm hình ellipse, dùng được để sinh mẫu mới.

**So sánh nhanh khi chọn thuật toán phân cụm:**
- Dữ liệu lớn, cụm hình cầu → **K-Means** (hoặc Mini-batch K-Means).
- Cụm hình ellipse, cần xác suất mềm → **GMM**.
- Cụm hình dạng bất kỳ, có nhiều nhiễu → **DBSCAN / HDBSCAN**.
- Muốn xem cấu trúc cây phân cấp, dữ liệu nhỏ → **Hierarchical (Ward)**.

### 4.3.5. Giảm chiều: PCA ⭐

**Mục tiêu:** chiếu dữ liệu lên không gian $k$ chiều sao cho **phương sai giữ lại lớn nhất** ($\Leftrightarrow$ lỗi tái tạo bình phương nhỏ nhất).

**Thuật toán:**
1. **Chuẩn hóa / trừ trung bình (centering):** $\tilde X=X-\bar{\mathbf x}$ (bắt buộc! Nếu các biến khác đơn vị phải chia thêm cho $\sigma$).
2. Ma trận hiệp phương sai $S=\frac{1}{n}\tilde X^\top\tilde X$ (hoặc $\frac{1}{n-1}$).
3. Phân rã trị riêng $S\mathbf u_j=\lambda_j\mathbf u_j$, sắp $\lambda_1\ge\lambda_2\ge\dots$ (thực tế dùng **SVD** của $\tilde X$ để ổn định số học hơn).
4. Lấy $k$ vector riêng đầu $U_k$; dữ liệu mới $Z=\tilde XU_k$.

- Các thành phần chính **trực giao**, các tọa độ mới **không tương quan**.
- Tỉ lệ phương sai giải thích: $\frac{\lambda_j}{\sum_i\lambda_i}$; chọn $k$ để giữ ~90–99% phương sai (scree plot).
- PCA là **tuyến tính, không giám sát** (không dùng nhãn — khác Fisher LDA; hướng phương sai lớn nhất chưa chắc là hướng tách lớp tốt nhất!).
- *Thực hành:* Khi dùng PCA trong bài toán có giám sát, chỉ `fit` PCA trên **train** rồi `transform` val/test. Với ma trận thưa (như TF-IDF), không thể trừ trung bình vì sẽ làm đặc ma trận → dùng **TruncatedSVD (LSA)**.

![PCA](../images/ml_pca.png)

> **Ví dụ.** Trị riêng: 4, 2, 1, 0.5, 0.5 (tổng 8). Giữ 2 thành phần ⇒ giữ (4+2)/8 = 75% phương sai.

**Các phương pháp giảm chiều khác:**
- **Kernel PCA:** giảm chiều phi tuyến bằng kernel trick.
- **t-SNE:** giữ cấu trúc lân cận cục bộ rất đẹp để trực quan hóa 2D/3D. *Lưu ý thực hành:* **không** diễn giải khoảng cách giữa các cụm xa nhau hay kích thước cụm trên t-SNE; phụ thuộc siêu tham số `perplexity` (5–50); không có hàm `transform` cho điểm mới; nên giảm chiều bằng PCA xuống ~50 chiều trước khi chạy t-SNE.
- **UMAP:** nhanh hơn t-SNE, giữ cả cấu trúc cục bộ lẫn một phần cấu trúc toàn cục, có thể `transform` điểm mới.
- **Autoencoder** (phi tuyến, xem [Chương 5](05_Deep_Learning.md)), **ICA** (tách nguồn độc lập, bài toán cocktail party), **NMF** (phân rã không âm, tách chủ đề).

### 4.3.6. Các bài toán không giám sát khác

- **Ước lượng mật độ:** Histogram, Parzen/KDE, GMM ([Chương 3](03_Nhan_Dang_Mau.md#35-ước-lượng-phi-tham-số)).
- **Phát hiện bất thường (Anomaly detection):** **Isolation Forest** (điểm bất thường bị cô lập ở độ sâu cây rất nông — rất nhanh và hiệu quả thực tế), One-class SVM, LOF (Local Outlier Factor), lỗi tái tạo của Autoencoder.
- **Luật kết hợp (Association rules)** – thuật toán **Apriori**, FP-Growth:
  - Support $(A\to B)=P(A\cup B)$ = tỉ lệ giao dịch chứa cả A và B.
  - Confidence $(A\to B)=\frac{\text{support}(A\cup B)}{\text{support}(A)}=P(B\mid A)$.
  - Lift $=\frac{\text{confidence}(A\to B)}{\text{support}(B)}$; Lift > 1: tương quan dương, Lift = 1: độc lập.
  - Nguyên lý Apriori: tập con của tập phổ biến cũng phổ biến (dùng để cắt tỉa không gian tìm kiếm).

### 4.3.7. Đánh giá phân cụm

- **Nội tại (không nhãn):** WCSS, Silhouette, Davies–Bouldin (càng nhỏ càng tốt), Calinski–Harabasz (càng lớn càng tốt).
- **Ngoại tại (có nhãn thật):** Purity, Rand Index / **Adjusted Rand Index (ARI)**, **NMI** (Normalized Mutual Information).

---

## 4.4. Học tăng cường (Reinforcement Learning)

### 4.4.1. Mô hình tương tác Agent – Environment

```mermaid
flowchart LR
    A["Agent (tác tử)<br/>chính sách π"] -->|"hành động aₜ"| E["Environment (môi trường)"]
    E -->|"trạng thái sₜ₊₁"| A
    E -->|"phần thưởng rₜ₊₁"| A
```

| Thành phần | Ý nghĩa |
|---|---|
| Trạng thái $s\in\mathcal S$ | Mô tả tình huống hiện tại |
| Hành động $a\in\mathcal A$ | Lựa chọn của agent |
| Phần thưởng $r$ | Tín hiệu vô hướng đánh giá tức thời |
| Chính sách (policy) $\pi(a\mid s)$ | Cách chọn hành động (xác định hoặc ngẫu nhiên) |
| Hàm giá trị $V^\pi(s)$, $Q^\pi(s,a)$ | Phần thưởng tích lũy kỳ vọng |
| Mô hình (model) | $P(s'\mid s,a)$, $R(s,a)$ — có thể biết hoặc không |

Đặc điểm khác biệt với Supervised Learning: không có "nhãn đúng", chỉ có phần thưởng; phần thưởng thường **trễ** (*credit assignment problem* — hành động nào trước đó dẫn đến thắng/thua?); hành động của agent ảnh hưởng trực tiếp phân phối dữ liệu tương lai (**dữ liệu không i.i.d.**).

### 4.4.2. Quá trình quyết định Markov (MDP)

MDP là bộ $(\mathcal S,\mathcal A,P,R,\gamma)$:
- **Tính Markov:** $P(s_{t+1}\mid s_t,a_t,s_{t-1},\dots)=P(s_{t+1}\mid s_t,a_t)$ — tương lai chỉ phụ thuộc hiện tại. (Nếu không quan sát đủ trạng thái → **POMDP**, thường khắc phục bằng cách ghép $k$ khung hình liên tiếp hoặc dùng RNN.)
- **Return (tổng phần thưởng chiết khấu):**
$$G_t=r_{t+1}+\gamma r_{t+2}+\gamma^2r_{t+3}+\dots=\sum_{k=0}^\infty\gamma^kr_{t+k+1}$$
- **Hệ số chiết khấu** $\gamma\in[0,1]$: $\gamma\to0$ "thiển cận" (chỉ quan tâm phần thưởng tức thời), $\gamma\to1$ "nhìn xa" (thường dùng $0.95$–$0.99$). Đảm bảo tổng hữu hạn; nếu $r$ không đổi thì $G=\frac{r}{1-\gamma}$.
- Tác vụ **episodic** (có trạng thái kết thúc) vs **continuing**.

> **Ví dụ.** $\gamma=0.9$, chuỗi thưởng 1, 0, 0, 10: $G_0=1+0+0+0.9^3\cdot10=1+7.29=8.29$.

### 4.4.3. Hàm giá trị và phương trình Bellman ⭐

$$V^\pi(s)=E_\pi[G_t\mid s_t=s],\qquad Q^\pi(s,a)=E_\pi[G_t\mid s_t=s,a_t=a]$$

**Phương trình kỳ vọng Bellman:**
$$V^\pi(s)=\sum_a\pi(a\mid s)\sum_{s'}P(s'\mid s,a)\big[R(s,a,s')+\gamma V^\pi(s')\big]$$

**Phương trình tối ưu Bellman:**
$$V^*(s)=\max_a\sum_{s'}P(s'\mid s,a)\big[R+\gamma V^*(s')\big],\qquad
Q^*(s,a)=\sum_{s'}P(s'\mid s,a)\big[R+\gamma\max_{a'}Q^*(s',a')\big]$$

**Chính sách tối ưu:** $\pi^*(s)=\arg\max_a Q^*(s,a)$. Quan hệ: $V^\pi(s)=\sum_a\pi(a|s)Q^\pi(s,a)$; $V^*(s)=\max_aQ^*(s,a)$.

![Grid world](../images/ml_rl_gridworld.png)

### 4.4.4. Quy hoạch động (Dynamic Programming) – khi biết mô hình

- **Policy Evaluation:** lặp phương trình kỳ vọng Bellman để tính $V^\pi$.
- **Policy Iteration:** lặp (đánh giá chính sách $\rightleftarrows$ cải thiện chính sách tham lam $\pi'(s)=\arg\max_aQ^\pi(s,a)$) đến khi ổn định.
- **Value Iteration:** $V_{k+1}(s)=\max_a\sum_{s'}P(s'|s,a)[R+\gamma V_k(s')]$, hội tụ về $V^*$ (ánh xạ co).

### 4.4.5. Học không cần mô hình (Model-free)

| Phương pháp | Cập nhật | Đặc điểm |
|---|---|---|
| **Monte Carlo** | $V(s)\leftarrow V(s)+\alpha[G_t-V(s)]$ | Chờ hết episode; không bias, **variance cao** |
| **TD(0)** | $V(s)\leftarrow V(s)+\alpha[r+\gamma V(s')-V(s)]$ | **Bootstrapping** (dùng ước lượng để cập nhật ước lượng); cập nhật từng bước; có bias, **variance thấp**. $\delta=r+\gamma V(s')-V(s)$ là **TD error** |
| **SARSA** (on-policy TD) | $Q(s,a)\leftarrow Q(s,a)+\alpha[r+\gamma Q(s',a')-Q(s,a)]$ | Dùng hành động $a'$ thực sự chọn theo chính sách hiện tại |
| **Q-learning** (off-policy TD) ⭐ | $Q(s,a)\leftarrow Q(s,a)+\alpha[r+\gamma\max_{a'}Q(s',a')-Q(s,a)]$ | Học $Q^*$ bất kể chính sách hành xử |

> **Ví dụ Q-learning.** $Q(s,a)=2$, $\alpha=0.5$, $\gamma=0.9$, $r=1$, $\max_{a'}Q(s',a')=4$:
> $Q\leftarrow2+0.5[1+0.9\cdot4-2]=2+0.5(2.6)=3.3$.

- **On-policy vs Off-policy (ví dụ Cliff Walking):** Đi gần mép vực ngắn nhất nhưng nếu khám phá ngẫu nhiên ($\varepsilon$-greedy) có thể rơi xuống vực. **SARSA (on-policy)** học chính sách **an toàn** đi vòng xa vực vì nó tính đến xác suất tự mình bước nhầm; **Q-learning (off-policy)** học đường **tối ưu sát vực** vì giả định bước sau luôn chọn hành động tối ưu nhất.
- **Model-based** (học/biết $P,R$ rồi lập kế hoạch — hiệu quả mẫu cao hơn) vs **Model-free**.

### 4.4.6. Exploration vs Exploitation

- **Khai thác (exploitation):** chọn hành động tốt nhất đã biết. **Khám phá (exploration):** thử hành động mới để tìm phần thưởng lớn hơn.
- **$\varepsilon$-greedy:** với xác suất $\varepsilon$ chọn ngẫu nhiên, ngược lại chọn $\arg\max_aQ(s,a)$; thường giảm dần $\varepsilon$ (ví dụ từ $1.0\to 0.05$).
- **Softmax/Boltzmann**, **UCB** (Upper Confidence Bound): $a=\arg\max\big[\hat Q(a)+c\sqrt{\frac{\ln t}{N(a)}}\big]$ (ưu tiên hành động ít được thử), **Thompson Sampling**.
- Bài toán **Multi-armed bandit**: RL với 1 trạng thái (dùng trong A/B testing, quảng cáo).

### 4.4.7. Deep RL, Policy Gradient & Lưu ý thực hành RL

- **Bộ ba tử thần (Deadly Triad):** Kết hợp *Function Approximation (mạng nơ-ron) + Bootstrapping + Off-policy* khiến quá trình huấn luyện rất dễ **phân kỳ / bất ổn**.
- **DQN (Deep Q-Network):** xấp xỉ $Q(s,a;\theta)$ bằng mạng nơ-ron; khắc phục bất ổn bằng:
  1. **Experience Replay:** lưu bộ $(s,a,r,s')$ vào bộ đệm rồi lấy mẫu ngẫu nhiên → phá tương quan giữa các bước liên tiếp và tái sử dụng dữ liệu.
  2. **Target Network:** dùng bản sao $\theta^-$ cập nhật chậm để tính mục tiêu $r+\gamma\max_{a'}Q(s',a';\theta^-)$ → tránh mục tiêu "chạy lung tung".
  - Cải tiến: **Double DQN** (giảm lỗi ước lượng quá cao – overestimation bias của $\max$), Dueling DQN, Prioritized Experience Replay.
- **Policy Gradient (REINFORCE):** tham số hóa trực tiếp $\pi_\theta(a|s)$, $\nabla_\theta J=E[\nabla_\theta\ln\pi_\theta(a|s)\,(G_t-b)]$; xử lý tự nhiên không gian **hành động liên tục** và chính sách ngẫu nhiên.
- **Actor–Critic:** Actor (học chính sách $\pi_\theta$) + Critic (học $V_\phi$ để tính **Advantage** $A_t = Q_t - V_t$, giảm variance mạnh). Các thuật toán chuẩn công nghiệp hiện nay: **PPO** (Proximal Policy Optimization — cắt tỉa tỉ lệ thay đổi chính sách để học ổn định, dễ dùng nhất), **SAC** (Soft Actor-Critic — tối đa hóa phần thưởng + entropy, rất tốt cho robot hành động liên tục), DDPG/TD3.
- **Lưu ý thực hành RL:**
  - **Reward Shaping & Reward Hacking:** Phần thưởng quá thưa (*sparse*, chỉ thưởng khi thắng) khiến agent không bao giờ học được; nhưng thiết kế thưởng phụ không khéo khiến agent "gian lận" (ví dụ chạy vòng tròn ăn điểm phụ thay vì về đích).
  - **Chuẩn hóa observation & reward** (reward clipping/scaling) giúp mạng nơ-ron học ổn định hơn nhiều.
  - RL có phương sai giữa các lần chạy rất lớn → luôn chạy và báo cáo trung bình trên **nhiều random seed** (ít nhất 3–5 seed).
- Ứng dụng: AlphaGo/AlphaZero, game Atari, điều khiển robot, **RLHF** (Reinforcement Learning from Human Feedback — căn chỉnh LLM như ChatGPT).

---

## 4.5. Kinh nghiệm thực hành, Debug & Checklist huấn luyện ML ⭐

### 4.5.1. Quy trình làm việc thực chiến (Baseline → Iterate)

1. **Hiểu bài toán & chọn đúng Metric trước khi code:** Phân lớp mất cân bằng → F1 / PR-AUC / MCC; Hồi quy có ngoại lai → MAE / Huber; Cần xếp hạng → ROC-AUC / NDCG.
2. **Xây dựng Baseline cực đơn giản ngay lập tức:**
   - DummyClassifier / DummyRegressor (đoán lớp đa số / trung bình) → kiểm tra xem mô hình của mình có thực sự học được hơn đoán mò không.
   - Logistic Regression / Ridge hoặc LightGBM mặc định → làm mốc (benchmark) chuẩn.
3. **Thay đổi từng thứ một (Controlled Experiments):** Ghi log mọi thí nghiệm (đặc trưng, siêu tham số, điểm CV) để biết chính xác thay đổi nào thực sự cải thiện kết quả.
4. **Phân tích lỗi (Error Analysis):** Lấy 20–50 mẫu dự đoán sai nặng nhất trên tập **validation** ra xem bằng mắt:
   - Có nhãn bị gán sai trong dữ liệu không?
   - Có nhóm dữ liệu cụ thể nào mô hình luôn đoán sai không?
   - Thiếu đặc trưng gì mà con người nhìn ra ngay nhưng mô hình không có?
5. **Chỉ chạm tập Test đúng 1 lần cuối cùng** sau khi đã chốt toàn bộ mô hình và siêu tham số.

### 4.5.2. Chẩn đoán nhanh bằng Learning Curves

Vẽ lỗi Train và lỗi Validation theo **số lượng mẫu huấn luyện $n$**:

| Hình dạng đồ thị | Chẩn đoán | Hành động đúng |
|---|---|---|
| Cả lỗi Train và Val đều **hội tụ ở mức cao** và sát nhau | **High Bias (Underfitting)** | **Thêm dữ liệu KHÔNG giúp ích!** Hãy dùng mô hình mạnh hơn, tạo thêm đặc trưng mới, giảm chính quy hóa |
| Lỗi Train rất thấp, lỗi Val cao nhưng đang **giảm dần khi $n$ tăng** (khoảng cách lớn) | **High Variance (Overfitting)** | **Thêm dữ liệu SẼ giúp ích!** Hoặc tăng chính quy hóa, giảm số đặc trưng, dùng Ensemble (Bagging) |

### 4.5.3. Bảng tra cứu chọn mô hình nhanh theo bài toán

| Tình huống thực tế | Mô hình nên thử đầu tiên |
|---|---|
| **Dữ liệu dạng bảng (Tabular)** — trung bình đến lớn | **LightGBM / CatBoost / XGBoost** (thường thắng cả Deep Learning), so sánh với Random Forest |
| **Dữ liệu bảng ít mẫu** ($n < 1{,}000$) | **Logistic/Ridge/Lasso**, SVM (RBF/Linear), Random Forest (tránh mô hình quá phức tạp) |
| **Cần giải thích rõ ràng cho nghiệp vụ** (ngân hàng, y tế) | **Logistic/Linear Regression**, Decision Tree nông, hoặc GBDT + **SHAP** |
| **Dữ liệu văn bản cơ bản** (phân loại nhanh, ít tài nguyên) | **TF-IDF + Logistic Regression / LinearSVC / Multinomial NB** (rất khó bị đánh bại ở tốc độ/hiệu năng!) |
| **Ảnh, âm thanh, văn bản phức tạp, chuỗi dài** | **Deep Learning** (CNN, Transformer — Chương 5) |
| **Nhiều chiều hơn số mẫu** ($d \gg n$, ví dụ dữ liệu gen) | **Lasso / Elastic Net / Linear SVM** |

### 4.5.4. Checklist chống lỗi kinh điển trước khi nộp/triển khai

- [ ] Đã kiểm tra trùng lặp dữ liệu (duplicates), giá trị vô lý (tuổi âm, giá = 0), tỷ lệ missing?
- [ ] Đã đóng gói toàn bộ tiền xử lý (Scaler, Imputer, Encoder, PCA, SMOTE) vào **`Pipeline`** để đảm bảo **không có Data Leakage**?
- [ ] Đã dùng đúng chiến lược chia dữ liệu? (Stratified cho phân lớp, Group cho dữ liệu theo user/bệnh nhân, TimeSeriesSplit cho chuỗi thời gian)
- [ ] Đã chuẩn hóa đặc trưng khi dùng k-NN, SVM, Logistic/Linear, PCA, K-Means chưa?
- [ ] Đã tinh chỉnh **ngưỡng quyết định (threshold)** trên tập validation thay vì mặc định 0.5 khi dữ liệu mất cân bằng chưa?
- [ ] Đã cố định `random_state` để tái lập được kết quả chưa?

---

## 4.6. Câu hỏi trắc nghiệm ôn tập

**Câu 1.** Bài toán dự đoán giá nhà từ diện tích là:
A. Phân lớp có giám sát B. Hồi quy có giám sát C. Phân cụm D. Học tăng cường

**Câu 2.** Mô hình có lỗi train 1%, lỗi test 25%. Hiện tượng và cách khắc phục:
A. Underfitting; tăng độ phức tạp B. Overfitting; thêm dữ liệu/chính quy hóa C. Underfitting; giảm dữ liệu D. Mô hình tốt

**Câu 3.** Chính quy hóa có xu hướng đưa nhiều trọng số về đúng 0:
A. L2 B. L1 C. Dropout D. Batch norm

**Câu 4.** Trong SVM, tham số $C$ rất lớn dẫn đến:
A. Lề rộng, cho phép nhiều vi phạm B. Lề hẹp, phạt nặng vi phạm (dễ overfit) C. Không ảnh hưởng D. Chuyển sang kernel RBF

**Câu 5.** Random Forest chủ yếu giảm ___ còn Boosting chủ yếu giảm ___:
A. bias; variance B. variance; bias C. bias; bias D. variance; variance

**Câu 6.** TP=30, FP=10, FN=20. Precision và Recall:
A. 0.75; 0.6 B. 0.6; 0.75 C. 0.75; 0.4 D. 0.3; 0.2

**Câu 7.** Phát biểu **sai** về K-means:
A. Cần chọn K trước B. Luôn hội tụ về cực tiểu toàn cục C. Nhạy với khởi tạo D. Giả định cụm dạng cầu

**Câu 8.** PCA tìm các hướng:
A. Phân tách lớp tốt nhất B. Có phương sai dữ liệu lớn nhất C. Có phương sai nhỏ nhất D. Song song với trục tọa độ

**Câu 9.** Entropy của tập có 4 mẫu dương và 4 mẫu âm:
A. 0 B. 0.5 C. 1 D. 2

**Câu 10.** Q-learning là phương pháp:
A. On-policy, model-based B. Off-policy, model-free C. On-policy, model-free D. Supervised

**Câu 11.** Hệ số chiết khấu $\gamma=0$ nghĩa là agent:
A. Chỉ quan tâm phần thưởng tức thời B. Quan tâm như nhau mọi phần thưởng tương lai C. Không học D. Khám phá ngẫu nhiên

**Câu 12.** Logistic regression có biên quyết định:
A. Bậc hai B. Tuyến tính C. Hình tròn D. Tùy kernel

**Câu 13.** $Q(s,a)=1, \alpha=0.1, \gamma=0.9, r=2, \max Q(s',\cdot)=5$. Giá trị $Q$ mới:
A. 1.55 B. 1.65 C. 6.5 D. 1.0

**Câu 14.** Thuật toán phân cụm phát hiện được nhiễu và cụm có hình dạng bất kỳ:
A. K-means B. DBSCAN C. PCA D. Naive Bayes

**Câu 15.** Dữ liệu 99% âm, 1% dương; mô hình luôn dự đoán âm. Phát biểu đúng:
A. Accuracy 99%, Recall = 0 B. Accuracy 1% C. Precision = 1 D. F1 = 0.99

**Câu 16.** Áp dụng `StandardScaler().fit_transform(X)` trên toàn bộ tập dữ liệu **trước** khi chia train/test sẽ gây ra hiện tượng gì?
A. Underfitting B. Data leakage (rò rỉ dữ liệu) C. Vanishing gradient D. Curse of dimensionality

**Câu 17.** Khi tập dữ liệu có nhiều bệnh nhân và mỗi bệnh nhân có nhiều ảnh X-quang, cách chia cross-validation đúng là:
A. KFold ngẫu nhiên B. GroupKFold theo mã bệnh nhân C. TimeSeriesSplit D. Leave-one-out

**Câu 18.** Thuật toán nào sau đây **không** bị ảnh hưởng nếu chưa chuẩn hóa thang đo đặc trưng?
A. k-NN B. SVM với kernel RBF C. Decision Tree / Random Forest D. PCA

**Câu 19.** Trong bài toán mất cân bằng lớp nghiêm trọng (0.5% dương), độ đo nào phản ánh hiệu năng trung thực hơn ROC-AUC?
A. Accuracy B. PR-AUC (Precision–Recall AUC) C. Specificity D. MSE

**Câu 20.** Đường cong học (learning curve) cho thấy cả lỗi train và lỗi validation đều cao và gần như trùng nhau khi tăng kích thước dữ liệu. Giải pháp nào **không** hiệu quả?
A. Tăng độ phức tạp mô hình B. Tạo thêm đặc trưng tốt hơn C. Thu thập thêm nhiều dữ liệu huấn luyện D. Giảm hệ số chính quy hóa $\lambda$

<details>
<summary><b>👉 Đáp án & lời giải</b></summary>

1. B · 2. B · 3. B · 4. B · 5. B · 6. A ($30/40$; $30/50$) · 7. B · 8. B · 9. C · 10. B · 11. A
12. B · 13. A ($1+0.1[2+4.5-1]=1.55$) · 14. B · 15. A
16. **B.** Thông tin mean/std của tập test đã lọt vào quá trình huấn luyện.
17. **B.** Tránh việc ảnh của cùng một bệnh nhân xuất hiện ở cả train và val (group leakage).
18. **C.** Cây quyết định chỉ dựa trên thứ tự ngưỡng chia từng đặc trưng nên bất biến với phép biến đổi đơn điệu.
19. **B.** ROC-AUC dễ trông cao giả tạo vì TN quá lớn làm FPR rất nhỏ.
20. **C.** Đây là High Bias (underfitting); thêm dữ liệu không giúp ích.

</details>

---
⬅️ [Chương 3 – Nhận dạng mẫu](03_Nhan_Dang_Mau.md) · 🏠 [Mục lục](../README.md) · ➡️ [Chương 5 – Deep Learning](05_Deep_Learning.md)
