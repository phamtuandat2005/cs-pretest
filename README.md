# GIÁO TRÌNH ÔN TẬP KHOA HỌC MÁY TÍNH 

Tài liệu ôn tập chi tiết theo dạng giáo trình, bám sát đầy đủ đề cương **Khoa học máy tính Pretest **, kèm hình ảnh minh họa, sơ đồ trực quan, ví dụ tính tay và bộ câu hỏi trắc nghiệm có lời giải cho từng chương.

---

## 📋 Thông tin & Lưu ý phòng thi

1. **Chuẩn bị dụng cụ:** Giấy nháp (**2 tờ giấy trắng** ghi rõ *Họ tên*, *Mã số sinh viên*) và bút viết.
2. **Hình thức thi:** Trắc nghiệm **offline**, thời gian **60 phút** trên máy tính tại phòng máy khoa CNTT.

> 💡 **Chiến thuật làm bài 60 phút:** Ưu tiên trả lời nhanh các câu lý thuyết/nhận dạng khái niệm trước; dùng 2 tờ giấy nháp cho các bài tính nhanh (Bayes, phân phối chuẩn, KTC/kiểm định, hồi quy OLS, MLE/MAP, kích thước & số tham số CNN, Q-learning). Đọc kỹ từ khóa phủ định (*"sai"*, *"không phải"*).

---

## 📚 Mục lục giáo trình

| Chương | Nội dung trọng tâm (theo đề cương) | File bài giảng | Hình minh họa | Trắc nghiệm |
|---|---|---|---|---|
| **Chương 1** | **Xác suất:** Xác suất có điều kiện & độc lập · Biến ngẫu nhiên rời rạc · Biến ngẫu nhiên liên tục · Xác suất hợp (joint probability) của hai biến ngẫu nhiên | [01_Xac_Suat.md](docs/01_Xac_Suat.md) | 8 hình + Mermaid | 12 câu |
| **Chương 2** | **Thống kê:** Ước lượng (điểm & khoảng tin cậy) · Kiểm định giả thuyết · Hồi qui tuyến tính (đơn & bội) | [02_Thong_Ke.md](docs/02_Thong_Ke.md) | 9 hình + Mermaid | 12 câu |
| **Chương 3** | **Nhận dạng mẫu:** Lý thuyết quyết định Bayes · MLE · MAP · Ước lượng Bayes · Ước lượng phi tham số (Parzen windows, k-NN) | [03_Nhan_Dang_Mau.md](docs/03_Nhan_Dang_Mau.md) | 10 hình + Mermaid | 14 câu |
| **Chương 4** | **Machine Learning:** Supervised Learning · Unsupervised Learning · Reinforcement Learning · Kinh nghiệm thực hành & Debug ML | [04_Machine_Learning.md](docs/04_Machine_Learning.md) | 13 hình + Mermaid | 20 câu |
| **Chương 5** | **Deep Learning:** Neural Networks · Convolutional Neural Networks (CNN) · Sequence Models · Kinh nghiệm train, Debug & Tối ưu GPU | [05_Deep_Learning.md](docs/05_Deep_Learning.md) | 12 hình + Mermaid | 22 câu |

**Tổng cộng:** 5 chương chi tiết · 50+ hình minh họa trực quan · 80 câu hỏi trắc nghiệm ôn tập có đáp án & lời giải.

### 🖥️ Bài thi thử trắc nghiệm trực tuyến (chọn đáp án trực tiếp)

- **Làm trực tiếp trên web (không cần tải về):** https://phamtuandat2005.github.io/cs-pretest/quiz/ (trang chủ: https://phamtuandat2005.github.io/cs-pretest/) *(cần bật GitHub Pages)*
- **Hoặc mở offline từ repo:** [`quiz/index.html`](quiz/index.html)

Hỗ trợ chọn đáp án trực tiếp, đồng hồ đếm ngược 60 phút, đặt cờ, trộn câu/đáp án, tự chấm điểm & xem lời giải chi tiết theo từng chủ đề:

- **Đề gốc (33 câu):** Dựng lại từ ảnh chụp đề thi đợt trước (các câu 15–49, đã giải lại & kiểm tra kỹ đáp án, kèm cảnh báo câu bẫy).
- **Câu mở rộng (18 câu):** Bổ sung theo đúng đề cương cả 5 chương.
- **Đề đầy đủ (51 câu / 60 phút):** Kết hợp cả hai phần để luyện tốc độ như phòng thi thật.

> 💡 **Khóa học mở rộng (từ học nền tảng đến đi làm):** Xem thêm thư mục [`ai-engineer/`](ai-engineer/README.md) — **10 học phần AI Engineer thực chiến** (Python/FastAPI/Docker, LLM & Context Eng., Hybrid Search/Vector DB, Production RAG, Agents/MCP, LoRA/QLoRA/DPO, Evals & Guardrails, vLLM/LLMOps, AI System Design, Portfolio & 35+ câu phỏng vấn).

---

## 🗺️ Sơ đồ liên kết kiến thức

Các nội dung trong đề thi không rời rạc mà xây dựng kế thừa trực tiếp lên nhau:

```mermaid
flowchart LR
    C1["Chương 1<br/>Xác suất<br/>(Bayes, PMF/PDF, Joint)"] --> C2["Chương 2<br/>Thống kê<br/>(Ước lượng, Kiểm định, OLS)"]
    C1 --> C3["Chương 3<br/>Nhận dạng mẫu<br/>(Bayes, MLE/MAP, Parzen, k-NN)"]
    C2 --> C3
    C2 --> C4["Chương 4<br/>Machine Learning<br/>(Supervised, Unsupervised, RL)"]
    C3 --> C4
    C4 --> C5["Chương 5<br/>Deep Learning<br/>(NN, CNN, Sequence Models)"]
```

- **Xác suất → Thống kê & Nhận dạng mẫu:** Công thức Bayes, phân phối chuẩn nhiều chiều, kỳ vọng/phương sai, xác suất hợp & biên là nền tảng trực tiếp cho KTC, kiểm định, quyết định Bayes và MLE/MAP.
- **Thống kê & Nhận dạng mẫu → Machine Learning:** OLS (hồi quy tuyến tính) là cầu nối sang Supervised Learning; MAP với prior Gauss/Laplace chính là chính quy hóa L2/L1; MLE cho Bernoulli chính là Cross-Entropy trong Logistic Regression; k-NN và LDA/QDA xuất hiện ở cả hai phần.
- **Machine Learning → Deep Learning:** Gradient Descent, hàm mất mát, Bias–Variance, chính quy hóa và đánh giá mô hình được mở rộng thành Backpropagation, MLP, CNN và các mô hình chuỗi (RNN/LSTM/Transformer).

---

## 🔍 Tóm tắt nhanh nội dung từng chương

### [Chương 1. Xác suất](docs/01_Xac_Suat.md)
- **Xác suất có điều kiện & độc lập:** $P(A\mid B)=\frac{P(A\cap B)}{P(B)}$, quy tắc nhân, công thức xác suất toàn phần, công thức **Bayes**, phân biệt độc lập vs xung khắc, độc lập có điều kiện.
- **Biến ngẫu nhiên rời rạc:** PMF, CDF, $E[X]$, $\mathrm{Var}(X)=E[X^2]-E[X]^2$, các phân phối Bernoulli, Nhị thức $B(n,p)$, Hình học (không nhớ), Poisson, Đều rời rạc, Siêu bội, Nhị thức âm, Đa thức.
- **Biến ngẫu nhiên liên tục:** PDF ($P(X=a)=0$, $f(x)$ có thể $>1$), CDF, biến đổi biến ngẫu nhiên; phân phối Đều, Mũ (không nhớ), **Chuẩn** $\mathcal N(\mu,\sigma^2)$ (chuẩn hóa $Z$, quy tắc 68–95–99.7), Gamma, Beta, Laplace; bất đẳng thức Markov & Chebyshev.
- **Xác suất hợp (Joint probability):** Phân phối hợp $p(x,y)$ / $f(x,y)$, phân phối biên (marginal), phân phối có điều kiện, kiểm tra độc lập, hiệp phương sai $\mathrm{Cov}(X,Y)$, tương quan $\rho$ (độc lập $\Rightarrow \mathrm{Cov}=0$, chiều ngược lại sai trừ Gauss hợp), phân phối Gauss nhiều chiều & khoảng cách Mahalanobis.

### [Chương 2. Thống kê](docs/02_Thong_Ke.md)
- **Nền tảng:** Tổng thể vs mẫu, $\bar X$, $S^2$ (chia $n-1$), Luật số lớn (LLN), **Định lý giới hạn trung tâm (CLT)**, các phân phối $\chi^2$, Student $t$, Fisher $F$.
- **Ước lượng:** Ước lượng điểm (không chệch, hiệu quả/Cramér–Rao, vững, đủ, $\mathrm{MSE}=\mathrm{Var}+\mathrm{Bias}^2$), Method of Moments, MLE; **Khoảng tin cậy** cho $\mu$ (Z và t), tỉ lệ $p$, phương sai $\sigma^2$, hiệu hai trung bình, công thức tính cỡ mẫu.
- **Kiểm định giả thuyết:** $H_0, H_1$, sai lầm loại I ($\alpha$), sai lầm loại II ($\beta$), lực kiểm định ($1-\beta$), **p-value**, kiểm định một phía/hai phía; Z-test, t-test (1 mẫu, 2 mẫu, cặp), $\chi^2$ (phương sai, phù hợp, độc lập), F-test, ANOVA, Bonferroni & kiểm định phi tham số.
- **Hồi qui tuyến tính:** Mô hình đơn & bội, phương pháp **OLS** ($\hat{\boldsymbol\beta}=(X^\top X)^{-1}X^\top\mathbf y$), phân rã $SST=SSR+SSE$, $R^2$ & $R^2$ hiệu chỉnh, suy diễn (t-test, F-test), 4 giả định **LINE**, đa cộng tuyến (VIF) và chẩn đoán phần dư.

### [Chương 3. Nhận dạng mẫu](docs/03_Nhan_Dang_Mau.md)
- **Lý thuyết quyết định Bayes:** Quy tắc cực tiểu lỗi (MAP decision), lỗi Bayes, hàm tổn thất & cực tiểu rủi ro, tỉ số hợp lý, hàm phân biệt; **phân phối chuẩn 3 trường hợp** ($\Sigma_i=\sigma^2 I \to$ Euclid, $\Sigma_i=\Sigma \to$ Mahalanobis/LDA tuyến tính, $\Sigma_i$ tùy ý $\to$ QDA bậc hai).
- **MLE:** Cực đại log-likelihood; công thức MLE cho Bernoulli, Gauss ($\hat\mu=\bar x$, $\hat\sigma^2$ chia $n$ bị chệch), Poisson, Exponential, Uniform; ưu/nhược điểm.
- **MAP:** Cực đại $\ln p(\mathcal D\mid\theta)+\ln p(\theta)$; prior liên hợp (Beta–Bernoulli, Gauss–Gauss, Dirichlet–Multinomial); **MAP $\Leftrightarrow$ chính quy hóa** (Gauss $\to$ L2, Laplace $\to$ L1).
- **Ước lượng Bayes:** Giữ toàn bộ phân phối hậu nghiệm $p(\theta\mid\mathcal D)$, tính phân phối dự đoán bằng tích phân $p(\mathbf x\mid\mathcal D)=\int p(\mathbf x\mid\theta)p(\theta\mid\mathcal D)\,d\theta$, học Bayes tuần tự, so sánh MLE vs MAP vs Bayes.
- **Ước lượng phi tham số:** Nguyên lý chung $p(\mathbf x)\approx\frac{k/n}{V}$; **Parzen windows** (cố định $V$, chọn bandwidth $h$ — $h$ nhỏ overfit, $h$ lớn underfit); **k-NN** (cố định $k$, mật độ thích nghi, phân lớp $P(\omega_i\mid\mathbf x)=k_i/k$, định lý Cover–Hart $P_{1\text{-NN}}\le 2P^*$, chuẩn hóa đặc trưng).

### [Chương 4. Machine Learning](docs/04_Machine_Learning.md)
- **Khái niệm chung:** Quy trình ML, tiền xử lý & data leakage, hàm mất mát, **Bias–Variance**, Overfitting vs Underfitting, k-fold CV, độ đo (Confusion Matrix, Precision, Recall, F1, ROC-AUC), Gradient Descent (Batch/SGD/Mini-batch).
- **Supervised Learning:** Linear Regression, **Logistic Regression** (Sigmoid + BCE), Perceptron, k-NN, Naive Bayes (+ Laplace smoothing), **Decision Tree** (Entropy/IG, Gini), **Ensemble** (Bagging/Random Forest giảm variance; Boosting/AdaBoost/GBDT giảm bias), Chính quy hóa (L1/L2/Elastic Net), **SVM** (lề $2/\|\mathbf w\|$, soft-margin $C$, đối ngẫu, Kernel trick), LDA/Fisher LDA.
- **Unsupervised Learning:** **K-Means** (Lloyd, k-means++, Elbow, Silhouette), Hierarchical clustering (dendrogram, linkage), **DBSCAN**, GMM & thuật toán **EM**, giảm chiều **PCA** (trị riêng/vector riêng ma trận hiệp phương sai), t-SNE/UMAP, Anomaly detection, Luật kết hợp (Apriori: Support, Confidence, Lift).
- **Reinforcement Learning:** Agent–Environment, **MDP** $(\mathcal S,\mathcal A,P,R,\gamma)$, Return $G_t$, hàm giá trị $V^\pi, Q^\pi$, **phương trình Bellman**, Dynamic Programming (Policy/Value Iteration), Model-free (Monte Carlo, TD(0), SARSA on-policy, **Q-learning** off-policy), Exploration vs Exploitation ($\varepsilon$-greedy, UCB), DQN, Policy Gradient & Actor–Critic.

### [Chương 5. Deep Learning](docs/05_Deep_Learning.md)
- **Neural Networks:** Perceptron & bài toán XOR, MLP, **hàm kích hoạt** (Sigmoid max đạo hàm 0.25, Tanh, ReLU & dying ReLU, Leaky ReLU, GELU, Softmax), **Backpropagation**, khởi tạo trọng số (Xavier, He), Optimizers (Momentum, RMSProp, **Adam**), Dropout, BatchNorm vs LayerNorm, Vanishing/Exploding gradient.
- **Convolutional Neural Networks (CNN):** Local connectivity, parameter sharing, công thức kích thước $W_{out}=\lfloor\frac{W_{in}-F+2P}{S}\rfloor+1$, số tham số $(F^2 C_{in}+1)K$, Conv 1×1, Max/Avg Pooling & GAP, kiến trúc kinh điển (LeNet, AlexNet, VGG, GoogLeNet, **ResNet** với skip connection $\mathbf y=F(\mathbf x)+\mathbf x$, MobileNet, ViT), Transfer learning, Object Detection (YOLO, IoU, NMS) & Segmentation (U-Net).
- **Sequence Models:** Các dạng ánh xạ chuỗi, Word Embeddings, **RNN** & BPTT (vấn đề phụ thuộc xa), **LSTM** (3 cổng: forget, input, output + cell state), **GRU** (2 cổng: update, reset), Seq2Seq & Teacher Forcing, **Attention**, **Transformer** ($\text{Attention}(Q,K,V)=\text{softmax}(\frac{QK^\top}{\sqrt{d_k}})V$, Multi-head, Positional Encoding), BERT (Encoder) vs GPT (Decoder), Autoencoder/VAE & GAN.

---

## 🗂️ Cấu trúc thư mục

```text
t:\on-pretest\
├── README.md                 # Tổng quan giáo trình, lưu ý thi & lộ trình ôn tập
├── docs/
│   ├── 01_Xac_Suat.md        # Chương 1: Xác suất
│   ├── 02_Thong_Ke.md        # Chương 2: Thống kê
│   ├── 03_Nhan_Dang_Mau.md   # Chương 3: Nhận dạng mẫu
│   ├── 04_Machine_Learning.md # Chương 4: Machine Learning
│   └── 05_Deep_Learning.md   # Chương 5: Deep Learning
├── ai-engineer/              # Khóa học AI Engineer đầy đủ 10 bài + code mẫu & phỏng vấn
├── images/                   # Toàn bộ hình ảnh minh họa (.png)
└── quiz/
    └── index.html            # Web thi thử trắc nghiệm tương tác (chọn đáp án trực tiếp)
```

---

## 🎯 Lộ trình ôn tập gợi ý

1. **Vòng 1 — Nắm khung lý thuyết:** Đọc lướt từng chương từ 1 → 5, xem kỹ hình minh họa, bảng so sánh và các mục có gắn dấu ⭐.
2. **Vòng 2 — Ghi nhớ công thức & ví dụ tính tay:** Tự viết lại bảng tóm tắt công thức cuối mỗi chương ra giấy nháp và làm lại các ví dụ mẫu không nhìn lời giải.
3. **Vòng 3 — Luyện trắc nghiệm:** Tự làm toàn bộ **80 câu trắc nghiệm** ở cuối 5 chương (bấm mở phần đáp án để tự chấm và xem giải thích những câu sai).
4. **Trước giờ thi:** Ôn lại các cặp khái niệm dễ nhầm lẫn: *độc lập vs xung khắc*, *sai lầm loại I vs loại II*, *MLE vs MAP vs Bayes*, *Parzen vs k-NN*, *Bagging vs Boosting*, *L1 vs L2*, *Precision vs Recall*, *On-policy (SARSA) vs Off-policy (Q-learning)*, *BatchNorm vs LayerNorm*, *LSTM vs GRU*, *BERT vs GPT*.
