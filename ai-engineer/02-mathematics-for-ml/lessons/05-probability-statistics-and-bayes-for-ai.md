# Bài 05. Xác suất, Thống kê, Định lý Bayes, Hợp lý Cực đại (MLE) & Cross-Entropy

> **Một câu tóm tắt cốt lõi:** Thế giới thực luôn chứa nhiễu và sự bất định; Lý thuyết Xác suất & Thông tin không chỉ giúp mô hình AI định lượng độ tự tin mà còn là **cội nguồn sinh ra các hàm mất mát kinh điển** — MSE sinh ra từ nhiễu Gaussian, Cross-Entropy sinh ra từ phân phối Categorical, và Regularization $L_2$ sinh ra từ phân phối tiên nghiệm Bayes!

- **Mục tiêu học tập (Learning Objectives):**
  - Nắm vững xác suất có điều kiện, tính độc lập, **Định lý Bayes** và giải thích được **Ngụy biện Tỷ lệ Nền (*Base-Rate Fallacy*)** khi đánh giá hệ thống phát hiện gian lận / chẩn đoán y khoa hiếm gặp.
  - Tính toán và hiểu ý nghĩa hình học của **Kỳ vọng ($\mathbb{E}[X]$)**, **Phương sai ($\operatorname{Var}(X)$)**, hiệu chỉnh không chệch Bessel ($n - 1$) và **Ma trận Hiệp phương sai ($\Sigma$)**.
  - Tự suy dẫn từ nguyên lý **Ước lượng Hợp lý Cực đại (*Maximum Likelihood Estimation — MLE*)** và **Hậu nghiệm Cực đại (*MAP*)** ra ba công thức nền tảng của ML/DL: **MSE Loss**, **Cross-Entropy Loss**, và **Weight Decay ($L_2$ Regularization)**.
  - Hiểu sâu **Entropy**, **Cross-Entropy**, tính bất đối xứng của **Phân kỳ Kullback–Leibler ($D_{\text{KL}}(p \parallel q)$)** và tự cài đặt thủ thuật **Log-Sum-Exp (`LSE`)** chống tràn/hụt số thực IEEE 754.
- **Kiến thức tiên quyết (Prerequisites):** [Bài 01 – Vector & Tích vô hướng](01-vectors-norms-inner-products-and-geometric-intuition.md), [Bài 03 – Ma trận đối xứng](03-eigenvalues-eigenvectors-and-svd-from-scratch.md), [Bài 04 – Đạo hàm & Gradient](04-calculus-partial-derivatives-chain-rule-jacobian-and-hessian.md).
- **Thời lượng tự học ước tính:** ~90 phút.

---

## 1. Đặt vấn đề thực tế (Problem Statement)

Khi mới học Machine Learning, hầu hết người học đều thắc mắc ba câu hỏi "Tại sao?":
1. Tại sao bài toán dự đoán giá nhà (hồi quy) lại tối thiểu hóa **bình phương sai số $(y - \hat{y})^2$ (MSE)**, trong khi bài toán phân loại ảnh hay huấn luyện ChatGPT dự đoán từ tiếp theo lại tối thiểu hóa **$-\ln \hat{p}_{\text{đúng}}$ (Cross-Entropy)**? Ai đã nghĩ ra những công thức đó và dựa trên cơ sở nào?
2. Tại sao một bộ lọc AI phát hiện giao dịch lừa đảo được quảng cáo *"đạt độ nhạy 99% và tỷ lệ báo nhầm chỉ 5%"*, khi đưa vào vận hành thực tế (nơi chỉ 1% giao dịch là lừa đảo thật), lại khiến **hơn 83% cảnh báo gửi tới nhân viên thẩm định là báo động giả**?
3. Tại sao nhân $500$ xác suất nhỏ $0.1 \times 0.1 \times \dots \times 0.1$ trên máy tính lại biến thành số `0.0` tròn trĩnh làm sập toàn bộ phép chia xác suất?

Bài học này trả lời trọn vẹn cả ba câu hỏi từ gốc rễ toán học và biểu diễn bộ nhớ máy tính.

---

## 2. Trực giác & Mô hình tư duy (Intuition)

1. **Định lý Bayes = Cập nhật niềm tin khi có bằng chứng mới:** Bạn không phán xét một sự kiện chỉ dựa trên một dấu hiệu đơn lẻ. Niềm tin sau khi thấy bằng chứng (**Posterior**) là sự cân bằng giữa niềm tin nền ban đầu trước khi thấy bằng chứng (**Prior** — sự kiện đó hiếm tới mức nào?) nhân với mức độ khớp của bằng chứng (**Likelihood**). Một triệu chứng "khớp 99% với bệnh cực hiếm 1/10.000" vẫn ít khả năng xảy ra hơn một cơn cảm cúm thông thường có 5% xác suất gây triệu chứng tương tự!
2. **MLE (Maximum Likelihood Estimation) = Chọn bộ tham số khiến dữ liệu thực tế đã quan sát trở nên "hợp lý, ít bất ngờ nhất":** Nếu bạn tung một đồng xu 10 lần và thấy 8 lần Ngửa, bạn sẽ đoán xác suất ra mặt Ngửa của đồng xu là $p = 0.8$ chứ không phải $p = 0.1$, bởi với $p = 0.8$ kết quả "8 Ngửa / 10 lần" có xác suất xảy ra cao nhất.
3. **Cross-Entropy = "Mức độ ngạc nhiên trung bình" tính bằng đơn vị thông tin:** Nếu từ tiếp theo chắc chắn là `"Việt_Nam"` ($p = 1$), một mô hình ngôn ngữ giỏi dự đoán $\hat{q} = 0.90$ sẽ rất ít ngạc nhiên ($-\ln 0.90 \approx 0.105$), còn một mô hình tệ dự đoán $\hat{q} = 0.001$ sẽ "cực kỳ sốc" ($-\ln 0.001 \approx 6.908$ — bị phạt nặng gấp 65 lần!).

```mermaid
flowchart TD
    Data["Dữ liệu quan sát D = {(x_i, y_i)}"] --> Likelihood["Hàm Hợp lý p(D | theta) = Tích p(y_i | x_i; theta)"]
    Likelihood -->|"Lấy -ln(...) để biến Tích thành Tổng<br/>(chống hụt số 0.0 trên float64!)"| NLL["Negative Log-Likelihood: NLL(theta) = -Sum ln p(y_i | x_i; theta)"]
    NLL -->|"Nếu giả định nhiễu cộng Gaussian N(0, sigma^2)"| MSE["Hàm mất mát MSE: Sum (y_i - f_theta(x_i))^2"]
    NLL -->|"Nếu giả định nhãn phân loại Bernoulli / Categorical"| CE["Hàm mất mát Cross-Entropy: -Sum y_ic ln p_hat_ic"]
    Prior["Tiên nghiệm Bayes p(theta) ~ Gaussian N(0, tau^2)"] -->|"Cộng -ln p(theta) vào NLL (Ước lượng MAP)"| Reg["Regularization L2 (Weight Decay): NLL + lambda ||theta||_2^2"]
```

---

## 3. Lý thuyết Hệ thống (Theory)

### 3.1. Xác suất Có điều kiện, Tính Độc lập & Định lý Bayes
- **Xác suất có điều kiện (*Conditional Probability*):** Xác suất xảy ra biến cố $A$ khi đã biết biến cố $B$ xảy ra (với $P(B) > 0$) là $P(A \mid B) = \frac{P(A \cap B)}{P(B)} \iff P(A \cap B) = P(A \mid B)P(B)$.
- **Độc lập thống kê (*Independence*):** $A$ và $B$ độc lập khi việc biết $B$ không thay đổi xác suất của $A$: $P(A \cap B) = P(A)P(B)$. *(Lưu ý quan trọng trong ML: Giả định các mẫu dữ liệu **i.i.d. — Independent and Identically Distributed** — độc lập và cùng phân phối chính là điều kiện cho phép ta viết xác suất của cả tập dữ liệu $N$ mẫu bằng **tích** xác suất của từng mẫu $\prod_{i=1}^{N} p(y_i \mid \mathbf{x}_i; \boldsymbol{\theta})$!)*.
- **Định lý Bayes & Quy tắc Xác suất Toàn phần:**

$$P(H \mid E) = \frac{P(E \mid H) P(H)}{P(E)} = \frac{P(E \mid H) P(H)}{P(E \mid H)P(H) + P(E \mid \neg H)P(\neg H)}$$

  Trong đó: $P(H)$ là **Tiên nghiệm (*Prior*)**, $P(E \mid H)$ là **Độ hợp lý (*Likelihood*)**, $P(E)$ là **Chứng cứ chuẩn hóa (*Evidence*)**, và $P(H \mid E)$ là **Hậu nghiệm (*Posterior*)**.

### 3.2. Kỳ vọng, Phương sai, Ma trận Hiệp phương sai & 3 Phân phối Trụ cột của AI
Cho biến ngẫu nhiên $X$:
- **Kỳ vọng (*Expectation* — trọng tâm phân phối):** $\mu = \mathbb{E}[X] = \sum_x x P(X=x)$ (rời rạc) hoặc $\int_{-\infty}^{\infty} x p(x)\,dx$ (liên tục). Kỳ vọng có **tính tuyến tính tuyệt đối**: $\mathbb{E}[aX + bY] = a\mathbb{E}[X] + b\mathbb{E}[Y]$ (đúng ngay cả khi $X, Y$ phụ thuộc nhau!).
- **Phương sai (*Variance* — độ phân tán quanh tâm):** $\operatorname{Var}(X) = \mathbb{E}[(X - \mu)^2] = \mathbb{E}[X^2] - (\mathbb{E}[X])^2$. Khi ước lượng từ một mẫu hữu hạn $n$ điểm $\{x_1, \dots, x_n\}$ mà trung bình mẫu $\bar{x} = \frac{1}{n}\sum_{i=1}^n x_i$ cũng được tính từ chính mẫu đó, ta mất 1 bậc tự do nên phải chia cho **$n - 1$ (Hiệu chỉnh Bessel — `ddof=1`)** để ước lượng không bị chệch thấp: $s^2 = \frac{1}{n - 1}\sum_{i=1}^n (x_i - \bar{x})^2$.
- **Ma trận Hiệp phương sai (*Covariance Matrix*) cho dữ liệu $d$ chiều $X \in \mathbb{R}^{n \times d}$:** Đặt $\tilde{X} = X - \mathbf{1}\bar{\mathbf{x}}^\top$ là dữ liệu đã trừ trung bình từng cột, khi đó:

$$\Sigma = \frac{1}{n - 1} \tilde{X}^\top \tilde{X} \in \mathbb{R}^{d \times d}, \qquad \Sigma_{jk} = \frac{1}{n - 1}\sum_{i=1}^{n}(x_{ij} - \bar{x}_j)(x_{ik} - \bar{x}_k)$$

  $\Sigma$ luôn là **ma trận đối xứng bán xác định dương** ($\mathbf{v}^\top \Sigma \mathbf{v} \ge 0$ với mọi $\mathbf{v}$): đường chéo $\Sigma_{jj}$ là phương sai đặc trưng $j$, còn phần tử ngoài đường chéo $\Sigma_{jk}$ đo mức độ hai đặc trưng cùng tăng ($\Sigma_{jk} > 0$) hay ngược chiều ($\Sigma_{jk} < 0$).

- **3 Phân phối xuất hiện khắp nơi trong AI:**
  1. **Bernoulli($p$):** Đầu ra phân loại nhị phân $y \in \{0, 1\}$, viết gọn thành một công thức duy nhất: $P(Y = y \mid p) = p^y (1 - p)^{1 - y}$.
  2. **Categorical($\mathbf{p}$):** Đầu ra phân loại $C$ lớp (hoặc chọn 1 token trong từ vựng $V$ của LLM), với $p_c \ge 0, \sum_{c=1}^C p_c = 1$. Dùng vector one-hot $\mathbf{y} \in \{0, 1\}^C$ ($y_{\text{đúng}} = 1$, các vị trí khác bằng $0$): $P(\mathbf{Y} = \mathbf{y} \mid \mathbf{p}) = \prod_{c=1}^{C} p_c^{y_c}$.
  3. **Gaussian (Chuẩn) $\mathcal{N}(\mu, \sigma^2)$:** Mô hình hóa nhiễu đo lường liên tục (theo Định lý Giới hạn Trung tâm, tổng nhiều nhiễu độc lập nhỏ hội tụ về phân phối Chuẩn): $p(x \mid \mu, \sigma^2) = \frac{1}{\sqrt{2\pi \sigma^2}} \exp\left(-\frac{(x - \mu)^2}{2\sigma^2}\right)$.

---

## 4. Nền tảng Toán học: Suy dẫn MSE, Cross-Entropy, KL Divergence & Ví dụ Tính tay

### 4.1. Suy dẫn MSE và Cross-Entropy từ Nguyên lý MLE (Negative Log-Likelihood)
Cho tập huấn luyện i.i.d. $\mathcal{D} = \{(\mathbf{x}_i, y_i)\}_{i=1}^N$. Vì hàm $\ln(\cdot)$ đồng biến nghiêm ngặt, việc cực đại hóa $\prod_{i=1}^N p(y_i \mid \mathbf{x}_i; \boldsymbol{\theta})$ tương đương với **cực tiểu hóa Hàm Hợp lý Âm Loga (*Negative Log-Likelihood — NLL*)**:

$$\mathcal{L}_{\text{NLL}}(\boldsymbol{\theta}) = -\sum_{i=1}^{N} \ln p(y_i \mid \mathbf{x}_i; \boldsymbol{\theta})$$

1. **Trường hợp 1 — Hồi quy với nhiễu Gaussian $\implies$ MSE Loss:** Giả sử giá trị thực $y_i = f_{\boldsymbol{\theta}}(\mathbf{x}_i) + \epsilon_i$ với $\epsilon_i \sim \mathcal{N}(0, \sigma^2) \iff y_i \mid \mathbf{x}_i \sim \mathcal{N}(f_{\boldsymbol{\theta}}(\mathbf{x}_i), \sigma^2)$. Thay hàm mật độ Gaussian vào $\mathcal{L}_{\text{NLL}}$:
   $$\mathcal{L}_{\text{NLL}}(\boldsymbol{\theta}) = -\sum_{i=1}^{N} \ln \left[\frac{1}{\sqrt{2\pi\sigma^2}} \exp\left(-\frac{(y_i - f_{\boldsymbol{\theta}}(\mathbf{x}_i))^2}{2\sigma^2}\right)\right] = \frac{1}{2\sigma^2} \sum_{i=1}^{N} \left(y_i - f_{\boldsymbol{\theta}}(\mathbf{x}_i)\right)^2 + \underbrace{\frac{N}{2}\ln(2\pi\sigma^2)}_{\text{hằng số theo }\boldsymbol{\theta}}$$
   Bỏ hằng số không phụ thuộc $\boldsymbol{\theta}$ và hệ số dương $\frac{1}{2\sigma^2}$, cực đại hóa hợp lý Gaussian **chính xác là cực tiểu hóa Tổng Bình phương Sai số (MSE)**!

2. **Trường hợp 2 — Phân loại Đa lớp / Dự đoán Token LLM với Categorical $\implies$ Cross-Entropy Loss:** Giả sử mô hình xuất ra phân phối $\hat{\mathbf{p}}_i = \text{softmax}(\mathbf{z}_i)$ cho nhãn one-hot $\mathbf{y}_i$. Thay $p(\mathbf{y}_i \mid \hat{\mathbf{p}}_i) = \prod_{c=1}^{C} \hat{p}_{ic}^{y_{ic}}$ vào $\mathcal{L}_{\text{NLL}}$:
   $$\mathcal{L}_{\text{NLL}}(\boldsymbol{\theta}) = -\sum_{i=1}^{N} \ln \left(\prod_{c=1}^{C} \hat{p}_{ic}^{y_{ic}}\right) = -\sum_{i=1}^{N} \sum_{c=1}^{C} y_{ic} \ln \hat{p}_{ic} = -\sum_{i=1}^{N} \ln \hat{p}_{i, c^*_i}$$
   (với $c^*_i$ là chỉ số lớp đúng của mẫu $i$). Đây **chính xác từng chữ là hàm mất mát Cross-Entropy**!

3. **Trường hợp 3 — Ước lượng Hậu nghiệm Cực đại (MAP) với Tiên nghiệm Gaussian $\implies$ Regularization $L_2$:** Nếu ta đặt niềm tin tiên nghiệm Bayes rằng các trọng số không nên quá lớn, $\theta_j \stackrel{\text{i.i.d.}}{\sim} \mathcal{N}(0, \tau^2)$, theo Định lý Bayes $p(\boldsymbol{\theta} \mid \mathcal{D}) \propto p(\mathcal{D} \mid \boldsymbol{\theta}) p(\boldsymbol{\theta})$, lấy $-\ln$:
   $$\mathcal{L}_{\text{MAP}}(\boldsymbol{\theta}) = -\ln p(\mathcal{D} \mid \boldsymbol{\theta}) - \ln p(\boldsymbol{\theta}) = \mathcal{L}_{\text{NLL}}(\boldsymbol{\theta}) + \frac{1}{2\tau^2} \sum_{j=1}^{d} \theta_j^2 + \text{const}$$
   Đặt $\lambda = \frac{1}{2\tau^2}$: thành phần phạt chuẩn $\lambda \lVert \boldsymbol{\theta} \rVert_2^2$ (*Ridge / Weight Decay*) chính là tiên nghiệm Gaussian quanh $0$! *(Tương tự, tiên nghiệm Laplace $p(\theta_j) \propto e^{-\lvert \theta_j \rvert / b}$ sinh ra phạt chuẩn $\lambda \lVert \boldsymbol{\theta} \rVert_1$ — Lasso tạo nghiệm thưa!)*

### 4.2. Entropy, Cross-Entropy và Phân kỳ KL (*Kullback–Leibler Divergence*)
Cho phân phối thật $p$ và phân phối mô hình dự đoán $q$ trên cùng tập giá trị:
- **Shannon Entropy:** $H(p) = -\sum_x p(x) \ln p(x) \ge 0$ (lượng bất định nội tại không thể nén thêm của $p$; quy ước $0 \ln 0 = 0$).
- **Cross-Entropy:** $H(p, q) = -\sum_x p(x) \ln q(x)$.
- **Phân kỳ KL:** Đo lượng thông tin thất thoát khi dùng $q$ để xấp xỉ $p$:
  $$D_{\text{KL}}(p \parallel q) = \sum_x p(x) \ln \frac{p(x)}{q(x)} = H(p, q) - H(p) \ge 0$$
  ($D_{\text{KL}} = 0 \iff p = q$). Vì $H(p)$ của nhãn thật là hằng số không chứa tham số mô hình, **tối thiểu hóa Cross-Entropy $H(p, q)$ theo $q$ hoàn toàn tương đương với tối thiểu hóa $D_{\text{KL}}(p \parallel q)$**! Đặc biệt lưu ý: **$D_{\text{KL}}(p \parallel q) \ne D_{\text{KL}}(q \parallel p)$** (không phải khoảng cách đối xứng; trong chưng cất tri thức LLM *Knowledge Distillation* và *RLHF/GRPO*, đảo chiều $p$ và $q$ thay đổi hẳn hành vi từ *bao phủ mọi đỉnh — mode-covering* sang *bám chặt một đỉnh — mode-seeking*!).

### 4.3. Hai Ví dụ Tính tay Từng bước

**Ví dụ 1 (Ngụy biện Tỷ lệ Nền — Base-Rate Fallacy trong AI Fraud Detection):**
Giả sử tỷ lệ giao dịch gian lận thực sự là $P(F) = 0.01$ ($1\% \implies P(\neg F) = 0.99$). Mô hình AI bắt đúng gian lận với độ nhạy $P(+ \mid F) = 0.99$, và báo nhầm giao dịch sạch với tỷ lệ $P(+ \mid \neg F) = 0.05$. Khi hệ thống bật còi báo động ($+$), xác suất giao dịch đó **thực sự gian lận** là:
1. Nhánh gian lận thật bị bắt: $P(+ \mid F)P(F) = 0.99 \times 0.01 = 0.0099$.
2. Nhánh giao dịch sạch bị báo nhầm: $P(+ \mid \neg F)P(\neg F) = 0.05 \times 0.99 = 0.0495$ *(lớn gấp 5 lần nhánh trên vì giao dịch sạch đông gấp 99 lần!)*.
3. Tổng xác suất còi kêu: $P(+) = 0.0099 + 0.0495 = 0.0594$.
4. Hậu nghiệm Bayes: $P(F \mid +) = \frac{0.0099}{0.0594} = \frac{1}{6} \approx \mathbf{16.67\%}$! *(Bài học xương máu cho AI Engineer: Với dữ liệu mất cân bằng nặng, `Accuracy` hay `FPR = 5%` nghe rất đẹp nhưng `Precision = 16.67%` mới là con số vận hành thực tế!)*

**Ví dụ 2 (Tính tay Log-Sum-Exp & Cross-Entropy ổn định):**
Cho vector logits 3 lớp $\mathbf{z} = [2.0, 1.0, 0.0]^\top$ và nhãn đúng là lớp $0$ ($\mathbf{y} = [1, 0, 0]^\top$).
1. Tìm đỉnh $m = \max(2.0, 1.0, 0.0) = 2.0$.
2. Tính $\operatorname{LSE}(\mathbf{z}) = 2.0 + \ln(e^{2-2} + e^{1-2} + e^{0-2}) = 2.0 + \ln(1 + e^{-1} + e^{-2}) \approx 2.0 + \ln(1 + 0.36788 + 0.13534) = 2.0 + \ln(1.50322) \approx 2.4076$.
3. Log-xác suất lớp đúng: $\ln \hat{p}_0 = z_0 - \operatorname{LSE}(\mathbf{z}) = 2.0 - 2.4076 = -0.4076$ ($\implies \hat{p}_0 = e^{-0.4076} \approx 0.6652$).
4. Giá trị mất mát Cross-Entropy: $\mathcal{L}_{\text{CE}} = -\ln \hat{p}_0 = \mathbf{0.4076}$.

---

## 5. Cơ chế Bộ nhớ Số học Bên trong: Chống Tràn (`inf`) và Hụt Số (`0.0`) bằng `Log-Sum-Exp`

Trên chuẩn IEEE 754 `float64`:
- Số dương nhỏ nhất khác $0$ (*subnormal minimum*) là $\approx 5 \times 10^{-324}$. Nếu bạn tính hợp lý của $N = 400$ mẫu bằng phép nhân trực tiếp $\prod_{i=1}^{400} 0.1 = 10^{-400}$, CPU làm tròn thẳng xuống **`0.0` (Underflow)**! Khi chuyển sang miền loga $\sum_{i=1}^{400} \ln(0.1) = -921.034$, con số nằm hoàn toàn an toàn trong phạm vi `float64`.
- Ngược lại, `math.exp(710.0)` vượt trần $1.797 \times 10^{308}$ gây **`OverflowError` / `inf`**, dẫn tới `inf / inf = nan` trong hàm Softmax ngây thơ `np.exp(z) / np.sum(np.exp(z))`!
- **Cơ chế `Log-Sum-Exp`:** Trừ đi $m = \max_j z_j$ đảm bảo mọi số mũ $z_j - m \le 0$, do đó $e^{z_j - m} \in (0, 1]$ **không bao giờ tràn lên `inf`**, đồng thời ít nhất một số hạng (tại vị trí đạt max) bằng đúng $e^0 = 1$, nên tổng dưới dấu $\ln$ luôn $\ge 1$ **không bao giờ hụt về $\ln(0) = -\infty$**!

---

## 6. Triển khai Từ Đầu & Đối chiếu `scipy.special`

```python
from __future__ import annotations
import math
import numpy as np
from scipy.special import log_softmax as scipy_log_softmax


def bayes_posterior_binary(prior: float, sensitivity: float, false_positive_rate: float) -> float:
    """Tính xác suất hậu nghiệm P(H | +) từ đầu bằng Định lý Bayes."""
    if not (0.0 <= prior <= 1.0 and 0.0 <= sensitivity <= 1.0 and 0.0 <= false_positive_rate <= 1.0):
        raise ValueError("Mọi xác suất phải nằm trong đoạn [0, 1]")
    true_pos_branch = sensitivity * prior
    false_pos_branch = false_positive_rate * (1.0 - prior)
    evidence = true_pos_branch + false_pos_branch
    if evidence == 0.0:
        raise ValueError("Xác suất toàn phần P(+) = 0, không thể điều kiện hóa")
    return true_pos_branch / evidence


def unbiased_covariance_from_scratch(X: np.ndarray) -> np.ndarray:
    """Tính ma trận hiệp phương sai mẫu không chệch (chia n - 1) từ đầu cho X kích thước (n, d)."""
    if X.ndim != 2 or X.shape[0] < 2:
        raise ValueError("X phải là ma trận 2D có ít nhất n >= 2 mẫu")
    n = X.shape[0]
    mean_vec = np.sum(X, axis=0, keepdims=True) / n
    X_centered = X - mean_vec
    return (X_centered.T @ X_centered) / (n - 1)


def stable_log_softmax(logits: np.ndarray) -> np.ndarray:
    """Tính ln(softmax(logits)) cho mảng 1D (C,) hoặc 2D theo batch (B, C) bằng Log-Sum-Exp."""
    z = np.asarray(logits, dtype=np.float64)
    m = np.max(z, axis=-1, keepdims=True)
    shifted = z - m
    lse = m + np.log(np.sum(np.exp(shifted), axis=-1, keepdims=True))
    return z - lse


def cross_entropy_loss_from_logits(logits: np.ndarray, target_indices: np.ndarray) -> float:
    """Tính trung bình Cross-Entropy trực tiếp từ logits (B, C) và chỉ số lớp đúng (B,) không qua log(prob)."""
    log_probs = stable_log_softmax(logits)
    batch_size = log_probs.shape[0]
    picked = log_probs[np.arange(batch_size), target_indices]
    return float(-np.mean(picked))


def kl_divergence_discrete(p: np.ndarray, q: np.ndarray, eps: float = 1e-15) -> float:
    """Tính D_KL(p || q) = sum_{x: p(x)>0} p(x) ln(p(x) / q(x))."""
    p_arr = np.asarray(p, dtype=np.float64)
    q_arr = np.asarray(q, dtype=np.float64)
    if not (math.isclose(float(np.sum(p_arr)), 1.0, rel_tol=1e-9) and math.isclose(float(np.sum(q_arr)), 1.0, rel_tol=1e-9)):
        raise ValueError("p và q phải là phân phối xác suất có tổng bằng 1")
    mask = p_arr > 0.0
    q_safe = np.clip(q_arr[mask], eps, 1.0)
    return float(np.sum(p_arr[mask] * np.log(p_arr[mask] / q_safe)))


def run_probability_experiments() -> dict[str, float]:
    # 1. Kiểm chứng ví dụ tính tay Bayes Fraud Detection -> 1/6 ≈ 0.166667
    post = bayes_posterior_binary(prior=0.01, sensitivity=0.99, false_positive_rate=0.05)
    assert math.isclose(post, 1.0 / 6.0, rel_tol=1e-12)

    # 2. Kiểm chứng Underflow tích trực tiếp vs Log-Likelihood trên 400 mẫu p = 0.1
    raw_prod = float(np.prod(np.full(400, 0.1, dtype=np.float64)))
    log_sum = float(np.sum(np.log(np.full(400, 0.1, dtype=np.float64))))
    assert raw_prod == 0.0 and math.isfinite(log_sum)

    # 3. Kiểm chứng Log-Softmax ổn định ngay cả khi logits cực lớn [1002.0, 1001.0, 1000.0] (exp(1002) gây tràn!)
    extreme_logits = np.array([[1002.0, 1001.0, 1000.0], [2.0, 1.0, 0.0]], dtype=np.float64)
    my_log_p = stable_log_softmax(extreme_logits)
    ref_log_p = scipy_log_softmax(extreme_logits, axis=-1)
    assert np.allclose(my_log_p, ref_log_p, atol=1e-13)

    ce = cross_entropy_loss_from_logits(extreme_logits, np.array([0, 0]))
    assert math.isclose(ce, 0.4076059644443804, rel_tol=1e-12)

    # 4. Kiểm chứng tính BẤT ĐỐI XỨNG của KL Divergence và sự khớp của Ma trận hiệp phương sai
    p = np.array([0.5, 0.5, 0.0])
    q = np.array([0.45, 0.45, 0.10])
    kl_pq = kl_divergence_discrete(p, q)
    kl_qp = kl_divergence_discrete(q, p)
    assert kl_pq > 0.0 and kl_qp > 0.0 and not math.isclose(kl_pq, kl_qp)

    rng = np.random.default_rng(7)
    X_sample = rng.normal(loc=[2.0, -1.0, 5.0], scale=[1.0, 3.0, 0.5], size=(200, 3))
    assert np.allclose(unbiased_covariance_from_scratch(X_sample), np.cov(X_sample, rowvar=False, ddof=1))

    return {
        "fraud_precision_pct": round(post * 100.0, 2),
        "raw_prod_400_samples": raw_prod,
        "extreme_logits_ce": round(ce, 6),
        "kl_p_to_q": round(kl_pq, 4),
        "kl_q_to_p": round(kl_qp, 4),
    }


if __name__ == "__main__":
    out = run_probability_experiments()
    print("Lesson 05 Probability & Information Theory verification:", out)
```

---

## 7. Đối chiếu Bản Tự Cài vs Thư viện Thực tế (`scipy.special`, `PyTorch nn.CrossEntropyLoss`)

1. **Tại sao `torch.nn.CrossEntropyLoss` cấm truyền đầu ra đã qua `Softmax` vào?**
   Như ta vừa thấy trong `cross_entropy_loss_from_logits`: nếu bạn gọi `p = softmax(z)` rồi mới gọi `-log(p)`, một logit âm sâu như $z_c = -900$ sẽ khiến `p_c` hụt xuống `0.0` trước, rồi `-log(0.0)` nổ thành **`+inf` / `NaN`**! Ngược lại, tính trực tiếp `z - LSE(z)` giữ giá trị tuyến tính `-900 - m` hữu hạn tuyệt đối. Vì vậy trong PyTorch, `nn.CrossEntropyLoss` nhận trực tiếp **`logits` thô** và dùng nội bộ `F.log_softmax` giống hệt hàm ta vừa tự viết!
2. **Lưu ý tham số `rowvar` của `np.cov`:** Theo quy ước dữ liệu chuẩn của ML (`X` có `shape = (n_samples, n_features)` — mỗi hàng là 1 mẫu), hàm `np.cov(X)` mặc định `rowvar=True` lại coi **mỗi hàng là 1 biến** (trả về ma trận `n × n` sai!). Bạn luôn phải truyền **`np.cov(X, rowvar=False)`** để khớp với $\frac{1}{n-1}\tilde{X}^\top \tilde{X}$ kích thước `d × d`.

---

## 8. Các lỗi thường gặp (Common Mistakes)

| Triệu chứng lỗi | Nguyên nhân gốc rễ | Cách khắc phục đúng |
|---|---|---|
| Loss huấn luyện nổ thành `NaN` sau vài bước dù learning rate nhỏ | Tính tay `-np.log(softmax(z))` thay vì dùng công thức gộp `Log-Sum-Exp` (`log_softmax`) | Luôn gộp `log` và `softmax` thành `stable_log_softmax` (hoặc `F.cross_entropy(logits, targets)`). |
| Báo cáo mô hình phát hiện bất thường đạt `99.5% Accuracy` nhưng khi chạy thực tế bỏ lọt hầu hết ca lỗi | Dữ liệu có `99.5%` mẫu bình thường (Base-Rate Fallacy): một hàm rác đoán toàn bộ là "bình thường" cũng đạt `99.5% Accuracy`! | Phải phân tích hậu nghiệm Bayes (`Precision / PPV`), `Recall` và diện tích dưới đường cong **`PR-AUC`** (sẽ học sâu ở Module 03). |
| Gọi `np.var(x)` mặc định rồi so với công thức thống kê mẫu bị lệch khi $n$ nhỏ | `np.var` mặc định chia cho `n` (`ddof=0` — ước lượng MLE chệch), trong khi `pandas` và `scipy` mặc định `ddof=1` (chia `n - 1`) | Ghi tường minh `ddof=1` khi cần phương sai mẫu không chệch, hoặc `ddof=0` khi tính moment quần thể. |

---

## 9. Bài tập thực hành & Tự kiểm tra kiến thức

- **Bài tập tự giải:** Làm **Bài 2.5** (cập nhật Bayes liên tiếp khi chạy xét nghiệm lần 2 & suy dẫn MLE cho phân phối đếm sự kiện Poisson($\lambda$)) và **Bài 2.7 / 2.8** tại [exercises/module-02-exercises.md](../exercises/module-02-exercises.md).
- **Câu hỏi tự kiểm tra nhanh:**
  1. Tại sao trong thực nghiệm phần 6 (`p = [0.5, 0.5, 0.0]`, `q = [0.45, 0.45, 0.10]`), giá trị `kl_q_to_p` ($D_{\text{KL}}(q \parallel p)$) lại vọt lên rất lớn (`~3.22`) trong khi `kl_p_to_q` ($D_{\text{KL}}(p \parallel q)$) chỉ bằng `~0.105`? Điều này nói lên rủi ro gì khi $p(x) = 0$ nhưng $q(x) > 0$?
  2. Giữa chuẩn hóa phạt $L_2$ (tương ứng tiên nghiệm Gaussian $\mathcal{N}(0, \tau^2)$) và phạt $L_1$ (tương ứng tiên nghiệm Laplace có đỉnh nhọn tại $0$), phương pháp nào có xu hướng ép hẳn các trọng số dư thừa về đúng số `0.0`?

---

## 10. Tài liệu tham khảo (References)

Xem danh mục nguồn chính thức tại [references.md](../references.md) (*Mathematics for Machine Learning* Chương 6 — Probability and Distributions; *Deep Learning* Chương 3 — Probability and Information Theory; Tài liệu `scipy.special.log_softmax`).

---
⬅️ [Bài 04 – Giải tích Đa biến: Gradient, Jacobian & Hessian](04-calculus-partial-derivatives-chain-rule-jacobian-and-hessian.md) · ➡️ [Bài 06 – Tối ưu hóa Liên tục & Gradient Descent từ Đầu](06-optimization-and-gradient-descent-from-scratch.md)
