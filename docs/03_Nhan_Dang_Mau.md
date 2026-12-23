# Chương 3. NHẬN DẠNG MẪU (Pattern Recognition)

> **Phạm vi đề thi:** (1) Lý thuyết quyết định Bayes · (2) Ước lượng hợp lý cực đại (MLE) · (3) Ước lượng hậu nghiệm cực đại (MAP) · (4) Ước lượng Bayes · (5) Ước lượng phi tham số (Parzen windows, k-nearest-neighbor).
>
> ⬅️ [Chương 2 – Thống kê](02_Thong_Ke.md) · 🏠 [Mục lục](../README.md) · ➡️ [Chương 4 – Machine Learning](04_Machine_Learning.md)
>
> *Tài liệu tham khảo chuẩn: Duda, Hart & Stork – Pattern Classification (Ch.2–4); Bishop – Pattern Recognition and Machine Learning (Ch.1–2).*

---

## Mục lục chương

- [3.0. Tổng quan hệ thống nhận dạng mẫu](#30-tổng-quan-hệ-thống-nhận-dạng-mẫu)
- [3.1. Lý thuyết quyết định Bayes](#31-lý-thuyết-quyết-định-bayes)
- [3.2. Ước lượng hợp lý cực đại (MLE)](#32-ước-lượng-hợp-lý-cực-đại-mle)
- [3.3. Ước lượng hậu nghiệm cực đại (MAP)](#33-ước-lượng-hậu-nghiệm-cực-đại-map)
- [3.4. Ước lượng Bayes](#34-ước-lượng-bayes-bayesian-estimation)
- [3.5. Ước lượng phi tham số](#35-ước-lượng-phi-tham-số)
- [3.6. Bảng so sánh tổng hợp](#36-bảng-so-sánh-tổng-hợp)
- [3.7. Câu hỏi trắc nghiệm ôn tập](#37-câu-hỏi-trắc-nghiệm-ôn-tập)

---

## 3.0. Tổng quan hệ thống nhận dạng mẫu

```mermaid
flowchart LR
    A[Cảm biến / Dữ liệu thô] --> B[Tiền xử lý & Phân đoạn]
    B --> C[Trích chọn đặc trưng x]
    C --> D[Bộ phân lớp]
    D --> E[Hậu xử lý / Quyết định]
```

- **Mẫu (pattern)** được biểu diễn bởi vector đặc trưng $\mathbf x\in\mathbb R^d$.
- **Lớp (class / state of nature)** $\omega_1,\dots,\omega_c$.
- Bài toán: từ $\mathbf x$ quyết định $\mathbf x$ thuộc lớp nào sao cho **rủi ro/lỗi nhỏ nhất**.
- Nếu biết đầy đủ $P(\omega_i)$ và $p(\mathbf x\mid\omega_i)$ ⇒ dùng **lý thuyết quyết định Bayes** (tối ưu). Thực tế phải **ước lượng** chúng từ dữ liệu:
  - **Tham số** (parametric): giả định dạng phân phối (ví dụ Gauss), ước lượng tham số $\theta$ bằng **MLE / MAP / Bayes**.
  - **Phi tham số** (non-parametric): không giả định dạng, ước lượng trực tiếp mật độ bằng **Parzen / k-NN**.

---

## 3.1. Lý thuyết quyết định Bayes

### 3.1.1. Các thành phần

| Ký hiệu | Tên | Ý nghĩa |
|---|---|---|
| $P(\omega_j)$ | Xác suất tiên nghiệm (prior) | Tần suất lớp trước khi quan sát $\mathbf x$, $\sum_j P(\omega_j)=1$ |
| $p(\mathbf x\mid\omega_j)$ | Hàm hợp lý / mật độ có điều kiện lớp (likelihood, class-conditional density) | Phân phối của đặc trưng trong lớp $\omega_j$ |
| $p(\mathbf x)=\sum_j p(\mathbf x\mid\omega_j)P(\omega_j)$ | Evidence | Hằng số chuẩn hóa |
| $P(\omega_j\mid\mathbf x)$ | Xác suất hậu nghiệm (posterior) | Xác suất lớp sau khi quan sát |

$$P(\omega_j\mid\mathbf x)=\frac{p(\mathbf x\mid\omega_j)P(\omega_j)}{p(\mathbf x)}\qquad\text{posterior}=\frac{\text{likelihood}\times\text{prior}}{\text{evidence}}$$

![Hàm hợp lý và quyết định Bayes](../images/pr_bayes_decision.png)
![Xác suất hậu nghiệm](../images/pr_posterior.png)

### 3.1.2. Quy tắc quyết định Bayes cực tiểu xác suất lỗi (Minimum-error-rate)

**Chọn lớp có hậu nghiệm lớn nhất (MAP decision):**
$$\text{Chọn }\omega_i\ \text{ nếu }\ P(\omega_i\mid\mathbf x)>P(\omega_j\mid\mathbf x)\ \ \forall j\neq i
\iff p(\mathbf x\mid\omega_i)P(\omega_i)>p(\mathbf x\mid\omega_j)P(\omega_j)$$

- Xác suất lỗi có điều kiện: $P(\text{error}\mid\mathbf x)=1-\max_i P(\omega_i\mid\mathbf x)$.
- Lỗi trung bình $P(\text{error})=\int P(\text{error}\mid\mathbf x)p(\mathbf x)d\mathbf x$ — quy tắc Bayes làm **cực tiểu** đại lượng này. Giá trị cực tiểu gọi là **lỗi Bayes (Bayes error)** — giới hạn dưới mà **không bộ phân lớp nào** vượt qua được.
- Trường hợp hai lớp: $P(\text{error})=\int_{\mathcal R_2}p(\mathbf x\mid\omega_1)P(\omega_1)d\mathbf x+\int_{\mathcal R_1}p(\mathbf x\mid\omega_2)P(\omega_2)d\mathbf x$ (vùng tô màu trong hình).

**Trường hợp đặc biệt:**
- Prior bằng nhau ⇒ quyết định chỉ dựa vào likelihood (**Maximum Likelihood decision**).
- Likelihood bằng nhau ⇒ quyết định chỉ dựa vào prior.
- Không có quan sát ⇒ chọn lớp có prior lớn nhất, lỗi $=1-\max P(\omega_j)$.

**Tỉ số hợp lý (likelihood ratio test) cho 2 lớp:**
$$\text{Chọn }\omega_1\ \text{ nếu }\ \Lambda(\mathbf x)=\frac{p(\mathbf x\mid\omega_1)}{p(\mathbf x\mid\omega_2)}>\frac{P(\omega_2)}{P(\omega_1)}$$

> **Ví dụ.** Phân loại cá: $P(\text{hồi})=2/3$, $P(\text{vược})=1/3$. Tại độ sáng $x$: $p(x\mid\text{hồi})=0.2$, $p(x\mid\text{vược})=0.5$.
> Hồi: $0.2\times\tfrac23=0.133$; Vược: $0.5\times\tfrac13=0.167$ ⇒ **chọn vược**. $P(\text{vược}\mid x)=\frac{0.167}{0.3}\approx0.556$; xác suất lỗi tại $x$ là 0.444.

### 3.1.3. Quyết định Bayes với hàm tổn thất – Cực tiểu rủi ro

Cho tập hành động $\{\alpha_1,\dots,\alpha_a\}$ và **hàm tổn thất** $\lambda(\alpha_i\mid\omega_j)=\lambda_{ij}$ (chi phí khi chọn $\alpha_i$ mà lớp thật là $\omega_j$).

- **Rủi ro có điều kiện:** $R(\alpha_i\mid\mathbf x)=\sum_{j=1}^{c}\lambda(\alpha_i\mid\omega_j)P(\omega_j\mid\mathbf x)$
- **Quy tắc Bayes:** chọn $\alpha^*=\arg\min_i R(\alpha_i\mid\mathbf x)$.
- **Rủi ro tổng** $R=\int R(\alpha(\mathbf x)\mid\mathbf x)p(\mathbf x)d\mathbf x$; giá trị nhỏ nhất gọi là **rủi ro Bayes** $R^*$.

**Hai lớp:** chọn $\omega_1$ nếu
$$(\lambda_{21}-\lambda_{11})P(\omega_1\mid\mathbf x)>(\lambda_{12}-\lambda_{22})P(\omega_2\mid\mathbf x)
\iff \frac{p(\mathbf x\mid\omega_1)}{p(\mathbf x\mid\omega_2)}>\frac{\lambda_{12}-\lambda_{22}}{\lambda_{21}-\lambda_{11}}\cdot\frac{P(\omega_2)}{P(\omega_1)}$$

**Tổn thất 0–1** ($\lambda_{ij}=0$ nếu $i=j$, $=1$ nếu $i\neq j$) ⇒ $R(\alpha_i\mid\mathbf x)=1-P(\omega_i\mid\mathbf x)$ ⇒ quay về quy tắc **cực tiểu lỗi / MAP**.

> **Ví dụ.** Chẩn đoán ung thư: $\lambda(\text{báo lành}\mid\text{ung thư})=100$, $\lambda(\text{báo ung thư}\mid\text{lành})=1$, đúng = 0. Giả sử $P(\text{ung thư}\mid x)=0.05$:
> $R(\text{báo lành})=100\times0.05=5$; $R(\text{báo ung thư})=1\times0.95=0.95$ ⇒ **báo ung thư** dù hậu nghiệm chỉ 5%.

**Lựa chọn từ chối (reject option):** nếu $\max_i P(\omega_i\mid\mathbf x)<\theta$ thì không quyết định (chi phí từ chối $\lambda_r$).

**Tiêu chí Minimax** (khi prior không biết/thay đổi): chọn biên quyết định cực tiểu rủi ro xấu nhất. **Neyman–Pearson:** cực tiểu lỗi một loại với ràng buộc lỗi loại kia ≤ hằng số (ví dụ radar).

### 3.1.4. Hàm phân biệt (Discriminant functions)

Bộ phân lớp gán $\mathbf x$ cho $\omega_i$ nếu $g_i(\mathbf x)>g_j(\mathbf x)\ \forall j\neq i$. Các lựa chọn tương đương cho Bayes:
$$g_i(\mathbf x)=P(\omega_i\mid\mathbf x)\ \equiv\ p(\mathbf x\mid\omega_i)P(\omega_i)\ \equiv\ \ln p(\mathbf x\mid\omega_i)+\ln P(\omega_i)$$
(mọi hàm **đơn điệu tăng** $f(g_i)$ cho cùng kết quả). Biên quyết định: $g_i(\mathbf x)=g_j(\mathbf x)$.
Hai lớp: dùng **dichotomizer** $g(\mathbf x)=g_1(\mathbf x)-g_2(\mathbf x)$, chọn $\omega_1$ nếu $g>0$.

### 3.1.5. Hàm phân biệt cho phân phối chuẩn ⭐

Với $p(\mathbf x\mid\omega_i)=\mathcal N(\boldsymbol\mu_i,\Sigma_i)$:
$$g_i(\mathbf x)=-\tfrac12(\mathbf x-\boldsymbol\mu_i)^\top\Sigma_i^{-1}(\mathbf x-\boldsymbol\mu_i)-\tfrac d2\ln2\pi-\tfrac12\ln|\Sigma_i|+\ln P(\omega_i)$$

| Trường hợp | Hàm phân biệt | Biên quyết định | Ghi chú |
|---|---|---|---|
| **1.** $\Sigma_i=\sigma^2I$ | $g_i=-\dfrac{\lVert\mathbf x-\boldsymbol\mu_i\rVert^2}{2\sigma^2}+\ln P(\omega_i)$ — **tuyến tính** | Siêu phẳng **vuông góc** với $\boldsymbol\mu_i-\boldsymbol\mu_j$ | Prior bằng nhau ⇒ **bộ phân lớp khoảng cách Euclid nhỏ nhất** (minimum-distance / nearest mean). Prior khác nhau ⇒ biên dịch ra xa lớp có prior lớn |
| **2.** $\Sigma_i=\Sigma$ (chung) | $g_i=-\tfrac12(\mathbf x-\boldsymbol\mu_i)^\top\Sigma^{-1}(\mathbf x-\boldsymbol\mu_i)+\ln P(\omega_i)$ — tuyến tính | Siêu phẳng, nói chung **không** vuông góc với $\boldsymbol\mu_i-\boldsymbol\mu_j$ | Prior bằng nhau ⇒ phân lớp theo **khoảng cách Mahalanobis** nhỏ nhất. Đây là **LDA** |
| **3.** $\Sigma_i$ tùy ý | Bậc hai (quadratic) | **Siêu bậc hai** (hyperquadric): ellipse, parabol, hyperbol, cặp đường thẳng… | **QDA** |

Trường hợp 1, hai lớp: biên là $\mathbf w^\top(\mathbf x-\mathbf x_0)=0$ với $\mathbf w=\boldsymbol\mu_i-\boldsymbol\mu_j$,
$\mathbf x_0=\tfrac12(\boldsymbol\mu_i+\boldsymbol\mu_j)-\dfrac{\sigma^2}{\|\boldsymbol\mu_i-\boldsymbol\mu_j\|^2}\ln\dfrac{P(\omega_i)}{P(\omega_j)}(\boldsymbol\mu_i-\boldsymbol\mu_j)$.

![Biên quyết định cho các trường hợp Gauss](../images/pr_gaussian_boundaries.png)

> **Ví dụ 1 chiều.** $p(x\mid\omega_1)=\mathcal N(0,1)$, $p(x\mid\omega_2)=\mathcal N(2,1)$, prior bằng nhau ⇒ biên $x^*=1$ (trung điểm). Nếu $P(\omega_1)=0.8$: $x^*=1+\frac{1}{2}\ln\frac{0.8}{0.2}=1+0.693=1.693$ (biên dịch về phía lớp có prior nhỏ).

### 3.1.6. Cận lỗi và đặc trưng nhị phân

- **Cận Chernoff** và **cận Bhattacharyya**: $P(\text{error})\le\sqrt{P(\omega_1)P(\omega_2)}\,e^{-k(1/2)}$ với $k(1/2)$ là khoảng cách Bhattacharyya.
- **ROC / d′** (discriminability): $d'=|\mu_2-\mu_1|/\sigma$.
- **Naive Bayes** với đặc trưng nhị phân/rời rạc: $p(\mathbf x\mid\omega)=\prod_i p(x_i\mid\omega)$ (độc lập có điều kiện) ⇒ hàm phân biệt tuyến tính theo $x_i$.
- **Đặc trưng bị thiếu (missing features):** lấy tích phân (marginalize) phần thiếu: $P(\omega_i\mid\mathbf x_g)=\frac{\int p(\omega_i,\mathbf x_g,\mathbf x_b)d\mathbf x_b}{p(\mathbf x_g)}$.

---

## 3.2. Ước lượng hợp lý cực đại (MLE)

### 3.2.1. Bối cảnh

Giả sử $p(\mathbf x\mid\omega_j)$ có dạng đã biết phụ thuộc tham số $\boldsymbol\theta_j$ (ví dụ $\mathcal N(\boldsymbol\mu_j,\Sigma_j)$). Dữ liệu $\mathcal D=\{\mathbf x_1,\dots,\mathbf x_n\}$ i.i.d.; mỗi lớp ước lượng độc lập.

**Quan điểm tần suất (frequentist):** $\boldsymbol\theta$ là **hằng số cố định chưa biết**.

### 3.2.2. Định nghĩa

$$\text{Likelihood:}\ \ p(\mathcal D\mid\boldsymbol\theta)=\prod_{k=1}^n p(\mathbf x_k\mid\boldsymbol\theta),\qquad
\text{Log-likelihood:}\ \ \ell(\boldsymbol\theta)=\sum_{k=1}^n\ln p(\mathbf x_k\mid\boldsymbol\theta)$$

$$\boxed{\hat{\boldsymbol\theta}_{ML}=\arg\max_{\boldsymbol\theta}\ \ell(\boldsymbol\theta)}\qquad\text{điều kiện cần: }\ \nabla_{\boldsymbol\theta}\ell=\sum_k\nabla_{\boldsymbol\theta}\ln p(\mathbf x_k\mid\boldsymbol\theta)=\mathbf 0$$

- Dùng log vì: biến tích thành tổng, tránh tràn số dưới (underflow), $\ln$ đơn điệu tăng nên không đổi điểm cực đại.
- Cần kiểm tra nghiệm là cực đại toàn cục (không phải cực tiểu/điểm yên ngựa) và xét biên.
- Cực đại likelihood ⇔ cực tiểu **negative log-likelihood (NLL)** ⇔ cực tiểu **KL-divergence** giữa phân phối thực nghiệm và mô hình.

### 3.2.3. Các kết quả cần nhớ

**(a) Bernoulli / tung đồng xu.** $n$ lần, $k$ lần ngửa: $L(\theta)=\theta^k(1-\theta)^{n-k}$.
$\ell'=\frac{k}{\theta}-\frac{n-k}{1-\theta}=0\Rightarrow\hat\theta=\frac kn$.

![MLE đồng xu](../images/pr_mle_coin.png)

**(b) Gauss, chưa biết $\mu$ (biết $\Sigma$):** $\hat{\boldsymbol\mu}=\dfrac1n\sum_k\mathbf x_k$ (trung bình mẫu).

**(c) Gauss, chưa biết cả $\mu$ và $\Sigma$:**
$$\hat{\boldsymbol\mu}=\frac1n\sum_{k}\mathbf x_k,\qquad \hat\Sigma=\frac1n\sum_k(\mathbf x_k-\hat{\boldsymbol\mu})(\mathbf x_k-\hat{\boldsymbol\mu})^\top$$
Một chiều: $\hat\sigma^2=\frac1n\sum(x_k-\hat\mu)^2$ — **chệch** ($E[\hat\sigma^2]=\frac{n-1}{n}\sigma^2$), nhưng **tiệm cận không chệch**. Ước lượng không chệch: $C=\frac{1}{n-1}\sum(\cdot)(\cdot)^\top$.

![MLE cho Gauss](../images/pr_mle_gauss.png)

**(d) Phân phối rời rạc/categorical** $K$ giá trị: $\hat\theta_j=\frac{n_j}{n}$ (đếm tần suất).
**(e) Poisson:** $\hat\lambda=\bar x$. **Exponential:** $\hat\lambda=1/\bar x$. **Uniform(0,θ):** $\hat\theta=\max x_k$.

### 3.2.4. Tính chất và hạn chế

| Ưu điểm | Nhược điểm |
|---|---|
| Vững, tiệm cận không chệch, tiệm cận hiệu quả (đạt cận Cramér–Rao) | **Overfitting** khi dữ liệu ít (ví dụ tung 3 lần đều ngửa ⇒ $\hat\theta=1$, nói rằng không bao giờ ra sấp!) |
| Bất biến qua phép biến đổi | Ước lượng phương sai chệch; ma trận hiệp phương sai có thể suy biến khi $n<d$ |
| Đơn giản, thường có nghiệm dạng đóng | Không dùng được kiến thức tiên nghiệm |
| | Nếu giả định mô hình sai ⇒ kết quả sai (model mismatch) |

**Liên hệ ML:** Hồi quy tuyến tính với nhiễu Gauss ⇒ MLE ≡ bình phương tối thiểu; Logistic regression ⇒ MLE ≡ cực tiểu cross-entropy.

---

## 3.3. Ước lượng hậu nghiệm cực đại (MAP)

### 3.3.1. Định nghĩa

Coi $\boldsymbol\theta$ là **biến ngẫu nhiên** có phân phối tiên nghiệm $p(\boldsymbol\theta)$. Theo Bayes:
$$p(\boldsymbol\theta\mid\mathcal D)=\frac{p(\mathcal D\mid\boldsymbol\theta)p(\boldsymbol\theta)}{p(\mathcal D)}\ \propto\ p(\mathcal D\mid\boldsymbol\theta)\,p(\boldsymbol\theta)$$

$$\boxed{\hat{\boldsymbol\theta}_{MAP}=\arg\max_{\boldsymbol\theta}\ p(\boldsymbol\theta\mid\mathcal D)=\arg\max_{\boldsymbol\theta}\Big[\underbrace{\ln p(\mathcal D\mid\boldsymbol\theta)}_{\text{log-likelihood}}+\underbrace{\ln p(\boldsymbol\theta)}_{\text{log-prior}}\Big]}$$

- MAP = **mốt (mode)** của phân phối hậu nghiệm.
- Không cần tính $p(\mathcal D)$ (không phụ thuộc $\theta$).
- **Prior đều (uniform/phẳng)** ⇒ **MAP ≡ MLE**.
- Khi $n\to\infty$: likelihood áp đảo prior ⇒ **MAP → MLE**.

### 3.3.2. MAP ⇔ Chính quy hóa (Regularization) ⭐

| Prior trên trọng số $\mathbf w$ | $-\ln p(\mathbf w)$ | Tương đương |
|---|---|---|
| Gauss $\mathcal N(0,\tau^2I)$ | $\frac{1}{2\tau^2}\lVert\mathbf w\rVert_2^2$ | **L2 / Ridge / weight decay** |
| Laplace $(0,b)$ | $\frac1b\lVert\mathbf w\rVert_1$ | **L1 / Lasso** (nghiệm thưa) |

⇒ $\hat{\mathbf w}_{MAP}=\arg\min\ [\text{NLL}(\mathbf w)+\lambda\,\Omega(\mathbf w)]$.

### 3.3.3. Prior liên hợp (Conjugate prior)

Prior **liên hợp** với likelihood nếu posterior cùng họ với prior ⇒ tính toán dạng đóng.

| Likelihood | Prior liên hợp | Posterior |
|---|---|---|
| Bernoulli / Nhị thức $(\theta)$ | $\text{Beta}(\alpha,\beta)$ | $\text{Beta}(\alpha+k,\ \beta+n-k)$ |
| Categorical / Đa thức | $\text{Dirichlet}(\boldsymbol\alpha)$ | $\text{Dirichlet}(\boldsymbol\alpha+\mathbf n)$ |
| Gauss (biết $\sigma^2$), tham số $\mu$ | $\text{Gauss}(\mu_0,\sigma_0^2)$ | $\text{Gauss}(\mu_n,\sigma_n^2)$ |
| Poisson $(\lambda)$ | $\text{Gamma}(\alpha,\beta)$ | $\text{Gamma}(\alpha+\sum x_i,\ \beta+n)$ |
| Gauss (biết $\mu$), tham số độ chính xác $1/\sigma^2$ | Gamma | Gamma |

### 3.3.4. Ví dụ Beta – Bernoulli

Prior $\text{Beta}(\alpha,\beta)$, quan sát $k$ ngửa/$n$ lần:

$$\hat\theta_{MLE}=\frac kn,\qquad \hat\theta_{MAP}=\frac{k+\alpha-1}{n+\alpha+\beta-2},\qquad \hat\theta_{Bayes}=E[\theta\mid\mathcal D]=\frac{k+\alpha}{n+\alpha+\beta}$$

- $\alpha,\beta$ đóng vai trò **"quan sát ảo" (pseudo-counts)**.
- Beta(1,1) = Uniform ⇒ MAP = MLE.
- Ước lượng Bayes với Beta(1,1): $\frac{k+1}{n+2}$ = **làm trơn Laplace (Laplace smoothing / add-one)** — dùng trong Naive Bayes để tránh xác suất 0.

![MLE vs MAP vs Bayes](../images/pr_map_vs_mle.png)

> **Ví dụ.** 10 lần tung, 9 ngửa, prior Beta(5,5):
> MLE = 0.9; MAP = (9+4)/(10+8) = 13/18 ≈ 0.722; Bayes (trung bình hậu nghiệm) = 14/20 = 0.70.

### 3.3.5. Ví dụ Gauss – Gauss (ước lượng trung bình)

Dữ liệu $x_k\sim\mathcal N(\mu,\sigma^2)$ ($\sigma^2$ đã biết), prior $\mu\sim\mathcal N(\mu_0,\sigma_0^2)$:
$$\mu_n=\frac{n\sigma_0^2}{n\sigma_0^2+\sigma^2}\,\bar x_n+\frac{\sigma^2}{n\sigma_0^2+\sigma^2}\,\mu_0,\qquad
\frac{1}{\sigma_n^2}=\frac{n}{\sigma^2}+\frac{1}{\sigma_0^2}$$

- $\mu_n$ là **trung bình có trọng số** giữa MLE $\bar x_n$ và prior $\mu_0$; $\hat\mu_{MAP}=\hat\mu_{Bayes}=\mu_n$ (posterior Gauss đối xứng nên mode = mean).
- $n\to\infty$: $\mu_n\to\bar x_n$, $\sigma_n^2\approx\sigma^2/n\to0$.
- $\sigma_0\to\infty$ (prior "mù"): $\mu_n\to\bar x_n$ (= MLE). $\sigma_0\to0$ (prior rất chắc chắn): $\mu_n\to\mu_0$.
- "Độ chính xác" (precision $=1/\sigma^2$) **cộng dồn**.

---

## 3.4. Ước lượng Bayes (Bayesian estimation)

### 3.4.1. Ý tưởng

MLE và MAP cho ra **một giá trị điểm** $\hat\theta$. **Ước lượng Bayes (Bayesian learning)** giữ **toàn bộ phân phối hậu nghiệm** $p(\boldsymbol\theta\mid\mathcal D)$ và tính **phân phối dự đoán (predictive distribution)** bằng cách **lấy trung bình theo mọi $\theta$**:

$$\boxed{p(\mathbf x\mid\mathcal D)=\int p(\mathbf x\mid\boldsymbol\theta)\,p(\boldsymbol\theta\mid\mathcal D)\,d\boldsymbol\theta}$$

Sau đó dùng $p(\mathbf x\mid\omega_i,\mathcal D_i)$ thay cho $p(\mathbf x\mid\omega_i)$ trong quy tắc quyết định Bayes.

```mermaid
flowchart LR
    P["Prior p(θ)"] --> B["Bayes: p(θ|D) ∝ p(D|θ)p(θ)"]
    D["Dữ liệu D"] --> B
    B --> I["Tích phân: p(x|D) = ∫ p(x|θ)p(θ|D)dθ"]
    I --> C["Phân lớp Bayes"]
```

### 3.4.2. Ước lượng điểm Bayes theo hàm tổn thất

Nếu cần một giá trị điểm, chọn $\hat\theta$ cực tiểu **rủi ro hậu nghiệm** $\int L(\hat\theta,\theta)p(\theta\mid\mathcal D)d\theta$:

| Hàm tổn thất | Ước lượng Bayes |
|---|---|
| Bình phương $(\hat\theta-\theta)^2$ | **Trung bình hậu nghiệm** $E[\theta\mid\mathcal D]$ (MMSE) |
| Tuyệt đối $\lvert\hat\theta-\theta\rvert$ | **Trung vị hậu nghiệm** |
| 0–1 | **Mốt hậu nghiệm** = **MAP** |

### 3.4.3. Ví dụ Gauss: phân phối dự đoán

Với ví dụ 3.3.5: $p(\mu\mid\mathcal D)=\mathcal N(\mu_n,\sigma_n^2)$ và
$$p(x\mid\mathcal D)=\mathcal N(\mu_n,\ \sigma^2+\sigma_n^2)$$
— phương sai dự đoán = nhiễu dữ liệu $\sigma^2$ + **độ bất định về tham số** $\sigma_n^2$.

![Học Bayes tuần tự](../images/pr_bayes_learning.png)

### 3.4.4. Học Bayes đệ quy (incremental / sequential)

$$p(\boldsymbol\theta\mid\mathcal D^n)=\frac{p(\mathbf x_n\mid\boldsymbol\theta)\,p(\boldsymbol\theta\mid\mathcal D^{n-1})}{\int p(\mathbf x_n\mid\boldsymbol\theta)\,p(\boldsymbol\theta\mid\mathcal D^{n-1})d\boldsymbol\theta}$$
"Hậu nghiệm hôm nay là tiên nghiệm ngày mai." Khi $n\to\infty$, posterior thường hội tụ về hàm **delta Dirac** tại $\theta$ thật ⇒ Bayes ≈ MLE.

### 3.4.5. So sánh MLE – MAP – Bayes

| Tiêu chí | MLE | MAP | Bayes |
|---|---|---|---|
| Bản chất $\theta$ | Hằng số chưa biết | Biến ngẫu nhiên | Biến ngẫu nhiên |
| Dùng prior? | Không | Có | Có |
| Kết quả | Điểm $\hat\theta$ | Điểm (mode của posterior) | **Toàn bộ phân phối** $p(\theta\mid\mathcal D)$ |
| Dự đoán | $p(x\mid\hat\theta)$ | $p(x\mid\hat\theta_{MAP})$ | $\int p(x\mid\theta)p(\theta\mid\mathcal D)d\theta$ |
| Độ phức tạp tính toán | Thấp (tối ưu) | Thấp (tối ưu) | Cao (tích phân; dùng MCMC, variational, Laplace approx.) |
| Dữ liệu ít | Dễ overfit | Tốt hơn nhờ prior | Tốt nhất, biểu diễn được độ bất định |
| $n\to\infty$ | | → MLE | → MLE |

**Vấn đề chung của ước lượng tham số:** lỗi Bayes (không tránh được), lỗi mô hình (giả định sai dạng phân phối), lỗi ước lượng (dữ liệu hữu hạn). Thêm: **lời nguyền số chiều (curse of dimensionality)** — số tham số của $\Sigma$ là $d(d+1)/2$, cần rất nhiều dữ liệu khi $d$ lớn.

**Các chủ đề liên quan:** Thuật toán **EM** (Expectation–Maximization) cho MLE khi có biến ẩn/dữ liệu thiếu (ví dụ Gaussian Mixture Model); **Hidden Markov Model** (HMM) với các bài toán đánh giá (forward), giải mã (Viterbi), học (Baum–Welch); **PCA** và **Fisher LDA** để giảm chiều (xem [Chương 4](04_Machine_Learning.md)).

---

## 3.5. Ước lượng phi tham số

### 3.5.1. Ý tưởng chung

Không giả định dạng phân phối. Xác suất một điểm rơi vào vùng $\mathcal R$ có thể tích $V$: $P=\int_{\mathcal R}p(\mathbf x')d\mathbf x'\approx p(\mathbf x)V$. Nếu $k$ trong $n$ mẫu rơi vào $\mathcal R$ thì $P\approx k/n$, nên:

$$\boxed{p(\mathbf x)\approx\frac{k/n}{V}}$$

Hội tụ về $p(\mathbf x)$ khi $n\to\infty$ nếu: $\lim V_n=0$, $\lim k_n=\infty$, $\lim k_n/n=0$.

| Phương pháp | Cố định | Thay đổi |
|---|---|---|
| **Cửa sổ Parzen** (kernel density estimation) | Thể tích $V_n$ (ví dụ $V_n=1/\sqrt n$) | Đếm $k$ |
| **k-NN** | Số điểm $k_n$ (ví dụ $k_n=\sqrt n$) | Mở rộng $V$ đến khi chứa $k$ điểm |

Ngoài ra còn **histogram**: chia không gian thành các ô cố định – đơn giản nhưng không trơn, phụ thuộc vị trí ô, số ô tăng theo hàm mũ của $d$.

### 3.5.2. Cửa sổ Parzen (Parzen windows)

Hàm cửa sổ siêu lập phương: $\varphi(\mathbf u)=1$ nếu $|u_j|\le\tfrac12\ \forall j$, ngược lại 0. Cạnh $h_n$, $V_n=h_n^d$. Số mẫu trong hộp tâm $\mathbf x$: $k_n=\sum_i\varphi\!\left(\frac{\mathbf x-\mathbf x_i}{h_n}\right)$.

$$\boxed{p_n(\mathbf x)=\frac1n\sum_{i=1}^n\frac{1}{V_n}\,\varphi\!\left(\frac{\mathbf x-\mathbf x_i}{h_n}\right)}$$

- Tổng quát $\varphi$ là **hàm nhân (kernel)** bất kỳ với $\varphi\ge0$, $\int\varphi=1$ ⇒ $p_n$ là mật độ hợp lệ. Hay dùng **nhân Gauss**: $\varphi(\mathbf u)=\frac{1}{(2\pi)^{d/2}}e^{-\|\mathbf u\|^2/2}$; ngoài ra Epanechnikov, tam giác…
- Ước lượng = **trung bình các "bướu" kernel đặt tại từng mẫu**.

**Ảnh hưởng của độ rộng cửa sổ $h$ (bandwidth) ⭐:**

| $h$ nhỏ | $h$ lớn |
|---|---|
| Ước lượng nhọn, nhiễu, "gai" tại từng điểm | Ước lượng trơn, mất chi tiết (gộp hai đỉnh) |
| Bias thấp, **variance cao** (overfit) | **Bias cao**, variance thấp (underfit) |

Chọn $h$ bằng cross-validation (cực đại log-likelihood trên tập validation) hoặc quy tắc Silverman $h\approx1.06\,\hat\sigma n^{-1/5}$.

![Cửa sổ Parzen](../images/pr_parzen.png)

**Phân lớp bằng Parzen:** ước lượng $p(\mathbf x\mid\omega_i)$ cho từng lớp, chọn lớp có $p(\mathbf x\mid\omega_i)P(\omega_i)$ lớn nhất. Biên quyết định phụ thuộc $h$: $h$ nhỏ → biên phức tạp (overfit), $h$ lớn → biên trơn.
**Mạng nơ-ron xác suất (PNN)** là cài đặt Parzen dưới dạng mạng.

**Ưu/nhược:** tổng quát, hội tụ về mật độ thật với bất kỳ phân phối nào khi $n\to\infty$; nhưng cần lưu **toàn bộ dữ liệu**, tính toán $O(n)$ mỗi truy vấn, cần số mẫu tăng theo hàm mũ với số chiều.

> **Ví dụ.** Mẫu 1-D: {1, 2, 2.5, 6}, cửa sổ hộp $h=2$. Ước lượng tại $x=2$: các điểm có $|x-x_i|\le1$ là 1, 2, 2.5 ⇒ $k=3$, $p(2)=\frac{3}{4\cdot2}=0.375$.

### 3.5.3. Ước lượng mật độ k láng giềng gần nhất (k-NN estimation)

Mở rộng vùng quanh $\mathbf x$ đến khi chứa đúng $k_n$ mẫu, thể tích $V_n(\mathbf x)$:
$$\boxed{p_n(\mathbf x)=\frac{k_n/n}{V_n(\mathbf x)}}$$

- Ưu điểm: **tự thích nghi** – vùng dày dữ liệu dùng thể tích nhỏ (độ phân giải cao), vùng thưa dùng thể tích lớn.
- Nhược: ước lượng **không phải mật độ hợp lệ** (tích phân phân kỳ, có "gai" tại mẫu khi $k=1$), không trơn.
- Chọn $k_n=\sqrt n$ là một lựa chọn kinh điển.

![Ước lượng mật độ k-NN](../images/pr_knn_density.png)

> **Ví dụ.** $n=100$, $k=5$, 1-D: khoảng cách đến láng giềng thứ 5 của $x$ là 0.25 ⇒ $V=0.5$ ⇒ $p(x)=\frac{5/100}{0.5}=0.1$.

### 3.5.4. Phân lớp k-NN

Đặt vùng chứa $k$ mẫu quanh $\mathbf x$; $k_i$ mẫu thuộc lớp $\omega_i$. Khi đó $p_n(\mathbf x,\omega_i)=\frac{k_i/n}{V}$ và:
$$P_n(\omega_i\mid\mathbf x)=\frac{p_n(\mathbf x,\omega_i)}{\sum_j p_n(\mathbf x,\omega_j)}=\frac{k_i}{k}$$
⇒ **Bỏ phiếu đa số** trong $k$ láng giềng gần nhất (ước lượng hậu nghiệm trực tiếp, không cần ước lượng mật độ!).

**Luật láng giềng gần nhất (1-NN):**
- Phân hoạch không gian thành các ô **Voronoi**.
- **Định lý Cover–Hart:** khi $n\to\infty$, lỗi 1-NN thỏa $P^*\le P\le P^*\left(2-\frac{c}{c-1}P^*\right)\le 2P^*$ — **không quá hai lần lỗi Bayes**.
- Với $k\to\infty$, $k/n\to0$: lỗi k-NN → lỗi Bayes.

**Lựa chọn k và các vấn đề thực tế:**

| Vấn đề | Ghi chú |
|---|---|
| $k$ nhỏ (k=1) | Biên quyết định phức tạp, nhạy nhiễu → **overfit** (variance cao) |
| $k$ lớn | Biên quá trơn, $k=n$ ⇒ luôn chọn lớp đa số → **underfit** (bias cao) |
| Chọn $k$ | Cross-validation; với 2 lớp chọn $k$ **lẻ** để tránh hòa |
| Độ đo khoảng cách | Euclid, Manhattan, Minkowski $L_p$, Mahalanobis, cosine, tangent distance… Phải là metric (không âm, đồng nhất, đối xứng, bất đẳng thức tam giác) |
| **Chuẩn hóa đặc trưng** | **Bắt buộc** (đặc trưng có thang đo lớn lấn át) – min-max hoặc z-score |
| Trọng số | Láng giềng gần hơn có phiếu lớn hơn (ví dụ trọng số $1/d$) |
| Chi phí | **Lazy learning**: không huấn luyện, nhưng dự đoán $O(nd)$; tăng tốc bằng KD-tree, ball tree, editing/pruning (loại mẫu thừa), prototype, LSH |
| Số chiều cao | Lời nguyền số chiều: khoảng cách trở nên tương tự nhau |

![Phân lớp k-NN](../images/pr_knn_classify.png)

> **Ví dụ.** Điểm truy vấn có 5 láng giềng gần nhất với nhãn {A, B, A, A, B} ⇒ $P(A\mid x)=3/5$ ⇒ gán **A**.

---

## 3.6. Bảng so sánh tổng hợp

| | Tham số (MLE/MAP/Bayes) | Parzen | k-NN |
|---|---|---|---|
| Giả định dạng phân phối | Có | Không | Không |
| Tham số điều khiển | Dạng mô hình, prior | Độ rộng cửa sổ $h$ | Số láng giềng $k$ |
| Lưu trữ | Chỉ tham số | Toàn bộ mẫu | Toàn bộ mẫu |
| Chi phí dự đoán | Thấp | $O(n)$ | $O(n)$ (có thể tăng tốc) |
| Lượng dữ liệu cần | Ít (nếu mô hình đúng) | Rất nhiều | Rất nhiều |
| Rủi ro | Mô hình sai | Chọn $h$ | Chọn $k$, độ đo |

---

## 3.7. Câu hỏi trắc nghiệm ôn tập

**Câu 1.** Quy tắc quyết định Bayes với tổn thất 0–1 tương đương với:
A. Chọn lớp có likelihood lớn nhất B. Chọn lớp có posterior lớn nhất C. Chọn lớp có prior lớn nhất D. Chọn ngẫu nhiên

**Câu 2.** $P(\omega_1)=0.7$, $P(\omega_2)=0.3$, $p(x\mid\omega_1)=0.2$, $p(x\mid\omega_2)=0.6$. Quyết định Bayes và $P(\omega_2\mid x)$:
A. $\omega_1$; 0.44 B. $\omega_2$; 0.5625 C. $\omega_2$; 0.75 D. $\omega_1$; 0.14

**Câu 3.** Hai lớp Gauss có cùng ma trận hiệp phương sai $\Sigma=\sigma^2I$, prior bằng nhau. Bộ phân lớp Bayes là:
A. Bậc hai B. Khoảng cách Euclid nhỏ nhất đến trung bình lớp C. Khoảng cách Mahalanobis D. k-NN

**Câu 4.** Khi các lớp Gauss có ma trận hiệp phương sai **khác nhau**, biên quyết định là:
A. Siêu phẳng B. Siêu bậc hai C. Luôn là đường tròn D. Không xác định

**Câu 5.** Tung đồng xu 5 lần ra 5 ngửa. MLE của $\theta$ và ước lượng Bayes (trung bình hậu nghiệm) với prior Beta(1,1):
A. 1 ; 6/7 B. 1 ; 1 C. 5/7 ; 6/7 D. 0.5 ; 0.5

**Câu 6.** MAP trùng MLE khi:
A. Prior là Gauss B. Prior là phân phối đều C. Dữ liệu ít D. Likelihood là Gauss

**Câu 7.** MAP với prior Gauss trên trọng số tương đương:
A. L1 regularization B. L2 regularization C. Dropout D. Early stopping

**Câu 8.** Điểm khác biệt chính của ước lượng Bayes so với MAP:
A. Không dùng prior B. Sử dụng toàn bộ phân phối hậu nghiệm và lấy tích phân để dự đoán C. Chỉ dùng cho Gauss D. Luôn cho kết quả bằng MLE

**Câu 9.** Trong cửa sổ Parzen, khi $h$ quá nhỏ thì:
A. Ước lượng quá trơn B. Ước lượng nhiễu, nhọn (variance cao) C. Bias cao D. Không thay đổi

**Câu 10.** Ước lượng mật độ k-NN cố định ___ và thay đổi ___:
A. $V$; $k$ B. $k$; $V$ C. $n$; $k$ D. $h$; $n$

**Câu 11.** Tiệm cận, lỗi của luật 1-NN:
A. Bằng lỗi Bayes B. Không vượt quá 2 lần lỗi Bayes C. Luôn bằng 0 D. Lớn hơn 2 lần lỗi Bayes

**Câu 12.** Trong phân lớp k-NN, $P(\omega_i\mid\mathbf x)$ được ước lượng bằng:
A. $k/n$ B. $k_i/k$ C. $k_i/n$ D. $k/V$

**Câu 13.** Prior Gauss $\mathcal N(\mu_0=0,\sigma_0^2=1)$, dữ liệu $\sigma^2=1$, $n=4$, $\bar x=2$. $\mu_n$ bằng:
A. 2 B. 1.6 C. 1 D. 0.4

**Câu 14.** Ước lượng MLE của phương sai Gauss:
A. Không chệch B. Chệch nhưng tiệm cận không chệch C. Luôn bằng 0 D. Bằng $S^2$

<details>
<summary><b>👉 Đáp án & lời giải</b></summary>

1. B
2. B. $0.7\times0.2=0.14$; $0.3\times0.6=0.18$ ⇒ $\omega_2$; $0.18/0.32=0.5625$.
3. B
4. B
5. A. MLE=5/5=1; Bayes=(5+1)/(5+2)=6/7.
6. B
7. B
8. B
9. B
10. B
11. B
12. B
13. B. $\mu_n=\frac{4\cdot1}{4+1}\cdot2+\frac{1}{5}\cdot0=1.6$.
14. B

</details>

---
⬅️ [Chương 2 – Thống kê](02_Thong_Ke.md) · 🏠 [Mục lục](../README.md) · ➡️ [Chương 4 – Machine Learning](04_Machine_Learning.md)
