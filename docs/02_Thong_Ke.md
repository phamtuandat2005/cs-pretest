# Chương 2. THỐNG KÊ

> **Phạm vi đề thi:** (1) Ước lượng · (2) Kiểm định giả thuyết · (3) Hồi qui tuyến tính.
>
> ⬅️ [Chương 1 – Xác suất](01_Xac_Suat.md) · 🏠 [Mục lục](../README.md) · ➡️ [Chương 3 – Nhận dạng mẫu](03_Nhan_Dang_Mau.md)

---

## Mục lục chương

- [2.0. Khái niệm nền tảng](#20-khái-niệm-nền-tảng)
- [2.1. Ước lượng](#21-ước-lượng)
- [2.2. Kiểm định giả thuyết](#22-kiểm-định-giả-thuyết)
- [2.3. Hồi qui tuyến tính](#23-hồi-qui-tuyến-tính)
- [2.4. Bảng tóm tắt](#24-bảng-tóm-tắt)
- [2.5. Câu hỏi trắc nghiệm ôn tập](#25-câu-hỏi-trắc-nghiệm-ôn-tập)

---

## 2.0. Khái niệm nền tảng

| Khái niệm | Ý nghĩa |
|---|---|
| **Tổng thể** (population) | Toàn bộ đối tượng nghiên cứu; có các **tham số** (parameter) cố định nhưng chưa biết: $\mu,\sigma^2,p$ |
| **Mẫu** (sample) | Tập con $X_1,\dots,X_n$ quan sát được; thường giả định **i.i.d.** (độc lập, cùng phân phối) |
| **Thống kê** (statistic) | Hàm của mẫu, ví dụ $\bar X$, $S^2$; là một biến ngẫu nhiên |
| **Phân phối mẫu** (sampling distribution) | Phân phối của một thống kê qua các mẫu khác nhau |

### 2.0.1. Các thống kê mẫu cơ bản

- **Trung bình mẫu:** $\bar X=\dfrac1n\sum_{i=1}^n X_i$, với $E[\bar X]=\mu$, $\mathrm{Var}(\bar X)=\dfrac{\sigma^2}{n}$.
- **Phương sai mẫu (hiệu chỉnh):** $S^2=\dfrac{1}{n-1}\sum_{i=1}^n (X_i-\bar X)^2$, $E[S^2]=\sigma^2$ (chia $n-1$ – **hiệu chỉnh Bessel** – để không chệch).
- **Sai số chuẩn (standard error):** $SE(\bar X)=\sigma/\sqrt n$ (ước lượng bởi $S/\sqrt n$).
- **Tỉ lệ mẫu:** $\hat p=\dfrac{\text{số lần thành công}}{n}$, $E[\hat p]=p$, $\mathrm{Var}(\hat p)=\dfrac{p(1-p)}{n}$.

### 2.0.2. Luật số lớn (LLN) và Định lý giới hạn trung tâm (CLT) ⭐

- **Luật số lớn:** $\bar X_n \to \mu$ khi $n\to\infty$.
- **CLT:** Với mẫu i.i.d. có $\mu$, $\sigma^2$ hữu hạn, khi $n$ đủ lớn (thường $n\ge30$):
$$\frac{\bar X-\mu}{\sigma/\sqrt n}\ \xrightarrow{d}\ \mathcal N(0,1)\quad\Longleftrightarrow\quad \bar X\ \dot\sim\ \mathcal N\!\left(\mu,\frac{\sigma^2}{n}\right)$$
  **bất kể** phân phối gốc là gì.

![Định lý giới hạn trung tâm](../images/s_clt.png)

### 2.0.3. Các phân phối dùng trong suy diễn thống kê

| Phân phối | Cách tạo ra | Dùng cho |
|---|---|---|
| $\mathcal N(0,1)$ | | Kiểm định/KTC cho $\mu$ khi biết $\sigma$ hoặc $n$ lớn; tỉ lệ |
| **Chi-bình phương** $\chi^2(k)$ | $\sum_{i=1}^k Z_i^2$, $Z_i\sim\mathcal N(0,1)$ độc lập; $E=k$, $\mathrm{Var}=2k$ | Phương sai: $\frac{(n-1)S^2}{\sigma^2}\sim\chi^2(n-1)$; kiểm định độc lập, phù hợp |
| **Student** $t(k)$ | $\dfrac{Z}{\sqrt{V/k}}$, $V\sim\chi^2(k)$ | $\mu$ khi **chưa biết $\sigma$**: $\frac{\bar X-\mu}{S/\sqrt n}\sim t(n-1)$ |
| **Fisher** $F(k_1,k_2)$ | $\dfrac{V_1/k_1}{V_2/k_2}$ | So sánh hai phương sai, ANOVA, kiểm định ý nghĩa chung của hồi quy |

![Phân phối t](../images/s_t_distribution.png)
![Phân phối Chi-bình phương](../images/s_chi2.png)

---

## 2.1. Ước lượng

### 2.1.1. Ước lượng điểm (Point estimation)

**Ước lượng (estimator)** $\hat\theta=g(X_1,\dots,X_n)$ là một thống kê dùng để đoán tham số $\theta$. Giá trị cụ thể tính từ dữ liệu gọi là **giá trị ước lượng (estimate)**.

**Các tiêu chuẩn đánh giá:**

| Tiêu chuẩn | Định nghĩa |
|---|---|
| **Không chệch** (unbiased) | $\mathrm{Bias}(\hat\theta)=E[\hat\theta]-\theta=0$ |
| **Hiệu quả** (efficient) | Trong các ước lượng không chệch, có phương sai nhỏ nhất (đạt cận **Cramér–Rao**: $\mathrm{Var}(\hat\theta)\ge \frac{1}{nI(\theta)}$, $I(\theta)$ là thông tin Fisher) |
| **Vững** (consistent) | $\hat\theta_n\xrightarrow{P}\theta$ khi $n\to\infty$ |
| **Đủ** (sufficient) | Chứa toàn bộ thông tin của mẫu về $\theta$ |
| **Sai số bình phương trung bình** | $\mathrm{MSE}(\hat\theta)=E[(\hat\theta-\theta)^2]=\mathrm{Var}(\hat\theta)+\mathrm{Bias}(\hat\theta)^2$ |

![Bias và Variance của ước lượng](../images/s_bias_variance_estimator.png)

> **Ví dụ.** $\hat\sigma^2_{MLE}=\frac1n\sum(X_i-\bar X)^2$ có $E[\hat\sigma^2]=\frac{n-1}{n}\sigma^2$ ⇒ **chệch** (nhưng vững). $S^2$ (chia $n-1$) không chệch.
> Một ước lượng chệch vẫn có thể có MSE nhỏ hơn ước lượng không chệch (đánh đổi bias–variance).

### 2.1.2. Phương pháp moment (Method of Moments – MoM)

Cân bằng moment lý thuyết với moment mẫu: $E[X^k]=\frac1n\sum X_i^k$, giải ra $\theta$.

> **Ví dụ.** $X\sim U(0,\theta)$: $E[X]=\theta/2=\bar X$ ⇒ $\hat\theta_{MoM}=2\bar X$.
> $X\sim Exp(\lambda)$: $1/\lambda=\bar X$ ⇒ $\hat\lambda=1/\bar X$.

### 2.1.3. Ước lượng hợp lý cực đại (MLE)

$$\hat\theta_{MLE}=\arg\max_\theta L(\theta)=\arg\max_\theta \prod_{i=1}^n p(x_i\mid\theta)=\arg\max_\theta\sum_{i=1}^n\ln p(x_i\mid\theta)$$

Giải $\dfrac{\partial \ln L}{\partial\theta}=0$. Kết quả quen thuộc:

| Mô hình | MLE |
|---|---|
| Bernoulli $(p)$ | $\hat p=\bar x$ |
| Poisson $(\lambda)$ | $\hat\lambda=\bar x$ |
| Exponential $(\lambda)$ | $\hat\lambda=1/\bar x$ |
| $\mathcal N(\mu,\sigma^2)$ | $\hat\mu=\bar x$, $\hat\sigma^2=\frac1n\sum(x_i-\bar x)^2$ |
| $U(0,\theta)$ | $\hat\theta=\max_i x_i$ (không dùng đạo hàm được!) |

Tính chất MLE: vững, tiệm cận chuẩn, tiệm cận hiệu quả, **bất biến** ($\widehat{g(\theta)}=g(\hat\theta)$). Chi tiết MLE/MAP/Bayes xem [Chương 3](03_Nhan_Dang_Mau.md#32-ước-lượng-hợp-lý-cực-đại-mle).

### 2.1.4. Ước lượng khoảng – Khoảng tin cậy (Confidence Interval)

**Khoảng tin cậy $(1-\alpha)\cdot 100$%** là khoảng ngẫu nhiên $[L,U]$ sao cho $P(L\le\theta\le U)=1-\alpha$.

**Dạng chung:** $\text{ước lượng điểm}\ \pm\ \text{(giá trị tới hạn)}\times\text{(sai số chuẩn)}$. Phần $\pm$ gọi là **biên sai số (margin of error)** $E$.

| Trường hợp | Khoảng tin cậy |
|---|---|
| $\mu$, **biết** $\sigma$ (hoặc $n\ge30$) | $\bar x\pm z_{\alpha/2}\dfrac{\sigma}{\sqrt n}$ |
| $\mu$, **chưa biết** $\sigma$, tổng thể chuẩn, $n$ nhỏ | $\bar x\pm t_{\alpha/2,\,n-1}\dfrac{s}{\sqrt n}$ |
| Tỉ lệ $p$ ($n\hat p\ge5$, $n(1-\hat p)\ge5$) | $\hat p\pm z_{\alpha/2}\sqrt{\dfrac{\hat p(1-\hat p)}{n}}$ |
| Phương sai $\sigma^2$ | $\left[\dfrac{(n-1)s^2}{\chi^2_{\alpha/2,n-1}},\ \dfrac{(n-1)s^2}{\chi^2_{1-\alpha/2,n-1}}\right]$ |
| Hiệu hai trung bình (độc lập, biết $\sigma$) | $(\bar x_1-\bar x_2)\pm z_{\alpha/2}\sqrt{\frac{\sigma_1^2}{n_1}+\frac{\sigma_2^2}{n_2}}$ |

Giá trị tới hạn: 90% → $z=1.645$; **95% → $z=1.96$**; 99% → $z=2.576$.

![Khoảng tin cậy](../images/s_confidence_intervals.png)

**Diễn giải đúng ⚠️:** "Nếu lặp lại việc lấy mẫu nhiều lần, khoảng 95% các khoảng được xây dựng sẽ chứa $\mu$ thật." **Không** được nói "$\mu$ có 95% xác suất nằm trong khoảng [a,b] cụ thể này" ($\mu$ là hằng số trong thống kê tần suất).

**Các yếu tố ảnh hưởng độ rộng khoảng ($2E$):**
- Tăng độ tin cậy $1-\alpha$ ⇒ khoảng **rộng** hơn.
- Tăng cỡ mẫu $n$ ⇒ khoảng **hẹp** hơn (tỉ lệ $1/\sqrt n$; muốn giảm một nửa độ rộng cần tăng $n$ gấp 4).
- $\sigma$ lớn ⇒ khoảng rộng hơn.

**Cỡ mẫu cần thiết** để biên sai số ≤ $E$: $n\ge\left(\dfrac{z_{\alpha/2}\,\sigma}{E}\right)^2$; cho tỉ lệ: $n\ge \dfrac{z_{\alpha/2}^2\,p(1-p)}{E^2}$ (dùng $p=0.5$ nếu chưa biết).

> **Ví dụ.** $n=36$, $\bar x=50$, $\sigma=12$. KTC 95%: $50\pm1.96\cdot\frac{12}{6}=50\pm3.92=[46.08;\ 53.92]$.
>
> **Ví dụ (t).** $n=16$, $\bar x=20$, $s=4$. $t_{0.025,15}=2.131$. KTC 95%: $20\pm2.131\cdot1=[17.87;\ 22.13]$.

---

## 2.2. Kiểm định giả thuyết

### 2.2.1. Các khái niệm

- **Giả thuyết không $H_0$** (null): trạng thái "mặc định", luôn chứa dấu "=" (ví dụ $\mu=\mu_0$).
- **Giả thuyết đối $H_1$ / $H_a$** (alternative): điều ta muốn tìm bằng chứng ủng hộ ($\mu\ne\mu_0$, $\mu>\mu_0$, $\mu<\mu_0$).
- **Thống kê kiểm định:** đo khoảng cách giữa dữ liệu và $H_0$ (ví dụ $z=\frac{\bar x-\mu_0}{\sigma/\sqrt n}$).
- **Miền bác bỏ** (critical region) và **giá trị tới hạn**.
- **Mức ý nghĩa** $\alpha$: xác suất sai lầm loại I cho phép (thường 0.05).

### 2.2.2. Hai loại sai lầm ⭐

| | $H_0$ đúng | $H_0$ sai |
|---|---|---|
| **Bác bỏ $H_0$** | ❌ **Sai lầm loại I** (dương tính giả), xác suất $=\alpha$ | ✅ Đúng, xác suất $=1-\beta$ (**lực kiểm định – power**) |
| **Không bác bỏ $H_0$** | ✅ Đúng, xác suất $=1-\alpha$ | ❌ **Sai lầm loại II** (âm tính giả), xác suất $=\beta$ |

![Sai lầm loại I, II và lực kiểm định](../images/s_hypothesis_test.png)

- Với $n$ cố định: giảm $\alpha$ ⇒ tăng $\beta$ (và ngược lại).
- Tăng $n$ ⇒ giảm cả $\alpha$ và $\beta$ (hoặc tăng power với $\alpha$ cố định).
- Power tăng khi: $n$ tăng, $\alpha$ tăng, hiệu ứng thật $|\mu_1-\mu_0|$ lớn, $\sigma$ nhỏ.

### 2.2.3. Quy trình kiểm định 5 bước

```mermaid
flowchart LR
    A["1. Phát biểu H0, H1"] --> B["2. Chọn mức ý nghĩa α"]
    B --> C["3. Tính thống kê kiểm định"]
    C --> D["4. Tìm miền bác bỏ hoặc p-value"]
    D --> E{"p-value ≤ α ?"}
    E -->|Có| F["Bác bỏ H0"]
    E -->|Không| G["Chưa đủ cơ sở bác bỏ H0"]
```

### 2.2.4. p-value ⭐

**p-value** = xác suất (giả sử $H_0$ đúng) quan sát được thống kê kiểm định **cực đoan bằng hoặc hơn** giá trị thực tế.

- **Quy tắc:** p-value ≤ α ⇒ bác bỏ $H_0$.
- p-value **nhỏ** ⇒ bằng chứng **mạnh** chống lại $H_0$.
- ⚠️ p-value **không phải** $P(H_0 \text{ đúng})$; "không bác bỏ $H_0$" **không có nghĩa** là chứng minh $H_0$ đúng.
- Ý nghĩa thống kê ≠ ý nghĩa thực tiễn (với $n$ rất lớn, hiệu ứng rất nhỏ cũng có ý nghĩa thống kê).

| Loại kiểm định | $H_1$ | p-value (với $z$ quan sát) |
|---|---|---|
| Hai phía | $\mu\ne\mu_0$ | $2\,[1-\Phi(\lvert z\rvert)]$ |
| Phía phải | $\mu>\mu_0$ | $1-\Phi(z)$ |
| Phía trái | $\mu<\mu_0$ | $\Phi(z)$ |

![Miền bác bỏ một phía và hai phía](../images/s_tails.png)

**Quan hệ với khoảng tin cậy:** kiểm định hai phía mức $\alpha$ bác bỏ $H_0:\mu=\mu_0$ ⇔ $\mu_0$ nằm **ngoài** KTC $(1-\alpha)$.

### 2.2.5. Các kiểm định thông dụng

| Kiểm định | Điều kiện | Thống kê | Phân phối dưới $H_0$ |
|---|---|---|---|
| **Z-test** một trung bình | Biết $\sigma$ hoặc $n$ lớn | $z=\dfrac{\bar x-\mu_0}{\sigma/\sqrt n}$ | $\mathcal N(0,1)$ |
| **t-test** một mẫu | Chưa biết $\sigma$, tổng thể chuẩn | $t=\dfrac{\bar x-\mu_0}{s/\sqrt n}$ | $t(n-1)$ |
| Z-test tỉ lệ | $np_0,n(1-p_0)\ge5$ | $z=\dfrac{\hat p-p_0}{\sqrt{p_0(1-p_0)/n}}$ | $\mathcal N(0,1)$ |
| t-test hai mẫu độc lập (phương sai bằng nhau) | | $t=\dfrac{\bar x_1-\bar x_2}{s_p\sqrt{1/n_1+1/n_2}}$, $s_p^2=\frac{(n_1-1)s_1^2+(n_2-1)s_2^2}{n_1+n_2-2}$ | $t(n_1+n_2-2)$ |
| Welch t-test | Phương sai khác nhau | $t=\dfrac{\bar x_1-\bar x_2}{\sqrt{s_1^2/n_1+s_2^2/n_2}}$ | $t$ (bậc tự do Welch) |
| **t-test cặp** (paired) | Đo trước–sau trên cùng đối tượng | $t=\dfrac{\bar d}{s_d/\sqrt n}$, $d_i=x_i-y_i$ | $t(n-1)$ |
| $\chi^2$ phương sai | Tổng thể chuẩn | $\chi^2=\dfrac{(n-1)s^2}{\sigma_0^2}$ | $\chi^2(n-1)$ |
| $\chi^2$ phù hợp (goodness of fit) | $E_i\ge5$ | $\chi^2=\sum\dfrac{(O_i-E_i)^2}{E_i}$ | $\chi^2(k-1-m)$ ($m$: số tham số ước lượng) |
| $\chi^2$ độc lập (bảng $r\times c$) | | $\chi^2=\sum\dfrac{(O_{ij}-E_{ij})^2}{E_{ij}}$, $E_{ij}=\frac{R_iC_j}{N}$ | $\chi^2((r-1)(c-1))$ |
| F-test hai phương sai | | $F=s_1^2/s_2^2$ | $F(n_1-1,n_2-1)$ |
| ANOVA một nhân tố | So sánh ≥3 trung bình | $F=\dfrac{MS_{between}}{MS_{within}}$ | $F(k-1,N-k)$ |

> **Ví dụ Z-test.** Nhà sản xuất nói pin dùng trung bình $\mu_0=500$ giờ, $\sigma=30$. Mẫu $n=36$ cho $\bar x=490$. Kiểm định $H_0:\mu=500$, $H_1:\mu<500$, $\alpha=0.05$.
> $z=\frac{490-500}{30/6}=-2$. Giá trị tới hạn $-1.645$. Vì $-2<-1.645$ ⇒ **bác bỏ $H_0$**. p-value $=\Phi(-2)\approx0.0228<0.05$.

> **Ví dụ $\chi^2$.** Tung xúc xắc 60 lần: số lần ra 1..6 là 8, 9, 12, 11, 6, 14. $E_i=10$.
> $\chi^2=\frac{4+1+4+1+16+16}{10}=4.2$; df=5; $\chi^2_{0.05,5}=11.07$ ⇒ không bác bỏ "xúc xắc cân đối".

**Kiểm định đa so sánh:** thực hiện $m$ kiểm định, xác suất có ít nhất 1 sai lầm loại I tăng ⇒ hiệu chỉnh **Bonferroni**: dùng $\alpha/m$.

**Kiểm định phi tham số** (khi không giả định phân phối chuẩn): Mann–Whitney U (thay t hai mẫu), Wilcoxon signed-rank (thay t cặp), Kruskal–Wallis (thay ANOVA), Kolmogorov–Smirnov.

---

## 2.3. Hồi qui tuyến tính

### 2.3.1. Mô hình hồi quy tuyến tính đơn

$$Y_i=\beta_0+\beta_1X_i+\varepsilon_i,\qquad \varepsilon_i\overset{iid}{\sim}\mathcal N(0,\sigma^2)$$

- $\beta_0$: hệ số chặn (intercept) – giá trị kỳ vọng của $Y$ khi $X=0$.
- $\beta_1$: hệ số góc (slope) – $Y$ thay đổi trung bình $\beta_1$ đơn vị khi $X$ tăng 1 đơn vị.
- $\varepsilon$: sai số ngẫu nhiên.

### 2.3.2. Phương pháp bình phương tối thiểu (OLS)

Cực tiểu tổng bình phương phần dư (SSE / RSS):
$$\min_{\beta_0,\beta_1}\ \sum_{i=1}^n\big(y_i-\beta_0-\beta_1x_i\big)^2$$

Nghiệm:
$$\boxed{\hat\beta_1=\frac{\sum(x_i-\bar x)(y_i-\bar y)}{\sum(x_i-\bar x)^2}=\frac{S_{xy}}{S_{xx}}=r\frac{s_y}{s_x},\qquad \hat\beta_0=\bar y-\hat\beta_1\bar x}$$

![Hồi quy tuyến tính và phần dư](../images/s_linear_regression.png)

**Tính chất của nghiệm OLS:**
- Đường hồi quy luôn đi qua điểm $(\bar x,\bar y)$.
- $\sum e_i=0$ và $\sum x_ie_i=0$ (phần dư $e_i=y_i-\hat y_i$).
- Dấu của $\hat\beta_1$ cùng dấu với hệ số tương quan $r$.
- **Định lý Gauss–Markov:** dưới các giả định (tuyến tính, $E[\varepsilon]=0$, phương sai đồng nhất, không tự tương quan), OLS là **BLUE** – ước lượng tuyến tính không chệch tốt nhất.
- Nếu $\varepsilon$ ~ Gauss thì **OLS ≡ MLE**.

> **Ví dụ.** $x=(1,2,3,4,5)$, $y=(2,4,5,4,5)$. $\bar x=3,\ \bar y=4$.
> $S_{xy}=(-2)(-2)+(-1)(0)+0+(1)(0)+(2)(1)=6$; $S_{xx}=10$ ⇒ $\hat\beta_1=0.6$, $\hat\beta_0=4-1.8=2.2$.
> $\hat y=2.2+0.6x$; dự đoán tại $x=6$: $\hat y=5.8$.

### 2.3.3. Đánh giá mô hình

**Phân rã tổng bình phương:**
$$\underbrace{\sum(y_i-\bar y)^2}_{SST}=\underbrace{\sum(\hat y_i-\bar y)^2}_{SSR\ (\text{giải thích được})}+\underbrace{\sum(y_i-\hat y_i)^2}_{SSE\ (\text{phần dư})}$$

![R² decomposition](../images/s_r2.png)

| Chỉ số | Công thức | Ý nghĩa |
|---|---|---|
| **Hệ số xác định** $R^2$ | $\dfrac{SSR}{SST}=1-\dfrac{SSE}{SST}$ | Tỉ lệ biến thiên của $Y$ được giải thích bởi mô hình, $0\le R^2\le1$ |
| Quan hệ với $r$ | $R^2=r^2$ (hồi quy đơn) | |
| $R^2$ hiệu chỉnh | $1-\dfrac{SSE/(n-p-1)}{SST/(n-1)}$ | Phạt thêm biến; dùng so sánh mô hình có số biến khác nhau |
| Ước lượng $\sigma^2$ | $\hat\sigma^2=MSE=\dfrac{SSE}{n-2}$ (đơn) / $\dfrac{SSE}{n-p-1}$ | |
| RMSE, MAE | $\sqrt{\frac1n\sum e_i^2}$, $\frac1n\sum\lvert e_i\rvert$ | |

⚠️ $R^2$ luôn **không giảm** khi thêm biến (kể cả biến vô nghĩa) ⇒ dùng $R^2$ hiệu chỉnh, AIC, BIC hoặc cross-validation.

### 2.3.4. Suy diễn trên hệ số hồi quy

- $SE(\hat\beta_1)=\dfrac{\hat\sigma}{\sqrt{S_{xx}}}$.
- Kiểm định $H_0:\beta_1=0$ (X không có ảnh hưởng tuyến tính): $t=\dfrac{\hat\beta_1}{SE(\hat\beta_1)}\sim t(n-2)$.
- KTC cho $\beta_1$: $\hat\beta_1\pm t_{\alpha/2,n-2}\,SE(\hat\beta_1)$.
- **F-test** ý nghĩa toàn mô hình: $F=\dfrac{SSR/p}{SSE/(n-p-1)}\sim F(p,n-p-1)$. Với hồi quy đơn $F=t^2$.
- **Khoảng dự báo** (cho một giá trị $y$ mới) **rộng hơn** khoảng tin cậy cho giá trị trung bình $E[Y\mid x_0]$, và cả hai rộng nhất khi $x_0$ xa $\bar x$.

### 2.3.5. Hồi quy tuyến tính bội (Multiple linear regression)

$$\mathbf y=X\boldsymbol\beta+\boldsymbol\varepsilon,\quad X\in\mathbb R^{n\times(p+1)}\ (\text{cột đầu toàn 1})$$

**Phương trình chuẩn (normal equation):**
$$\boxed{\hat{\boldsymbol\beta}=(X^\top X)^{-1}X^\top\mathbf y}$$

- $\hat{\mathbf y}=H\mathbf y$ với $H=X(X^\top X)^{-1}X^\top$ (ma trận "hat" – phép chiếu).
- $\mathrm{Cov}(\hat{\boldsymbol\beta})=\sigma^2(X^\top X)^{-1}$.
- Diễn giải $\beta_j$: thay đổi trung bình của $Y$ khi $X_j$ tăng 1 đơn vị, **giữ nguyên các biến khác**.
- Biến định tính dùng **biến giả (dummy)**: $k$ nhóm → $k-1$ biến giả (tránh "bẫy biến giả").
- Hồi quy đa thức ($y=\beta_0+\beta_1x+\beta_2x^2+\dots$) vẫn là **tuyến tính theo tham số**.
- Khi $X^\top X$ suy biến/gần suy biến (đa cộng tuyến hoặc $p>n$): dùng **Ridge** $\hat\beta=(X^\top X+\lambda I)^{-1}X^\top y$ hoặc **Lasso** (xem [Chương 4](04_Machine_Learning.md#428-chính-quy-hóa-regularization)).

### 2.3.6. Các giả định (LINE) và chẩn đoán

| Giả định | Nội dung | Cách kiểm tra | Hậu quả khi vi phạm |
|---|---|---|---|
| **L**inearity | Quan hệ tuyến tính | Residual plot không có hình dạng cong | Mô hình chệch |
| **I**ndependence | Sai số độc lập | Durbin–Watson (chuỗi thời gian) | SE sai |
| **N**ormality | $\varepsilon$ chuẩn | Q-Q plot, Shapiro–Wilk | Suy diễn (t, F) sai khi $n$ nhỏ |
| **E**qual variance (homoscedasticity) | $\mathrm{Var}(\varepsilon)$ không đổi | Residual plot không có hình "phễu" | SE sai (heteroscedasticity) |
| Không đa cộng tuyến | Các $X_j$ không tương quan mạnh | **VIF** $=1/(1-R_j^2)$ > 10 là đáng lo | Hệ số không ổn định, SE lớn |

Ngoài ra: **điểm ngoại lai** (outlier – phần dư lớn), **điểm đòn bẩy cao** (leverage – $x$ xa $\bar x$), **điểm ảnh hưởng** (Cook's distance lớn).

⚠️ **Tương quan không phải nhân quả**; không nên ngoại suy ra ngoài miền dữ liệu.

---

## 2.4. Bảng tóm tắt

| Mục tiêu | Công cụ |
|---|---|
| Ước lượng $\mu$ | $\bar X$; KTC $\bar x\pm z\sigma/\sqrt n$ hoặc $\bar x\pm t\,s/\sqrt n$ |
| Ước lượng $\sigma^2$ | $S^2$ (chia $n-1$); KTC dùng $\chi^2$ |
| Ước lượng $p$ | $\hat p$; KTC $\hat p\pm z\sqrt{\hat p(1-\hat p)/n}$ |
| So sánh 2 trung bình | t-test hai mẫu / t cặp |
| So sánh ≥3 trung bình | ANOVA (F) |
| Biến định tính | $\chi^2$ |
| Quan hệ tuyến tính | Hồi quy OLS, $R^2$, t-test cho $\beta$ |

---

## 2.5. Câu hỏi trắc nghiệm ôn tập

**Câu 1.** Ước lượng nào của $\sigma^2$ là không chệch?
A. $\frac1n\sum(X_i-\bar X)^2$ B. $\frac{1}{n-1}\sum(X_i-\bar X)^2$ C. $\frac{1}{n+1}\sum(X_i-\bar X)^2$ D. $\sum(X_i-\bar X)^2$

**Câu 2.** MSE của một ước lượng bằng:
A. Bias + Var B. Bias² + Var C. Bias × Var D. Var − Bias²

**Câu 3.** Muốn giảm độ rộng KTC xuống còn một nửa (giữ nguyên độ tin cậy), cần tăng cỡ mẫu lên:
A. 2 lần B. 4 lần C. $\sqrt2$ lần D. 8 lần

**Câu 4.** Sai lầm loại I là:
A. Không bác bỏ $H_0$ khi $H_0$ sai B. Bác bỏ $H_0$ khi $H_0$ đúng C. Bác bỏ $H_0$ khi $H_0$ sai D. Chấp nhận $H_1$ khi $H_1$ đúng

**Câu 5.** p-value = 0.03, $\alpha=0.05$. Kết luận:
A. Bác bỏ $H_0$ B. Chấp nhận $H_0$ C. $H_0$ đúng với xác suất 3% D. Không kết luận được

**Câu 6.** Lực kiểm định (power) bằng:
A. $\alpha$ B. $1-\alpha$ C. $\beta$ D. $1-\beta$

**Câu 7.** KTC 95% cho $\mu$ là [12; 18]. Kiểm định hai phía $H_0:\mu=20$ với $\alpha=0.05$ sẽ:
A. Bác bỏ $H_0$ B. Không bác bỏ C. Cần thêm dữ liệu D. Bác bỏ $H_1$

**Câu 8.** Trong hồi quy đơn, $r=-0.8$. Phát biểu đúng:
A. $R^2=0.8$ B. $R^2=0.64$, hệ số góc âm C. $R^2=-0.64$ D. Hệ số góc dương

**Câu 9.** Nghiệm OLS của hồi quy bội là:
A. $(X^\top X)^{-1}X^\top y$ B. $X^\top y$ C. $(XX^\top)^{-1}y$ D. $X^{-1}y$

**Câu 10.** Kiểm định so sánh điểm trước và sau khóa học trên cùng 20 sinh viên nên dùng:
A. t-test hai mẫu độc lập B. t-test cặp C. $\chi^2$ độc lập D. F-test

**Câu 11.** Đường hồi quy OLS (có hệ số chặn) luôn đi qua:
A. Gốc tọa độ B. $(\bar x,\bar y)$ C. Điểm dữ liệu đầu tiên D. $(0,\bar y)$

**Câu 12.** Kiểm định $\chi^2$ độc lập cho bảng 3×4 có bậc tự do:
A. 12 B. 7 C. 6 D. 11

<details>
<summary><b>👉 Đáp án</b></summary>

1. B · 2. B · 3. B (độ rộng ∝ $1/\sqrt n$) · 4. B · 5. A · 6. D · 7. A (20 nằm ngoài KTC) · 8. B · 9. A · 10. B · 11. B · 12. C ($(3-1)(4-1)=6$)

</details>

---
⬅️ [Chương 1 – Xác suất](01_Xac_Suat.md) · 🏠 [Mục lục](../README.md) · ➡️ [Chương 3 – Nhận dạng mẫu](03_Nhan_Dang_Mau.md)
