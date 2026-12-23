# Chương 1. XÁC SUẤT

> **Phạm vi đề thi:** (1) Xác suất có điều kiện và độc lập · (2) Biến ngẫu nhiên rời rạc · (3) Biến ngẫu nhiên liên tục · (4) Xác suất hợp (joint probability) của hai biến ngẫu nhiên.
>
> ⬅️ [Về mục lục](../README.md) · ➡️ [Chương 2 – Thống kê](02_Thong_Ke.md)

---

## Mục lục chương

- [1.0. Kiến thức nền tảng](#10-kiến-thức-nền-tảng)
- [1.1. Xác suất có điều kiện và độc lập](#11-xác-suất-có-điều-kiện-và-độc-lập)
- [1.2. Biến ngẫu nhiên rời rạc](#12-biến-ngẫu-nhiên-rời-rạc)
- [1.3. Biến ngẫu nhiên liên tục](#13-biến-ngẫu-nhiên-liên-tục)
- [1.4. Xác suất hợp của hai biến ngẫu nhiên](#14-xác-suất-hợp-joint-probability-của-hai-biến-ngẫu-nhiên)
- [1.5. Bảng tóm tắt công thức](#15-bảng-tóm-tắt-công-thức)
- [1.6. Câu hỏi trắc nghiệm ôn tập](#16-câu-hỏi-trắc-nghiệm-ôn-tập)

---

## 1.0. Kiến thức nền tảng

### 1.0.1. Các khái niệm cơ bản

| Khái niệm | Định nghĩa | Ví dụ (tung 1 xúc xắc) |
|---|---|---|
| **Phép thử** (experiment) | Hành động có kết quả không biết trước | Tung xúc xắc |
| **Không gian mẫu** $\Omega$ | Tập tất cả kết quả có thể | $\Omega=\{1,2,3,4,5,6\}$ |
| **Biến cố** (event) $A$ | Tập con của $\Omega$ | $A$ = "ra số chẵn" $=\{2,4,6\}$ |
| Biến cố chắc chắn | $\Omega$ | "ra số ≤ 6" |
| Biến cố không thể | $\varnothing$ | "ra số 7" |
| Biến cố đối $\bar A$ (hay $A^c$) | $\Omega\setminus A$ | "ra số lẻ" |
| Hợp $A\cup B$ | $A$ **hoặc** $B$ xảy ra | |
| Giao $A\cap B$ (hay $AB$) | $A$ **và** $B$ cùng xảy ra | |
| **Xung khắc** (mutually exclusive / disjoint) | $A\cap B=\varnothing$ | "ra 1" và "ra 2" |

### 1.0.2. Tiên đề Kolmogorov

1. $P(A)\ge 0$ với mọi biến cố $A$.
2. $P(\Omega)=1$.
3. Nếu $A_1, A_2,\dots$ đôi một xung khắc thì $P\left(\bigcup_i A_i\right)=\sum_i P(A_i)$.

**Hệ quả quan trọng:**

- $P(\bar A)=1-P(A)$; $P(\varnothing)=0$; $0\le P(A)\le 1$.
- Nếu $A\subseteq B$ thì $P(A)\le P(B)$.
- **Công thức cộng:** $P(A\cup B)=P(A)+P(B)-P(A\cap B)$.
- Ba biến cố: $P(A\cup B\cup C)=P(A)+P(B)+P(C)-P(AB)-P(AC)-P(BC)+P(ABC)$ (nguyên lý bao hàm – loại trừ).

### 1.0.3. Xác suất cổ điển và tổ hợp

Nếu các kết quả đồng khả năng: $P(A)=\dfrac{|A|}{|\Omega|}$.

| Công thức | Ý nghĩa |
|---|---|
| Hoán vị $n!$ | Số cách sắp xếp $n$ phần tử |
| Chỉnh hợp $A_n^k=\dfrac{n!}{(n-k)!}$ | Chọn $k$ từ $n$ **có thứ tự** |
| Tổ hợp $C_n^k=\binom{n}{k}=\dfrac{n!}{k!(n-k)!}$ | Chọn $k$ từ $n$ **không thứ tự** |
| Chỉnh hợp lặp $n^k$ | Chọn $k$ lần, có hoàn lại, có thứ tự |

> **Ví dụ.** Rút 2 lá từ bộ 52 lá. Xác suất cả hai là Át: $\dfrac{C_4^2}{C_{52}^2}=\dfrac{6}{1326}\approx 0.0045$.

---

## 1.1. Xác suất có điều kiện và độc lập

### 1.1.1. Xác suất có điều kiện

**Định nghĩa.** Xác suất của $A$ khi biết $B$ đã xảy ra ($P(B)>0$):

$$P(A\mid B)=\frac{P(A\cap B)}{P(B)}$$

![Venn - xác suất có điều kiện](../images/p_venn.png)

**Trực giác:** biết $B$ đã xảy ra ⇒ "không gian mẫu mới" chỉ còn là $B$; trong đó phần thuộc $A$ là $A\cap B$.

**Tính chất:** $P(\cdot\mid B)$ cũng là một độ đo xác suất, nên:
- $P(\bar A\mid B)=1-P(A\mid B)$
- $P(A\cup C\mid B)=P(A\mid B)+P(C\mid B)-P(A\cap C\mid B)$
- ⚠️ Nói chung $P(A\mid B)\neq P(B\mid A)$ (lỗi "nhầm lẫn điều kiện" – prosecutor's fallacy).

> **Ví dụ.** Tung 2 xúc xắc. $A$="tổng = 8", $B$="xúc xắc 1 ra số chẵn".
> $B$ có 18 kết quả; $A\cap B=\{(2,6),(4,4),(6,2)\}$ ⇒ $P(A\mid B)=\frac{3/36}{18/36}=\frac{1}{6}$.

### 1.1.2. Quy tắc nhân (chain rule)

$$P(A\cap B)=P(A\mid B)P(B)=P(B\mid A)P(A)$$

Tổng quát: 
$$P(A_1A_2\cdots A_n)=P(A_1)\,P(A_2\mid A_1)\,P(A_3\mid A_1A_2)\cdots P(A_n\mid A_1\cdots A_{n-1})$$

> **Ví dụ.** Hộp có 5 bi đỏ, 3 bi xanh. Rút lần lượt 2 bi không hoàn lại. $P(\text{cả 2 đỏ})=\frac{5}{8}\cdot\frac{4}{7}=\frac{5}{14}$.

### 1.1.3. Công thức xác suất toàn phần (Law of Total Probability)

Nếu $\{B_1,\dots,B_n\}$ là một **phân hoạch** (hệ đầy đủ) của $\Omega$ — đôi một xung khắc và hợp lại bằng $\Omega$ — thì:

$$P(A)=\sum_{i=1}^{n}P(A\mid B_i)\,P(B_i)$$

### 1.1.4. Công thức Bayes ⭐

$$\boxed{P(B_i\mid A)=\frac{P(A\mid B_i)\,P(B_i)}{\sum_{j}P(A\mid B_j)\,P(B_j)}}$$

| Thành phần | Tên gọi | Ý nghĩa |
|---|---|---|
| $P(B_i)$ | **Tiên nghiệm** (prior) | Niềm tin trước khi quan sát |
| $P(A\mid B_i)$ | **Hợp lý** (likelihood) | Khả năng quan sát $A$ nếu $B_i$ đúng |
| $P(A)$ | **Bằng chứng** (evidence) | Hằng số chuẩn hóa |
| $P(B_i\mid A)$ | **Hậu nghiệm** (posterior) | Niềm tin sau khi quan sát |

```mermaid
flowchart LR
    S((Bệnh nhân)) -->|"P(D)=0.01"| D[Có bệnh D]
    S -->|"P(¬D)=0.99"| ND[Không bệnh ¬D]
    D -->|"P(+|D)=0.95"| DP["+ : 0.0095"]
    D -->|"P(−|D)=0.05"| DN["− : 0.0005"]
    ND -->|"P(+|¬D)=0.05"| NP["+ : 0.0495"]
    ND -->|"P(−|¬D)=0.95"| NN["− : 0.9405"]
```

> **Ví dụ kinh điển (xét nghiệm y khoa).** Tỉ lệ mắc bệnh 1%. Xét nghiệm có độ nhạy $P(+\mid D)=0.95$, tỉ lệ dương tính giả $P(+\mid\bar D)=0.05$. Một người xét nghiệm dương tính, xác suất thực sự mắc bệnh?
>
> $P(+)=0.95(0.01)+0.05(0.99)=0.0095+0.0495=0.059$
>
> $P(D\mid +)=\dfrac{0.0095}{0.059}\approx \mathbf{0.161}$ — chỉ khoảng 16%! (do prior rất nhỏ — "base rate fallacy").

### 1.1.5. Sự độc lập

**Hai biến cố độc lập** khi và chỉ khi:

$$P(A\cap B)=P(A)\,P(B)\quad\Longleftrightarrow\quad P(A\mid B)=P(A)\ \ (P(B)>0)$$

- Nếu $A, B$ độc lập thì các cặp $(A,\bar B)$, $(\bar A,B)$, $(\bar A,\bar B)$ cũng độc lập.
- ⚠️ **Độc lập ≠ xung khắc.** Nếu $A, B$ xung khắc và $P(A),P(B)>0$ thì $P(A\cap B)=0\neq P(A)P(B)$ ⇒ **không** độc lập (biết $A$ xảy ra thì chắc chắn $B$ không xảy ra).

**Độc lập toàn phần (mutual independence)** của $A_1,\dots,A_n$: với **mọi** tập con chỉ số $S$,
$P\left(\bigcap_{i\in S}A_i\right)=\prod_{i\in S}P(A_i)$.

**Độc lập từng đôi (pairwise)** không suy ra độc lập toàn phần.

> **Phản ví dụ.** Tung 2 đồng xu. $A$="đồng 1 sấp", $B$="đồng 2 sấp", $C$="hai đồng giống nhau". $P(A)=P(B)=P(C)=\tfrac12$, $P(AB)=P(AC)=P(BC)=\tfrac14$ (độc lập từng đôi) nhưng $P(ABC)=\tfrac14\neq\tfrac18$.

**Độc lập có điều kiện:** $A\perp B\mid C \iff P(A\cap B\mid C)=P(A\mid C)P(B\mid C)$.
- Độc lập không kéo theo độc lập có điều kiện và ngược lại. (Đây là nền tảng của **Naive Bayes**: giả định các đặc trưng độc lập có điều kiện khi biết lớp.)

### 1.1.6. Dãy phép thử độc lập

Xác suất "ít nhất một lần thành công" trong $n$ phép thử độc lập, mỗi lần xác suất $p$:
$$P(\text{ít nhất 1})=1-(1-p)^n$$

---

## 1.2. Biến ngẫu nhiên rời rạc

### 1.2.1. Định nghĩa

**Biến ngẫu nhiên (BNN)** $X$ là một hàm $X:\Omega\to\mathbb{R}$. $X$ **rời rạc** nếu tập giá trị đếm được (hữu hạn hoặc vô hạn đếm được).

- **Hàm khối xác suất (PMF):** $p_X(x)=P(X=x)$, với $p_X(x)\ge 0$ và $\sum_x p_X(x)=1$.
- **Hàm phân phối tích lũy (CDF):** $F_X(x)=P(X\le x)=\sum_{t\le x}p_X(t)$ — hàm bậc thang, không giảm, liên tục phải, $F(-\infty)=0$, $F(+\infty)=1$.
- $P(a<X\le b)=F(b)-F(a)$.

### 1.2.2. Kỳ vọng (Expectation)

$$E[X]=\mu=\sum_x x\,p_X(x),\qquad E[g(X)]=\sum_x g(x)\,p_X(x)\ \ \text{(LOTUS)}$$

**Tính chất:**
- $E[aX+b]=aE[X]+b$
- $E[X+Y]=E[X]+E[Y]$ (luôn đúng, **kể cả khi không độc lập**)
- Nếu $X\perp Y$: $E[XY]=E[X]E[Y]$
- Nói chung $E[g(X)]\neq g(E[X])$. (Bất đẳng thức Jensen: $g$ lồi ⇒ $E[g(X)]\ge g(E[X])$.)

### 1.2.3. Phương sai (Variance) và độ lệch chuẩn

$$\mathrm{Var}(X)=\sigma^2=E\big[(X-\mu)^2\big]=E[X^2]-(E[X])^2,\qquad \sigma=\sqrt{\mathrm{Var}(X)}$$

**Tính chất:**
- $\mathrm{Var}(X)\ge 0$; $\mathrm{Var}(c)=0$
- $\mathrm{Var}(aX+b)=a^2\,\mathrm{Var}(X)$ (hằng số $b$ không ảnh hưởng)
- $\mathrm{Var}(X\pm Y)=\mathrm{Var}(X)+\mathrm{Var}(Y)\pm 2\,\mathrm{Cov}(X,Y)$
- Nếu $X\perp Y$: $\mathrm{Var}(X\pm Y)=\mathrm{Var}(X)+\mathrm{Var}(Y)$ (chú ý: **cộng** cả khi trừ!)

**Các đặc trưng khác:** Mốt (mode) – giá trị có xác suất lớn nhất; Trung vị (median) – $m$ sao cho $P(X\le m)\ge\tfrac12$ và $P(X\ge m)\ge \tfrac12$; Moment bậc $k$: $E[X^k]$.

> **Ví dụ.** $X$ có PMF: $P(X=0)=0.2,\ P(X=1)=0.5,\ P(X=2)=0.3$.
> $E[X]=0+0.5+0.6=1.1$; $E[X^2]=0+0.5+1.2=1.7$; $\mathrm{Var}(X)=1.7-1.21=0.49$; $\sigma=0.7$.

### 1.2.4. Các phân phối rời rạc quan trọng

![Các phân phối rời rạc](../images/p_discrete_pmfs.png)

| Phân phối | Mô tả | PMF $P(X=k)$ | $E[X]$ | $\mathrm{Var}(X)$ |
|---|---|---|---|---|
| **Bernoulli** $(p)$ | 1 phép thử, thành công =1 | $p^k(1-p)^{1-k},\ k\in\{0,1\}$ | $p$ | $p(1-p)$ |
| **Nhị thức** $B(n,p)$ | Số lần thành công trong $n$ phép thử Bernoulli độc lập | $\binom{n}{k}p^k(1-p)^{n-k}$ | $np$ | $np(1-p)$ |
| **Hình học** $Geo(p)$ | Số lần thử **đến khi** thành công đầu tiên ($k\ge1$) | $(1-p)^{k-1}p$ | $1/p$ | $(1-p)/p^2$ |
| **Poisson** $(\lambda)$ | Số sự kiện trong một khoảng (thời gian/không gian) | $\dfrac{e^{-\lambda}\lambda^k}{k!}$ | $\lambda$ | $\lambda$ |
| **Đều rời rạc** $\{a..b\}$ | Mỗi giá trị đồng khả năng | $\dfrac{1}{b-a+1}$ | $\dfrac{a+b}{2}$ | $\dfrac{(b-a+1)^2-1}{12}$ |
| **Siêu bội** $H(N,K,n)$ | Rút $n$ **không hoàn lại** từ $N$ phần tử có $K$ "tốt" | $\dfrac{\binom{K}{k}\binom{N-K}{n-k}}{\binom{N}{n}}$ | $n\frac{K}{N}$ | $n\frac{K}{N}\frac{N-K}{N}\frac{N-n}{N-1}$ |
| **Nhị thức âm** $NB(r,p)$ | Số lần thử đến khi đạt $r$ thành công | $\binom{k-1}{r-1}p^r(1-p)^{k-r}$ | $r/p$ | $r(1-p)/p^2$ |
| **Categorical / Đa thức** | Mở rộng Bernoulli/nhị thức cho $K$ loại | $\frac{n!}{k_1!\cdots k_K!}\prod p_i^{k_i}$ | $np_i$ | $np_i(1-p_i)$ |

**Lưu ý quan trọng:**
- **Tính không nhớ (memoryless)** của phân phối hình học: $P(X>m+n\mid X>m)=P(X>n)$. (Là phân phối rời rạc **duy nhất** có tính chất này.)
- **Xấp xỉ Poisson cho nhị thức:** khi $n$ lớn, $p$ nhỏ ($np$ vừa phải), $B(n,p)\approx \text{Poisson}(\lambda=np)$.
- Tổng các Poisson độc lập: $\text{Poisson}(\lambda_1)+\text{Poisson}(\lambda_2)=\text{Poisson}(\lambda_1+\lambda_2)$.
- Tổng $n$ Bernoulli $(p)$ độc lập = $B(n,p)$.

> **Ví dụ nhị thức.** Một bài thi 10 câu trắc nghiệm, mỗi câu 4 đáp án, đoán ngẫu nhiên. Xác suất đúng đúng 3 câu:
> $\binom{10}{3}(0.25)^3(0.75)^7\approx 120\times0.015625\times0.1335\approx 0.250$. $E[X]=2.5$.

> **Ví dụ Poisson.** Trung bình 3 cuộc gọi/phút. $P(X=0)=e^{-3}\approx0.0498$; $P(X\le1)=e^{-3}(1+3)\approx0.199$.

---

## 1.3. Biến ngẫu nhiên liên tục

### 1.3.1. Hàm mật độ (PDF) và CDF

$X$ **liên tục** nếu tồn tại hàm mật độ $f_X(x)\ge0$ sao cho:

$$P(a\le X\le b)=\int_a^b f_X(x)\,dx,\qquad \int_{-\infty}^{\infty}f_X(x)\,dx=1$$

![Diện tích dưới PDF](../images/p_pdf_area.png)

- $F_X(x)=P(X\le x)=\int_{-\infty}^{x}f_X(t)\,dt$ và $f_X(x)=F_X'(x)$.
- ⚠️ $P(X=a)=0$ với mọi $a$ ⇒ $P(a\le X\le b)=P(a<X<b)=P(a\le X<b)$.
- ⚠️ $f_X(x)$ **không phải xác suất** và **có thể lớn hơn 1** (ví dụ Uniform(0, 0.5) có $f=2$).
- **Phân vị (quantile)** mức $q$: $x_q=F^{-1}(q)$; trung vị $=F^{-1}(0.5)$.

**Kỳ vọng và phương sai:**
$$E[X]=\int x f(x)\,dx,\quad E[g(X)]=\int g(x)f(x)\,dx,\quad \mathrm{Var}(X)=E[X^2]-(E[X])^2$$

> **Ví dụ.** $f(x)=2x$ trên $[0,1]$. $E[X]=\int_0^1 2x^2dx=\tfrac23$; $E[X^2]=\int_0^1 2x^3dx=\tfrac12$; $\mathrm{Var}=\tfrac12-\tfrac49=\tfrac1{18}$. $F(x)=x^2$; trung vị $=\sqrt{0.5}\approx0.707$.

### 1.3.2. Các phân phối liên tục quan trọng

![Các phân phối liên tục](../images/p_continuous_pdfs.png)

| Phân phối | PDF $f(x)$ | $E[X]$ | $\mathrm{Var}(X)$ | Ứng dụng |
|---|---|---|---|---|
| **Đều** $U(a,b)$ | $\dfrac{1}{b-a}$, $a\le x\le b$ | $\dfrac{a+b}{2}$ | $\dfrac{(b-a)^2}{12}$ | Khởi tạo ngẫu nhiên, không có thông tin |
| **Mũ** $Exp(\lambda)$ | $\lambda e^{-\lambda x}$, $x\ge0$ | $\dfrac{1}{\lambda}$ | $\dfrac{1}{\lambda^2}$ | Thời gian chờ giữa các sự kiện Poisson |
| **Chuẩn** $\mathcal N(\mu,\sigma^2)$ | $\dfrac{1}{\sigma\sqrt{2\pi}}e^{-\frac{(x-\mu)^2}{2\sigma^2}}$ | $\mu$ | $\sigma^2$ | Sai số đo, CLT |
| **Gamma** $(\alpha,\beta)$ | $\dfrac{\beta^\alpha}{\Gamma(\alpha)}x^{\alpha-1}e^{-\beta x}$ | $\dfrac{\alpha}{\beta}$ | $\dfrac{\alpha}{\beta^2}$ | Tổng các biến mũ; prior |
| **Beta** $(\alpha,\beta)$ | $\dfrac{x^{\alpha-1}(1-x)^{\beta-1}}{B(\alpha,\beta)}$, $0\le x\le 1$ | $\dfrac{\alpha}{\alpha+\beta}$ | $\dfrac{\alpha\beta}{(\alpha+\beta)^2(\alpha+\beta+1)}$ | Prior cho xác suất $p$ |
| **Laplace** $(\mu,b)$ | $\frac{1}{2b}e^{-\lvert x-\mu\rvert/b}$ | $\mu$ | $2b^2$ | Liên quan L1 |

- **Mũ** có CDF $F(x)=1-e^{-\lambda x}$, $P(X>x)=e^{-\lambda x}$, và **không nhớ**: $P(X>s+t\mid X>s)=P(X>t)$ — là phân phối liên tục **duy nhất** có tính chất này.
- Các phân phối $\chi^2$, Student $t$, Fisher $F$ được trình bày ở [Chương 2](02_Thong_Ke.md).

### 1.3.3. Phân phối chuẩn ⭐

- Đối xứng quanh $\mu$; mean = median = mode $=\mu$.
- **Chuẩn hóa:** nếu $X\sim\mathcal N(\mu,\sigma^2)$ thì $Z=\dfrac{X-\mu}{\sigma}\sim\mathcal N(0,1)$. Ký hiệu CDF chuẩn tắc là $\Phi(z)$, $\Phi(-z)=1-\Phi(z)$.
- Biến đổi tuyến tính: $aX+b\sim\mathcal N(a\mu+b,\ a^2\sigma^2)$.
- Tổng các chuẩn độc lập: $X+Y\sim\mathcal N(\mu_X+\mu_Y,\ \sigma_X^2+\sigma_Y^2)$.

![Quy tắc 68-95-99.7](../images/p_normal_rule.png)

| Giá trị quan trọng | |
|---|---|
| $\Phi(1)\approx0.8413$, $\Phi(1.645)\approx0.95$ | $z_{0.05}=1.645$ |
| $\Phi(1.96)\approx0.975$ | $z_{0.025}=1.96$ |
| $\Phi(2.576)\approx0.995$ | $z_{0.005}=2.576$ |

> **Ví dụ.** Điểm thi $X\sim\mathcal N(70, 10^2)$. $P(X>85)=P(Z>1.5)=1-\Phi(1.5)\approx1-0.9332=0.0668$.

### 1.3.4. Hàm của biến ngẫu nhiên

Nếu $Y=g(X)$ với $g$ đơn điệu, khả vi:
$$f_Y(y)=f_X\big(g^{-1}(y)\big)\left|\frac{d\,g^{-1}(y)}{dy}\right|$$

> **Ví dụ.** $X\sim U(0,1)$, $Y=-\frac{1}{\lambda}\ln X$ ⇒ $Y\sim Exp(\lambda)$ (phương pháp biến đổi ngược – inverse transform sampling).

### 1.3.5. Các bất đẳng thức hữu ích

- **Markov:** $X\ge0$: $P(X\ge a)\le \dfrac{E[X]}{a}$.
- **Chebyshev:** $P(|X-\mu|\ge k\sigma)\le \dfrac{1}{k^2}$.

---

## 1.4. Xác suất hợp (Joint probability) của hai biến ngẫu nhiên

### 1.4.1. Trường hợp rời rạc

**PMF hợp:** $p_{X,Y}(x,y)=P(X=x, Y=y)$, $\sum_x\sum_y p(x,y)=1$.

**Phân phối biên (marginal) – "quy tắc tổng":**
$$p_X(x)=\sum_y p_{X,Y}(x,y),\qquad p_Y(y)=\sum_x p_{X,Y}(x,y)$$

**Phân phối có điều kiện:**
$$p_{X\mid Y}(x\mid y)=\frac{p_{X,Y}(x,y)}{p_Y(y)}$$

![Bảng xác suất hợp](../images/p_joint_table.png)

> **Ví dụ từ bảng trên:**
> - $P(X=1)=0.2+0.4=0.6$; $P(Y=1)=0.3+0.4=0.7$.
> - $P(X=1\mid Y=1)=\dfrac{0.4}{0.7}\approx0.571$.
> - Độc lập? $P(X=0,Y=0)=0.10$ còn $P(X=0)P(Y=0)=0.4\times0.3=0.12$ ⇒ **không độc lập**.
> - $E[X]=0.6$, $E[Y]=0.7$, $E[XY]=1\cdot1\cdot0.4=0.4$ ⇒ $\mathrm{Cov}(X,Y)=0.4-0.42=-0.02$.

### 1.4.2. Trường hợp liên tục

**PDF hợp** $f_{X,Y}(x,y)\ge0$: $P\big((X,Y)\in A\big)=\iint_A f_{X,Y}(x,y)\,dx\,dy$, $\iint f=1$.

- CDF hợp: $F(x,y)=P(X\le x,Y\le y)$, $f(x,y)=\dfrac{\partial^2F}{\partial x\,\partial y}$.
- **Biên:** $f_X(x)=\int f_{X,Y}(x,y)\,dy$, $f_Y(y)=\int f_{X,Y}(x,y)\,dx$.
- **Có điều kiện:** $f_{X\mid Y}(x\mid y)=\dfrac{f_{X,Y}(x,y)}{f_Y(y)}$.

![Phân phối Gauss hai chiều và các biên](../images/p_joint_gaussian.png)

> **Ví dụ.** $f(x,y)=x+y$ trên $[0,1]^2$. Kiểm tra: $\iint (x+y)=\tfrac12+\tfrac12=1$ ✓.
> $f_X(x)=\int_0^1(x+y)dy=x+\tfrac12$. $P(X\le\tfrac12,Y\le\tfrac12)=\int_0^{1/2}\int_0^{1/2}(x+y)dydx=\tfrac18$.
> Độc lập? $f_X(x)f_Y(y)=(x+\tfrac12)(y+\tfrac12)\neq x+y$ ⇒ không độc lập.

### 1.4.3. Các quy tắc cốt lõi (dùng xuyên suốt ML)

| Quy tắc | Công thức |
|---|---|
| Quy tắc tổng (sum rule / marginalization) | $p(x)=\sum_y p(x,y)$ hoặc $\int p(x,y)dy$ |
| Quy tắc tích (product rule) | $p(x,y)=p(y\mid x)p(x)=p(x\mid y)p(y)$ |
| Định lý Bayes | $p(y\mid x)=\dfrac{p(x\mid y)p(y)}{\sum_{y'}p(x\mid y')p(y')}$ |
| Toàn phần cho kỳ vọng | $E[X]=E\big[E[X\mid Y]\big]$ |
| Toàn phần cho phương sai | $\mathrm{Var}(X)=E[\mathrm{Var}(X\mid Y)]+\mathrm{Var}(E[X\mid Y])$ |

### 1.4.4. Độc lập của hai biến ngẫu nhiên

$$X\perp Y \iff p_{X,Y}(x,y)=p_X(x)\,p_Y(y)\ \ \forall x,y\quad(\text{hoặc } f_{X,Y}=f_Xf_Y)$$

Tương đương: $p(x\mid y)=p(x)$. **Mẹo:** nếu miền xác định không phải hình chữ nhật (ví dụ $0<x<y<1$) thì chắc chắn **không** độc lập.

### 1.4.5. Hiệp phương sai và hệ số tương quan

$$\mathrm{Cov}(X,Y)=E\big[(X-\mu_X)(Y-\mu_Y)\big]=E[XY]-E[X]E[Y]$$

$$\rho_{XY}=\mathrm{Corr}(X,Y)=\frac{\mathrm{Cov}(X,Y)}{\sigma_X\sigma_Y}\in[-1,1]$$

![Hệ số tương quan](../images/p_correlation.png)

**Tính chất:**
- $\mathrm{Cov}(X,X)=\mathrm{Var}(X)$; $\mathrm{Cov}(X,Y)=\mathrm{Cov}(Y,X)$.
- $\mathrm{Cov}(aX+b,cY+d)=ac\,\mathrm{Cov}(X,Y)$; $\rho$ không đổi khi đổi đơn vị (chỉ đổi dấu nếu $ac<0$).
- $|\rho|=1 \iff Y=aX+b$ (quan hệ tuyến tính hoàn hảo).
- **Độc lập ⇒ $\mathrm{Cov}=0$ (không tương quan). Chiều ngược lại SAI.**
  Phản ví dụ: $X\sim U(-1,1)$, $Y=X^2$: $\mathrm{Cov}(X,Y)=E[X^3]-0=0$ nhưng $Y$ phụ thuộc hoàn toàn vào $X$.
- Ngoại lệ: với **Gauss hợp (jointly Gaussian)**, không tương quan ⇔ độc lập.
- $\rho$ chỉ đo quan hệ **tuyến tính**.

### 1.4.6. Vector ngẫu nhiên và phân phối Gauss nhiều chiều

Vector $\mathbf{x}\in\mathbb{R}^d$ với vector kỳ vọng $\boldsymbol\mu$ và **ma trận hiệp phương sai** $\Sigma$ ($\Sigma_{ij}=\mathrm{Cov}(x_i,x_j)$, đối xứng, nửa xác định dương):

$$\mathcal N(\mathbf x\mid\boldsymbol\mu,\Sigma)=\frac{1}{(2\pi)^{d/2}|\Sigma|^{1/2}}\exp\!\left(-\tfrac12(\mathbf x-\boldsymbol\mu)^\top\Sigma^{-1}(\mathbf x-\boldsymbol\mu)\right)$$

- $(\mathbf x-\boldsymbol\mu)^\top\Sigma^{-1}(\mathbf x-\boldsymbol\mu)$ là **khoảng cách Mahalanobis** bình phương; các đường đồng mức là các ellipse.
- Biên và điều kiện của Gauss hợp vẫn là Gauss.
- Hai chiều: $\Sigma=\begin{pmatrix}\sigma_1^2&\rho\sigma_1\sigma_2\\ \rho\sigma_1\sigma_2&\sigma_2^2\end{pmatrix}$; $E[X_1\mid X_2=x_2]=\mu_1+\rho\frac{\sigma_1}{\sigma_2}(x_2-\mu_2)$.
- $\mathrm{Cov}(A\mathbf x+\mathbf b)=A\Sigma A^\top$.

### 1.4.7. Tổng của hai biến ngẫu nhiên độc lập (tích chập)

$$p_{Z}(z)=\sum_x p_X(x)\,p_Y(z-x),\qquad f_Z(z)=\int f_X(x)\,f_Y(z-x)\,dx\quad(Z=X+Y)$$

> **Ví dụ.** Tổng 2 xúc xắc: $P(Z=7)=6/36=1/6$ (giá trị có xác suất lớn nhất).

---

## 1.5. Bảng tóm tắt công thức

| Chủ đề | Công thức cần nhớ |
|---|---|
| Điều kiện | $P(A\mid B)=P(AB)/P(B)$ |
| Toàn phần | $P(A)=\sum_i P(A\mid B_i)P(B_i)$ |
| Bayes | $P(B\mid A)=P(A\mid B)P(B)/P(A)$ |
| Độc lập | $P(AB)=P(A)P(B)$ |
| Kỳ vọng | $E[aX+bY+c]=aE[X]+bE[Y]+c$ |
| Phương sai | $\mathrm{Var}(X)=E[X^2]-E[X]^2$, $\mathrm{Var}(aX+b)=a^2\mathrm{Var}(X)$ |
| Hiệp phương sai | $\mathrm{Cov}=E[XY]-E[X]E[Y]$; $\rho=\mathrm{Cov}/(\sigma_X\sigma_Y)$ |
| Biên | $p(x)=\sum_y p(x,y)$ |
| Chuẩn hóa | $Z=(X-\mu)/\sigma$ |

---

## 1.6. Câu hỏi trắc nghiệm ôn tập

**Câu 1.** Cho $P(A)=0.5$, $P(B)=0.4$, $P(A\cup B)=0.7$. $P(A\mid B)$ bằng:
A. 0.2 B. 0.4 C. 0.5 D. 0.8

**Câu 2.** Hai biến cố $A, B$ xung khắc với $P(A)=0.3$, $P(B)=0.4$. Phát biểu nào đúng?
A. $A$, $B$ độc lập B. $P(A\cap B)=0.12$ C. $A$, $B$ không độc lập D. $P(A\cup B)=0.58$

**Câu 3.** $X\sim B(20, 0.3)$. $\mathrm{Var}(X)$ bằng:
A. 6 B. 4.2 C. 0.21 D. 14

**Câu 4.** $X\sim\text{Poisson}(4)$. Phát biểu đúng:
A. $E[X]=4,\mathrm{Var}(X)=16$ B. $E[X]=\mathrm{Var}(X)=4$ C. $E[X]=2$ D. $\mathrm{Var}(X)=2$

**Câu 5.** Với BNN liên tục $X$, phát biểu nào **sai**?
A. $P(X=2)=0$ B. $f(x)$ có thể > 1 C. $F(x)$ không giảm D. $f(x)=P(X=x)$

**Câu 6.** $\mathrm{Var}(3X-2)$ bằng:
A. $3\mathrm{Var}(X)-2$ B. $9\mathrm{Var}(X)$ C. $9\mathrm{Var}(X)-2$ D. $3\mathrm{Var}(X)$

**Câu 7.** $X, Y$ độc lập, $\mathrm{Var}(X)=2$, $\mathrm{Var}(Y)=3$. $\mathrm{Var}(X-Y)=$
A. $-1$ B. 1 C. 5 D. 6

**Câu 8.** $\mathrm{Cov}(X,Y)=0$ suy ra:
A. $X,Y$ độc lập B. $X,Y$ không tương quan tuyến tính C. $Y$ là hằng D. $E[XY]=0$

**Câu 9.** Thời gian chờ $T\sim Exp(\lambda=0.5)$ (phút). $E[T]$ và $P(T>2)$ lần lượt là:
A. 0.5 ; $e^{-1}$ B. 2 ; $e^{-1}$ C. 2 ; $e^{-4}$ D. 0.5 ; $e^{-4}$

**Câu 10.** Tỉ lệ mắc bệnh 2%, xét nghiệm độ nhạy 90%, dương tính giả 10%. $P(\text{bệnh}\mid +)\approx$
A. 0.90 B. 0.155 C. 0.018 D. 0.50

**Câu 11.** Cho $f(x)=cx^2$ trên $[0,3]$. Giá trị $c$:
A. 1/3 B. 1/9 C. 1/27 D. 1/6

**Câu 12.** Từ bảng hợp $p(0,0)=0.1, p(0,1)=0.3, p(1,0)=0.2, p(1,1)=0.4$, $P(Y=0\mid X=1)=$
A. 0.2 B. 1/3 C. 0.3 D. 2/3

<details>
<summary><b>👉 Đáp án & lời giải</b></summary>

1. **C.** $P(AB)=0.5+0.4-0.7=0.2$; $P(A\mid B)=0.2/0.4=0.5$.
2. **C.** Xung khắc ⇒ $P(AB)=0\ne0.12$ ⇒ không độc lập; $P(A\cup B)=0.7$.
3. **B.** $np(1-p)=20(0.3)(0.7)=4.2$.
4. **B.**
5. **D.**
6. **B.**
7. **C.** $2+3=5$.
8. **B.**
9. **B.** $E=1/\lambda=2$; $P(T>2)=e^{-0.5\cdot2}=e^{-1}$.
10. **B.** $\frac{0.9(0.02)}{0.9(0.02)+0.1(0.98)}=\frac{0.018}{0.116}\approx0.155$.
11. **B.** $c\cdot 27/3=9c=1$.
12. **B.** $P(X=1)=0.6$; $0.2/0.6=1/3$.

</details>

---
⬅️ [Về mục lục](../README.md) · ➡️ [Chương 2 – Thống kê](02_Thong_Ke.md)
