# Chương 5. DEEP LEARNING

> **Phạm vi đề thi:** (1) Neural Networks · (2) Convolutional Neural Networks · (3) Sequence Models.
> **Bổ sung thực hành:** Normalization & Loss hiện đại · Transfer Learning 2 giai đoạn · Tokenization, KV Cache, LoRA · Kinh nghiệm train, debug lỗi NaN/không hội tụ & tối ưu GPU VRAM.
>
> ⬅️ [Chương 4 – Machine Learning](04_Machine_Learning.md) · 🏠 [Mục lục](../README.md)

---

## Mục lục chương

- [5.1. Mạng nơ-ron (Neural Networks)](#51-mạng-nơ-ron-neural-networks)
- [5.2. Mạng nơ-ron tích chập (CNN)](#52-mạng-nơ-ron-tích-chập-convolutional-neural-networks)
- [5.3. Mô hình chuỗi (Sequence Models)](#53-mô-hình-chuỗi-sequence-models)
- [5.4. Kinh nghiệm thực hành, Debug & Tối ưu khi huấn luyện Deep Learning](#54-kinh-nghiệm-thực-hành-debug--tối-ưu-khi-huấn-luyện-deep-learning)
- [5.5. Bảng tóm tắt công thức](#55-bảng-tóm-tắt-công-thức)
- [5.6. Câu hỏi trắc nghiệm ôn tập](#56-câu-hỏi-trắc-nghiệm-ôn-tập)

---

## 5.1. Mạng nơ-ron (Neural Networks)

### 5.1.1. Nơ-ron nhân tạo và Perceptron

$$z=\mathbf w^\top\mathbf x+b=\sum_{i}w_ix_i+b,\qquad a=f(z)$$

![Nơ-ron nhân tạo](../images/dl_neuron.png)

- $\mathbf w$: trọng số, $b$: độ lệch (bias), $f$: **hàm kích hoạt**.
- Perceptron (Rosenblatt, 1958) dùng hàm bậc thang ⇒ bộ phân lớp tuyến tính; **không giải được XOR** (Minsky & Papert, 1969) ⇒ cần nhiều lớp (MLP) để tạo biên phi tuyến.

### 5.1.2. Mạng nhiều lớp (MLP / Feedforward Neural Network)

![MLP](../images/dl_mlp.png)

Lan truyền xuôi (forward propagation) với lớp $l=1..L$:
$$\mathbf z^{[l]}=W^{[l]}\mathbf a^{[l-1]}+\mathbf b^{[l]},\qquad\mathbf a^{[l]}=f^{[l]}(\mathbf z^{[l]}),\qquad\mathbf a^{[0]}=\mathbf x$$

- $W^{[l]}$ có kích thước $(n_l\times n_{l-1})$, $\mathbf b^{[l]}$ có kích thước $(n_l\times 1)$.
- **Số tham số** lớp fully-connected: $n_{l-1}\times n_l+n_l$.
  > Ví dụ: mạng 784–128–10: $(784\cdot128+128)+(128\cdot10+10)=100{,}480+1{,}290=101{,}770$ tham số.
- **Nếu không có hàm kích hoạt phi tuyến**, nhiều lớp tuyến tính chồng lên nhau tương đương **một lớp tuyến tính** ($W_2(W_1\mathbf x+\mathbf b_1)+\mathbf b_2 = W'\mathbf x+\mathbf b'$) ⇒ hàm kích hoạt phi tuyến là bắt buộc.
- **Định lý xấp xỉ vạn năng (Universal Approximation Theorem):** mạng 1 lớp ẩn với đủ nơ-ron và hàm kích hoạt phi tuyến (không phải đa thức) có thể xấp xỉ bất kỳ hàm liên tục nào trên miền compact với độ chính xác tùy ý. *Thực tế:* mạng **sâu** (nhiều lớp) biểu diễn hàm phức tạp hiệu quả hơn theo cấp số mũ so với mạng **rộng** 1 lớp.

### 5.1.3. Hàm kích hoạt (Activation functions) ⭐

![Hàm kích hoạt](../images/dl_activations.png)

| Hàm | Công thức | Miền giá trị | Đạo hàm | Ưu / nhược & Thực hành |
|---|---|---|---|---|
| **Sigmoid** | $\sigma(z)=\frac{1}{1+e^{-z}}$ | (0, 1) | $\sigma(1-\sigma)$, **max = 0.25** | Chỉ dùng cho **lớp ra nhị phân / đa nhãn** hoặc cổng (LSTM/GRU). Tránh dùng ở lớp ẩn vì bão hòa ⇒ **vanishing gradient**, không tâm 0 |
| **Tanh** | $\frac{e^z-e^{-z}}{e^z+e^{-z}}=2\sigma(2z)-1$ | (−1, 1) | $1-\tanh^2$, max = 1 | Tâm 0 (tốt hơn sigmoid), nhưng vẫn bão hòa ở hai đầu; dùng trong RNN/LSTM |
| **ReLU** | $\max(0,z)$ | [0, ∞) | 0 ($z<0$) hoặc 1 ($z>0$) | Mặc định cho MLP/CNN: nhanh, giảm vanishing, kích hoạt thưa. Nhược: **"dying ReLU"** (nếu LR quá lớn đẩy $z<0$ mãi thì nơ-ron chết vĩnh viễn) |
| **Leaky ReLU** | $\max(\alpha z,z)$, $\alpha\approx0.01$ | $\mathbb R$ | $\alpha$ hoặc 1 | Khắc phục dying ReLU; **PReLU** học $\alpha$ như tham số |
| **ELU** | $z$ nếu $z>0$; $\alpha(e^z-1)$ | $(-\alpha, \infty)$ | $1$ hoặc $\alpha e^z$ | Trơn, trung bình đầu ra gần 0; tính $e^z$ chậm hơn ReLU |
| **GELU / SiLU (Swish)** | $z\Phi(z)$ / $z\sigma(z)$ | $\approx(-0.17,\infty)$ | Trơn khắp nơi | Tiêu chuẩn hiện đại trong **Transformer (BERT, GPT, ViT, LLaMA dùng SwiGLU)** |
| **Softmax** | $\frac{e^{z_k}}{\sum_je^{z_j}}$ | (0,1), tổng = 1 | $s_k(\delta_{kj}-s_j)$ | Lớp ra **phân lớp đa lớp** (1 nhãn duy nhất) |

**Lựa chọn lớp đầu ra & hàm mất mát (Loss functions):**

| Bài toán | Kích hoạt lớp ra | Hàm mất mát | Lưu ý thực hành |
|---|---|---|---|
| Hồi quy | Tuyến tính (identity) | MSE / MAE / Huber | Nếu target có giá trị rất lớn (ví dụ giá nhà hàng tỷ), chuẩn hóa target giúp train ổn định hơn |
| Phân lớp nhị phân | Sigmoid (1 đầu ra) | Binary Cross-Entropy | Trong PyTorch luôn dùng **`BCEWithLogitsLoss`** (nhận logits chưa qua sigmoid) để ổn định số học |
| Phân lớp đa lớp (1 nhãn) | Softmax ($C$ đầu ra) | Categorical Cross-Entropy $-\sum_k y_k\ln\hat y_k$ | Dùng **`CrossEntropyLoss`** (đã tích hợp sẵn `LogSoftmax` — **đừng gọi `softmax` trước khi truyền vào!**) |
| Đa nhãn (multi-label) | Sigmoid cho từng đầu ra | BCE độc lập cho từng nhãn | Một ảnh có thể vừa là "chó" vừa là "công viên" |
| Mất cân bằng lớp nặng | Sigmoid / Softmax | **Focal Loss:** $-\alpha_t(1-p_t)^\gamma\ln p_t$ | Hệ số $(1-p_t)^\gamma$ giảm trọng số mẫu dễ, ép mạng tập trung học mẫu khó/lớp hiếm |
| Chống quá tự tin | Softmax | **Label Smoothing** | Thay nhãn cứng `[0, 1, 0]` thành `[0.05, 0.9, 0.05]` → giảm overfit, cải thiện hiệu chỉnh xác suất |
| Học biểu diễn / Metric | L2-normalized embedding | **Triplet / Contrastive / InfoNCE Loss** | Kéo cặp cùng lớp (positive) lại gần, đẩy khác lớp (negative) ra xa (nhận diện khuôn mặt, CLIP) |

> **Ví dụ softmax.** $\mathbf z=(2,1,0)$: $e^2=7.39$, $e^1=2.72$, $e^0=1$, tổng 11.11 ⇒ $\hat{\mathbf y}=(0.665,0.245,0.090)$. Nếu nhãn đúng là lớp 1: loss $=-\ln0.665\approx0.408$.
> *Mẹo ổn định số:* luôn trừ $\max_j z_j$ trước khi lấy mũ ($\text{softmax}(\mathbf z)=\text{softmax}(\mathbf z-c)$) để tránh `exp` tràn số (`Inf`/`NaN`).

### 5.1.4. Lan truyền ngược (Backpropagation) ⭐

Áp dụng **quy tắc chuỗi (chain rule)** trên đồ thị tính toán (computational graph), đi từ đầu ra về đầu vào:

$$\boldsymbol\delta^{[L]}=\frac{\partial\mathcal L}{\partial\mathbf z^{[L]}},\qquad
\boldsymbol\delta^{[l]}=\big(W^{[l+1]\top}\boldsymbol\delta^{[l+1]}\big)\odot f'(\mathbf z^{[l]})$$
$$\frac{\partial\mathcal L}{\partial W^{[l]}}=\boldsymbol\delta^{[l]}\mathbf a^{[l-1]\top},\qquad\frac{\partial\mathcal L}{\partial\mathbf b^{[l]}}=\boldsymbol\delta^{[l]}$$

- **Kết quả đẹp:** Softmax + Cross-entropy (hoặc Sigmoid + BCE) ⇒ $\boldsymbol\delta^{[L]}=\hat{\mathbf y}-\mathbf y$.
- Chi phí backprop ≈ 2–3 lần forward; cần lưu lại các giá trị kích hoạt $\mathbf a^{[l]}$ trong quá trình forward (chiếm phần lớn VRAM!). Các framework (PyTorch, TensorFlow, JAX) dùng **reverse-mode automatic differentiation**.

> **Ví dụ số.** $x=1$, $w=0.5$, $b=0$, $\hat y=\sigma(wx+b)=\sigma(0.5)\approx0.622$, nhãn $y=1$, BCE.
> $\frac{\partial\mathcal L}{\partial z}=\hat y-y=-0.378$; $\frac{\partial\mathcal L}{\partial w}=-0.378\times x=-0.378$.
> Với $\eta=0.1$: $w\leftarrow0.5+0.0378=0.5378$.

**Vòng lặp huấn luyện:**
```mermaid
flowchart LR
    A["Khởi tạo trọng số"] --> B["Lấy mini-batch"]
    B --> C["Forward: tính ŷ"]
    C --> D["Tính loss L(ŷ, y)"]
    D --> E["zero_grad + Backward: tính ∇L"]
    E --> F["Optimizer step: θ ← θ − η∇L"]
    F -->|"lặp qua các epoch"| B
```

**Thuật ngữ:** *epoch* = 1 lượt qua toàn bộ dữ liệu; *iteration/step* = 1 lần cập nhật với 1 mini-batch; số step/epoch $=\lceil n/\text{batch size}\rceil$.

### 5.1.5. Khởi tạo trọng số

- **Không** khởi tạo tất cả bằng 0 (hoặc bằng cùng một hằng số) ⇒ các nơ-ron trong cùng lớp nhận gradient giống hệt nhau và mãi mãi đối xứng (**symmetry breaking problem**). Bias khởi tạo 0 được (trừ trường hợp muốn khởi tạo bias lớp ra theo tỉ lệ lớp mất cân bằng: $b=\ln\frac{p}{1-p}$ để giảm loss ngay từ step 0!).
- Trọng số quá lớn ⇒ kích hoạt bão hòa / exploding; quá nhỏ ⇒ tín hiệu tắt dần / vanishing.
- **Xavier / Glorot:** $\mathrm{Var}(W)=\frac{2}{n_{in}+n_{out}}$ — dùng cho **Sigmoid, Tanh**.
- **He / Kaiming:** $\mathrm{Var}(W)=\frac{2}{n_{in}}$ — dùng cho **ReLU / Leaky ReLU** (nhân đôi phương sai vì ReLU triệt tiêu một nửa giá trị âm).

### 5.1.6. Thuật toán tối ưu (Optimizers) ⭐

| Optimizer | Cập nhật | Ý tưởng & Kinh nghiệm chọn |
|---|---|---|
| SGD | $\theta\leftarrow\theta-\eta g$ | Cơ bản, dễ kẹt vùng thung lũng hẹp |
| **SGD + Momentum** | $v\leftarrow\beta v+g$; $\theta\leftarrow\theta-\eta v$ ($\beta\approx0.9$) | Tích lũy "đà", giảm dao động, vượt điểm yên ngựa. **Rất mạnh cho CNN phân lớp ảnh** (tổng quát hóa thường nhỉnh hơn Adam nếu tune LR kỹ) |
| Nesterov (NAG) | Tính gradient tại vị trí "nhìn trước" $\theta-\eta\beta v$ | Hãm phanh tốt hơn Momentum thường |
| AdaGrad | $G\leftarrow G+g^2$; $\theta\leftarrow\theta-\frac{\eta}{\sqrt G+\epsilon}g$ | LR thích nghi theo từng tham số (tốt cho dữ liệu thưa); nhưng $G$ tăng mãi làm LR tắt sớm |
| **RMSProp** | $s\leftarrow\beta s+(1-\beta)g^2$; $\theta\leftarrow\theta-\frac{\eta}{\sqrt s+\epsilon}g$ | Trung bình trượt của $g^2$ — khắc phục LR tắt sớm của AdaGrad |
| **Adam** | $m\leftarrow\beta_1m+(1-\beta_1)g$; $v\leftarrow\beta_2v+(1-\beta_2)g^2$; $\hat m=\frac{m}{1-\beta_1^t}$, $\hat v=\frac{v}{1-\beta_2^t}$; $\theta\leftarrow\theta-\eta\frac{\hat m}{\sqrt{\hat v}+\epsilon}$ | Momentum + RMSProp; hội tụ cực nhanh, ít nhạy LR ($\beta_1=0.9,\beta_2=0.999,\eta=10^{-3}$ hoặc $3\cdot10^{-4}$ – *"Karpathy constant"*) |
| **AdamW** | Tách **weight decay** khỏi bước cập nhật thích nghi của Adam | **Tiêu chuẩn vàng hiện nay** cho Transformer, ViT, LLM (vì L2 penalty trong Adam gốc bị chia cho $\sqrt{\hat v}$ nên không tương đương weight decay!) |

**Lịch trình Learning Rate (LR Schedulers):**
- **Warmup:** tăng tuyến tính LR từ $0 \to \eta_{max}$ trong 5–10% bước đầu (rất quan trọng với Adam/Transformer & batch size lớn để tránh phá hỏng trọng số lúc đầu khi moment chưa ổn định).
- **Cosine Annealing:** giảm LR mượt theo nửa chu kỳ hàm $\cos$ — lựa chọn mặc định tốt nhất hiện nay.
- **OneCycleLR:** tăng LR lên đỉnh rồi giảm sâu xuống gần 0 trong 1 chu kỳ (hội tụ cực nhanh – *super-convergence*).
- **ReduceLROnPlateau:** tự động giảm LR (nhân 0.1 hoặc 0.5) khi val loss đứng yên sau vài epoch.

### 5.1.7. Normalization & Chính quy hóa

**So sánh các phương pháp chuẩn hóa lớp (Normalization) ⭐:**

Với tensor đầu vào $(N, C, H, W)$ ($N$: batch, $C$: kênh/đặc trưng, $H\times W$: không gian):

| Phương pháp | Tính $\mu,\sigma$ theo trục nào? | Phụ thuộc Batch Size? | Khi nào dùng? |
|---|---|---|---|
| **Batch Normalization (BN)** | Theo $(N, H, W)$ cho từng kênh $C$ | **Có** (hỏng khi batch size < 8!) | CNN tiêu chuẩn với batch size vừa/lớn. Khi test dùng **running mean/var** (phải gọi `model.eval()`!) |
| **Layer Normalization (LN)** | Theo $(C, H, W)$ cho từng mẫu $n$ | **Không** | **RNN, Transformer, ViT, LLM** (xử lý chuỗi độ dài khác nhau, batch nhỏ) |
| **Instance Normalization (IN)** | Theo $(H, W)$ cho từng mẫu và từng kênh | **Không** | Style transfer, GAN ảnh |
| **Group Normalization (GN)** | Chia $C$ kênh thành $G$ nhóm (thường $G=32$), tính theo $(C/G, H, W)$ | **Không** | **Object Detection / Segmentation** (ảnh độ phân giải lớn nên batch size rất nhỏ 1–4) |
| **RMSNorm** | Bỏ trừ trung bình, chỉ chia cho căn bậc hai trung bình bình phương (RMS) | **Không** | **LLM hiện đại** (LLaMA, Gemma, Mistral) — nhanh hơn LayerNorm ~10–20% mà chất lượng tương đương |

*Lưu ý BN:* Lớp Linear/Conv ngay trước BatchNorm **không cần bias** (vì phép trừ $\mu_B$ của BN sẽ triệt tiêu bias đó). Thứ tự thường dùng: `Conv → BN → ReLU` (hoặc `Pre-Norm` trong Transformer: `x + Sublayer(LN(x))` ổn định hơn `Post-Norm`: `LN(x + Sublayer(x))`).

**Các kỹ thuật chính quy hóa khác:**
- **Weight Decay (L2):** phạt trọng số lớn (thường **không** áp dụng weight decay lên bias và tham số $\gamma,\beta$ của Normalization!).
- **Dropout:** khi train tắt ngẫu nhiên mỗi nơ-ron với xác suất $p$ (thường 0.1–0.5 ở lớp FC, ít dùng hoặc dùng nhỏ 0.1 ở lớp Conv vì Conv đã chia sẻ tham số và có BN; thay bằng **Spatial Dropout / DropPath (Stochastic Depth)** trong mạng sâu hiện đại). Khi test dùng toàn bộ mạng (inverted dropout: chia cho $1-p$ lúc train).
- **Early Stopping:** dừng khi val metric không cải thiện sau `patience` epoch, khôi phục trọng số tốt nhất.
- **Data Augmentation:** tăng đa dạng dữ liệu hiệu quả nhất để chống overfit.
- **Gradient Clipping:** cắt chuẩn $\|\mathbf g\|_2 \le \tau$ (thường $\tau=1.0$) — **bắt buộc** với RNN và rất nên dùng cho Transformer.

![Dropout](../images/dl_dropout.png)

### 5.1.8. Vanishing / Exploding gradient

- Gradient ở lớp đầu là **tích** của nhiều đạo hàm qua các lớp. Nếu các thừa số $<1$ (ví dụ sigmoid có đạo hàm $\le 0.25$) ⇒ gradient **biến mất** (lớp đầu không học được); nếu $>1$ ⇒ **bùng nổ** (loss ra `NaN`).
- **Bộ giải pháp đầy đủ:** ReLU/GELU, khởi tạo Xavier/He, BatchNorm/LayerNorm, **kết nối tắt (residual connections)**, gradient clipping, LSTM/GRU (cho RNN).

![Vanishing gradient](../images/dl_vanishing.png)

---

## 5.2. Mạng nơ-ron tích chập (Convolutional Neural Networks)

### 5.2.1. Động cơ

Với ảnh 224×224×3, một lớp FC 1000 nơ-ron cần ~150 triệu trọng số. CNN khai thác cấu trúc không gian của ảnh qua 3 ý tưởng:
1. **Kết nối cục bộ (local connectivity / sparse interactions):** mỗi nơ-ron chỉ nhìn một vùng nhỏ (**receptive field**).
2. **Chia sẻ tham số (parameter sharing):** cùng một bộ lọc trượt trên toàn ảnh ⇒ giảm mạnh số tham số.
3. **Đồng biến tịnh tiến (translation equivariance):** dịch ảnh thì feature map dịch tương ứng; kết hợp pooling tạo tính **bất biến** cục bộ với dịch chuyển nhỏ.

### 5.2.2. Phép tích chập (Convolution)

$$S(i,j)=(I*K)(i,j)=\sum_m\sum_nI(i+m,j+n)\,K(m,n)$$
(Trong deep learning thực chất là **cross-correlation** – không lật kernel.)

![Phép tích chập](../images/dl_convolution.png)

**Các siêu tham số:** kích thước kernel $F$ (3×3, 5×5…), **stride** $S$ (bước trượt), **padding** $P$ (đệm 0 viền ảnh), số bộ lọc $K$.

**Công thức kích thước đầu ra ⭐:**
$$\boxed{W_{out}=\left\lfloor\frac{W_{in}-F+2P}{S}\right\rfloor+1}$$

- **Valid padding:** $P=0$ (ảnh nhỏ dần). **Same padding:** giữ nguyên kích thước khi $S=1$: $P=\frac{F-1}{2}$.
- Độ sâu đầu ra = **số bộ lọc** $K$. Mỗi bộ lọc có độ sâu bằng số kênh đầu vào $C_{in}$.
- **Số tham số lớp conv:** $(F\times F\times C_{in}+1)\times K$ (nếu có bias; bỏ $+1$ nếu ngay sau là BatchNorm) — **không phụ thuộc kích thước ảnh $H\times W$**.

> **Ví dụ.** Đầu vào 32×32×3, 16 bộ lọc 5×5, stride 1, padding 2:
> $W_{out}=\frac{32-5+4}{1}+1=32$ ⇒ đầu ra **32×32×16**. Tham số: $(5\cdot5\cdot3+1)\times16=1216$.
>
> **Ví dụ.** Đầu vào 227×227×3, 96 bộ lọc 11×11, stride 4, P=0 (AlexNet): $\frac{227-11}{4}+1=55$ ⇒ 55×55×96.

**Các biến thể tích chập quan trọng:**
- **Conv 1×1 (Pointwise):** trộn thông tin giữa các kênh, giảm/tăng chiều sâu $C$ để tiết kiệm tính toán (dùng trong Inception, ResNet Bottleneck `1×1 → 3×3 → 1×1`).
- **Depthwise Separable Conv (MobileNet):** tách tích chập thường thành (1) *Depthwise* (mỗi kênh 1 bộ lọc $F\times F$ riêng) + (2) *Pointwise* (1×1 trộn kênh). Giảm chi phí tính toán & tham số theo tỉ lệ $\frac{1}{K}+\frac{1}{F^2}$ (với $F=3$, giảm ~8–9 lần!).
- **Dilated / Atrous Conv:** chèn khoảng trống giữa các phần tử kernel với tỉ lệ $r$ → mở rộng receptive field mà không tăng tham số hay giảm độ phân giải (dùng trong DeepLab segmentation, WaveNet).
- **Transposed Conv (Deconvolution):** tăng kích thước ảnh (upsampling) trong Segmentation/GAN. *Lưu ý thực hành:* dễ gây hiệu ứng **ô bàn cờ (checkerboard artifacts)** → thường thay bằng `Bilinear/Nearest Upsample + Conv 3×3`.

**Công thức Receptive Field (vùng tiếp nhận):**
$$RF_l = RF_{l-1} + (F_l - 1)\prod_{i=1}^{l-1} S_i$$
Hai lớp conv 3×3 ($S=1$) có $RF = 5\times5$, ba lớp có $RF = 7\times7$ — vừa ít tham số hơn một lớp 7×7 ($27C^2$ vs $49C^2$), vừa có thêm 2 lớp phi tuyến ReLU (ý tưởng của **VGG**).

### 5.2.3. Pooling

![Pooling](../images/dl_pooling.png)

- **Max pooling** (giữ đặc trưng nổi bật nhất) / **Average pooling**; thường 2×2, stride 2 ⇒ giảm một nửa chiều rộng và cao.
- **Không có tham số học**; áp dụng độc lập trên từng kênh (độ sâu giữ nguyên).
- **Global Average Pooling (GAP):** lấy trung bình toàn bộ mỗi feature map $(H\times W\times C \to 1\times 1\times C)$ ⇒ thay cho lớp Flatten+FC khổng lồ, giảm cực mạnh tham số và cho phép mạng nhận **ảnh kích thước đầu vào bất kỳ**.
- Backprop qua max pooling: gradient chỉ truyền về đúng ô đạt giá trị max (các ô khác nhận 0).

### 5.2.4. Kiến trúc CNN điển hình

$$\text{INPUT}\to[\text{CONV}\to\text{BN}\to\text{ReLU}]\times N\to\text{POOL}\ \ (\text{lặp }M\text{ lần})\to\text{GAP / FLATTEN}\to\text{FC}\to\text{Softmax}$$

![Kiến trúc CNN](../images/dl_cnn_arch.png)

- Các lớp đầu học đặc trưng cấp thấp (cạnh, góc, kết cấu), lớp giữa học bộ phận, lớp cuối học đối tượng hoàn chỉnh (**học biểu diễn phân cấp**).
- Càng sâu: chiều rộng/cao **giảm**, số kênh **tăng**.

### 5.2.5. Các kiến trúc CNN nổi tiếng

| Mạng | Năm | Đóng góp chính |
|---|---|---|
| **LeNet-5** | 1998 | Nhận dạng chữ số viết tay; khuôn mẫu Conv–Pool–FC |
| **AlexNet** | 2012 | Thắng ImageNet; ReLU, Dropout, GPU, data augmentation; 8 lớp, ~60M tham số |
| **VGG-16/19** | 2014 | Chỉ dùng conv 3×3 xếp chồng; kiến trúc đồng nhất nhưng rất nặng (~138M tham số, chủ yếu ở 3 lớp FC cuối) |
| **GoogLeNet / Inception** | 2014 | Module Inception (song song 1×1, 3×3, 5×5, pool), conv 1×1 giảm chiều, GAP; chỉ ~5M tham số |
| **ResNet** | 2015 | **Kết nối tắt (skip/residual)** $\mathbf y=F(\mathbf x)+\mathbf x$; giải quyết vấn đề **suy giảm (degradation)** khi mạng sâu 50–152+ lớp |
| **DenseNet** | 2017 | Mỗi lớp nối (concatenate) với mọi lớp trước → tái sử dụng đặc trưng, gradient chảy mạnh |
| **MobileNet / EfficientNet / ConvNeXt** | 2017–2022 | Depthwise separable conv; compound scaling; hiện đại hóa CNN theo triết lý Transformer (ConvNeXt) |
| **Vision Transformer (ViT)** | 2020 | Cắt ảnh thành các patch (16×16) coi như token rồi đưa vào Transformer Encoder; cần nhiều dữ liệu pretrain |

![Residual block](../images/dl_residual.png)

**Vì sao Residual Block hiệu quả:** Mạng chỉ cần học phần dư $F(\mathbf x)=H(\mathbf x)-\mathbf x$. Nếu một lớp thừa không cần biến đổi gì, đẩy $F(\mathbf x)\to 0$ dễ hơn nhiều so với ép nhiều lớp phi tuyến học ánh xạ đồng nhất $H(\mathbf x)=\mathbf x$. Khi backprop: $\frac{\partial\mathbf y}{\partial\mathbf x}=\frac{\partial F}{\partial\mathbf x}+I$ — số hạng $+I$ giúp gradient chảy thẳng về lớp đầu mà không bị tiêu biến.

### 5.2.6. Transfer Learning, Data Augmentation & Ứng dụng thị giác máy tính

**Quy trình Transfer Learning thực chiến (khi dữ liệu của bạn nhỏ/vừa):**
- **Luôn tiền xử lý ảnh đúng chuẩn** của mô hình gốc (ví dụ với backbone ImageNet: chuẩn hóa pixel về `[0,1]` rồi trừ `mean=[0.485, 0.456, 0.406]`, chia `std=[0.229, 0.224, 0.225]`).
- **Giai đoạn 1 (Feature Extraction / Warmup Head):** Đóng băng (*freeze*) toàn bộ backbone, thay lớp phân lớp cuối bằng head mới, train vài epoch với LR vừa ($10^{-3}$). *Mẹo quan trọng:* đặt các lớp **BatchNorm của backbone ở chế độ `eval()`** khi freeze để không làm hỏng `running_mean/var` của ImageNet!
- **Giai đoạn 2 (Fine-tuning):** Mở băng một số block cuối (hoặc toàn bộ nếu dữ liệu đủ lớn), train tiếp với **LR rất nhỏ** ($10^{-5}$ đến $10^{-4}$) để không phá hủy đặc trưng đã học (*catastrophic forgetting*). Có thể dùng **discriminative learning rates** (lớp đầu LR nhỏ nhất, lớp cuối LR lớn hơn).

**Data Augmentation hiện đại cho ảnh:**
- Cơ bản: `RandomResizedCrop`, `RandomHorizontalFlip` (⚠️ cẩn thận: không lật ngang nếu bài toán phân biệt chữ số 6/9 hay biển báo rẽ trái/phải!), `ColorJitter`, xoay nhẹ.
- Nâng cao: **Cutout / Random Erasing** (che ngẫu nhiên 1 ô vuông), **Mixup** (trộn tuyến tính 2 ảnh và 2 nhãn: $\tilde x=\lambda x_1+(1-\lambda)x_2$, $\tilde y=\lambda y_1+(1-\lambda)y_2$), **CutMix** (dán 1 mảng của ảnh 2 lên ảnh 1 và trộn nhãn theo diện tích), **RandAugment**.

**Các bài toán thị giác máy tính lớn:**
- **Phát hiện đối tượng (Object Detection):**
  - *Two-stage:* R-CNN → Fast R-CNN → **Faster R-CNN** (RPN đề xuất vùng → phân lớp & tinh chỉnh khung) — chính xác cao.
  - *One-stage:* **YOLO**, SSD, RetinaNet — dự đoán trực tiếp khung + lớp trong 1 lượt, chạy thời gian thực.
  - *Transformer-based:* **DETR** (bỏ anchor box và NMS).
  - Độ đo & hậu xử lý: **IoU** (Intersection over Union) $=\frac{|A\cap B|}{|A\cup B|}$, **mAP** (mean Average Precision, ví dụ mAP@0.5, mAP@0.5:0.95), **NMS** (Non-Maximum Suppression — loại bỏ các khung trùng lặp quanh cùng 1 vật thể), **FPN** (Feature Pyramid Network — phát hiện tốt cả vật thể nhỏ lẫn lớn).
- **Phân đoạn ảnh (Segmentation):**
  - *Semantic:* gán nhãn từng pixel — FCN, **U-Net** (kiến trúc Encoder–Decoder với skip connection giữ chi tiết không gian, vua của ảnh y khoa), DeepLab. Loss thường dùng: **Dice Loss + Cross-Entropy**.
  - *Instance:* tách riêng từng cá thể cùng loại — Mask R-CNN, SAM (Segment Anything).

---

## 5.3. Mô hình chuỗi (Sequence Models)

### 5.3.1. Dữ liệu chuỗi, Tokenization & Embeddings

Dữ liệu có thứ tự, độ dài thay đổi: văn bản, giọng nói, chuỗi thời gian, DNA, video.

![Các dạng RNN](../images/dl_rnn_types.png)

| Dạng | Ví dụ |
|---|---|
| One-to-many | Sinh chú thích ảnh (image captioning), sinh nhạc |
| Many-to-one | Phân tích cảm xúc, phân loại văn bản |
| Many-to-many (độ dài khác nhau) | Dịch máy, tóm tắt (encoder–decoder) |
| Many-to-many (đồng bộ) | Gán nhãn từ loại (POS), nhận dạng thực thể (NER), phân loại khung hình video |

**Tokenization (tách từ) trong thực tế:**
- *Word-level:* từ điển quá lớn, gặp từ mới bị thành `<UNK>` (Out-Of-Vocabulary – OOV).
- *Character-level:* từ điển nhỏ, không bị OOV, nhưng chuỗi quá dài khó học ngữ nghĩa.
- **Subword Tokenization (chuẩn hiện đại):** **BPE** (Byte-Pair Encoding – GPT), **WordPiece** (BERT), **SentencePiece / Unigram** (T5, LLaMA) → tách từ hiếm thành các mảnh con có nghĩa (ví dụ `unhappiness` → `un`, `happi`, `ness`), cân bằng hoàn hảo giữa kích thước từ vựng và OOV.

**Word Embedding:** ánh xạ token ID sang vector đặc $d$ chiều sao cho các từ gần nghĩa gần nhau:
- Tĩnh (1 từ = 1 vector cố định): **Word2Vec** (Skip-gram, CBOW), **GloVe**, FastText. ($\vec{king}-\vec{man}+\vec{woman}\approx\vec{queen}$.)
- Ngữ cảnh (cùng từ nhưng nghĩa khác nhau tùy câu, ví dụ *"bank"*): ELMo, **BERT**, GPT.

**Padding & Masking (rất quan trọng khi code thực tế!):**
- Các câu trong cùng 1 mini-batch có độ dài khác nhau → phải đệm thêm token `<PAD>` cho bằng câu dài nhất trong batch (hoặc sắp xếp các câu gần độ dài vào cùng batch – *bucketing* để đỡ tốn tính toán).
- **Bắt buộc tạo Attention Mask / Padding Mask** (và đặt `ignore_index=PAD_ID` trong `CrossEntropyLoss`) để mô hình bỏ qua hoàn toàn các vị trí `<PAD>`.

### 5.3.2. Mạng nơ-ron hồi quy (RNN)

$$\mathbf h_t=\tanh\big(W_{hh}\mathbf h_{t-1}+W_{xh}\mathbf x_t+\mathbf b_h\big),\qquad\hat{\mathbf y}_t=\text{softmax}\big(W_{hy}\mathbf h_t+\mathbf b_y\big)$$

![RNN unrolled](../images/dl_rnn_unrolled.png)

- $\mathbf h_t$ là **trạng thái ẩn** – "bộ nhớ" tóm tắt quá khứ.
- **Cùng bộ tham số** $W_{hh},W_{xh},W_{hy}$ dùng ở mọi bước thời gian ⇒ xử lý chuỗi độ dài bất kỳ, số tham số không phụ thuộc độ dài.
- Số tham số (đầu vào $d$, ẩn $h$): $h(d+h+1)$ (chưa tính lớp ra).
- Huấn luyện bằng **Backpropagation Through Time (BPTT)**: trải mạng theo thời gian rồi backprop; dùng **Truncated BPTT** cho chuỗi quá dài.
- **Vấn đề:** $\frac{\partial\mathbf h_t}{\partial\mathbf h_k}=\prod_{i=k+1}^{t}\frac{\partial\mathbf h_i}{\partial\mathbf h_{i-1}}$ chứa tích lặp của $W_{hh}$ ⇒ **vanishing gradient** (không nhớ được phụ thuộc xa – **long-term dependency**) hoặc **exploding gradient** (khắc phục bằng **gradient clipping**).
- **Nhược điểm tốc độ:** tính tuần tự bước $t$ phải chờ bước $t-1$ ⇒ không song song hóa được theo chiều thời gian trên GPU.

**Biến thể:** **Bidirectional RNN (BiRNN)** (chạy 2 chiều xuôi + ngược, ghép trạng thái — chỉ dùng khi có sẵn toàn bộ câu, không dùng cho dự báo thời gian thực); **Deep/Stacked RNN** (nhiều lớp chồng lên nhau).

### 5.3.3. LSTM (Long Short-Term Memory) ⭐

Thêm **trạng thái ô nhớ (cell state)** $\mathbf c_t$ chạy "thẳng" qua thời gian, điều khiển bởi 3 **cổng (gates)** dùng sigmoid (giá trị 0–1):

$$\begin{aligned}
\mathbf f_t&=\sigma(W_f[\mathbf h_{t-1},\mathbf x_t]+\mathbf b_f) &&\text{(cổng quên – forget gate)}\\
\mathbf i_t&=\sigma(W_i[\mathbf h_{t-1},\mathbf x_t]+\mathbf b_i) &&\text{(cổng vào – input gate)}\\
\tilde{\mathbf c}_t&=\tanh(W_c[\mathbf h_{t-1},\mathbf x_t]+\mathbf b_c) &&\text{(nội dung ứng viên)}\\
\mathbf c_t&=\mathbf f_t\odot\mathbf c_{t-1}+\mathbf i_t\odot\tilde{\mathbf c}_t &&\text{(cập nhật ô nhớ)}\\
\mathbf o_t&=\sigma(W_o[\mathbf h_{t-1},\mathbf x_t]+\mathbf b_o) &&\text{(cổng ra – output gate)}\\
\mathbf h_t&=\mathbf o_t\odot\tanh(\mathbf c_t) &&\text{(trạng thái ẩn)}
\end{aligned}$$

```mermaid
flowchart LR
    C0["c(t-1)"] --> M1(("×"))
    F["Forget gate f = σ"] --> M1
    M1 --> A1(("+"))
    I["Input gate i = σ"] --> M2(("×"))
    G["Candidate c̃ = tanh"] --> M2
    M2 --> A1
    A1 --> C1["c(t)"]
    A1 --> T["tanh"]
    T --> M3(("×"))
    O["Output gate o = σ"] --> M3
    M3 --> H["h(t)"]
```

- Phép **cộng** trong cập nhật $\mathbf c_t$ tạo "đường cao tốc gradient" (giống residual connection theo thời gian) ⇒ giảm mạnh vanishing gradient, nhớ phụ thuộc xa.
- *Mẹo thực hành:* khởi tạo **bias của cổng quên $\mathbf b_f = 1$** (thay vì 0) để lúc đầu mạng mặc định "nhớ" thay vì "quên sạch".
- Số tham số: $4\times h(d+h+1)$ (gấp 4 lần RNN thường).

### 5.3.4. GRU (Gated Recurrent Unit)

Đơn giản hơn LSTM: 2 cổng, gộp cell state và hidden state thành $\mathbf h_t$:
$$\begin{aligned}
\mathbf z_t&=\sigma(W_z[\mathbf h_{t-1},\mathbf x_t]) &&\text{(cổng cập nhật – update)}\\
\mathbf r_t&=\sigma(W_r[\mathbf h_{t-1},\mathbf x_t]) &&\text{(cổng đặt lại – reset)}\\
\tilde{\mathbf h}_t&=\tanh(W[\mathbf r_t\odot\mathbf h_{t-1},\mathbf x_t])\\
\mathbf h_t&=(1-\mathbf z_t)\odot\mathbf h_{t-1}+\mathbf z_t\odot\tilde{\mathbf h}_t
\end{aligned}$$
Số tham số: $3\times h(d+h+1)$. Hiệu năng thường tương đương LSTM nhưng nhanh và ít tham số hơn (rất tốt khi dữ liệu ít).

| | RNN | LSTM | GRU |
|---|---|---|---|
| Số cổng | 0 | 3 (forget, input, output) | 2 (update, reset) |
| Trạng thái | $h$ | $h$, $c$ | $h$ |
| Tham số (bội số của $h(d+h+1)$) | 1× | 4× | 3× |
| Phụ thuộc xa | Kém | Tốt | Tốt |

### 5.3.5. Seq2Seq (Encoder–Decoder) & Chiến lược giải mã

- **Encoder** đọc chuỗi vào, nén thành vector ngữ cảnh $\mathbf c$. **Decoder** sinh chuỗi ra từng token.
- **Teacher Forcing:** khi train, đưa token **đúng** ở bước $t-1$ vào decoder (giúp học nhanh, ổn định). Nhược: **Exposure Bias** (khi test không có nhãn đúng, sai 1 từ dễ kéo sai cả câu → khắc phục bằng *Scheduled Sampling*).
- **Chiến lược giải mã / sinh văn bản (Decoding):**
  - **Greedy:** luôn chọn token xác suất cao nhất (nhanh nhưng dễ lặp, không tối ưu toàn câu).
  - **Beam Search:** giữ $B$ chuỗi ứng viên tốt nhất mỗi bước (chuẩn cho dịch máy).
  - **Temperature $T$:** chia logits cho $T$ trước softmax ($\text{softmax}(\mathbf z/T)$): $T<1$ phân phối nhọn hơn (an toàn, ít sáng tạo), $T>1$ phẳng hơn (đa dạng, sáng tạo hơn).
  - **Top-k & Top-p (Nucleus sampling):** chỉ lấy mẫu trong $k$ token đầu hoặc tập token nhỏ nhất có tổng xác suất $\ge p$ (ví dụ $p=0.9$) — chuẩn cho LLM/chatbot.
- Đánh giá: dịch máy dùng **BLEU / ROUGE**; mô hình ngôn ngữ dùng **Perplexity** $=\exp(\text{Cross-Entropy trung bình})$ (càng thấp càng tốt).

### 5.3.6. Cơ chế Attention

Tại mỗi bước giải mã $t$, decoder "nhìn lại" tất cả trạng thái encoder $\mathbf h_1..\mathbf h_T$ với trọng số căn chỉnh động:
$$e_{t,i}=\text{score}(\mathbf s_{t-1},\mathbf h_i),\qquad\alpha_{t,i}=\frac{\exp(e_{t,i})}{\sum_j\exp(e_{t,j})},\qquad\mathbf c_t=\sum_i\alpha_{t,i}\mathbf h_i$$
- Score: dot-product, general ($\mathbf s^\top W\mathbf h$ – Luong), additive/MLP (Bahdanau).
- Bỏ hoàn toàn nút thắt cổ chai của Seq2Seq, xử lý câu dài tốt, trực quan hóa được sự căn chỉnh từ.

![Attention](../images/dl_attention.png)

### 5.3.7. Transformer ("Attention is All You Need", 2017) ⭐

Bỏ hoàn toàn hồi quy, chỉ dùng attention ⇒ **song song hóa toàn bộ chuỗi** khi train, khoảng cách kết nối giữa 2 từ bất kỳ luôn là **1 bước**.

**Scaled Dot-Product Attention:**
$$\boxed{\text{Attention}(Q,K,V)=\text{softmax}\!\left(\frac{QK^\top}{\sqrt{d_k}}\right)V}$$
- $Q=XW^Q$ (query), $K=XW^K$ (key), $V=XW^V$ (value). **Self-attention:** $Q, K, V$ đều xuất phát từ cùng một chuỗi.
- **Vì sao chia $\sqrt{d_k}$?** Khi $d_k$ lớn, phương sai của $q^\top k$ tăng tỉ lệ với $d_k$ → giá trị đầu vào softmax quá lớn đẩy softmax về trạng thái bão hòa (gần one-hot) làm gradient biến mất.
- **Multi-head attention:** $h$ đầu attention song song ($d_k = d_{model}/h$), ghép lại và chiếu qua $W^O$ ⇒ học đồng thời nhiều kiểu quan hệ (ngữ pháp, đại từ, ngữ nghĩa…).
- **Positional Encoding:** vì self-attention bất biến với hoán vị (không biết thứ tự từ) → cộng mã hóa vị trí (sin/cos, học được, hoặc **RoPE** – Rotary Positional Embedding trong các LLM hiện đại).
- **Decoder** có **Causal / Masked Self-Attention** (che tam giác trên bằng $-\infty$ trước softmax để không "nhìn trộm" token tương lai) + Cross-Attention.
- **Độ phức tạp & Tham số:** Self-attention tốn $O(n^2 d)$ theo độ dài chuỗi $n$ (nút thắt với ngữ cảnh rất dài → giải quyết bằng **FlashAttention** tối ưu bộ nhớ GPU IO, hoặc Sparse/Linear Attention). Một tầng Transformer chuẩn có khoảng $\approx 12 d_{model}^2$ tham số ($4d^2$ cho MHA + $8d^2$ cho FFN với chiều ẩn $4d$).
- **KV Cache (khi suy luận LLM):** Lưu lại $K, V$ của các token đã sinh để mỗi token mới chỉ cần tính $q$ mới nhân với $K,V$ cũ → giảm chi phí mỗi bước sinh từ $O(n^2)$ xuống $O(n)$.

```mermaid
flowchart TB
    subgraph Encoder["Encoder × N"]
        E1["Input Embedding + Positional Encoding"] --> E2["Multi-Head Self-Attention"]
        E2 --> E3["Add & LayerNorm"]
        E3 --> E4["Feed Forward"]
        E4 --> E5["Add & LayerNorm"]
    end
    subgraph Decoder["Decoder × N"]
        D1["Output Embedding + Positional Encoding"] --> D2["Masked Multi-Head Self-Attention"]
        D2 --> D3["Add & LayerNorm"]
        D3 --> D4["Cross-Attention (K,V từ Encoder)"]
        D4 --> D5["Add & LayerNorm → Feed Forward → Add & LayerNorm"]
    end
    E5 --> D4
    D5 --> L["Linear + Softmax"]
```

**Các họ mô hình Transformer & Fine-tuning hiện đại:**

| Mô hình | Kiến trúc | Huấn luyện trước & Ứng dụng |
|---|---|---|
| **BERT / RoBERTa** | Chỉ Encoder (hai chiều) | Masked Language Modeling (MLM); mạnh nhất cho hiểu ngôn ngữ (phân loại, NER, trích xuất QA, embedding) |
| **GPT / LLaMA / Gemma** | Chỉ Decoder (một chiều, tự hồi quy) | Causal LM (dự đoán token tiếp theo); sinh văn bản, lập luận, chatbot (LLM) |
| **T5 / BART** | Encoder–Decoder | Text-to-text, dịch máy, tóm tắt văn bản |
| **ViT / Whisper** | Encoder / Enc–Dec | Thị giác máy tính (patch ảnh), nhận dạng giọng nói |

- **PEFT & LoRA (Low-Rank Adaptation):** Fine-tune toàn bộ LLM hàng tỷ tham số quá tốn VRAM → **LoRA** đóng băng trọng số gốc $W_0$ và chỉ học ma trận cập nhật hạng thấp $\Delta W = B A$ ($r \ll d$, ví dụ $r=8,16$), giảm >99% số tham số cần train mà chất lượng gần tương đương full fine-tuning! **QLoRA** kết hợp thêm lượng tử hóa 4-bit cho $W_0$.

### 5.3.8. Các mô hình sinh (Generative Models) liên quan

- **Autoencoder (AE):** encoder nén $\mathbf x\to\mathbf z$, decoder tái tạo $\hat{\mathbf x}$. **VAE** (Variational AE): mã hóa thành phân phối $\mathcal N(\mu,\sigma^2)$, dùng *reparameterization trick* $z=\mu+\sigma\odot\epsilon$ để backprop, loss = tái tạo + $D_{KL}$.
- **GAN:** Generator sinh dữ liệu giả, Discriminator phân biệt thật/giả; trò chơi minimax $\min_G\max_D\ E[\log D(x)]+E[\log(1-D(G(z)))]$. Nhược: khó train, dễ **mode collapse** (chỉ sinh lặp đi lặp lại vài mẫu).
- **Diffusion Models (DDPM, Stable Diffusion):** thêm nhiễu Gauss dần dần vào ảnh (quá trình thuận), rồi huấn luyện mạng (U-Net / DiT) dự đoán nhiễu để khử nhiễu từng bước (quá trình ngược) — chất lượng sinh ảnh cao và ổn định hơn GAN.

---

## 5.4. Kinh nghiệm thực hành, Debug & Tối ưu khi huấn luyện Deep Learning ⭐

*(Tổng hợp từ thực chiến huấn luyện mạng nơ-ron và "A Recipe for Training Neural Networks" — Andrej Karpathy.)*

### 5.4.1. Quy trình vàng 7 bước khi train một mô hình Deep Learning

1. **Soi dữ liệu bằng mắt trước khi viết 1 dòng code model:** Kiểm tra kích thước ảnh, phân bố nhãn, ảnh hỏng/nhãn sai, độ dài câu. Rất nhiều lỗi "mô hình không học" thực ra là lỗi dữ liệu!
2. **Thiết lập khung đánh giá & Sanity Check Loss ở Step 0:**
   - Với bài toán phân lớp $C$ lớp cân bằng, khởi tạo ngẫu nhiên phải cho Cross-Entropy loss ban đầu $\approx \ln(C)$ (ví dụ 10 lớp $\Rightarrow \approx 2.302$; 2 lớp $\Rightarrow \approx 0.693$).
   - Nếu loss ban đầu khác xa giá trị này → kiểm tra lại: có quên chuẩn hóa đầu vào, có gọi `softmax` 2 lần, hay khởi tạo sai không?
   - Kiểm tra xem loss có tăng lên đúng như kỳ vọng khi bật regularization không.
3. **Bước debug quan trọng nhất — Overfit 1 mini-batch nhỏ (4–16 mẫu):**
   - Tắt hết Dropout, Augmentation, Weight Decay; lấy cố định 1 batch nhỏ và train thử 50–200 bước.
   - **Yêu cầu:** Train loss **phải giảm sát về 0** (accuracy đạt 100%).
   - Nếu không overfit nổi 1 batch → **chắc chắn code có bug** (sai chiều tensor, mất gradient, quên `zero_grad`, nhầm nhãn, LR quá sai). Tuyệt đối không chạy cả dataset trước khi vượt qua bài test này!
4. **Xây dựng Baseline đơn giản trước → tăng dần độ phức tạp:** Chọn kiến trúc đã được chứng minh (ResNet/ConvNeXt cho ảnh, DeBERTa/RoBERTa cho text, MLP+LayerNorm cho tabular) thay vì tự chế kiến trúc phức tạp từ đầu.
5. **Tinh chỉnh Learning Rate (siêu tham số quan trọng nhất!):**
   - Thử nhanh **LR Finder** (tăng LR theo hàm mũ từ $10^{-7}\to 10^0$ trong 1 epoch, chọn LR ở đoạn loss giảm dốc nhất, thường lùi lại 3–10× trước điểm loss nổ).
   - Mặc định an toàn để bắt đầu: **AdamW với `lr=3e-4`** (train từ đầu) hoặc **`lr=2e-5`–`5e-5`** (fine-tune pretrained Transformer/CNN) + **Cosine Annealing + Warmup**.
6. **Chính quy hóa có hệ thống (chỉ bật sau khi mô hình đã overfit được tập train!):**
   - Ưu tiên theo thứ tự hiệu quả: *Thêm dữ liệu / Data Augmentation* → *Weight Decay* → *Dropout / DropPath* → *Label Smoothing* → *Early Stopping*.
7. **Kéo thêm hiệu năng ở bước cuối:** **EMA** (Exponential Moving Average của trọng số mô hình — thường tăng 0.5–1% accuracy miễn phí), **TTA** (Test-Time Augmentation — dự đoán trên ảnh gốc + ảnh lật rồi lấy trung bình), **Ensemble** các mô hình khác họ.

### 5.4.2. Bảng chẩn đoán sự cố kinh điển (Troubleshooting Guide)

| Triệu chứng khi train | Nguyên nhân phổ biến nhất | Cách khắc phục ngay |
|---|---|---|
| **Loss = `NaN` hoặc `Inf`** | LR quá lớn; Exploding gradient; `log(0)` / chia cho 0; dữ liệu có sẵn `NaN`; tràn số FP16 | Giảm LR (chia 3–10×); bật **Gradient Clipping** (`max_norm=1.0`); kiểm tra `torch.isnan(x)`; dùng **`BCEWithLogitsLoss`/`CrossEntropyLoss`** thay vì tự viết log; chuyển từ FP16 sang **BF16** (hoặc dùng `GradScaler`) |
| **Loss đứng yên, không giảm** | Quên `optimizer.zero_grad()` hoặc `optimizer.step()`; sai tên loss/nhãn; LR quá nhỏ; **Dying ReLU**; input chưa chuẩn hóa (ví dụ pixel `[0,255]` chưa chia 255); `requires_grad=False` | Chạy bài test **overfit 1 batch**; in norm của gradient từng lớp (`p.grad.norm()`); chuẩn hóa input; thử LeakyReLU/GELU; tăng LR |
| **Train cực tốt, Val/Test cực tệ** | **Quên `model.eval()` và `torch.no_grad()`** khi đánh giá (Dropout vẫn tắt ngẫu nhiên & BatchNorm vẫn cập nhật!); khác phép chuẩn hóa giữa train và val; nhầm thứ tự kênh RGB/BGR; **Overfit nặng** | Kiểm tra lại `model.eval()` & pipeline tiền xử lý val; bật Augmentation + Weight Decay + Dropout |
| **Val loss THẤP HƠN Train loss** | Không hẳn là lỗi! (1) Dropout/Augmentation mạnh làm bài tập lúc train khó hơn lúc val; (2) Train loss lấy trung bình suốt cả epoch (khi model còn yếu ở đầu epoch) còn val loss tính cuối epoch | Bình thường — theo dõi xu hướng giảm của cả hai đường |
| **Val loss dao động dữ dội** | LR quá cao; batch size quá nhỏ; tập validation quá nhỏ | Giảm LR, dùng Cosine scheduler, tăng batch size hoặc dùng EMA |
| **GPU chạy chậm (GPU utilization thấp)** | Nghẽn cổ chai ở CPU đọc dữ liệu (DataLoader), không phải do model! | Tăng `num_workers` (4–8), bật `pin_memory=True`, `persistent_workers=True`, lưu dữ liệu trên SSD, tránh decode ảnh/video quá nặng mỗi epoch |

### 5.4.3. Tối ưu bộ nhớ VRAM & Tốc độ huấn luyện trên GPU

| Kỹ thuật | Cách hoạt động | Lợi ích & Lưu ý |
|---|---|---|
| **Mixed Precision (FP16 / BF16)** | Forward/Backward ở 16-bit, giữ bản sao trọng số master ở 32-bit | **Giảm ~40–50% VRAM, nhanh hơn 1.5–3×** trên GPU hiện đại. Ưu tiên **BF16** (trên RTX 30xx/40xx, A100/H100) vì cùng dải mũ với FP32 nên không bị tràn số `NaN` như FP16 |
| **Gradient Accumulation** | Chạy forward/backward $k$ micro-batch liên tiếp (chia loss cho $k$) rồi mới gọi `optimizer.step()` và `zero_grad()` | Mô phỏng batch size lớn ($B_{eff}=k\times B_{micro}$) khi VRAM nhỏ. *Lưu ý:* BatchNorm vẫn tính trên $B_{micro}$! |
| **Gradient Checkpointing** | Không lưu toàn bộ activation trung gian lúc forward, mà **tính lại** khi backward | Giảm cực mạnh VRAM (cho phép train mạng rất sâu/LLM), đổi lại chậm hơn ~20–30% |
| **Batch Size & Learning Rate** | Batch lớn ⇒ gradient ít nhiễu hơn, chạy nhanh hơn trên GPU, nhưng dễ rơi vào *sharp minima* (tổng quát hóa kém hơn nếu quá lớn) | **Linear Scaling Rule:** tăng batch size $k$ lần → tăng LR $\approx k$ lần (với SGD) hoặc $\sqrt k$ lần (với Adam) + thêm Warmup |
| **Checkpointing & Logging** | Luôn lưu 2 file: `best.pt` (theo val metric tốt nhất) và `last.pt` (lưu đủ `model`, `optimizer`, `scheduler`, `epoch` để resume khi mất điện/crash) | Log train/val loss, metric, LR, gradient norm lên **TensorBoard / Weights & Biases (W&B)** |

---

## 5.5. Bảng tóm tắt công thức

| Chủ đề | Công thức |
|---|---|
| Nơ-ron | $a=f(\mathbf w^\top\mathbf x+b)$ |
| Sigmoid' | $\sigma(1-\sigma)\le0.25$ |
| Softmax + CE gradient | $\hat{\mathbf y}-\mathbf y$ |
| Tham số FC | $n_{in}n_{out}+n_{out}$ |
| Kích thước conv | $\lfloor(W-F+2P)/S\rfloor+1$ |
| Tham số conv | $(F^2C_{in}+1)K$ |
| Same padding ($S=1$) | $P=(F-1)/2$ |
| Receptive field | $RF_l = RF_{l-1} + (F_l-1)\prod_{i=1}^{l-1}S_i$ |
| RNN | $\mathbf h_t=\tanh(W_{hh}\mathbf h_{t-1}+W_{xh}\mathbf x_t+\mathbf b)$ |
| LSTM cell | $\mathbf c_t=\mathbf f_t\odot\mathbf c_{t-1}+\mathbf i_t\odot\tilde{\mathbf c}_t$ |
| Attention | $\text{softmax}(QK^\top/\sqrt{d_k})V$ |
| Residual | $\mathbf y=F(\mathbf x)+\mathbf x$ |
| Sanity-check CE loss | $\mathcal L_0 \approx \ln(C)$ (phân lớp $C$ lớp cân bằng) |

---

## 5.6. Câu hỏi trắc nghiệm ôn tập

**Câu 1.** Nếu bỏ tất cả hàm kích hoạt phi tuyến trong một MLP 5 lớp, mạng tương đương:
A. Mạng 5 lớp phi tuyến B. Một mô hình tuyến tính C. Một CNN D. Một cây quyết định

**Câu 2.** Đạo hàm lớn nhất của hàm sigmoid là:
A. 1 B. 0.5 C. 0.25 D. 0

**Câu 3.** Hàm kích hoạt thường dùng ở lớp ra cho bài toán phân lớp 10 lớp (mỗi mẫu 1 nhãn):
A. ReLU B. Sigmoid C. Softmax D. Tanh

**Câu 4.** Ảnh 64×64×3 qua lớp conv 32 bộ lọc 3×3, stride 1, padding 1. Kích thước đầu ra và số tham số:
A. 64×64×32; 896 B. 62×62×32; 896 C. 64×64×32; 864 D. 32×32×32; 896

**Câu 5.** Ảnh 28×28, kernel 5×5, stride 1, không padding. Kích thước đầu ra:
A. 28×28 B. 24×24 C. 23×23 D. 26×26

**Câu 6.** Lớp max pooling 2×2 có bao nhiêu tham số học?
A. 4 B. 1 C. 0 D. Tùy số kênh

**Câu 7.** Khởi tạo tất cả trọng số bằng 0 sẽ:
A. Giúp hội tụ nhanh B. Làm các nơ-ron trong cùng lớp học giống nhau C. Gây exploding gradient D. Không ảnh hưởng

**Câu 8.** Đóng góp chính của ResNet:
A. Dùng kernel 11×11 B. Kết nối tắt (skip connection) giúp huấn luyện mạng rất sâu C. Module Inception D. Dropout

**Câu 9.** Cổng nào trong LSTM quyết định loại bỏ thông tin khỏi cell state?
A. Input gate B. Output gate C. Forget gate D. Reset gate

**Câu 10.** Vấn đề chính của RNN thuần với chuỗi dài:
A. Quá ít tham số B. Vanishing/exploding gradient, khó học phụ thuộc xa C. Không xử lý được chuỗi D. Không dùng backprop

**Câu 11.** Trong Transformer, chia $QK^\top$ cho $\sqrt{d_k}$ nhằm:
A. Tăng tốc tính toán B. Tránh tích vô hướng lớn làm softmax bão hòa C. Chuẩn hóa dữ liệu đầu vào D. Giảm số tham số

**Câu 12.** Positional encoding cần thiết trong Transformer vì:
A. Self-attention không phân biệt thứ tự các token B. Để giảm overfit C. Để tăng số chiều D. Thay cho softmax

**Câu 13.** Dropout khi **suy luận (test)**:
A. Vẫn tắt ngẫu nhiên nơ-ron B. Tắt dropout, dùng toàn bộ mạng (đã hiệu chỉnh tỉ lệ) C. Tăng tỉ lệ dropout D. Bỏ lớp cuối

**Câu 14.** GRU có số cổng là:
A. 1 B. 2 C. 3 D. 4

**Câu 15.** Optimizer kết hợp Momentum và RMSProp:
A. SGD B. AdaGrad C. Adam D. Nesterov

**Câu 16.** BERT sử dụng phần nào của Transformer?
A. Chỉ Decoder B. Chỉ Encoder C. Cả hai D. Không dùng Transformer

**Câu 17.** Khi huấn luyện bài toán phân lớp 10 lớp cân bằng với khởi tạo trọng số ngẫu nhiên, giá trị Cross-Entropy loss ban đầu hợp lý nhất xấp xỉ:
A. 0.0 B. 0.693 C. 2.302 D. 10.0

**Câu 18.** Loại chuẩn hóa nào **không** phụ thuộc vào kích thước mini-batch và được dùng chuẩn trong Transformer?
A. Batch Normalization B. Layer Normalization C. Z-score theo batch D. Min-Max theo batch

**Câu 19.** Khi dùng GPU có VRAM hạn chế nhưng muốn mô phỏng hiệu ứng của batch size lớn, kỹ thuật nào phù hợp nhất?
A. Tăng learning rate gấp 10 lần B. Gradient Accumulation C. Bỏ hàm kích hoạt D. Giảm số epoch

**Câu 20.** Trong thực hành debug Deep Learning, bước kiểm tra quan trọng nhất trước khi huấn luyện toàn bộ tập dữ liệu lớn là:
A. Bật ngay tất cả Data Augmentation và Dropout tối đa B. Thử overfit một mini-batch nhỏ (4–16 mẫu) về loss ≈ 0 C. Dùng batch size = 1024 ngay lập tức D. Huấn luyện 500 epoch rồi mới xem kết quả

**Câu 21.** Khi fine-tune một mô hình CNN/Transformer tiền huấn luyện (pretrained), vì sao cần dùng learning rate rất nhỏ ở giai đoạn unfreeze backbone?
A. Để tăng số lượng tham số B. Tránh phá hỏng các đặc trưng tốt đã học trước đó (catastrophic forgetting) C. Để tăng vanishing gradient D. Vì Adam không chạy được với LR lớn

**Câu 22.** LoRA (Low-Rank Adaptation) giúp fine-tune LLM tiết kiệm bộ nhớ bằng cách:
A. Xóa bớt một nửa số tầng của mô hình B. Đóng băng trọng số gốc $W_0$ và chỉ huấn luyện cặp ma trận hạng thấp $BA$ bổ sung C. Thay Transformer bằng RNN D. Chỉ dùng 1 token đầu vào

<details>
<summary><b>👉 Đáp án & lời giải</b></summary>

1. B · 2. C · 3. C · 4. A (đầu ra $\frac{64-3+2}{1}+1=64$; tham số $(3\cdot3\cdot3+1)\cdot32=896$)
5. B ($28-5+1=24$) · 6. C · 7. B · 8. B · 9. C · 10. B · 11. B · 12. A · 13. B · 14. B · 15. C · 16. B
17. **C.** $\ln(10)\approx 2.3026$.
18. **B.** LayerNorm tính trên các đặc trưng của từng mẫu độc lập nên không phụ thuộc batch size.
19. **B.** Gradient Accumulation cộng dồn gradient qua nhiều micro-batch trước khi cập nhật trọng số.
20. **B.** Nếu không overfit nổi 1 batch nhỏ thì chắc chắn có bug trong code/dữ liệu.
21. **B.**
22. **B.**

</details>

---
⬅️ [Chương 4 – Machine Learning](04_Machine_Learning.md) · 🏠 [Mục lục](../README.md)
