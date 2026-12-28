# Bài 6. FINE-TUNING, PEFT (LoRA / QLoRA) & POST-TRAINING

> **Mục tiêu:** Biết chính xác **khi nào nên (và KHÔNG nên) Fine-tune**, nắm vững quy trình chuẩn bị dữ liệu SFT chất lượng cao, toán học & siêu tham số của **LoRA / QLoRA**, bức tranh **Post-training (DPO / RLHF / GRPO)**, ước lượng VRAM và cách tự sửa lỗi khi loss bị nổ hoặc model "học ngu đi".
>
> ⬅️ [Bài 5 – AI Agents, Tool Calling & MCP](../05-agents-tools-and-mcp/README.md) · ➡️ [Bài 7 – Evaluation, Observability & Guardrails](../07-evals-observability-and-guardrails/README.md)

---

## 1. Cây quyết định sống còn: Prompt vs RAG vs Fine-Tuning

Sai lầm tốn tiền nhất của người mới là *"chưa kịp làm Prompt & RAG đã đòi Fine-tune!"*.

| Mục tiêu của bạn | Dùng Prompting? | Dùng RAG? | Dùng Fine-tuning? |
|---|---|---|---|
| **Cập nhật kiến thức mới / thay đổi hàng ngày** (giá, chính sách, tài liệu nội bộ) | ❌ | ✅ **Phù hợp nhất** | ❌ (Fine-tune kém hiệu quả để nạp sự kiện thay đổi liên tục) |
| **Chỉnh văn phong, định dạng đặc thù, ngôn ngữ chuyên ngành** | ⚠️ (ổn với few-shot) | ❌ | ✅ **Rất hiệu quả** |
| **Ép độ chính xác & giảm chi phí/độ trễ** (thay prompt dài + model lớn bằng **model nhỏ 3B–8B** chạy nhanh hơn tùy phần cứng) | ❌ | ❌ | ✅ **Đáng cân nhắc (Distillation)** |
| **Dạy kỹ năng/nhiệm vụ hẹp** (SQL nội bộ, NER y khoa, tool-calling schema riêng) | ⚠️ | ⚠️ (đưa schema) | ✅ **Rất hiệu quả** |
| **Giảm Hallucination về dữ liệu công ty** | ⚠️ | ✅ **Phù hợp nhất** (grounding) | ⚠️ (chỉ hỗ trợ dạy cách từ chối khi thiếu context) |

> **Quy tắc thực nghiệm (heuristic):** Thường nên đi theo thứ tự **Prompt + Structured Output → Eval → RAG → (nếu vẫn chưa đạt chất lượng/tốc độ/chi phí?) → Fine-tune**. Thực tế hay kết hợp **RAG + Fine-tune** (RAG cung cấp sự thật mới nhất, Fine-tune dạy model đọc context đó và trả lời đúng chuẩn công ty).

---

## 2. Dữ liệu — 80% thành công của Fine-Tuning

*"1.000 mẫu dữ liệu sạch, chuẩn xác do chuyên gia duyệt thường thắng 100.000 mẫu cào rác trên mạng."*

### 2.1. Định dạng chuẩn SFT (Supervised Fine-Tuning)

Dùng **chat template đúng của từng base/instruct model** (ví dụ Qwen, Llama, Mistral — sai template `<|im_start|>`/`<|eot_id|>` là model hỏng ngay!):

```json
{
  "messages": [
    {"role": "system", "content": "Phân loại ticket hỗ trợ và trích xuất JSON."},
    {"role": "user", "content": "Khách báo không thanh toán được bằng thẻ Visa từ sáng nay."},
    {"role": "assistant", "content": "{\"category\":\"billing\",\"severity\":\"high\"}"}
  ]
}
```

### 2.2. Checklist chất lượng dữ liệu (Data Curation)

- **Loss masking (Completion-only loss):** Chỉ tính Cross-Entropy loss trên token phần **`assistant`**, đặt label = `-100` cho phần `system` và `user` (không bắt model học thuộc lại câu hỏi!).
- **Đa dạng & bao phủ edge case:** Đưa cả trường hợp *"không đủ thông tin / từ chối trả lời"* để tránh model học thói bịa đặt.
- **Loại trùng & lọc nhiễu:** Deduplication (exact + MinHash/embedding similarity) và lọc bỏ mẫu cụt/lỗi encoding/sai format.
- **Chống rò rỉ tập eval (Decontamination):** Kiểm tra tuyệt đối không để mẫu nào trong tập test/golden eval lọt vào tập train!
- **Synthetic Data / Distillation:** Dùng model đầu bảng (GPT-4o / Claude / Gemini Pro) sinh dữ liệu + dùng code/judge kiểm lọc kỹ để dạy model nhỏ (Qwen-7B/Llama-8B) → tiết kiệm 10–30× chi phí khi deploy production!

---

## 3. Lý thuyết PEFT: LoRA, QLoRA & DoRA

Full fine-tuning một model 7B–8B ở FP16/AdamW (mixed precision) thường cần khoảng **~110–145 GB VRAM** chưa tính activation lớn (phải thuê nhiều GPU A100/H100). **PEFT (Parameter-Efficient Fine-Tuning)** giảm mạnh nhu cầu bộ nhớ và số tham số huấn luyện.

### 3.1. LoRA (Low-Rank Adaptation)

![Cơ chế LoRA và so sánh VRAM](../../../images/ai_lora_vram.png)

Đóng băng ma trận trọng số gốc $W_0 \in \mathbb R^{d \times k}$, chỉ học ma trận cập nhật hạng thấp:
$$W = W_0 + \Delta W = W_0 + \frac{\alpha}{r}\, B A,\qquad A \in \mathbb R^{r \times k},\ B \in \mathbb R^{d \times r},\ r \ll \min(d, k)$$

- Khởi tạo $A \sim \mathcal N(0, \sigma^2)$, **$B = 0$** → tại bước 0, $\Delta W = 0$ (mô hình giữ nguyên năng lực gốc).
- **Giảm >99% tham số cần train** (ví dụ $4096 \times 4096 \approx 16.7\text{M}$ xuống còn $r=16 \Rightarrow 16\cdot(4096+4096) \approx 131\text{K}$!).
- **Không tốn thêm độ trễ khi inference** nếu merge trọng số ($W = W_0 + \frac{\alpha}{r}BA$) trước khi deploy. Hoặc giữ 1 base model và gắn **nhiều LoRA adapter** phục vụ nhiều khách hàng/tác vụ (*multi-LoRA serving* trên vLLM)!

### 3.2. QLoRA (Quantized LoRA): Toán học lượng tử hóa khối 4-bit & Double Quantization

- Lượng tử hóa trọng số gốc $W_0$ theo từng khối nhỏ kích thước $B$ (trong QLoRA mặc định $B = 64$ phần tử) xuống **4-bit NormalFloat (NF4 — Dettmers et al., NeurIPS 2023)**:
  1. **Blockwise Absmax Normalization:** Với mỗi khối vector $\mathbf{w} \in \mathbb{R}^{B}$, tính hệ số co giãn $c = \max_i \lvert w_i \rvert$ rồi đưa về đoạn $[-1, 1]$: $\tilde{w}_i = w_i / c$.
  2. **Ánh xạ phân vị chuẩn (NF4):** Thay vì chia 16 mức đều nhau (lãng phí độ phân giải ở hai đuôi vì trọng số mạng nơ-ron xấp xỉ phân phối chuẩn $\mathcal{N}(0, \sigma^2)$), NF4 đặt 16 mức $q_0, \dots, q_{15} \in [-1, 1]$ theo **phân vị xác suất bằng nhau** của $\mathcal{N}(0, 1)$ (có điểm $0$ chính xác):
     $$k_i = \arg\min_{k \in \{0,\dots,15\}} \lvert \tilde{w}_i - q_k \rvert, \qquad \hat{w}_i = c \cdot q_{k_i}$$
  3. **Ví dụ tính tay chi phí bộ nhớ Double Quantization:**
     - Bản thân mỗi trọng số NF4 tốn **4 bit = 0.5 byte**.
     - Nếu lưu hằng số scale $c$ của mỗi khối $B = 64$ ở kiểu `FP32` (32 bit), chi phí phụ trên mỗi trọng số là $\frac{32}{64} = \mathbf{0.5\text{ bit/tham số}}$ (tổng $4.5$ bit/tham số).
     - **Double Quantization** lượng tử hóa tiếp các hằng số $c$ xuống `FP8` (8 bit) theo siêu khối $B_2 = 256$ (kèm 1 scale cấp hai `FP32`):
       $$\text{Overhead mới} = \frac{8}{64} + \frac{32}{64 \times 256} = 0.125 + 0.00195 \approx \mathbf{0.127\text{ bit/tham số}}$$
       → Tiết kiệm được $0.5 - 0.127 = 0.373$ bit/tham số (với model 65B tiết kiệm thêm **~3 GB VRAM** chỉ từ bảng hằng số scale!).
- Khi forward/backward, từng khối $W_0^{\text{NF4}}$ được giải nén tạm thời (*on-the-fly dequantize*) lên `BF16`/`FP16` để tính:
  $$\mathbf{Y} = \mathbf{X} \cdot \text{dequant}(W_0^{\text{NF4}})^\top + \frac{\alpha}{r} (\mathbf{X} A^\top) B^\top$$
- **Hệ quả thực tế:** Cho phép fine-tune model **7B–8B trong khoảng ~8–16 GB VRAM** (phụ thuộc độ dài chuỗi và batch size; phù hợp với 1 GPU 16–24 GB như RTX 3090/4090, L4 hoặc T4).

### 3.3. DoRA (Weight-Decomposed Low-Rank Adaptation)

*(Bổ sung sau Audit `C2` — nguồn: Liu et al., ICML 2024, arXiv:2402.09353.)*

**Động cơ hình thành:** Khi phân tích trọng số trước và sau khi huấn luyện, các tác giả DoRA nhận thấy **Full Fine-Tuning** thường thay đổi **hoặc hướng (direction) hoặc biên độ (magnitude)** với tỉ lệ khá độc lập, trong khi **LoRA** có xu hướng làm biên độ và hướng thay đổi tương quan tuyến tính với nhau. Điều này đôi khi khiến LoRA khó đạt cùng năng lực biểu diễn như Full FT trên các tác vụ suy luận phức tạp.

**Nền tảng toán học:** Tách ma trận trọng số $W \in \mathbb{R}^{d \times k}$ (theo chuẩn `nn.Linear` của PyTorch: `out_features = d`, `in_features = k`) thành hai thành phần:
- **Vector biên độ (magnitude)** theo từng cột: $\mathbf{m} \in \mathbb{R}^{1 \times k}$, khởi tạo bằng chuẩn $L_2$ của từng cột $W_0$:
  $$m_j = \lVert W_{0,:,j} \rVert_2, \qquad j = 1, \dots, k$$
- **Ma trận hướng (directional component):** $V \in \mathbb{R}^{d \times k}$, khởi tạo bằng $V_0 = W_0$.

Khi áp dụng cập nhật hạng thấp kiểu LoRA **chỉ vào thành phần hướng** $V$, ma trận trọng số mới là:
$$W' = \mathbf{m} \odot \frac{V + \Delta V}{\lVert V + \Delta V \rVert_c} = \mathbf{m} \odot \frac{W_0 + \frac{\alpha}{r} B A}{\left\lVert W_0 + \frac{\alpha}{r} B A \right\rVert_c}$$
trong đó:
- $\lVert \cdot \rVert_c$ là **chuẩn Euclid ($L_2$) theo từng cột** (vector-wise norm across columns): với ma trận $U \in \mathbb{R}^{d \times k}$, kết quả là vector hàng $[ \lVert U_{:,1} \rVert_2, \dots, \lVert U_{:,k} \rVert_2 ] \in \mathbb{R}^{1 \times k}$.
- $\odot$ (kèm broadcast theo cột): nhân mỗi cột $j$ đã chuẩn hóa đơn vị với hệ số vô hướng $m_j$.
- $A \in \mathbb{R}^{r \times k}$, $B \in \mathbb{R}^{d \times r}$ là hai ma trận hạng thấp của LoRA ($B$ khởi tạo bằng $0$).
- Khi huấn luyện, cả $\mathbf{m}$, $A$ và $B$ đều được cập nhật (**chỉ thêm đúng $k$ tham số** so với LoRA!), còn $W_0$ vẫn đóng băng.

**Ví dụ tính tay từng bước (ma trận $2 \times 2$):**
Giả sử $W_0 = \begin{bmatrix} 3 & 0 \\ 4 & 5 \end{bmatrix}$ (`d = 2`, `k = 2`).
1. **Khởi tạo:**
   - Cột 1: $[3, 4]^\top \Rightarrow m_1 = \sqrt{3^2 + 4^2} = 5$.
   - Cột 2: $[0, 5]^\top \Rightarrow m_2 = \sqrt{0^2 + 5^2} = 5$.
   - Do đó $\mathbf{m} = [5, 5]$, $V = W_0$. Khi $\Delta V = 0$: $W' = \begin{bmatrix} 5 \cdot \frac{3}{5} & 5 \cdot \frac{0}{5} \\ 5 \cdot \frac{4}{5} & 5 \cdot \frac{5}{5} \end{bmatrix} = W_0$ (giữ nguyên đầu ra bước 0!).
2. **Giả sử sau 1 bước cập nhật**, $\Delta V = \frac{\alpha}{r}BA = \begin{bmatrix} 1 & 0 \\ -1 & 0 \end{bmatrix}$ và biên độ mới học được là $\mathbf{m}' = [6, 5]$:
   - $U = V + \Delta V = \begin{bmatrix} 4 & 0 \\ 3 & 5 \end{bmatrix}$.
   - Chuẩn từng cột: $\lVert U_{:,1} \rVert_2 = \sqrt{4^2 + 3^2} = 5$, $\lVert U_{:,2} \rVert_2 = 5$.
   - Hướng đơn vị: $\hat{U} = \begin{bmatrix} 0.8 & 0 \\ 0.6 & 1 \end{bmatrix}$.
   - Trọng số mới của **DoRA**: $W'_{\text{DoRA}} = \begin{bmatrix} 6 \cdot 0.8 & 5 \cdot 0 \\ 6 \cdot 0.6 & 5 \cdot 1 \end{bmatrix} = \begin{bmatrix} 4.8 & 0 \\ 3.6 & 5 \end{bmatrix}$.
   - *So sánh:* Cột 1 có **biên độ đúng $6.0$** và **hướng $[0.8, 0.6]^\top$** được điều khiển tách biệt! Nếu là **LoRA thuần** ($W_0 + \Delta V = \begin{bmatrix} 4 & 0 \\ 3 & 5 \end{bmatrix}$), biên độ bị khóa cứng theo $\Delta V$ (ở ví dụ này vẫn là $5.0$, không thể vừa xoay hướng vừa phóng to riêng lẻ nếu không đổi cả $\Delta V$).

**So sánh LoRA vs DoRA vs QLoRA:**

| Tiêu chí | LoRA | DoRA | QLoRA |
|---|---|---|---|
| Số tham số train thêm trên $W \in \mathbb{R}^{d \times k}$ | $r(d + k)$ | $r(d + k) + k$ *(rất ít!)* | $r(d + k)$ *(trên base 4-bit)* |
| Điều khiển hướng & biên độ | Gắn chặt với nhau | **Tách rời** ($\mathbf{m}$ vs $V + \Delta V$) | Gắn chặt với nhau |
| Bộ nhớ & tốc độ khi **train** | Nhanh, ít overhead | Chậm hơn và tốn activation hơn một chút *(dùng mẹo `stop_grad`/detach mẫu số $\lVert V + \Delta V \rVert_c$ để giảm VRAM!)* | Tiết kiệm VRAM nhất (4-bit NF4 base) |
| Chi phí khi **inference** (sau khi merge) | **0% thêm** ($W = W_0 + \frac{\alpha}{r}BA$) | **0% thêm** ($W = W'$) | Giải nén khi chưa merge |
| Điều kiện nên dùng | Mặc định tốt, nhanh, nhẹ | Thử khi LoRA tiệm cận giới hạn trên tác vụ suy luận/multimodal (có thể kết hợp QDoRA!) | Khi giới hạn GPU VRAM (1 GPU 16–24 GB) |

**Triển khai minh họa DoRA bằng NumPy thuần (zero GPU):**

```python
import numpy as np


class DoRALinear:
    """Minh họa DoRA (Liu et al., ICML 2024) tách magnitude m và direction V."""

    def __init__(self, W0: np.ndarray, r: int = 4, alpha: float = 8.0, seed: int = 0):
        rng = np.random.default_rng(seed)
        self.W0 = W0.copy()
        d_out, d_in = W0.shape
        self.scale = alpha / r
        self.eps = 1e-12
        # Magnitude theo từng cột: shape (1, d_in)
        self.m = np.linalg.norm(W0, axis=0, keepdims=True)
        self.A = rng.normal(0.0, 0.02, size=(r, d_in))
        self.B = np.zeros((d_out, r))

    def effective_weight(self) -> np.ndarray:
        U = self.W0 + self.scale * (self.B @ self.A)
        col_norm = np.linalg.norm(U, axis=0, keepdims=True) + self.eps
        return self.m * (U / col_norm)

    def forward(self, x: np.ndarray) -> np.ndarray:
        return x @ self.effective_weight().T

    def step_mse(self, x: np.ndarray, y_target: np.ndarray, lr: float = 0.05) -> float:
        """1 bước SGD với xấp xỉ stop-gradient trên col_norm (giống tùy chọn tiết kiệm RAM của DoRA)."""
        U = self.W0 + self.scale * (self.B @ self.A)
        col_norm = np.linalg.norm(U, axis=0, keepdims=True) + self.eps
        U_hat = U / col_norm
        W_eff = self.m * U_hat

        err = x @ W_eff.T - y_target
        loss = float(np.mean(err ** 2))
        grad_y = (2.0 / err.size) * err
        grad_W = grad_y.T @ x

        # Gradient theo m (dùng công thức chính xác)
        grad_m = np.sum(grad_W * U_hat, axis=0, keepdims=True)
        # Xấp xỉ detach(col_norm) khi truyền gradient ngược vào U = W0 + scale * (B @ A)
        grad_U = grad_W * (self.m / col_norm)
        grad_B = self.scale * (grad_U @ self.A.T)
        grad_A = self.scale * (self.B.T @ grad_U)

        self.m -= lr * grad_m
        self.B -= lr * grad_B
        self.A -= lr * grad_A
        return loss
```

> **Lưu ý học thuật:** Trong `step_mse` trên, việc coi `col_norm` là hằng số khi tính `grad_U` là mẹo **gradient detachment** được đề xuất trong chính bài báo DoRA (Mục 4.2) để giảm ~24% bộ nhớ activation khi huấn luyện; nếu muốn đạo hàm chính xác đầy đủ của phép chuẩn hóa $L_2$, bạn cần trừ thêm hình chiếu theo phương cột: $\nabla_U \leftarrow \frac{\mathbf{m}}{\lVert U \rVert_c}\left(\nabla_W - \hat{U}\langle \nabla_W, \hat{U} \rangle_c\right)$.

### 3.4. Bảng công thức ước lượng nhanh VRAM

| Chế độ | VRAM xấp xỉ cho 1 tham số (chưa tính activation) | Model 8B |
|---|---|---|
| Inference FP16 / BF16 | ~2 bytes | ~16–19 GB |
| Inference INT4 (AWQ/GPTQ/GGUF) | ~0.5–0.7 bytes | ~5–6 GB |
| Full Fine-tune (AdamW, mixed precision) | ~16–18 bytes *(weights + grads + 2 optimizer states)* | **~130–145 GB** |
| **LoRA (BF16 base)** | ~2.5 bytes | ~22–28 GB |
| **QLoRA (4-bit NF4 base)** | ~0.7–1 byte (+ activations) | **~8–14 GB** |

*(Ghi chú: các con số trên là ước lượng lý thuyết bậc độ lớn; VRAM thực tế còn tăng đáng kể theo `batch_size`, `max_length`, `KV cache` và có bật `gradient_checkpointing` hay không.)*

### 3.5. Siêu tham số LoRA khuyến nghị để bắt đầu

| Tham số | Giá trị khởi đầu hợp lý | Lưu ý |
|---|---|---|
| `r` (rank) | `8`, `16` (tác vụ hẹp/format) · `32`, `64` (nhiệm vụ phức tạp/kiến thức domain) | Quá lớn dễ overfit trên dataset nhỏ |
| `lora_alpha` | Thường `2 * r` (hoặc `= r`) | Điều khiển hệ số khuếch đại $\alpha/r$ |
| `target_modules` | **`all-linear`** (`q,k,v,o,gate,up,down_proj`) | Thường đạt chất lượng tốt hơn so với chỉ gắn vào `q_proj, v_proj` |
| `lora_dropout` | `0.05` (dữ liệu ít có thể `0.1`) | Giảm overfit |
| `learning_rate` | `1e-4` đến `2e-4` (LoRA/QLoRA); Full FT nhỏ hơn ~10× (`1e-5`–`2e-5`) | Dùng Cosine scheduler + Warmup ~5% |
| `epochs` | `1 – 3` epoch | Dễ overfit sau epoch 3 — theo dõi val loss |

---

## 4. Code mẫu PyTorch / HuggingFace / PEFT / TRL (QLoRA SFT)

> **Trạng thái kiểm thử (theo Audit `H2`):** Script GPU dưới đây **chưa được kiểm thử runtime trong môi trường kiểm định** (máy kiểm định không có GPU CUDA, `torch`, `peft`, `trl`, `bitsandbytes`). Lưu ý ghim phiên bản trước khi chạy vì API `trl` thay đổi nhanh:
> - `transformers >= 4.41` (dùng `eval_strategy` thay vì `evaluation_strategy` cũ).
> - `trl >= 0.16`: tham số `max_seq_length` trong `SFTConfig` đã được đổi thành **`max_length`**.
> - Có thể bật `use_dora=True` trong `LoraConfig` (trên `peft >= 0.10`) để chạy DoRA thay vì LoRA chuẩn.

```python
# Ví dụ tham chiếu: pip install "torch>=2.3" "transformers>=4.46" "datasets>=3.0" "peft>=0.13" "trl>=0.16" "bitsandbytes>=0.44" "accelerate>=1.0"
import torch
from datasets import load_dataset
from peft import LoraConfig, prepare_model_for_kbit_training
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
from trl import SFTConfig, SFTTrainer

MODEL_ID = "Qwen/Qwen2.5-7B-Instruct"

# 1. Cấu hình lượng tử hóa 4-bit NF4 (QLoRA)
bnb_config = BitsAndBytesConfig(
    load_in_4bit=True,
    bnb_4bit_quant_type="nf4",
    bnb_4bit_use_double_quant=True,
    bnb_4bit_compute_dtype=torch.bfloat16,  # T4 cũ không hỗ trợ bf16 -> dùng torch.float16
)

tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)
if tokenizer.pad_token is None:
    tokenizer.pad_token = tokenizer.eos_token

model = AutoModelForCausalLM.from_pretrained(
    MODEL_ID,
    quantization_config=bnb_config,
    device_map="auto",
)
model.config.use_cache = False  # bắt buộc tắt KV cache khi bật gradient checkpointing
model = prepare_model_for_kbit_training(model)

# 2. Cấu hình LoRA gắn vào toàn bộ lớp Linear
peft_config = LoraConfig(
    r=16,
    lora_alpha=32,
    lora_dropout=0.05,
    bias="none",
    task_type="CAUSAL_LM",
    target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
)

# 3. Load dataset JSONL có trường "messages" (đã tách train/val!)
dataset = load_dataset("json", data_files={"train": "train.jsonl", "val": "val.jsonl"})

# 4. Huấn luyện với SFTTrainer
train_args = SFTConfig(
    output_dir="./outputs/qwen-qlora",
    num_train_epochs=2,
    per_device_train_batch_size=2,
    gradient_accumulation_steps=8,     # batch hiệu dụng = 16
    learning_rate=2e-4,
    lr_scheduler_type="cosine",
    warmup_ratio=0.05,
    bf16=True,
    gradient_checkpointing=True,
    max_length=2048,  # trl < 0.16 dùng max_seq_length
    logging_steps=10,
    eval_strategy="steps",
    eval_steps=50,
    save_strategy="steps",
    save_steps=50,
    load_best_model_at_end=True,
    report_to="none",
)

trainer = SFTTrainer(
    model=model,
    args=train_args,
    train_dataset=dataset["train"],
    eval_dataset=dataset["val"],
    processing_class=tokenizer,
    peft_config=peft_config,
)
trainer.train()

# Chỉ lưu adapter (~vài chục–trăm MB). Khi cần deploy độc lập thì gọi merge_and_unload().
trainer.model.save_pretrained("./outputs/qwen-qlora-adapter")
tokenizer.save_pretrained("./outputs/qwen-qlora-adapter")
```

> **Mẹo tăng tốc thực tế (chưa benchmark nội bộ):** Các thư viện tối ưu kernel như **Unsloth** thường giảm thời gian huấn luyện QLoRA và tiêu thụ VRAM so với script HuggingFace thuần (mức cải thiện cụ thể phụ thuộc vào model, GPU và độ dài chuỗi).

---

### 4.1. Giải thích từng bước trong script QLoRA (`SFTTrainer`)

| Khối code / Hàm | Vai trò & Vì sao bắt buộc? |
|---|---|
| `BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4")` | Nén trọng số gốc $W_0$ xuống **4-bit NormalFloat**, bật *double quantization* và tính toán ở `bfloat16` (T4 cũ đổi sang `float16`) → giảm VRAM từ ~140 GB xuống còn **~10–14 GB**. |
| `model.config.use_cache = False` | Tắt KV Cache lúc huấn luyện — bắt buộc khi bật `gradient_checkpointing` để không lỗi & không tốn RAM thừa. |
| `prepare_model_for_kbit_training(model)` | Đóng băng base weights, chuyển các lớp LayerNorm/output sang độ chính xác cao hơn giúp train QLoRA ổn định không nổ gradient. |
| `LoraConfig(r=16, lora_alpha=32, target_modules=...)` | Gắn adapter hạng thấp vào toàn bộ lớp Linear (`q,k,v,o,gate,up,down_proj`) — chất lượng vượt trội so với chỉ gắn `q, v`. |
| `SFTConfig(...)` & `SFTTrainer(...)` | Quản lý batch hiệu dụng (`2 × 8 = 16`), cosine LR scheduler có warmup 5%, tự đánh giá `eval_steps=50` và giữ lại checkpoint tốt nhất (`load_best_model_at_end=True`). |
| `trainer.model.save_pretrained(...)` | Chỉ lưu **trọng số adapter** (~vài chục–trăm MB) thay vì copy cả model 16 GB. |

### 4.2. Thực hành từ đầu: Tự code lớp LoRA bằng NumPy thuần (không cần GPU!)

```python
"""Phase 06: LoRA forward + manual backward + merge in pure NumPy (zero GPU required)."""
import numpy as np


class LoRALinear:
    def __init__(self, W0: np.ndarray, r: int = 4, alpha: float = 8.0, seed: int = 0):
        rng = np.random.default_rng(seed)
        self.W0 = W0.copy()
        d_out, d_in = W0.shape
        self.r = r
        self.scale = alpha / r
        self.A = rng.normal(0.0, 0.02, size=(r, d_in))
        self.B = np.zeros((d_out, r))  # B=0 => delta_W=0 at step 0!

    def trainable_params(self) -> int:
        return self.A.size + self.B.size

    def base_params(self) -> int:
        return self.W0.size

    def forward(self, x: np.ndarray) -> np.ndarray:
        return x @ self.W0.T + self.scale * ((x @ self.A.T) @ self.B.T)

    def step_mse(self, x: np.ndarray, y_target: np.ndarray, lr: float = 0.05) -> float:
        h = x @ self.A.T
        y_pred = x @ self.W0.T + self.scale * (h @ self.B.T)
        err = y_pred - y_target
        loss = float(np.mean(err ** 2))
        grad_y = (2.0 / err.size) * err
        grad_B = self.scale * (grad_y.T @ h)
        grad_h = self.scale * (grad_y @ self.B)
        grad_A = grad_h.T @ x
        self.B -= lr * grad_B
        self.A -= lr * grad_A
        return loss

    def merge(self) -> np.ndarray:
        return self.W0 + self.scale * (self.B @ self.A)


def main() -> None:
    rng = np.random.default_rng(7)
    d_in, d_out, r = 64, 64, 4
    W0 = rng.normal(0.0, 0.1, size=(d_out, d_in))
    lora = LoRALinear(W0, r=r, alpha=8.0)

    x = rng.normal(0.0, 1.0, size=(32, d_in))
    # Verify exact identity at initialization (delta_W == 0)
    assert np.allclose(lora.forward(x), x @ W0.T)

    # Create a low-rank adaptation target
    true_delta = rng.normal(0.0, 0.2, size=(d_out, 2)) @ rng.normal(0.0, 0.2, size=(2, d_in))
    y_target = x @ (W0 + true_delta).T

    loss_start = lora.step_mse(x, y_target, lr=0.5)
    loss_end = loss_start
    for _ in range(400):
        loss_end = lora.step_mse(x, y_target, lr=0.5)

    # Verify merged weights produce identical output with ZERO extra runtime latency
    W_merged = lora.merge()
    assert np.allclose(lora.forward(x), x @ W_merged.T, atol=1e-10)
    assert loss_end < loss_start * 0.05

    ratio = lora.trainable_params() / lora.base_params() * 100
    print(f"Base params: {lora.base_params()} | LoRA trainable (r={r}): {lora.trainable_params()} ({ratio:.1f}%)")
    print(f"MSE loss: {loss_start:.6f} -> {loss_end:.6f}")
    print("Merge equivalence verified (atol=1e-10)")
    print("ALL CHECKS PASSED")


if __name__ == "__main__":
    main()
```

#### Giải thích từng phương thức của `LoRALinear`

| Phương thức | Chức năng chính | Ý nghĩa toán học / kỹ thuật |
|---|---|---|
| `__init__(W0, r, alpha)` | Đóng băng $W_0$, khởi tạo $A \sim \mathcal N(0, 0.02)$ và **$B = 0$** | Đảm bảo ngay ở bước 0 thì $\Delta W = \frac{\alpha}{r}BA = 0$ (giữ nguyên năng lực gốc của model), nhưng vẫn phá đối xứng để gradient truyền được vào $B$! |
| `trainable_params()` / `base_params()` | Đếm số tham số cần học vs tổng tham số gốc | Cho thấy rõ tỉ lệ giảm mạnh (từ $d_{out} \times d_{in}$ xuống $r(d_{in}+d_{out})$). |
| `forward(x)` | Tính $x W_0^\top + \frac{\alpha}{r} (x A^\top) B^\top$ | Tách nhánh adapter song song, không sửa trực tiếp vào $W_0$. |
| `step_mse(x, y_target, lr)` | Tính đạo hàm ngược thủ công cho `B` và `A`, cập nhật bằng SGD | Giúp hiểu chính xác backpropagation qua LoRA trong khi `W0` đứng yên. |
| `merge()` | Gộp thành $W_{merged} = W_0 + \frac{\alpha}{r} B A$ | Sau khi train xong, gộp thẳng vào trọng số gốc → **tốn 0% độ trễ thêm lúc suy luận**! |

#### Pseudocode chuẩn & Đối chiếu bản NumPy tự cài vs HuggingFace `peft`

```text
ALGORITHM LoRA_Forward_Backward_Step(X, Y_target, W0_frozen, A, B, alpha, r, lr):
  scale  <- alpha / r
  H      <- X @ A^T                         // chiếu xuống không gian hạng thấp r: (batch, r)
  Y_pred <- X @ W0_frozen^T + scale*(H @ B^T)
  grad_Y <- dLoss_dY(Y_pred, Y_target)      // (batch, d_out)
  grad_B <- scale * (grad_Y^T @ H)          // W0_frozen không cần tính và không lưu grad!
  grad_A <- scale * ((grad_Y @ B)^T @ X)
  B <- B - lr * grad_B;  A <- A - lr * grad_A
```

| Khía cạnh | `LoRALinear` / `DoRALinear` (NumPy thuần) | Thư viện `peft` + `bitsandbytes` + `trl` (PyTorch/CUDA) |
|---|---|---|
| Đạo hàm & Optimizer | Tính tay gradient MSE với SGD phẳng | Autograd tự động trên đồ thị bất kỳ, AdamW 8-bit / PagedAdamW32bit, gradient clipping & cosine warmup |
| Quản lý bộ nhớ gốc $W_0$ | Giữ mảng `float64` đầy đủ trong CPU RAM | Nén `NF4` 4-bit trên GPU VRAM, dequantize theo từng tile trong CUDA kernel, kết hợp `gradient_checkpointing` |
| Phục vụ đa khách hàng | Gộp cứng `merge()` ra 1 ma trận duy nhất | Hỗ trợ cả `merge_and_unload()` lẫn **Multi-LoRA batching** (1 base model phục vụ hàng chục adapter khác nhau trong cùng 1 batch trên `vLLM`/`SGLang`) |

---

## 5. Toàn cảnh Post-Training hiện đại (Sau bước SFT)

SFT chỉ dạy model *"bắt chước câu trả lời đúng"*. Để model **ưu tiên câu trả lời tốt, tránh câu trả lời tệ và học lập luận sâu**, người ta dùng thêm giai đoạn **Alignment / Post-training**:

| Phương pháp | Dữ liệu cần | Bản chất ngắn gọn |
|---|---|---|
| **RLHF (PPO)** | Cặp `(chosen, rejected)` → train Reward Model → tối ưu policy bằng PPO | Kinh điển (InstructGPT/ChatGPT); hiệu quả nhưng **khó train, tốn 4 model trong VRAM** |
| **DPO** *(Direct Preference Optimization)* | Cặp `(prompt, chosen, rejected)` | Bỏ Reward Model & PPO, tối ưu trực tiếp bằng loss tương tự phân lớp nhị phân — **đơn giản, ổn định, chuẩn công nghiệp cho alignment nhẹ** |
| **ORPO / SimPO** | Cặp `(chosen, rejected)` | Không cần giữ *reference model* thứ hai → tiết kiệm VRAM hơn DPO |
| **RLVR / GRPO** *(DeepSeek-R1)* | Prompt có **đáp án kiểm chứng được tự động** (toán, code unit test, JSON schema) | Không cần Critic model (dùng trung bình phần thưởng theo nhóm *group*); sinh ra các mô hình **reasoning** mạnh mẽ |

---

## 6. Bảng khắc phục sự cố thường gặp (Troubleshooting)

| Sự cố | Nguyên nhân | Cách khắc phục |
|---|---|---|
| **Model trả lời lặp vô tận, không chịu dừng** | `pad_token == eos_token` bị mask mất luôn token `<EOS>` hoặc sai chat template! | Kiểm tra lại template, đảm bảo `<EOS>` được giữ lại trong labels và không bị cắt mất do `max_seq_length` |
| **Val loss tăng vọt sau vài trăm bước (Overfit / Catastrophic Forgetting)** | Train quá nhiều epoch, LR quá cao, dataset quá hẹp | Giảm epoch (1–2), hạ LR, tăng `lora_dropout`/`weight_decay`, **trộn thêm ~10–20% dữ liệu hội thoại tổng quát** (replay data) |
| **Train loss giảm rất đẹp nhưng model vẫn kém khi chạy eval thật** | Tính loss cả trên prompt hệ thống lặp đi lặp lại; hoặc data leakage; hoặc định dạng lúc inference khác lúc train | Bật **completion-only loss**, so sánh y hệt string sau `apply_chat_template` ở lúc train vs lúc infer |
| **`CUDA Out Of Memory (OOM)`** | `max_seq_length` lớn, batch size lớn | Bật `gradient_checkpointing`, giảm `per_device_train_batch_size` (tăng `gradient_accumulation_steps`), dùng QLoRA 4-bit, bật **FlashAttention-2** |
| **Merge adapter xong chất lượng tụt mạnh** | Merge trực tiếp vào model 4-bit thay vì model gốc BF16/FP16 | Luôn load lại **base model BF16/FP16 gốc**, gắn adapter rồi mới `merge_and_unload()` (sau đó mới quantize nếu muốn!) |

---

## 7. Bài tập thực hành (Lab 6 — Dự án Portfolio #3)

1. Chuẩn bị 500–1.000 mẫu `train.jsonl` / `val.jsonl` cho 1 tác vụ cụ thể (ví dụ: trích xuất JSON hóa đơn tiếng Việt hoặc sinh SQL).
2. Đo baseline trên **model gốc (zero-shot/few-shot)** bằng tập test 100 mẫu giữ riêng.
3. Chạy QLoRA SFT (`r=16`, `all-linear`, 2 epoch) trên Colab L4/T4 hoặc GPU cá nhân.
4. So sánh bảng kết quả **trước vs sau fine-tune**: Độ chính xác JSON, F1/Exact Match, độ trễ và chi phí suy luận trên 1.000 request! *(Đây là bảng số liệu nhà tuyển dụng AI thích nhất trong CV.)*

---

## 8. Câu hỏi phỏng vấn nhanh

1. **Khi nào bạn từ chối yêu cầu fine-tune của sếp?**
   → Khi bài toán cần cập nhật sự thật thường xuyên (dùng RAG), chưa có eval set để đo cải thiện, hoặc prompt tốt trên model API đã đạt KPI với chi phí chấp nhận được.
2. **Tại sao LoRA khởi tạo $B = 0$ còn $A$ ngẫu nhiên (không phải cả hai bằng 0)?**
   → Để $\Delta W = BA = 0$ ngay bước 0 (không phá đầu ra gốc của model). Với $\nabla_B \mathcal{L} = \frac{\alpha}{r}(\nabla_W \mathcal{L}) A^\top$ và $\nabla_A \mathcal{L} = \frac{\alpha}{r} B^\top (\nabla_W \mathcal{L})$: tại bước 0 do $B = 0$ nên $\nabla_A = 0$ còn $\nabla_B \ne 0$ (nhờ $A$ ngẫu nhiên khác 0). Nhờ vậy $B$ cập nhật trước ở bước 0, và từ bước 1 trở đi cả $A$ lẫn $B$ đều nhận gradient khác 0! Nếu cả $A=0$ và $B=0$ thì gradient cả hai đều bằng 0 và không bao giờ học được.
3. **Điểm khác biệt cốt lõi giữa DPO và RLHF (PPO)?**
   → PPO cần train riêng Reward Model rồi chạy vòng lặp RL trực tuyến (phức tạp, bất ổn, ngốn VRAM). DPO biến đổi toán học mục tiêu RLHF thành một hàm loss có dạng đóng trực tiếp trên dữ liệu cặp `(chosen, rejected)` mà không cần Reward Model hay bước sampling RL.

---

## 9. Đánh giá năng lực & Tài liệu tham khảo gốc

- 📝 **Bài tập tự luyện (Tính tay + Code + Phân tích lỗi):** [exercises/exercises.md](exercises/exercises.md)
- ✅ **Lời giải chi tiết & Giải thích đáp án nhiễu:** [solutions/solutions.md](solutions/solutions.md)
- 📚 **Danh mục bài báo gốc & Tài liệu chính thống:** [references.md](references.md)

---
⬅️ [Bài 5 – AI Agents, Tool Calling & MCP](../05-agents-tools-and-mcp/README.md) · ➡️ [Bài 7 – Evaluation, Observability & Guardrails](../07-evals-observability-and-guardrails/README.md)
