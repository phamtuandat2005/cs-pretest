# Bài 6. FINE-TUNING, PEFT (LoRA / QLoRA) & POST-TRAINING

> **Mục tiêu:** Biết chính xác **khi nào nên (và KHÔNG nên) Fine-tune**, nắm vững quy trình chuẩn bị dữ liệu SFT chất lượng cao, toán học & siêu tham số của **LoRA / QLoRA**, bức tranh **Post-training (DPO / RLHF / GRPO)**, ước lượng VRAM và cách tự sửa lỗi khi loss bị nổ hoặc model "học ngu đi".
>
> ⬅️ [Bài 5 – AI Agents, Tool Calling & MCP](../05-agents-tools-and-mcp/README.md) · ➡️ [Bài 7 – Evaluation, Observability & Guardrails](../07-evals-observability-and-guardrails/README.md)

---

## 1. Cây quyết định sống còn: Prompt vs RAG vs Fine-Tuning

Sai lầm tốn tiền nhất của người mới là *"chưa kịp làm Prompt & RAG đã đòi Fine-tune!"*.

| Mục tiêu của bạn | Dùng Prompting? | Dùng RAG? | Dùng Fine-tuning? |
|---|---|---|---|
| **Cập nhật kiến thức mới / thay đổi hàng ngày** (giá, chính sách, tài liệu nội bộ) | ❌ | ✅ **Tốt nhất** | ❌ (Fine-tune rất tệ để nạp sự kiện thay đổi liên tục!) |
| **Chỉnh văn phong, định dạng đặc thù, ngôn ngữ chuyên ngành** | ⚠️ (ổn với few-shot) | ❌ | ✅ **Rất tốt** |
| **Ép độ chính xác & giảm chi phí/độ trễ** (thay prompt 3.000 token + model lớn bằng **model nhỏ 3B–8B** chạy nhanh gấp 10×) | ❌ | ❌ | ✅ **Cực kỳ đáng giá (Distillation!)** |
| **Dạy kỹ năng/nhiệm vụ hẹp** (SQL nội bộ, NER y khoa, tool-calling schema riêng) | ⚠️ | ⚠️ (đưa schema) | ✅ **Rất tốt** |
| **Giảm Hallucination về dữ liệu công ty** | ⚠️ | ✅ **Tốt nhất** (grounding) | ⚠️ (chỉ dạy cách từ chối khi thiếu context) |

> **Quy tắc thực chiến:** Thứ tự luôn là **Prompt + Structured Output → Eval → RAG → (vẫn chưa đạt chất lượng/tốc độ/chi phí?) → Fine-tune**. Thực tế hay kết hợp **RAG + Fine-tune** (RAG cung cấp sự thật mới nhất, Fine-tune dạy model đọc context đó và trả lời đúng chuẩn công ty!).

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

Full fine-tuning một model 7B–8B ở FP16/AdamW cần **~110–130 GB VRAM** (phải thuê nhiều GPU H100/A100). **PEFT (Parameter-Efficient Fine-Tuning)** giải quyết triệt để vấn đề này.

### 3.1. LoRA (Low-Rank Adaptation)

![Cơ chế LoRA và so sánh VRAM](../../../images/ai_lora_vram.png)

Đóng băng ma trận trọng số gốc $W_0 \in \mathbb R^{d \times k}$, chỉ học ma trận cập nhật hạng thấp:
$$W = W_0 + \Delta W = W_0 + \frac{\alpha}{r}\, B A,\qquad A \in \mathbb R^{r \times k},\ B \in \mathbb R^{d \times r},\ r \ll \min(d, k)$$

- Khởi tạo $A \sim \mathcal N(0, \sigma^2)$, **$B = 0$** → tại bước 0, $\Delta W = 0$ (mô hình giữ nguyên năng lực gốc).
- **Giảm >99% tham số cần train** (ví dụ $4096 \times 4096 \approx 16.7\text{M}$ xuống còn $r=16 \Rightarrow 16\cdot(4096+4096) \approx 131\text{K}$!).
- **Không tốn thêm độ trễ khi inference** nếu merge trọng số ($W = W_0 + \frac{\alpha}{r}BA$) trước khi deploy. Hoặc giữ 1 base model và gắn **nhiều LoRA adapter** phục vụ nhiều khách hàng/tác vụ (*multi-LoRA serving* trên vLLM)!

### 3.2. QLoRA (Quantized LoRA)

- Lượng tử hóa trọng số gốc $W_0$ xuống **4-bit NormalFloat (NF4)** + *Double Quantization* + *Paged Optimizers*.
- Khi forward/backward thì giải nén tạm lên BF16/FP16 để nhân với adapter $BA$.
- **Kết quả kỳ diệu:** Fine-tune model **7B–8B chỉ cần ~8–16 GB VRAM** (chạy thoải mái trên 1 GPU RTX 3090/4090 hoặc Google Colab T4/L4!).

### 3.3. Bảng công thức ước lượng nhanh VRAM

| Chế độ | VRAM xấp xỉ cho 1 tham số (chưa tính activation) | Model 8B |
|---|---|---|
| Inference FP16 / BF16 | ~2 bytes | ~16–19 GB |
| Inference INT4 (AWQ/GPTQ/GGUF) | ~0.5–0.7 bytes | ~5–6 GB |
| Full Fine-tune (AdamW, mixed precision) | ~16–18 bytes *(weights + grads + 2 optimizer states)* | **~130–145 GB** |
| **LoRA (BF16 base)** | ~2.5 bytes | ~22–28 GB |
| **QLoRA (4-bit NF4 base)** | ~0.7–1 byte (+ activations) | **~8–14 GB** |

### 3.4. Siêu tham số LoRA khuyến nghị để bắt đầu

| Tham số | Giá trị khởi đầu tốt | Lưu ý |
|---|---|---|
| `r` (rank) | `8`, `16` (tác vụ hẹp/format) · `32`, `64` (nhiệm vụ phức tạp/kiến thức domain) | Quá lớn dễ overfit trên dataset nhỏ |
| `lora_alpha` | Thường `2 * r` (hoặc `= r`) | Điều khiển hệ số khuếch đại $\alpha/r$ |
| `target_modules` | **`all-linear`** (`q,k,v,o,gate,up,down_proj`) | Tốt hơn nhiều so với chỉ gắn vào `q_proj, v_proj`! |
| `lora_dropout` | `0.05` (dữ liệu ít có thể `0.1`) | Giảm overfit |
| `learning_rate` | `1e-4` đến `2e-4` (LoRA/QLoRA); Full FT nhỏ hơn 10× (`1e-5`–`2e-5`) | Dùng **Cosine scheduler + Warmup 5%** |
| `epochs` | `1 – 3` epoch | Rất dễ overfit sau epoch 3 — luôn theo dõi val loss! |

---

## 4. Code mẫu PyTorch / HuggingFace / PEFT / TRL (QLoRA SFT)

```python
# pip install torch transformers datasets peft trl bitsandbytes accelerate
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
    max_seq_length=2048,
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

> **Mẹo tăng tốc thực tế:** Dùng **Unsloth** có thể giúp train QLoRA nhanh hơn ~2× và tiết kiệm thêm ~30–50% VRAM so với script HuggingFace thuần.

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
   → Để $\Delta W = BA = 0$ ngay bước 0 (không phá đầu ra gốc của model), nhưng vẫn phá đối xứng để gradient truyền được vào $B$ ngay bước 1! Nếu cả $A=0$ và $B=0$ thì gradient cả hai đều bằng 0 và không học được.
3. **Điểm khác biệt cốt lõi giữa DPO và RLHF (PPO)?**
   → PPO cần train riêng Reward Model rồi chạy vòng lặp RL trực tuyến (phức tạp, bất ổn, ngốn VRAM). DPO biến đổi toán học mục tiêu RLHF thành một hàm loss có dạng đóng trực tiếp trên dữ liệu cặp `(chosen, rejected)` mà không cần Reward Model hay bước sampling RL.

---
⬅️ [Bài 5 – AI Agents, Tool Calling & MCP](../05-agents-tools-and-mcp/README.md) · ➡️ [Bài 7 – Evaluation, Observability & Guardrails](../07-evals-observability-and-guardrails/README.md)
