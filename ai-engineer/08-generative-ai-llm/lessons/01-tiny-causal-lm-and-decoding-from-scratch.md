# Bài 01. Xây dựng Tiny Causal LM, Decoding (`Temp`, `Top-k`, `Top-p`) & KV Cache

> **Một câu tóm tắt cốt lõi:** Quá trình tiền huấn luyện (*Pretraining*) LLM cực kỳ tối giản về mục tiêu — chỉ dạy mạng **dự đoán token tiếp theo (*Next-Token Prediction / Causal Language Modeling*)** bằng `Cross-Entropy`; toàn bộ hành vi sáng tạo hay chính xác lúc suy luận (*Inference*) đến từ thuật toán chọn mẫu (**Decoding**) và bộ nhớ đệm tăng tốc (**`KV Cache`**)!

- **Mục tiêu học tập (Learning Objectives):**
  - Tự huấn luyện một **mô hình ngôn ngữ tự hồi quy mini (`Tiny Bigram + MLP Causal LM`)** bằng thuần NumPy từ con số 0 và sinh văn bản thực tế.
  - Tự cài đặt chính xác 3 cơ chế điều khiển sinh token: **`Temperature` ($T$)**, **`Top-k`** và **`Top-p` (*Nucleus Sampling* — Holtzman et al., ICLR 2020)**.
  - Tính chính xác dung lượng **`KV Cache` VRAM** theo công thức $2 \cdot L \cdot n_{\text{kv}} \cdot d_h \cdot S \cdot B \cdot b$ và giải thích vì sao **`GQA` (*Grouped-Query Attention*)** giảm tới `4–8×` VRAM ngữ cảnh dài!
- **Kiến thức tiên quyết (Prerequisites):** [Module 07 – Bài 04 & 05 (Causal Transformer)](../../07-natural-language-processing/README.md).
- **Thời lượng tự học ước tính:** ~80 phút.

---

## 1. Giải phẫu Decoding & `KV Cache`

1. **Temperature ($T > 0$):** Chia logits cho $T$ trước khi qua Softmax: $p_i = \operatorname{softmax}(z_i / T)$.
   - $T \to 0^+$: Đỉnh xác suất nhọn tuyệt đối $\to$ **Greedy Decoding** ($\arg\max_i z_i$, tất định, thích hợp trích xuất JSON/code).
   - $T > 1$: Phẳng hóa phân phối $\to$ sáng tạo hơn nhưng dễ sinh từ vô nghĩa (*hallucination*).
2. **Top-k vs Top-p (*Nucleus Sampling*):**
   - **Top-k:** Chỉ giữ lại $k$ token có xác suất cao nhất (rủi ro: nếu phân phối đã cực nhọn `[0.95, 0.02, ...]`, `top-k=50` vẫn nhét 49 token rác vào; nếu phẳng đều thì cắt cụt quá mạnh!).
   - **Top-p:** Chọn **tập nhỏ nhất các token đứng đầu sao cho tổng xác suất tích lũy $\ge p$** (vd `0.90`) — tự động co gọn khi mô hình tự tin và mở rộng khi câu có nhiều cách tiếp nối hợp lý!
3. **Công thức `KV Cache` (tại sao ngữ cảnh dài `128K` ăn hết VRAM?):** Khi sinh token thứ `t`, các vector **Key (`K`) và Value (`V`)** của các token `0 .. t-1` **không hề thay đổi** nên được lưu lại trên VRAM thay vì tính lại từ đầu (hạ độ phức tạp sinh $T$ token từ $O(T^3)$ xuống $O(T^2)$!). Số byte VRAM tiêu thụ:
   $$\text{Bytes}_{\text{KV}} = \underbrace{2}_{\text{K và V}} \times L_{\text{layers}} \times n_{\text{kv\_heads}} \times d_{\text{head}} \times T_{\text{seq}} \times B_{\text{batch}} \times \text{bytes\_per\_elem}$$

---

## 2. Triển khai Từ Đầu: Huấn luyện `TinyCausalLM`, Sampling (`Temp`/`Top-k`/`Top-p`) & `KV Cache` Estimator

```python
from __future__ import annotations
import math
import numpy as np


def sample_next_token(
    logits: np.ndarray,
    temperature: float = 1.0,
    top_k: int | None = None,
    top_p: float | None = None,
    rng: np.random.Generator | None = None,
) -> int:
    """Lấy mẫu token tiếp theo chuẩn từ logits (V,) hỗ trợ Greedy (T=0), Temperature, Top-k & Top-p."""
    z = np.asarray(logits, dtype=np.float64).copy()
    if temperature <= 0.0:
        return int(np.argmax(z))
    z /= temperature

    if top_k is not None and 0 < top_k < len(z):
        cutoff = np.partition(z, len(z) - top_k)[len(z) - top_k]
        z = np.where(z < cutoff, -1e9, z)

    m = np.max(z)
    probs = np.exp(z - m)
    probs /= np.sum(probs)

    if top_p is not None and 0.0 < top_p < 1.0:
        order = np.argsort(-probs)
        sorted_probs = probs[order]
        cum_probs = np.cumsum(sorted_probs)
        # Giữ lại ít nhất token xác suất cao nhất (vị trí 0) dù tự nó đã >= top_p!
        remove_mask = cum_probs - sorted_probs >= top_p
        sorted_probs = np.where(remove_mask, 0.0, sorted_probs)
        probs = np.zeros_like(probs)
        probs[order] = sorted_probs / np.sum(sorted_probs)

    generator = rng or np.random.default_rng()
    return int(generator.choice(len(probs), p=probs))


def kv_cache_gib(
    num_layers: int,
    num_kv_heads: int,
    head_dim: int,
    seq_len: int,
    batch_size: int = 1,
    bytes_per_elem: int = 2,
) -> float:
    """Tính dung lượng KV Cache theo GiB (chia 2^30). Với BF16/FP16: bytes_per_elem = 2."""
    total_bytes = 2 * num_layers * num_kv_heads * head_dim * seq_len * batch_size * bytes_per_elem
    return total_bytes / float(2 ** 30)


def train_tiny_causal_bigram_lm(text: str, steps: int = 300, lr: float = 0.8) -> tuple[np.ndarray, list[str], float]:
    """Huấn luyện mô hình ngôn ngữ tự hồi quy ký tự (Cross-Entropy Next-Token Prediction) bằng NumPy."""
    chars = sorted(set(text))
    c2i = {c: i for i, c in enumerate(chars)}
    V = len(chars)
    ids = np.array([c2i[c] for c in text], dtype=np.int64)
    x_idx, y_idx = ids[:-1], ids[1:]
    N = len(x_idx)

    # Trọng số logits W[curr_char, next_char]
    W = np.zeros((V, V), dtype=np.float64)
    loss_final = 0.0
    for _ in range(steps):
        logits = W[x_idx]
        m = np.max(logits, axis=1, keepdims=True)
        exp_s = np.exp(logits - m)
        sum_exp = np.sum(exp_s, axis=1, keepdims=True)
        probs = exp_s / sum_exp
        log_p = (logits - m) - np.log(sum_exp)
        loss_final = float(-np.mean(log_p[np.arange(N), y_idx]))

        dlogits = probs.copy()
        dlogits[np.arange(N), y_idx] -= 1.0
        dlogits /= float(N)
        grad_W = np.zeros_like(W)
        np.add.at(grad_W, x_idx, dlogits)
        W -= lr * grad_W
    return W, chars, loss_final


if __name__ == "__main__":
    # 1. Huấn luyện Tiny Causal LM trên câu lặp -> Loss phải giảm sâu về sát ngưỡng entropy tối thiểu (~0.56 do nhánh 'u ' -> d/g và khoảng trắng)!
    W, chars, final_loss = train_tiny_causal_bigram_lm("hoc sau tu dau. hoc sau tu goc. " * 4, steps=250, lr=1.5)
    assert final_loss < 0.65

    # Sinh thử 16 ký tự từ chữ 'h' bằng Greedy (T=0)
    c2i = {c: i for i, c in enumerate(chars)}
    cur = c2i["h"]
    generated = [chars[cur]]
    for _ in range(15):
        cur = sample_next_token(W[cur], temperature=0.0)
        generated.append(chars[cur])
    gen_text = "".join(generated)
    # Bigram 1 ký tự đi đúng "hoc sau " rồi lặp lại "sau sau " khi Greedy chọn ' ' -> 's' (minh chứng vì sao cần ngữ cảnh dài hơn + sampling!)
    assert gen_text.startswith("hoc sau ")

    # 2. Kiểm chứng Top-p không bao giờ rơi vào mảng xác suất tổng bằng 0 và chọn tập nhỏ nhất
    rng = np.random.default_rng(7)
    sharp = np.array([20.0, 1.0, 0.0, -5.0])
    assert sample_next_token(sharp, temperature=1.0, top_p=0.9, rng=rng) == 0

    # 3. So sánh KV Cache của MHA (32 KV heads) vs GQA (8 KV heads) cho LLM ~8B ở ngữ cảnh 32K, B=4 (BF16)
    kv_mha = kv_cache_gib(32, 32, 128, 32768, batch_size=4, bytes_per_elem=2)
    kv_gqa = kv_cache_gib(32, 8, 128, 32768, batch_size=4, bytes_per_elem=2)
    assert math.isclose(kv_mha / kv_gqa, 4.0, rel_tol=1e-12)
    print(f"Lesson 01 Tiny Causal LM verified! Loss={final_loss:.3f}, gen={gen_text!r}, KV MHA={kv_mha:.1f} GiB vs GQA={kv_gqa:.1f} GiB")
```

- **Đọc tiếp chuyên sâu:** Toàn bộ kỹ thuật Prompting, Context Rot, Structured Outputs xem tại [Chuyên đề Phase 02](../../phases/02-llm-foundations-and-prompting/README.md).

---
⬅️ [Mục lục Module 08](../README.md) · ➡️ [Bài 02 – Quantization, LoRA/DoRA/QLoRA & Alignment](02-lora-dora-quantization-and-alignment.md)
