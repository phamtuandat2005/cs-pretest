# Bài 03. Kiến trúc Mixture of Experts (MoE), Chưng cất LLM, Chạy Local & Prompting Nâng cao

> **Một câu tóm tắt cốt lõi:** Để mở rộng sức mạnh LLM mà không nhân bội chi phí suy luận mỗi token, các mô hình hiện đại dùng **Mixture of Experts (`MoE`)** chỉ kích hoạt một nhóm nhỏ chuyên gia trên từng token; đi kèm với **Chưng cất Tri thức (*Distillation*)**, các chiến lược **Chạy Local** (`Ollama`, `LM Studio`, `vLLM`, `llama.cpp`) và **Verbalized Sampling** chống suy giảm đa dạng sau căn chỉnh!

- **Mục tiêu học tập (Learning Objectives):**
  - Hiểu và tự cài đặt **Bộ định tuyến Top-K Sparse MoE Router** bằng NumPy; giải thích rõ 2 thách thức huấn luyện (*Expert Collapse / dưới huấn luyện* và *Load Balancing*).
  - Phân biệt **7 tham số sinh văn bản** (`max_tokens`, `temperature`, `top_k`, `top_p`, `frequency_penalty`, `presence_penalty`, `stop`) và **4 chiến lược giải mã** (*Greedy, Multinomial, Beam Search, Contrastive Search*).
  - Hiểu **3 kỹ thuật huấn luyện LLM bằng một LLM khác** (Pre-training / Post-training Soft-label vs Synthetic Data Distillation) và **4 công cụ chạy LLM cục bộ**.
  - Nắm vững **Prompting nâng cao 2025**: *Reasoning Prompting* (CoT / Self-Consistency / ToT), **JSON Prompting** và **Verbalized Sampling** khắc phục thiên kiến điển hình (*Typicality Bias*).
- **Kiến thức tiên quyết (Prerequisites):** [Bài 01 – Tiny Causal LM & Decoding](01-tiny-causal-lm-and-decoding-from-scratch.md), [Bài 02 – Quantization & Alignment](02-lora-dora-quantization-and-alignment.md).
- **Thời lượng tự học ước tính:** ~85 phút.
- **Nguồn tham khảo bổ sung:** Biên soạn mở rộng từ *AI Engineering (2025 Edition)* — Akshay Pachaar & Avi Chawla (*Daily Dose of Data Science*, tr. 29–62).

---

## 1. Dense Transformer vs Mixture of Experts (`MoE`)

Trong một khối **Dense Transformer** chuẩn, mỗi token đi qua cùng 1 mạng `FFN` khổng lồ — tăng gấp đôi dung lượng tri thức nghĩa là tăng gấp đôi **FLOPs** cho từng token sinh ra. **Mixture of Experts (`MoE`)** thay khối `FFN` đơn lẻ bằng $E$ mạng chuyên gia nhỏ hơn $\{E_1, \dots, E_E\}$ cùng một **Router / Gating Network** nhỏ $g(\mathbf{x}) = \mathbf{x} W_g$:

$$\mathbf{y} = \sum_{i \in \operatorname{TopK}(g(\mathbf{x}) + \boldsymbol{\epsilon}_{\text{noise}})} w_i \, E_i(\mathbf{x}), \qquad w_i = \frac{\exp(g_i)}{\sum_{j \in \operatorname{TopK}} \exp(g_j)}$$

![So sánh Dense Transformer và Mixture of Experts (MoE)](../../../images/ai_gb_01_dense_vs_moe.png)

### Hai thách thức kinh điển khi huấn luyện MoE & cách xử lý
1. **Vòng lặp sụp đổ chuyên gia (*Expert Collapse*):** Nếu `Expert 2` tình cờ được chọn sớm và cập nhật tốt hơn một chút, Router càng thích chọn `Expert 2`, khiến các chuyên gia còn lại bị bỏ đói không học được gì. **Cách khắc phục:** (a) thêm nhiễu khám phá (*noisy gating*) vào logits Router lúc train, (b) cộng **Auxiliary Load-Balancing Loss** phạt sự mất cân bằng tỷ lệ phân bổ token, hoặc cơ chế *auxiliary-loss-free bias balancing*.
2. **Quá tải một chuyên gia & giới hạn năng lực (*Capacity Factor*):** Đặt trần số token tối đa mỗi chuyên gia được xử lý trong 1 batch; nếu tràn trần thì token thừa được đẩy sang chuyên gia tốt tiếp theo hoặc bỏ qua qua kết nối tắt (*Residual*).
- **Lưu ý triển khai phần cứng:** Mô hình MoE **giảm FLOPs suy luận** (nhanh hơn), nhưng **tất cả $E$ chuyên gia vẫn phải nằm trong bộ nhớ VRAM/RAM** (nếu không offload)!

---

## 2. Huấn luyện LLM bằng LLM khác (`Distillation`) & Chạy LLM Cục bộ

### 2.1. Ba kỹ thuật tận dụng Teacher LLM → Student LLM
1. **Post-training Soft-Label / Logits Distillation:** Teacher đã huấn luyện xong truyền phân phối xác suất *logits* mềm (chứa quan hệ ngữ nghĩa giữa cả các token sai!) cho Student nhỏ hơn. *Rào cản:* Lưu softmax trên từ vựng `100K` cho `5 nghìn tỷ` token tốn dung lượng khổng lồ — thực tế thường chỉ giữ `top-k` logits hoặc dùng kỹ thuật dưới.
2. **Synthetic Data / Sequence-Level Distillation:** Dùng Teacher mạnh sinh hàng triệu cặp câu hỏi + lời giải từng bước (*chain-of-thought*) chất lượng cao, lọc sạch rồi dùng để **SFT** Student (điển hình: chưng cất năng lực suy luận kiểu DeepSeek-R1 sang các mô hình Qwen/Llama nhỏ!).
3. **Co-training / Online Distillation (Pre-training):** Huấn luyện đồng thời Teacher và Student trên cùng batch đang chạy để không phải lưu trước soft-labels khổng lồ ra đĩa (phần nhãn cứng ground-truth giữ ổn định giai đoạn đầu).

### 2.2. Bốn công cụ phổ biến chạy LLM cục bộ

| Công cụ | Điểm mạnh cốt lõi | Phù hợp nhất khi |
|---|---|---|
| **`Ollama`** | Cài đặt 1 lệnh, quản lý model `GGUF` dễ dàng, có REST API tương thích OpenAI | Phát triển cục bộ nhanh trên laptop/macOS/Windows |
| **`LM Studio`** | Giao diện đồ họa giống ChatGPT, bảo mật local, dễ tải/thử nghiệm model lượng tử hóa | Người dùng cá nhân thử nghiệm, demo không cần dòng lệnh |
| **`llama.cpp`** | Engine C/C++ tối ưu CPU/Apple Silicon/GPU lẻ bằng lượng tử hóa **`GGUF`** | Thiết bị biên, máy cấu hình khiêm tốn, nhúng vào ứng dụng |
| **`vLLM`** | **PagedAttention + Continuous Batching**, thông lượng cao trên GPU NVIDIA | Phục vụ sản xuất (*production serving*) nhiều người dùng đồng thời |

---

## 3. Chiến lược Sinh văn bản, 7 Tham số & `Verbalized Sampling`

- **7 đòn bẩy điều khiển sinh văn bản:** `max_tokens` (trần token), `temperature` (độ ngẫu nhiên), `top_k` (giữ $k$ đỉnh cao nhất), `top_p` (tập nhỏ nhất đạt khối xác suất $p$), **`frequency_penalty`** (phạt lặp tỉ lệ với số lần token đã xuất hiện), **`presence_penalty`** (phạt nhị phân nếu token đã xuất hiện ít nhất 1 lần để thúc đẩy chủ đề mới), và **`stop` sequences**.
- **4 chiến lược giải mã:** *Greedy* (chọn max cục bộ — dễ lặp câu), *Multinomial Sampling* (lấy mẫu theo xác suất), *Beam Search* (giữ `k` chuỗi dở dang tốt nhất — tốt cho dịch máy), và *Contrastive Search* (cân bằng độ trôi chảy với hình phạt trùng lặp vector ẩn).
- **Verbalized Sampling (Chống *Mode Collapse* sau RLHF):** Sau khi căn chỉnh bằng sở thích con người (*RLHF/DPO*), do **thiên kiến điển hình (*Typicality Bias*)** của người chấm (ưu tiên câu quen thuộc, dễ đọc), mô hình bị co cụm vào 1–2 câu trả lời rập khuôn. Kỹ thuật **Verbalized Sampling** yêu cầu mô hình **xuất ra cả phân phối** — ví dụ: *"Hãy sinh 5 phương án khác nhau kèm xác suất ước lượng tương ứng của từng phương án"* — giúp khơi lại sự đa dạng vốn đã học trong pha Pre-training mà không cần huấn luyện lại mô hình!

---

## 4. Triển khai Từ Đầu bằng NumPy: Sparse Top-K MoE Layer + Load-Balancing Loss

```python
from __future__ import annotations
import math
import numpy as np


def sparse_moe_forward(
    x: np.ndarray,
    W_gate: np.ndarray,
    experts: list[tuple[np.ndarray, np.ndarray]],
    top_k: int = 2,
    rng: np.random.Generator | None = None,
    noise_std: float = 0.0,
) -> tuple[np.ndarray, float, np.ndarray]:
    """Thực thi 1 lớp Sparse Top-K MoE (tính toán + Auxiliary Load-Balancing Loss).

    x: (N_tokens, D), W_gate: (D, E), experts: E cặp (W_up (D, H), W_down (H, D)).
    """
    N, D = x.shape
    E = len(experts)
    assert W_gate.shape == (D, E) and 1 <= top_k <= E

    logits = x @ W_gate  # (N, E)
    if noise_std > 0.0:
        gen = rng or np.random.default_rng(0)
        logits = logits + gen.normal(0.0, noise_std, size=logits.shape)

    # Softmax đầy đủ (dùng để đo phân phối xác suất trung bình P_i trong Load-Balancing Loss)
    m_full = np.max(logits, axis=1, keepdims=True)
    e_full = np.exp(logits - m_full)
    probs_full = e_full / np.sum(e_full, axis=1, keepdims=True)  # (N, E)

    # Chỉ giữ Top-K chuyên gia cao nhất cho mỗi token (phần còn lại -> -inf -> sau softmax = 0)
    top_idx = np.argpartition(-logits, kth=top_k - 1, axis=1)[:, :top_k]  # (N, K)
    top_logits = np.take_along_axis(logits, top_idx, axis=1)
    m_top = np.max(top_logits, axis=1, keepdims=True)
    e_top = np.exp(top_logits - m_top)
    top_weights = e_top / np.sum(e_top, axis=1, keepdims=True)  # (N, K)

    out = np.zeros((N, D), dtype=np.float64)
    counts = np.zeros(E, dtype=np.float64)
    for t in range(N):
        for slot in range(top_k):
            e_id = int(top_idx[t, slot])
            w_val = float(top_weights[t, slot])
            W_up, W_down = experts[e_id]
            h = np.maximum(0.0, x[t] @ W_up)  # ReLU expert FFN
            out[t] += w_val * (h @ W_down)
            counts[e_id] += 1.0

    # Auxiliary Load-Balancing Loss (Switch Transformer): E * sum_i (f_i * P_i)
    # Tối ưu tuyệt đối khi chia đều hoàn hảo f_i = P_i = 1/E => loss = 1.0!
    f_frac = counts / (N * top_k)
    p_mean = np.mean(probs_full, axis=0)
    aux_loss = float(E * np.sum(f_frac * p_mean))
    return out, aux_loss, f_frac


if __name__ == "__main__":
    rng = np.random.default_rng(42)
    N, D, H, E = 40, 16, 24, 4
    x = rng.normal(size=(N, D))
    experts = [(rng.normal(0, 0.2, (D, H)), rng.normal(0, 0.2, (H, D))) for _ in range(E)]

    # 1. Router cân bằng ngẫu nhiên -> aux_loss gần 1.0
    W_balanced = rng.normal(0, 0.2, (D, E))
    y_bal, loss_bal, frac_bal = sparse_moe_forward(x, W_balanced, experts, top_k=2, rng=rng)
    assert y_bal.shape == (N, D) and 0.85 <= loss_bal <= 1.35

    # 2. Router lệch cực đoan (bias dồn hết về Expert 0!) -> aux_loss tăng vọt cảnh báo sụp đổ!
    W_collapsed = np.zeros((D, E))
    W_collapsed[:, 0] = 50.0
    # Đảm bảo x tích cực đẩy vào Expert 0 bằng cách tạo x có tổng dương
    x_pos = np.abs(x) + 1.0
    _, loss_col, frac_col = sparse_moe_forward(x_pos, W_collapsed, experts, top_k=1)
    assert frac_col[0] == 1.0 and loss_col > 3.5  # Expert 0 gánh 100%, aux_loss = 4.0!
    print(f"Lesson 03 MoE verified! Balanced aux_loss={loss_bal:.3f} vs Collapsed aux_loss={loss_col:.3f} (frac={frac_col.tolist()})")
```

---
⬅️ [Bài 02 – Quantization, LoRA/DoRA & DPO](02-lora-dora-quantization-and-alignment.md) · 📘 [Chuyên sâu Prompting & LLM tại Phase 02](../../phases/02-llm-foundations-and-prompting/README.md)
