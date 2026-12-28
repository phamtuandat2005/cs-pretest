# Bài 02. Quantization (`INT8`/`INT4`), `LoRA`/`DoRA`/`QLoRA` & Alignment (`SFT → DPO → GRPO`)

> **Một câu tóm tắt cốt lõi:** Bạn không cần cụm máy chủ 8×H100 để tùy biến mô hình ngôn ngữ lớn! **Lượng tử hóa (`Quantization`)** nén trọng số tĩnh từ `16 bit` xuống `4 bit` (**giảm ~4× VRAM**), kết hợp **Tinh chỉnh Hạng thấp (`LoRA` / `DoRA` / `QLoRA`)** chỉ học `< 1%` tham số bộ điều hợp $B A$, rồi căn chỉnh hành vi theo sở thích con người qua **`SFT → DPO / GRPO`**.

- **Mục tiêu học tập (Learning Objectives):**
  - Tự cài đặt lượng tử hóa đối xứng **`INT8` Absmax Quantization & Dequantization** từ đầu bằng NumPy và đo chính xác sai số lượng tử hóa (`RMSE`).
  - Nắm chắc trực giác phân rã **LoRA** ($W = W_0 + \frac{\alpha}{r}BA$), cải tiến tách độ lớn–hướng của **DoRA** và tiết kiệm bộ nhớ của **QLoRA (`NF4` + Double Quantization)**.
  - Hiểu phương trình hàm mất mát **`DPO`** (*Direct Preference Optimization* — Rafailov et al., 2023) loại bỏ nhu cầu huấn luyện mô hình phần thưởng (*Reward Model*) riêng biệt của `PPO`.
- **Kiến thức tiên quyết (Prerequisites):** [Bài 01 – Tiny Causal LM](01-tiny-causal-lm-and-decoding-from-scratch.md), [Module 02 – Bài 03 (SVD hạng thấp)](../../02-mathematics-for-ml/lessons/03-eigenvalues-eigenvectors-and-svd-from-scratch.md).
- **Thời lượng tự học ước tính:** ~75 phút.

---

## 1. Lượng tử hóa Đối xứng `INT8` Absmax & `LoRA / DoRA / DPO`

1. **Quantization `INT8` Absmax:** Ánh xạ mảng trọng số thực `W` về số nguyên có dấu `[-127, 127]` (`int8`, `1 B/số`):
   $$s = \frac{\max \lvert W \rvert}{127}, \qquad W_q = \operatorname{clip}\!\left(\operatorname{round}\!\left(\frac{W}{s}\right), -127, 127\right), \qquad \hat{W} = s \cdot W_q$$
   *Bẫy thực tế:* Chỉ **1 giá trị ngoại lai lớn (*outlier feature*)** trong một ma trận `4096 × 4096` sẽ kéo trần $s$ lên cao vọt làm 99.9% trọng số bình thường bị làm tròn về **`0`**! Giải pháp thực tế: **Lượng tử hóa theo nhóm nhỏ (*Group-wise / Per-channel Quantization*, nhóm `64–128` phần tử)** như `GPTQ`, `AWQ` và `NF4` của **QLoRA**!
2. **Tiến trình Hậu huấn luyện (`Post-Training`):**
   - **SFT (*Supervised Fine-Tuning*):** Huấn luyện `Cross-Entropy` **chỉ tính loss trên token trả lời của trợ lý** (*assistant-only loss masking*).
   - **DPO (*Direct Preference Optimization*):** Tối ưu trực tiếp từ cặp dữ liệu sở thích `(x, y_chosen, y_rejected)` đối chiếu với mô hình tham chiếu $\pi_{\text{ref}}$:
     $$\mathcal{L}_{\text{DPO}}(\theta) = -\mathbb{E}\left[\ln \sigma\!\left(\beta \ln \frac{\pi_\theta(y_w \mid x)}{\pi_{\text{ref}}(y_w \mid x)} - \beta \ln \frac{\pi_\theta(y_l \mid x)}{\pi_{\text{ref}}(y_l \mid x)}\right)\right]$$
   - *(Chi tiết đầy đủ suy dẫn **DoRA**, **LoRA Rank Selection**, **QLoRA VRAM** và **GRPO** xem trực tiếp tại **[Chuyên đề Phase 06](../../phases/06-finetuning-peft-and-post-training/README.md)**!)*

---

## 2. Triển khai Từ Đầu: `INT8` Absmax vs Group-wise Quantization & `DPO Loss`

```python
from __future__ import annotations
import math
import numpy as np


def quantize_int8_absmax(W: np.ndarray) -> tuple[np.ndarray, float]:
    abs_max = float(np.max(np.abs(W)))
    scale = abs_max / 127.0 if abs_max > 0.0 else 1.0
    q = np.clip(np.round(W / scale), -127, 127).astype(np.int8)
    return q, scale


def quantize_int8_groupwise(W: np.ndarray, group_size: int = 32) -> tuple[np.ndarray, np.ndarray]:
    flat = W.reshape(-1)
    assert flat.size % group_size == 0
    groups = flat.reshape(-1, group_size)
    abs_max = np.max(np.abs(groups), axis=1, keepdims=True)
    scales = np.where(abs_max > 0.0, abs_max / 127.0, 1.0)
    q = np.clip(np.round(groups / scales), -127, 127).astype(np.int8)
    return q, scales


def dpo_loss_single(logp_w: float, logp_l: float, ref_logp_w: float, ref_logp_l: float, beta: float = 0.1) -> float:
    margin = beta * ((logp_w - ref_logp_w) - (logp_l - ref_logp_l))
    # -log(sigmoid(margin)) = log(1 + exp(-margin)) ổn định số học
    return float(np.logaddexp(0.0, -margin))


if __name__ == "__main__":
    # Thí nghiệm thực chứng tác hại của 1 trọng số outlier lên Per-Tensor vs Group-wise INT8!
    rng = np.random.default_rng(42)
    W = rng.normal(0.0, 0.1, size=(16, 32))
    W[0, 0] = 25.0  # 1 outlier khổng lồ gấp 250 lần std!

    q_global, s_global = quantize_int8_absmax(W)
    W_hat_global = q_global.astype(np.float64) * s_global
    rmse_global = float(np.sqrt(np.mean((W - W_hat_global) ** 2)))

    q_grp, s_grp = quantize_int8_groupwise(W, group_size=32)
    W_hat_grp = (q_grp.astype(np.float64) * s_grp).reshape(W.shape)
    rmse_grp = float(np.sqrt(np.mean((W - W_hat_grp) ** 2)))

    assert rmse_grp < rmse_global * 0.3  # Group-wise cô lập outlier chỉ trong 1 nhóm duy nhất!
    # Kiểm chứng DPO: khi mô hình hiện tại chưa lệch khỏi ref -> loss = ln(2) ≈ 0.6931!
    assert math.isclose(dpo_loss_single(-10.0, -12.0, -10.0, -12.0), math.log(2.0), rel_tol=1e-12)
    print(f"Lesson 02 Quantization verified! RMSE global={rmse_global:.4f} vs groupwise={rmse_grp:.4f} (giảm {(1 - rmse_grp/rmse_global)*100:.1f}%)")
```

---
⬅️ [Bài 01 – Tiny Causal LM](01-tiny-causal-lm-and-decoding-from-scratch.md) · 📘 [Tiếp tục Deep-Dive Fine-Tuning tại Phase 06](../../phases/06-finetuning-peft-and-post-training/README.md)
