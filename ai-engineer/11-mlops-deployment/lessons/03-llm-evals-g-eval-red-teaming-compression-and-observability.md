# Bài 03. Nén Mô hình, LLM Inference (`vLLM` vs `LitServe`), `G-Eval`, Arena-as-a-Judge & Observability

> **Một câu tóm tắt cốt lõi:** Đánh giá truyền thống (`BLEU`/`ROUGE`) bất lực trước câu trả lời mở của LLM, còn batching tĩnh bỏ phí GPU tới hơn 60% thời gian; hệ thống AI chuyên nghiệp kết hợp **Continuous Batching (`vLLM`) + lớp bọc dịch vụ (`LitServe`/FastAPI)** với vòng lặp kép **`Offline Evaluation (G-Eval / Arena / Red-Teaming)` ↔ `Online Observability (Traces & Drift)`**!

- **Mục tiêu học tập (Learning Objectives):**
  - Giải thích bản chất khác biệt giữa **Suy luận ML Cổ điển** (1 lượt cố định) và **Suy luận LLM** (2 pha *Prefill Compute-Bound* & *Decode Memory-Bound*, độ dài biến thiên, `Continuous Batching` + `PagedAttention`).
  - Hiểu tổng thể **3 trụ cột Nén mô hình (*Model Compression*)**: *Pruning*, *Quantization*, *Knowledge Distillation* — và tự cài **Magnitude Pruning** bằng NumPy.
  - Phân biệt **`G-Eval`** (chấm theo tiêu chí bằng CoT + trung bình trọng số xác suất token!), **`LLM Arena-as-a-Judge`** (so cặp A/B đổi vị trí trị thiên kiến vị trí!), **Multi-turn / Component-level Evals**, **Red Teaming**, và **Evaluation vs Observability**.
- **Kiến thức tiên quyết (Prerequisites):** [Bài 01 – Caching & p95/p99](01-ai-app-engineering-fastapi-caching-and-observability.md), [Bài 02 – Registry & Drift PSI](02-mlops-llmops-registry-drift-and-serving.md).
- **Thời lượng tự học ước tính:** ~80 phút.
- **Nguồn tham khảo bổ sung:** Biên soạn mở rộng từ *AI Engineering (2025 Edition)* — Akshay Pachaar & Avi Chawla (*Daily Dose of Data Science*, tr. 305–374).

---

## 1. Regular ML Inference vs LLM Inference (`vLLM` & `LitServe`)

![Suy luận ML Cổ điển vs LLM Inference (Continuous Batching)](../../../images/ai_gb_07_llm_inference_batching.png)

- **`vLLM` vs `LitServe` (tại sao thực tế hay dùng cả hai lớp?):**
  - **`vLLM`** tối ưu lõi GPU ở tầng thấp (*PagedAttention, Continuous Batching, Prefix Caching, Tensor Parallelism*).
  - **`LitServe` (hoặc FastAPI Gateway)** bọc bên ngoài xử lý *xác thực (auth), kiểm định request, tiền/hậu xử lý đa mô hình (OCR → Embedding → LLM), custom routing, rate limiting và logging*.

---

## 2. Offline Evaluation (`G-Eval`, `Arena-as-a-Judge`, Red-Teaming) vs Online Observability

![Vòng lặp Chất lượng LLM: Offline Evaluation vs Online Observability](../../../images/ai_gb_08_eval_vs_observability.png)

- **`G-Eval` (Liu et al., 2023):** Khắc phục nhược điểm chấm điểm cảm tính `1–5` rời rạc của LLM-as-a-Judge! G-Eval (1) yêu cầu LLM sinh các bước kiểm tra trung gian bằng CoT từ tiêu chí tự nhiên, rồi (2) tính **điểm kỳ vọng có trọng số theo xác suất logprob** của từng mức điểm $s \in \{1..5\}$:
  $$\text{Score}_{\text{G-Eval}} = \sum_{s=1}^{5} s \cdot P(\text{token} = s \mid \text{prompt}, \text{CoT})$$
- **`LLM Arena-as-a-Judge`:** Thay vì cho điểm đơn lẻ dễ bị trượt thang đo, so **đối đầu A vs B**; bắt buộc **hoán đổi vị trí `(A, B)` và `(B, A)`** để khử **Position Bias** (LLM thường thiên vị câu trả lời đứng trước hoặc dài hơn!).
- **Red Teaming:** Chủ động đóng vai kẻ tấn công kiểm thử *jailbreak*, *PII leakage*, *indirect prompt injection* và rò rỉ system prompt **trước khi phát hành**.
- **Evaluation vs Observability:** *Evaluation* hỏi *"Phiên bản mới có đạt ngưỡng trên bộ test cố định trước khi deploy?"*; *Observability* hỏi *"Ngay lúc này trên người dùng thật, bước nào đang chậm, lỗi, tốn tiền hay bị trôi dạt?"*.

---

## 3. Triển khai Từ Đầu: `G-Eval` Weighted Scorer, Position-Debiased Pairwise Judge & `Magnitude Pruning`

```python
from __future__ import annotations
import math
import numpy as np


def geval_weighted_score(score_logits: np.ndarray, levels: tuple[int, ...] = (1, 2, 3, 4, 5)) -> float:
    """Tính điểm G-Eval kỳ vọng = sum(s * P(s)) từ logits các token điểm số (ổn định Log-Sum-Exp)."""
    z = np.asarray(score_logits, dtype=np.float64)
    m = np.max(z)
    probs = np.exp(z - m)
    probs /= np.sum(probs)
    return float(np.dot(probs, np.asarray(levels, dtype=np.float64)))


def position_debiased_arena_verdict(judge_fn, ans_a: str, ans_b: str) -> str:
    """Chạy so cặp Arena-as-a-Judge 2 lượt (A, B) và (B, A) để triệt tiêu Position Bias!"""
    r1 = judge_fn(ans_a, ans_b)        # "FIRST" | "SECOND" | "TIE"
    r2 = judge_fn(ans_b, ans_a)        # Đổi vị trí!
    win1 = "A" if r1 == "FIRST" else ("B" if r1 == "SECOND" else "TIE")
    win2 = "B" if r2 == "FIRST" else ("A" if r2 == "SECOND" else "TIE")
    if win1 == win2:
        return win1
    return "TIE_POSITION_BIAS"


def magnitude_prune_unstructured(W: np.ndarray, sparsity: float = 0.5) -> tuple[np.ndarray, float]:
    """Cắt tỉa trọng số độ lớn nhỏ nhất (Unstructured Magnitude Pruning)."""
    assert 0.0 <= sparsity < 1.0
    threshold = float(np.quantile(np.abs(W), sparsity))
    mask = np.abs(W) > threshold
    pruned = W * mask
    actual_sparsity = float(np.mean(pruned == 0.0))
    return pruned, actual_sparsity


if __name__ == "__main__":
    # 1. Kiểm chứng G-Eval mượt hơn argmax rời rạc (phân phối dồn giữa điểm 4 và 5 -> ~4.45!)
    g_score = geval_weighted_score(np.array([-5.0, -4.0, -2.0, 1.0, 0.8]))
    assert 4.2 < g_score < 4.7

    # 2. Kiểm chứng Position-Debiased Arena Judge phát hiện giám khảo luôn thiên vị câu đứng FIRST!
    biased_always_first = lambda first, second: "FIRST"
    assert position_debiased_arena_verdict(biased_always_first, "A", "B") == "TIE_POSITION_BIAS"
    consistent_b = lambda first, second: "SECOND" if first == "A" else "FIRST"
    assert position_debiased_arena_verdict(consistent_b, "A", "B") == "B"

    # 3. Kiểm chứng Magnitude Pruning loại đúng ~50% trọng số gần 0 nhất
    rng = np.random.default_rng(7)
    W = rng.normal(0.0, 1.0, size=(64, 64))
    Wp, sp = magnitude_prune_unstructured(W, sparsity=0.5)
    assert 0.49 <= sp <= 0.51 and math.isclose(float(np.mean(W[Wp != 0] ** 2)) > float(np.mean(W ** 2)), True)
    print(f"Lesson 03 G-Eval / Arena Debias / Pruning verified! G-Eval={g_score:.3f}, Sparsity={sp*100:.1f}%")
```

---
⬅️ [Bài 02 – Registry, vLLM & Drift PSI](02-mlops-llmops-registry-drift-and-serving.md) · 📘 [Chuyên sâu Serving & Evals tại Phase 07/08](../../phases/08-serving-inference-and-llmops/README.md)
