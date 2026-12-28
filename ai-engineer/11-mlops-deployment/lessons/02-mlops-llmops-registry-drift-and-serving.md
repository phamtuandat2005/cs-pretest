# Bài 02. MLOps & LLMOps: Registry, Docker, CI/CD, `vLLM` Serving & Phát hiện Drift (`PSI`)

> **Một câu tóm tắt cốt lõi:** Mô hình AI không phải phần mềm tĩnh viết một lần chạy mãi — theo thời gian, hành vi người dùng và dữ liệu thế giới thật trôi dạt (**Data / Concept Drift**). Một quy trình **MLOps/LLMOps** khép kín luôn kết hợp **quản lý phiên bản `(Code + Data + Model)`**, **CI Evaluation Gate** trước khi deploy, **`vLLM` Continuous Batching** trên GPU, và cảnh báo tự động khi chỉ số **`PSI` > `0.20`**!

- **Mục tiêu học tập (Learning Objectives):**
  - Hiểu vòng đời triển khai chuẩn từ môi trường phát triển lên production: **Experiment Tracking → Model Registry (`Staging / Production / Archived`) → Docker Multi-stage Build → CI/CD Eval Gate → Canary Rollout**.
  - Giải thích vì sao **`vLLM` (PagedAttention + Continuous Batching)** tăng thông lượng phục vụ LLM gấp nhiều lần so với batching tĩnh.
  - Tự cài đặt **Population Stability Index (`PSI`)** từ đầu bằng NumPy để tự động phát hiện lệch phân phối dữ liệu đầu vào!
- **Kiến thức tiên quyết (Prerequisites):** [Bài 01 – App Engineering](01-ai-app-engineering-fastapi-caching-and-observability.md), [Module 08 – KV Cache](../../08-generative-ai-llm/lessons/01-tiny-causal-lm-and-decoding-from-scratch.md).
- **Thời lượng tự học ước tính:** ~75 phút.

---

## 1. Công thức `PSI` (*Population Stability Index*) Giám sát Data Drift

Chia miền giá trị đặc trưng (hoặc điểm xác suất mô hình) thành $K$ khoảng (*bins*) cố định dựa trên tập huấn luyện gốc. Gọi $p_i$ là tỷ lệ mẫu trong bin $i$ ở tập gốc (*Expected*) và $q_i$ là tỷ lệ ở dữ liệu mới trên production (*Actual*):

$$\operatorname{PSI} = \sum_{i=1}^{K} (q_i - p_i) \ln\left(\frac{q_i}{p_i}\right)$$

*(Chú ý: Đây chính là **Phân kỳ KL đối xứng hóa — Jeffreys Divergence**!)*
- Ngưỡng cảnh báo thực hành chuẩn trong ngành (tài chính / ML production):
  - **`PSI < 0.10`:** Phân phối ổn định.
  - **`0.10 <= PSI < 0.20`:** Trôi dạt nhẹ — bật cảnh báo theo dõi.
  - **`PSI >= 0.20`:** **Trôi dạt nghiêm trọng (*Significant Drift*)** — kích hoạt kiểm tra pipeline dữ liệu hoặc tái huấn luyện mô hình!

---

## 2. Triển khai Từ Đầu: Bộ Phát hiện Drift `PSI` bằng NumPy

```python
from __future__ import annotations
import numpy as np


def compute_psi(expected_ref: np.ndarray, actual_prod: np.ndarray, num_bins: int = 10, eps: float = 1e-4) -> float:
    """Tính Population Stability Index (PSI) dùng phân vị trên tập tham chiếu gốc."""
    quantiles = np.linspace(0.0, 1.0, num_bins + 1)
    edges = np.quantile(expected_ref, quantiles)
    edges[0] = -np.inf
    edges[-1] = np.inf
    # Khử cạnh trùng nếu dữ liệu gốc có nhiều giá trị lặp
    edges = np.unique(edges)
    if len(edges) < 3:
        raise ValueError("Dữ liệu tham chiếu không đủ độ phân tán để chia bin")

    ref_counts, _ = np.histogram(expected_ref, bins=edges)
    prod_counts, _ = np.histogram(actual_prod, bins=edges)

    p = np.clip(ref_counts / max(len(expected_ref), 1), eps, 1.0)
    q = np.clip(prod_counts / max(len(actual_prod), 1), eps, 1.0)
    p /= np.sum(p)
    q /= np.sum(q)
    return float(np.sum((q - p) * np.log(q / p)))


if __name__ == "__main__":
    rng = np.random.default_rng(42)
    train_dist = rng.normal(0.0, 1.0, size=5000)
    prod_stable = rng.normal(0.02, 1.0, size=5000)
    prod_drifted = rng.normal(0.95, 1.3, size=5000)  # Lệch trung bình gần 1 std!

    psi_stable = compute_psi(train_dist, prod_stable)
    psi_drifted = compute_psi(train_dist, prod_drifted)
    assert psi_stable < 0.05 and psi_drifted > 0.25
    print(f"Lesson 02 Drift PSI verified! Stable PSI={psi_stable:.4f} vs Drifted PSI={psi_drifted:.4f}")
```

- **Đọc tiếp chuyên sâu:** Xem trọn bộ **Continuous Batching, PagedAttention, Speculative Decoding, Circuit Breaker Gateway & Cost Optimization** tại [Chuyên đề Phase 08](../../phases/08-serving-inference-and-llmops/README.md).

---
⬅️ [Bài 01 – App Engineering & Observability](01-ai-app-engineering-fastapi-caching-and-observability.md) · 📘 [Tiếp tục Deep-Dive tại Phase 08](../../phases/08-serving-inference-and-llmops/README.md)
