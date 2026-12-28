# Lời giải chi tiết — Bài 10: Thiết kế Thực nghiệm, Kiểm định Benchmark & Phỏng vấn

⬅️ [Đề bài tập](../exercises/exercises.md) · 📖 [Quay lại Bài 10](../README.md) · 📚 [Tài liệu tham khảo](../references.md)

---

### Lời giải Bài 10.1 — Thiết kế Bảng Ablation Study & Khoảng tin cậy 95%

1. **Bảng Ablation Study 4 dòng chuẩn mực (mỗi dòng chỉ thêm đúng 1 thay đổi để cô lập nhân quả):**
   - **Dòng 1:** `BM25-only (Top 5)` — đo baseline khớp từ khóa.
   - **Dòng 2:** `Dense-only (Top 5)` — đo baseline ngữ nghĩa Bi-Encoder.
   - **Dòng 3:** `Hybrid (BM25 + Dense + RRF, Top 5)` — cô lập chính xác phần cải thiện nhờ hợp nhất lexical + semantic (chưa tốn GPU rerank).
   - **Dòng 4:** `Hybrid (Top 30) + Cross-Encoder Rerank (Top 5)` — cô lập phần tăng thêm `Recall@5`/`MRR`/`Faithfulness` so với chi phí độ trễ cộng thêm (`+Δ Latency P95 ms`) của Reranker!
   *(Các cột bắt buộc: `Recall@5`, `MRR`, `Faithfulness`, `Refusal Rate`, `TTFT P95 (ms)`, `Cost / 1k queries (USD)`, kèm ghi chú rõ phần cứng, phiên bản model và kích thước tập test $N = 200$.)*

2. **Tính sai số chuẩn & Khoảng tin cậy 95% cho $\hat{p} = \frac{166}{200} = 0.830$:**
   - $\text{SE}(\hat{p}) = \sqrt{\frac{0.830 \times (1 - 0.830)}{200}} = \sqrt{\frac{0.1411}{200}} = \sqrt{0.0007055} \approx \mathbf{0.0266}$.
   - Biên sai số 95%: $1.96 \times 0.0266 \approx \mathbf{0.0521}$ (`±5.2%`).
   - Khoảng tin cậy 95%: $[0.830 - 0.052,\; 0.830 + 0.052] = \mathbf{[0.778,\; 0.882]}$.
   - *Ý nghĩa thực tiễn:* Với $N = 200$, một thay đổi chỉ làm metric nhích từ `0.830` lên `0.835` (`+0.5%`) nằm hoàn toàn trong nhiễu lấy mẫu! Để kiểm định chính xác sự khác biệt giữa hai mô hình trên cùng bộ 200 câu hỏi, nên dùng kiểm định bắt cặp (**McNemar's test** hoặc **Paired Bootstrap Resampling**).

---

### Lời giải Bài 10.2 — `evaluate_release_gate` kiểm soát đồng thời Chất lượng, Độ trễ & Chi phí

```python
from __future__ import annotations

REQUIRED_KEYS = {
    "recall@5",
    "faithfulness",
    "refusal_rate",
    "citation_validity",
    "latency_p95_ms",
    "cost_per_1k_usd",
}


def evaluate_release_gate(
    baseline: dict[str, float],
    candidate: dict[str, float],
    max_latency_p95_ms: float,
    max_cost_per_1k_usd: float,
) -> tuple[bool, list[str]]:
    if not REQUIRED_KEYS.issubset(baseline) or not REQUIRED_KEYS.issubset(candidate):
        raise ValueError("Thiếu chỉ số bắt buộc trong baseline hoặc candidate")

    reasons: list[str] = []

    if candidate["citation_validity"] < 0.99:
        reasons.append("citation_validity_below_0.99")

    for metric in ("recall@5", "faithfulness", "refusal_rate"):
        if candidate[metric] < baseline[metric] - 0.01 - 1e-12:
            reasons.append(f"regression_{metric}")

    quality_gain = (
        (candidate["recall@5"] >= baseline["recall@5"] + 0.02 - 1e-12)
        or (candidate["faithfulness"] >= baseline["faithfulness"] + 0.02 - 1e-12)
    )
    cost_saving = (
        baseline["cost_per_1k_usd"] > 0
        and candidate["cost_per_1k_usd"] <= baseline["cost_per_1k_usd"] * 0.80 + 1e-12
    )
    if not (quality_gain or cost_saving):
        reasons.append("insufficient_quality_or_cost_improvement")

    if candidate["latency_p95_ms"] > max_latency_p95_ms:
        reasons.append("exceeds_latency_slo")
    if candidate["cost_per_1k_usd"] > max_cost_per_1k_usd:
        reasons.append("exceeds_cost_budget")

    return (len(reasons) == 0), reasons


if __name__ == "__main__":
    base = {
        "recall@5": 0.78,
        "faithfulness": 0.86,
        "refusal_rate": 0.95,
        "citation_validity": 1.0,
        "latency_p95_ms": 950.0,
        "cost_per_1k_usd": 1.20,
    }
    good = {**base, "recall@5": 0.83, "latency_p95_ms": 1050.0}
    ok, errs = evaluate_release_gate(base, good, max_latency_p95_ms=1200.0, max_cost_per_1k_usd=1.50)
    assert ok is True and errs == []

    bad = {**base, "recall@5": 0.85, "refusal_rate": 0.80, "latency_p95_ms": 1500.0}
    ok2, errs2 = evaluate_release_gate(base, bad, max_latency_p95_ms=1200.0, max_cost_per_1k_usd=1.50)
    assert ok2 is False and "regression_refusal_rate" in errs2 and "exceeds_latency_slo" in errs2
```

---

### Lời giải Bài 10.3 — Trắc nghiệm Data Contamination & Shadow Side-Effects

- **Đáp án đúng: B.**
- **Giải thích bản chất:**
  1. Tập kiểm thử `golden_eval.jsonl` phải được cách ly nghiêm ngặt (**held-out + decontamination** bằng exact/n-gram/embedding deduplication). Dùng nó làm hạt giống sinh dữ liệu train biến phép đo tổng quát hóa thành phép đo học thuộc lòng.
  2. Trong hệ thống **Agent có công cụ thay đổi trạng thái (state-mutating tools)**, Shadow Mode **bắt buộc** phải thay thế toàn bộ write-tools bằng lớp **Dry-Run / Shadow Recorder** (chỉ ghi log *"Agent v2 định gọi `refund_order(ORD-9, 200k)`"* để đối chiếu với quyết định thật của Agent v1/nhân viên, tuyệt đối không bắn request thật sang Stripe hay SMTP!).
- **Phân tích các đáp án nhiễu sai:**
  - *A, C, D sai:* Giao thức TCP không hề có khái niệm tự rollback nghiệp vụ thanh toán ứng dụng, và `lora_dropout` không thể chữa được rò rỉ dữ liệu từ tập test vào tập train.

---

### Lời giải Bài 10.4 — Phân tích câu hỏi phỏng vấn chuyên sâu

1. **Vì sao trung thực về thí nghiệm thất bại và giới hạn kỹ thuật là tín hiệu Senior rõ nhất:**
   - Mọi kỹ sư từng vận hành hệ thống AI thật đều biết **không có hệ thống xác suất nào không có chế độ lỗi (*failure modes*)**. Một ứng viên tuyên bố *"chặn 100% lỗi, hoàn hảo mọi trường hợp"* chứng tỏ họ chưa từng kiểm thử nghiêm túc trên dữ liệu thực tế hoặc chưa hiểu bản chất giới hạn của mô hình.
   - Ngược lại, ghi rõ *"Thử Semantic Chunking làm ingest chậm 4× nhưng `Recall@5` chỉ tăng `+0.008` (không có ý nghĩa thống kê trên $N=150$) nên quay về Recursive Markdown Chunking; hiện tại hệ thống vẫn còn yếu trên bảng biểu gộp ô ngang trang"* cho thấy tư duy thực nghiệm khoa học, biết đo ROI kỹ thuật và đáng tin cậy khi giao hệ thống production.
2. **Cách phân tích điểm nghẽn theo thứ tự khi tải tăng $50\times$:**
   - Không đoán chung chung *"mua thêm server"*, mà đi dọc đường đi của 1 request và đối chiếu giới hạn cứng:
     1. **Quota RPM/TPM của LLM Provider bên ngoài (hoặc GPU KV Cache nếu self-host)** thường chạm trần đầu tiên → xử lý bằng Exact/Semantic Cache, Prefix Caching, Model Routing sang tier nhẹ và cân bằng tải đa provider/nhiều replica `vLLM`.
     2. **Connection Pool & Filtered Search trên DB (`Postgres/pgvector`)** → thêm PgBouncer, chuyển sang chỉ mục chuyên biệt / read-replicas hoặc tách sang `Qdrant` khi quy mô vector và QPS vượt ngưỡng.
     3. **Độ trễ nối tiếp của Reranker / Guardrail** → gom dynamic mini-batch trên GPU và chạy input guardrail song song (`asyncio.gather`) với bước retrieval.
