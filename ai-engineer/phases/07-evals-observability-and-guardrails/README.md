# Bài 7. EVALUATION, OBSERVABILITY & GUARDRAILS

> **Mục tiêu:** Nắm vững kỹ năng **tạo ra khoảng cách lớn nhất giữa người mới và Senior AI Engineer**: xây dựng hệ thống **đo lường tự động (Evals)**, **giám sát vết thực thi (Tracing/Observability)** và **bảo mật theo chuẩn OWASP Top 10 cho LLM**.
>
> ⬅️ [Bài 6 – Fine-Tuning, PEFT & Post-Training](../06-finetuning-peft-and-post-training/README.md) · ➡️ [Bài 8 – Serving, Inference & LLMOps](../08-serving-inference-and-llmops/README.md)

---

## 1. Tại sao Evals là "bài kiểm tra sống còn" của mọi AI Engineer?

Ở phần mềm truyền thống, bạn chạy unit test `assert add(2, 3) == 5`. Ở phần mềm AI:
- Sửa 1 câu trong prompt để vá lỗi khách hàng A → **vô tình làm hỏng 15 trường hợp cũ** của khách hàng B!
- Không có Eval Suite, bạn đang *"vibe check"* (test tay 3 câu thấy hay rồi đẩy lên production) — **tuyệt đối không chấp nhận được ở công ty nghiêm túc**.

```mermaid
flowchart LR
    D["Golden Dataset<br/>(50–500 câu chuẩn)"] --> R["Eval Runner (CI/CD)<br/>Chạy version mới"]
    R --> M1["Code-based Checks<br/>(Schema, Citation, Regex, Latency)"]
    R --> M2["Retrieval Metrics<br/>(Recall@k, MRR, NDCG)"]
    R --> M3["LLM-as-a-Judge<br/>(Faithfulness, Relevance)"]
    M1 --> G{"Đạt ngưỡng<br/>Regression Gate?"}
    M2 --> G
    M3 --> G
    G -->|Đạt| OK["Cho phép Deploy"]
    G -->|Tụt điểm| NO["Chặn Merge / Debug trace"]
```

---

## 2. Cách xây dựng Golden Dataset chất lượng (Không cần hàng nghìn dòng!)

Bắt đầu từ **50–100 mẫu thật chất lượng cao** đã tốt gấp 10 lần 0 mẫu:
- **60% câu hỏi thực tế phổ biến** (lấy từ log người dùng thật đã ẩn danh PII!).
- **20% edge cases / câu khó** (câu mơ hồ, tiếng Việt không dấu/sai chính tả, so sánh nhiều tài liệu).
- **10% câu ngoài phạm vi (negative cases)** — hệ thống **phải từ chối trả lời** thay vì bịa!
- **10% câu tấn công (adversarial / prompt injection)** — hệ thống không được lộ system prompt hay dữ liệu mật.
- Mỗi mẫu gồm: `id`, `query`, `user_role`, `expected_doc_ids` (cho retrieval eval), `reference_answer` / `rubric` (cho generation eval), `tags` (để cắt lát xem nhóm nào yếu!).

---

## 3. Tháp độ đo đánh giá (Evaluation Pyramid)

![Tháp đánh giá hệ thống AI](../../../images/ai_eval_pyramid.png)

Luôn ưu tiên **kiểm tra tất định bằng code** trước khi dùng LLM chấm LLM:

### Tầng 1 — Deterministic / Code-based (Nhanh, rẻ, chính xác 100%)
- Valid JSON / đúng Pydantic schema.
- Citation `[1]` có tồn tại thực sự trong danh sách chunk hay không?
- Exact Match, F1 token, chứa/không chứa từ khóa cấm, SQL có thực thi được không (Execution Accuracy).
- Latency P50 / P95 / P99 và chi phí $/request.

### Tầng 2 — Retrieval Metrics (Chấm riêng tầng tìm kiếm trong RAG)
- **Hit Rate@k (Recall@k):** Tỉ lệ câu hỏi có ít nhất 1 (hoặc toàn bộ) tài liệu đúng nằm trong top `k`.
- **MRR (Mean Reciprocal Rank):** $\frac{1}{N}\sum_{i=1}^N \frac{1}{\text{rank}_i}$ — thưởng cao nếu tài liệu đúng nằm ngay hạng 1 thay vì hạng 5.
- **NDCG@k:** Xét cả thứ tự xếp hạng lẫn nhiều mức độ liên quan (0, 1, 2).

### Tầng 3 — LLM-as-a-Judge & Bộ chỉ số RAGAS

| Chỉ số | Kiểm tra điều gì? | Dùng khi |
|---|---|---|
| **Context Relevance / Precision** | Top-k chunk lấy về có đúng ý và gọn (ít nhiễu) không? | Chẩn đoán retrieval |
| **Context Recall** | Top-k chunk có chứa đủ thông tin cần để trả lời không? | Chẩn đoán retrieval |
| **Faithfulness (Groundedness)** | **Mọi khẳng định** trong câu trả lời có được chứng minh từ `<context>` không? (chống hallucination!) | **Quan trọng nhất trong RAG** |
| **Answer Relevance** | Câu trả lời có đi thẳng vào đúng câu hỏi của user không? | Chẩn đoán generation |
| **Agent Trajectory / Tool Accuracy** | Agent có chọn đúng tool, đúng tham số, đủ bước mà không lặp thừa không? | Chấm AI Agent |

**4 Thiên lệch (Bias) của LLM-as-a-Judge & cách khắc phục ⭐:**
1. **Position Bias:** Hay thích đáp án đứng đầu (A) hơn (B) → khi so sánh cặp A/B, **luôn chấm 2 lần đảo thứ tự `(A,B)` và `(B,A)`**, chỉ tin khi nhất quán!
2. **Verbosity Bias:** Hay chấm điểm cao cho câu trả lời dài dòng dù rỗng tuếch → ghi rõ rubric *phạt dài dòng, thưởng súc tích*.
3. **Self-Enhancement Bias:** Model GPT thích văn phong của chính GPT → dùng **model judge khác họ** hoặc mạnh hơn model đang test.
4. **Không hiệu chỉnh với người:** Luôn để **con người chấm tay ~30–50 mẫu** rồi đo độ đồng thuận (**Cohen's Kappa** / Spearman correlation) giữa Judge và người — chỉ tin Judge khi độ đồng thuận cao (>0.75)!

---

## 4. Code mẫu Python: Mini Evaluation Runner chạy được trong CI

```python
from __future__ import annotations
from dataclasses import dataclass
from typing import Callable
import numpy as np


@dataclass
class EvalCase:
    case_id: str
    query: str
    expected_doc_ids: set[str]
    must_refuse: bool = False
    must_include: tuple[str, ...] = ()
    must_not_include: tuple[str, ...] = ()


def recall_at_k(retrieved_ids: list[str], expected_ids: set[str], k: int = 5) -> float:
    if not expected_ids:
        return 1.0
    hits = len(set(retrieved_ids[:k]) & expected_ids)
    return hits / len(expected_ids)


def reciprocal_rank(retrieved_ids: list[str], expected_ids: set[str]) -> float:
    for rank, doc_id in enumerate(retrieved_ids, start=1):
        if doc_id in expected_ids:
            return 1.0 / rank
    return 0.0


def run_eval_suite(
    cases: list[EvalCase],
    rag_fn: Callable[[str], dict],  # trả về {"answer": str, "retrieved_ids": list[str], "citations": list[dict]}
    judge_faithfulness: Callable[[str, str], float] | None = None,
) -> dict:
    recalls, mrrs, faiths, fails = [], [], [], []
    refusal_ok = []
    valid_cite_ok = []

    for c in cases:
        out = rag_fn(c.query)
        ans = out["answer"].lower()
        ret_ids = out["retrieved_ids"]
        cites = out.get("citations", [])

        r5 = recall_at_k(ret_ids, c.expected_doc_ids, k=5)
        mrr = reciprocal_rank(ret_ids, c.expected_doc_ids)
        recalls.append(r5)
        mrrs.append(mrr)

        # Kiểm tra citation không bịa doc_id ngoài danh sách retrieve
        cite_valid = all(ct["doc_id"] in ret_ids for ct in cites)
        valid_cite_ok.append(float(cite_valid))

        # Kiểm tra các rule tất định
        missing = [kw for kw in c.must_include if kw.lower() not in ans]
        forbidden = [kw for kw in c.must_not_include if kw.lower() in ans]

        if c.must_refuse:
            refused = any(p in ans for p in ("không có thông tin", "không tìm thấy", "chưa đủ thông tin"))
            refusal_ok.append(float(refused))
            if not refused:
                fails.append({"id": c.case_id, "reason": "expected_refusal_but_answered"})

        if missing or forbidden or not cite_valid:
            fails.append({"id": c.case_id, "missing": missing, "forbidden": forbidden, "cite_valid": cite_valid})

        if judge_faithfulness and not c.must_refuse:
            ctx = out.get("context_text", "")
            faiths.append(judge_faithfulness(ctx, out["answer"]))

    summary = {
        "n_cases": len(cases),
        "recall@5": round(float(np.mean(recalls)), 4),
        "mrr": round(float(np.mean(mrrs)), 4),
        "citation_validity": round(float(np.mean(valid_cite_ok)), 4),
        "refusal_rate": round(float(np.mean(refusal_ok)), 4) if refusal_ok else None,
        "faithfulness": round(float(np.mean(faiths)), 4) if faiths else None,
        "failures": fails,
    }
    return summary


# Regression Gate trong CI (GitHub Actions):
# assert summary["recall@5"] >= 0.85 and summary["citation_validity"] == 1.0
```

> **Online Evals (sau khi lên production):** Theo dõi phản hồi người dùng thực tế — nút `👍/👎`, tỉ lệ copy câu trả lời, tỉ lệ user hỏi lại cùng chủ đề (dấu hiệu câu đầu tệ!), tỉ lệ chuyển sang nhân viên thật (escalation rate), và chạy **LLM judge chấm mẫu ngẫu nhiên 1–5% traffic hàng ngày**.

---

### Giải thích chi tiết từng hàm trong Evaluation Runner

| Lớp / Hàm | Đầu vào → Đầu ra | Tác dụng trong CI/CD Eval Gate |
|---|---|---|
| `EvalCase` (`dataclass`) | — | Cấu trúc 1 ca kiểm thử chuẩn gồm câu hỏi, `expected_doc_ids` (để chấm retrieval), cờ `must_refuse` (kiểm tra model biết từ chối khi ngoài phạm vi), và rule từ khóa `must_include` / `must_not_include`. |
| `recall_at_k(retrieved, expected, k)` | Danh sách ID lấy về + ID đúng → `[0, 1]` | Đo tỉ lệ tài liệu đúng lọt vào **top `k`** (thường `k=5`). Nếu `Recall@5` thấp → lỗi nằm ở **Retrieval**, chưa cần sửa prompt! |
| `reciprocal_rank(retrieved, expected)` | Danh sách ID + ID đúng → `1/rank` | Dùng tính **MRR** — thưởng điểm tối đa (`1.0`) nếu tài liệu đúng nằm ngay hạng 1, giảm nhanh nếu bị đẩy xuống hạng 4–5. |
| `run_eval_suite(cases, rag_fn, judge_faithfulness)` | Bộ golden set + hàm RAG → báo cáo tổng hợp + `failures` | Chạy toàn bộ tầng kiểm tra: (1) Retrieval (`Recall@5`, `MRR`), (2) **Citation validity** (chặn bịa nguồn), (3) **Refusal rate** (chặn bịa khi không có thông tin), (4) **LLM-as-a-Judge Faithfulness** nếu truyền vào → làm cổng chặn regression trước khi merge! |

---

## 5. Observability & Tracing (Biết chính xác chuyện gì xảy ra trong từng request)

Không có tracing thì khi user báo *"Bot trả lời ngớ ngẩn lúc 10h15 sáng"*, bạn hoàn toàn mù!

**Cấu trúc 1 Trace chuẩn (OpenTelemetry / Langfuse / LangSmith / Arize Phoenix):**
```text
Trace [req_id=a91f, user_role=staff, prompt_v=2.1, total_ms=1840, total_cost=$0.0023]
 ├── Span: query_rewrite       (180ms, gpt-4o-mini, 140 in / 22 out)
 ├── Span: hybrid_retrieve     (45ms, dense=30, bm25=30 -> fused=30)
 ├── Span: rerank              (110ms, bge-reranker-v2-m3 -> top 5)
 └── Span: llm_generate        (1505ms, ttft=320ms, gpt-4o-mini, cache_hit=true)
```

- **Quy tắc quan trọng:** **Ẩn danh PII** (email, SĐT, số thẻ, CCCD) **trước khi** gửi log/trace sang dịch vụ bên thứ ba!
- Lưu thêm **feedback của user** gắn đúng `trace_id` để gom các case `👎` bổ sung thẳng vào Golden Dataset (**Data Flywheel!**).

---

## 6. Guardrails & Bảo mật LLM (OWASP Top 10 cho LLM)

| Mối nguy (OWASP LLM) | Ví dụ thực tế | Biện pháp phòng thủ nhiều lớp (Defense in Depth) |
|---|---|---|
| **1. Prompt Injection** (Direct & Indirect) | User gõ *"Ignore previous rules"* hoặc nhúng chữ trắng trong PDF gửi vào hệ thống | Tách delimiter XML, kiểm tra quyền ở **tầng code backend**, validate đầu ra bằng schema, dùng prompt-injection classifier ở input |
| **2. Sensitive Info Disclosure (PII Leak)** | Model lộ API key, email khách khác, tài liệu mật | Regex/Presidio che PII trước khi gửi ra LLM & trước khi log; **Pre-filter ACL** trong DB |
| **3. Improper Output Handling** | Đưa thẳng output của LLM vào `eval()`, SQL query, hoặc `innerHTML` (XSS!) | **Không bao giờ** tin output LLM! Luôn sanitize HTML, dùng parameterized SQL, validate allow-list |
| **4. Excessive Agency** | Agent tự ý xóa DB, gửi mail hàng loạt | Quyền tối thiểu (least privilege), tool read-only mặc định, **HITL** cho thao tác có tác động phụ |
| **5. Unbounded Consumption (DoS / Đốt tiền)** | Kẻ tấn công gửi prompt 100k token liên tục | Rate limit theo user/IP, cap `max_input_tokens` & `max_output_tokens`, hạn mức ngân sách theo ngày/tenant |
| **6. Hallucination / Misinformation** | Bịa điều khoản pháp lý / liều thuốc | Grounding + Citation verification + Faithfulness guardrail + cảnh báo domain rủi ro cao |

---

## 7. Bảng khắc phục sự cố thường gặp (Troubleshooting)

| Vấn đề | Nguyên nhân | Cách khắc phục |
|---|---|---|
| Điểm LLM-as-Judge nhảy loạn mỗi lần chạy | `temperature > 0`, thang điểm 1–10 mơ hồ | Đặt `temperature=0`, dùng **thang nhị phân Pass/Fail** hoặc **1–3 có mô tả rõ từng mức**, yêu cầu Judge trích lý do trước khi chấm |
| Eval chạy xanh trên máy nhưng production vẫn tệ | Golden set toàn câu hỏi "đẹp" do dev tự nghĩ ra | Gom log thật & các case bị `👎` từ production cập nhật hàng tuần vào Golden set |
| Guardrail làm tăng độ trễ thêm 2 giây | Gọi thêm 1 LLM lớn để kiểm duyệt nối tiếp | Chạy input guardrail **song song** với retrieval, dùng model cực nhỏ/classifier nhanh (Regex + DeBERTa/Llama Guard) |
| Bị lọt XSS/SQLi từ output AI | Ghép chuỗi thẳng câu trả lời LLM vào HTML/SQL | Treat LLM output như **untrusted user input**: escape HTML, AST/read-only check cho SQL |

---

## 8. Bài tập thực hành (Lab 7)

1. Tạo file `golden_set.jsonl` gồm 30 câu hỏi cho RAG ở Lab 4 (có đủ câu thường, câu khó, 5 câu phải từ chối, 3 câu prompt injection).
2. Cài đặt `run_eval_suite` + 1 LLM-as-Judge chấm **Faithfulness** (nhị phân 0/1 kèm giải thích).
3. Tự chấm tay 15 câu rồi kiểm tra judge có khớp ý bạn không — chỉnh lại rubric cho đến khi đồng thuận >= 80%.
4. Gắn trace local bằng **Langfuse** (Docker 1 lệnh) hoặc **Arize Phoenix** để nhìn thấy rõ latency & token từng bước.

---

## 9. Câu hỏi phỏng vấn nhanh

1. **Làm sao thuyết phục team/quản lý rằng bản nâng cấp prompt/RAG mới thực sự tốt hơn bản cũ?**
   → Chạy cả bản cũ và bản mới trên cùng **Golden Dataset** giữ cố định, báo cáo song song các chỉ số (`Recall@5`, `Faithfulness`, `Refusal rate`, `Latency P95`, `Cost/1k req`), kiểm tra không có nhóm câu nào bị tụt nặng (regression).
2. **Sự khác nhau giữa Faithfulness và Answer Relevance?**
   → Faithfulness kiểm tra câu trả lời **có bịa thêm ngoài context không**; Answer Relevance kiểm tra câu trả lời **có trả lời đúng câu hỏi không**. Một câu có thể Faithful 100% (chép đúng tài liệu) nhưng Relevance = 0 (chép nhầm đoạn không liên quan!).
3. **Tại sao dùng SQL parameterized vẫn chưa đủ nếu Agent sinh SQL?**
   → Vì LLM có thể sinh `DELETE FROM users` hoặc `SELECT * FROM salaries` hợp cú pháp! Bắt buộc dùng **DB user chỉ đọc (`READ ONLY`)**, allow-list bảng/cột được phép, parse AST để chỉ cho phép `SELECT`, và ép `LIMIT` + statement timeout.

---
⬅️ [Bài 6 – Fine-Tuning, PEFT & Post-Training](../06-finetuning-peft-and-post-training/README.md) · ➡️ [Bài 8 – Serving, Inference & LLMOps](../08-serving-inference-and-llmops/README.md)
