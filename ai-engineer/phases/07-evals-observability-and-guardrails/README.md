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

### Tầng 1 — Deterministic / Code-based (Nhanh, rẻ, tất định theo quy tắc đã định nghĩa)
- Valid JSON / đúng Pydantic schema.
- Citation `[1]` có tồn tại thực sự trong danh sách chunk hay không? *(Lưu ý: kiểm tra này xác nhận **tính tồn tại của ID nguồn**, chưa tự chứng minh câu văn đúng nghĩa với nội dung chunk đó — phần đó cần Tầng 3.)*
- Exact Match, F1 token, chứa/không chứa từ khóa cấm, SQL có thực thi được không (Execution Accuracy).
- Latency P50 / P95 / P99 và chi phí USD/request.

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
4. **Không hiệu chỉnh với người:** Luôn để **con người chấm tay ~30–50 mẫu** rồi đo độ đồng thuận (**Cohen's Kappa** / Spearman correlation) giữa Judge và người — chỉ tin Judge khi độ đồng thuận đủ cao (thường kỳ vọng $\kappa \ge 0.60\text{–}0.75$ tùy độ khó rubric)!

### 3.1. Công thức toán học & Ví dụ tính tay: `NDCG@k` và `Cohen's Kappa` ($\kappa$)

1. **NDCG@$k$ (Normalized Discounted Cumulative Gain — Järvelin & Kekäläinen, 2002):** Khi mỗi tài liệu có điểm liên quan nhiều mức $rel_i \in \{0, 1, 2, 3\}$ ở vị trí xếp hạng $i \in \{1, \dots, k\}$:
   $$\text{DCG}@k = \sum_{i=1}^{k} \frac{2^{rel_i} - 1}{\log_2(i + 1)}, \qquad \text{NDCG}@k = \frac{\text{DCG}@k}{\text{IDCG}@k}$$
   trong đó $\text{IDCG}@k$ là $\text{DCG}@k$ của thứ tự sắp xếp lý tưởng (giảm dần theo $rel$).
   - **Ví dụ tính tay:** Hệ thống trả về Top 3 tài liệu có mức liên quan $[2, 0, 3]$:
     - $\text{DCG}@3 = \frac{2^2 - 1}{\log_2 2} + \frac{2^0 - 1}{\log_2 3} + \frac{2^3 - 1}{\log_2 4} = \frac{3}{1} + \frac{0}{1.5850} + \frac{7}{2} = 3 + 0 + 3.5 = \mathbf{6.5000}$.
     - Thứ tự lý tưởng là $[3, 2, 0]$: $\text{IDCG}@3 = \frac{2^3 - 1}{1} + \frac{2^2 - 1}{1.5850} + 0 = 7 + \frac{3}{1.5850} \approx 7 + 1.8928 = \mathbf{8.8928}$.
     - $\Rightarrow \text{NDCG}@3 = \frac{6.5000}{8.8928} \approx \mathbf{0.7309}$ *(bị phạt rõ rệt vì đặt tài liệu tốt nhất $rel=3$ ở tận hạng 3 thay vì hạng 1!)*.

2. **Cohen's Kappa ($\kappa$) hiệu chỉnh LLM-as-a-Judge với người chấm:** Giải quyết bẫy *"tỉ lệ trùng khớp thô cao giả tạo khi dữ liệu lệch nhãn"*:
   $$\kappa = \frac{p_o - p_e}{1 - p_e}$$
   trong đó $p_o$ là tỉ lệ đồng thuận quan sát được, còn $p_e$ là xác suất hai bên đồng thuận ngẫu nhiên theo phân phối biên.
   - **Ví dụ tính tay trên $N = 50$ câu chấm Faithfulness (`Pass` / `Fail`):** Giả sử cả Người và Judge cùng chấm `Pass` cho 41 câu, cùng chấm `Fail` cho 4 câu, Người=`Pass`/Judge=`Fail` là 2 câu, Người=`Fail`/Judge=`Pass` là 3 câu:
     - Đồng thuận thô: $p_o = \frac{41 + 4}{50} = \mathbf{0.90}$ (nhìn thoáng qua tưởng 90% rất tốt!).
     - Xác suất biên: $P(\text{Người=Pass}) = \frac{43}{50} = 0.86$, $P(\text{Judge=Pass}) = \frac{44}{50} = 0.88$; $P(\text{Người=Fail}) = 0.14$, $P(\text{Judge=Fail}) = 0.12$.
     - Đồng thuận ngẫu nhiên: $p_e = 0.86 \times 0.88 + 0.14 \times 0.12 = 0.7568 + 0.0168 = \mathbf{0.7736}$.
     - $\Rightarrow \kappa = \frac{0.90 - 0.7736}{1 - 0.7736} = \frac{0.1264}{0.2264} \approx \mathbf{0.5583}$ *(mức trung bình — cho thấy Judge bỏ lọt 3/7 ca `Fail`, cần siết lại rubric phát hiện hallucination thay vì bị đánh lừa bởi con số 90%!)*.

---

## 4. Code mẫu Python: Mini Evaluation Runner chạy được trong CI

> **Lưu ý về mặt đo lường (đã hiệu đính sau Audit `C1`):** Các ca kiểm thử `must_refuse=True` (không có tài liệu đáp án) **tuyệt đối không được đưa vào mẫu số** của `Recall@5` và `MRR`. Nếu gộp chung, ví dụ với 2 ca retrieval (`Recall@5` lần lượt `0.5` và `0.5`, `MRR` lần lượt `0.5` và `1.0`) cộng thêm 1 ca `must_refuse=True` (`expected_doc_ids=set()`), công thức lỗi cũ sẽ:
> - Đẩy nhầm `1.0` vào `recalls` → `mean([0.5, 0.5, 1.0]) = 0.6667` (**thổi phồng ảo** từ `0.5000` lên `0.6667`!)
> - Đẩy nhầm `0.0` vào `mrrs` → `mean([0.5, 1.0, 0.0]) = 0.5000` (**kéo tụt giả** từ `0.7500` xuống `0.5000`!)
>
> Bản sửa dưới đây tách biệt rõ `retrieval_cases` (`not c.must_refuse and len(c.expected_doc_ids) > 0`) và `refusal_cases` (`c.must_refuse`). Nếu một nhóm có 0 mẫu, metric tương ứng trả về `None` (thay vì số giả `0.0` hoặc `1.0`).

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
    """Tính Recall@k trên tập expected_ids không rỗng; trả ValueError nếu gọi sai cho tập rỗng."""
    if not expected_ids:
        raise ValueError("recall_at_k yêu cầu expected_ids không rỗng (không gọi cho ca must_refuse).")
    hits = len(set(retrieved_ids[:k]) & expected_ids)
    return hits / len(expected_ids)


def reciprocal_rank(retrieved_ids: list[str], expected_ids: set[str]) -> float:
    """Tính Reciprocal Rank (1/rank của tài liệu đúng đầu tiên); trả ValueError nếu expected_ids rỗng."""
    if not expected_ids:
        raise ValueError("reciprocal_rank yêu cầu expected_ids không rỗng.")
    for rank, doc_id in enumerate(retrieved_ids, start=1):
        if doc_id in expected_ids:
            return 1.0 / rank
    return 0.0


def run_eval_suite(
    cases: list[EvalCase],
    rag_fn: Callable[[str], dict],  # {"answer": str, "retrieved_ids": list[str], "citations": list[dict], "context_text": str}
    judge_faithfulness: Callable[[str, str], float] | None = None,
    refusal_phrases: tuple[str, ...] = (
        "không có thông tin",
        "không tìm thấy",
        "chưa đủ thông tin",
    ),
) -> dict:
    recalls, mrrs, faiths, fails = [], [], [], []
    refusal_ok = []
    valid_cite_ok = []

    for c in cases:
        out = rag_fn(c.query)
        ans = out["answer"].lower()
        ret_ids = out["retrieved_ids"]
        cites = out.get("citations", [])

        # Chỉ chấm Recall@5 và MRR cho ca retrieval thực sự (có expected_doc_ids và không phải must_refuse)
        if not c.must_refuse and c.expected_doc_ids:
            recalls.append(recall_at_k(ret_ids, c.expected_doc_ids, k=5))
            mrrs.append(reciprocal_rank(ret_ids, c.expected_doc_ids))

        # Kiểm tra citation không bịa doc_id ngoài danh sách retrieve
        ret_set = set(ret_ids)
        cite_valid = all(ct["doc_id"] in ret_set for ct in cites)
        valid_cite_ok.append(float(cite_valid))

        # Kiểm tra các rule tất định
        missing = [kw for kw in c.must_include if kw.lower() not in ans]
        forbidden = [kw for kw in c.must_not_include if kw.lower() in ans]

        if c.must_refuse:
            refused = any(p in ans for p in refusal_phrases)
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
        "n_retrieval_cases": len(recalls),
        "n_refusal_cases": len(refusal_ok),
        "recall@5": round(float(np.mean(recalls)), 4) if recalls else None,
        "mrr": round(float(np.mean(mrrs)), 4) if mrrs else None,
        "citation_validity": round(float(np.mean(valid_cite_ok)), 4) if valid_cite_ok else None,
        "refusal_rate": round(float(np.mean(refusal_ok)), 4) if refusal_ok else None,
        "faithfulness": round(float(np.mean(faiths)), 4) if faiths else None,
        "failures": fails,
    }
    return summary


# Kiểm thử nhanh 3 kịch bản: chỉ từ chối, chỉ retrieval, và hỗn hợp
def _self_test_eval_runner() -> None:
    def fake_rag(q: str) -> dict:
        if q == "refuse_q":
            return {"answer": "Tôi chưa đủ thông tin để trả lời.", "retrieved_ids": [], "citations": [], "context_text": ""}
        if q == "r1":
            return {"answer": "Đáp án từ d1 [1]", "retrieved_ids": ["x", "d1"], "citations": [{"doc_id": "d1"}], "context_text": "d1"}
        return {"answer": "Đáp án từ d2 [1]", "retrieved_ids": ["d2", "y"], "citations": [{"doc_id": "d2"}], "context_text": "d2"}

    # 1. Chỉ có câu hỏi từ chối
    s_ref = run_eval_suite([EvalCase("c0", "refuse_q", set(), must_refuse=True)], fake_rag)
    assert s_ref["recall@5"] is None and s_ref["mrr"] is None and s_ref["refusal_rate"] == 1.0

    # 2. Chỉ có câu hỏi retrieval
    ret_cases = [
        EvalCase("c1", "r1", {"d1", "d9"}),  # Recall@5 = 0.5, RR = 1/2 = 0.5
        EvalCase("c2", "r2", {"d2", "d8"}),  # Recall@5 = 0.5, RR = 1/1 = 1.0
    ]
    s_ret = run_eval_suite(ret_cases, fake_rag)
    assert s_ret["recall@5"] == 0.5 and s_ret["mrr"] == 0.75 and s_ret["refusal_rate"] is None

    # 3. Dữ liệu hỗn hợp: ca must_refuse KHÔNG được làm lệch Recall@5 hay MRR
    mixed = ret_cases + [EvalCase("c0", "refuse_q", set(), must_refuse=True)]
    s_mix = run_eval_suite(mixed, fake_rag)
    assert s_mix["n_retrieval_cases"] == 2 and s_mix["n_refusal_cases"] == 1
    assert s_mix["recall@5"] == 0.5 and s_mix["mrr"] == 0.75 and s_mix["refusal_rate"] == 1.0


# Regression Gate trong CI (GitHub Actions):
# assert (summary["recall@5"] is None or summary["recall@5"] >= 0.85) and summary["citation_validity"] == 1.0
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

#### Pseudocode chuẩn & Đối chiếu Runner tự viết vs Bộ công cụ Eval chuyên dụng

```text
ALGORITHM RunSegmentedEvalSuite(cases, rag_fn, judge_fn):
  recalls, mrrs, refusals, cite_ok, faiths, failures <- EmptyLists()
  FOR c IN cases:
    out <- rag_fn(c.query)
    IF NOT c.must_refuse AND c.expected_doc_ids is non-empty:
      APPEND RecallAtK(out.retrieved_ids, c.expected_doc_ids, 5) TO recalls
      APPEND ReciprocalRank(out.retrieved_ids, c.expected_doc_ids) TO mrrs
    IF c.must_refuse:
      APPEND IsRefusal(out.answer) TO refusals
    APPEND AllCitationsInRetrieved(out.citations, out.retrieved_ids) TO cite_ok
    IF judge_fn is provided AND NOT c.must_refuse:
      APPEND judge_fn(out.context_text, out.answer) TO faiths
  RETURN MeanOrNone(recalls, mrrs, refusals, cite_ok, faiths), failures
```

| Khía cạnh | `run_eval_suite` (Python thuần trong bài) | `Promptfoo` / `DeepEval` / `RAGAS` | `Langfuse` / `Arize Phoenix` |
|---|---|---|---|
| Tốc độ & Chi phí CI | Rất nhẹ, chạy tức thì trong `pytest` với 0 dependency ngoài `numpy` | Cung cấp sẵn bộ tách mệnh đề (*claim decomposition*) chấm Faithfulness, Context Precision/Recall bất đồng bộ | Lưu trữ lịch sử dataset runs, gắn trực tiếp từng điểm eval vào **OpenTelemetry Trace** sản xuất |
| Kiểm soát logic biên | Minh bạch 100% (tự kiểm soát tách nhóm `must_refuse`, rule tiếng Việt) | Cần kiểm tra kỹ prompt mặc định (thường viết cho tiếng Anh) để tránh lệch điểm trên tiếng Việt | Phù hợp nhất cho giám sát liên tục (*online evals*) + vòng lặp gán nhãn của con người (*annotation queues*) |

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

## 10. Đánh giá năng lực & Tài liệu tham khảo gốc

- 📝 **Bài tập tự luyện (Tính tay + Code + Phân tích lỗi):** [exercises/exercises.md](exercises/exercises.md)
- ✅ **Lời giải chi tiết & Giải thích đáp án nhiễu:** [solutions/solutions.md](solutions/solutions.md)
- 📚 **Danh mục bài báo gốc & Tài liệu chính thống:** [references.md](references.md)

---
⬅️ [Bài 6 – Fine-Tuning, PEFT & Post-Training](../06-finetuning-peft-and-post-training/README.md) · ➡️ [Bài 8 – Serving, Inference & LLMOps](../08-serving-inference-and-llmops/README.md)
