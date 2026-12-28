# Bài 8. SERVING, INFERENCE OPTIMIZATION & MLOps / LLMOps

> **Mục tiêu:** Hiểu cách vận hành hệ thống AI **nhanh, rẻ, chịu tải cao và không bao giờ chết** trên production: lượng tử hóa (Quantization), **vLLM / PagedAttention / Continuous Batching**, **LLM Gateway (routing, fallback, rate limit, cost control)**, CI/CD/CT, và giám sát drift.
>
> ⬅️ [Bài 7 – Evaluation, Observability & Guardrails](../07-evals-observability-and-guardrails/README.md) · ➡️ [Bài 9 – AI System Design & Architecture](../09-ai-system-design/README.md)

---

## 1. Self-host Model vs Dùng API thương mại — Chọn thế nào?

| Tiêu chí | Commercial API (OpenAI / Anthropic / Gemini) | Self-host Open-weight (vLLM / SGLang + Qwen/Llama) |
|---|---|---|
| **Thời gian ra sản phẩm** | Vài giờ | Vài ngày – vài tuần |
| **Chi phí lúc traffic thấp** | **Rất rẻ** (trả theo token) | Đắt (thuê GPU 24/7 dù không có khách!) |
| **Chi phí lúc traffic cực lớn / ổn định** | Tăng tuyến tính rất cao | **Rẻ hơn 3–10×** (nếu tận dụng GPU > 60%) |
| **Quyền riêng tư / Tuân thủ (Ngân hàng, Y tế)** | Phụ thuộc SLA/DPA (ZDR) | **Kiểm soát dữ liệu 100% nội bộ (on-prem/VPC)** |
| **Model nhỏ sau khi fine-tune (Distillation)** | Fine-tune đắt/giới hạn | **Tối ưu cực mạnh** (chạy 1–2 GPU phục vụ hàng nghìn req/phút) |

> **Lời khuyên thực chiến:** Khởi đầu bằng **API thương mại** để xác minh giá trị sản phẩm & xây Golden Dataset → khi traffic lớn, yêu cầu bảo mật nội bộ, hoặc đã fine-tune model nhỏ → chuyển dần các tác vụ phù hợp sang **self-host**!

---

## 2. 5 kỹ thuật tối ưu Inference LLM bắt buộc phải biết

1. **Quantization (Lượng tử hóa):** Giảm độ chính xác số của trọng số từ `FP16` (16-bit) xuống `FP8`, `INT8`, `INT4`.
   - **FP8:** Gần như không mất chất lượng trên GPU H100/L40S/4090, tăng throughput mạnh.
   - **AWQ / GPTQ (4-bit):** Chuẩn cho GPU server (vLLM, SGLang) — giảm **~3.5–4× VRAM**, giảm tốc độ đọc bộ nhớ!
   - **GGUF (`Q4_K_M`):** Chuẩn cho CPU / Apple Silicon / máy cá nhân (`llama.cpp`, Ollama).
2. **PagedAttention (vLLM):** Thay vì cấp phát bộ nhớ KV Cache liên tục cho độ dài tối đa (lãng phí 60–80% VRAM vì phân mảnh), PagedAttention chia KV Cache thành các "trang" cố định giống bộ nhớ ảo của hệ điều hành → **tăng gấp 2–4× số user phục vụ đồng thời!**
3. **Continuous (In-flight) Batching:** Thay vì đợi cả batch 16 câu xong câu dài nhất mới nhả chỗ (static batching), Continuous Batching chèn ngay request mới vào GPU ở **mỗi bước token** khi 1 request cũ vừa chạm `<EOS>`.
4. **Prefix Caching (Automatic Prefix Caching):** Tái sử dụng KV Cache cho phần system prompt / tài liệu chung lặp lại giữa nhiều request.
5. **Speculative Decoding:** Dùng 1 model nháp siêu nhỏ (*draft model*) đoán nhanh 4–5 token, rồi model lớn kiểm chứng cả 5 token trong **1 lượt forward song song** → tăng tốc **1.5–3× mà không giảm 1% chất lượng nào!**

### Bảng chọn Serving Engine

![So sánh Static Batching và Continuous Batching](../../../images/ai_vllm_batching.png)

| Engine | Đặc điểm nổi bật | Dùng khi |
|---|---|---|
| **vLLM** | Chuẩn công nghiệp: PagedAttention, Continuous Batching, OpenAI-compatible API, Multi-LoRA, Prefix Caching | **Mặc định #1** khi deploy GPU production |
| **SGLang** | **RadixAttention** (cache prefix dạng cây cực mạnh cho agent/few-shot nhiều lượt) + structured output cực nhanh | Hệ thống Agent / JSON decoding mật độ cao |
| **TensorRT-LLM** | Tối ưu sâu nhất cho phần cứng NVIDIA | Đội hạ tầng lớn cần vắt kiệt từng ms |
| **Ollama / llama.cpp** | Cài 1 dòng lệnh, hỗ trợ CPU/Mac/GGUF | Chạy local dev, máy nội bộ không có GPU mạnh |

```bash
# Chạy vLLM production-ready OpenAI-compatible API trong 1 dòng lệnh
vllm serve Qwen/Qwen2.5-7B-Instruct-AWQ \
  --quantization awq \
  --max-model-len 8192 \
  --gpu-memory-utilization 0.90 \
  --enable-prefix-caching \
  --port 8001
```

---

## 3. Kiến trúc LLM Gateway (Lớp bảo vệ giữa App và Model)

**Không bao giờ** để 5 service backend gọi thẳng OpenAI rải rác bằng 5 key khác nhau! Luôn đi qua một **LLM Gateway** (tự viết gọn hoặc dùng **LiteLLM Proxy**):

```mermaid
flowchart LR
    A1[App A] --> GW["LLM Gateway<br/>• Auth & Rate Limit<br/>• Cost Tracking / Budget<br/>• Semantic/Exact Cache<br/>• Model Router<br/>• Retry + Fallback<br/>• PII Redaction + Trace"]
    A2[App B] --> GW
    GW -->|"Tác vụ dễ (80%)"| M1["Model nhỏ / rẻ<br/>(gpt-4o-mini / Qwen-7B)"]
    GW -->|"Tác vụ khó (20%)"| M2["Model mạnh<br/>(Claude / GPT-4o / Pro)"]
    GW -.->|"Lỗi 5xx / 429 / Timeout"| M3["Provider dự phòng<br/>(Fallback)"]
```

### Code mẫu Python: Model Router + Fallback + Cost Tracker

```python
import time
import asyncio
from dataclasses import dataclass

# Đơn giá mẫu USD / 1M tokens (luôn đọc từ file config để cập nhật dễ!)
PRICING_PER_1M = {
    "fast": {"in": 0.15, "out": 0.60},
    "smart": {"in": 2.50, "out": 10.00},
    "backup": {"in": 0.30, "out": 1.20},
}


@dataclass
class LLMResult:
    text: str
    model_tier: str
    input_tokens: int
    output_tokens: int
    cost_usd: float
    latency_ms: float


def estimate_cost(tier: str, in_tok: int, out_tok: int) -> float:
    p = PRICING_PER_1M[tier]
    return (in_tok * p["in"] + out_tok * p["out"]) / 1_000_000


class LLMGateway:
    def __init__(self, providers: dict):
        """providers: {"fast": async_fn, "smart": async_fn, "backup": async_fn}"""
        self.providers = providers

    async def complete(self, prompt: str, tier: str = "fast", timeout_s: float = 20.0) -> LLMResult:
        # Chuỗi fallback rõ ràng: model chính -> dự phòng
        chain = [tier, "backup"] if tier != "backup" else ["backup"]
        last_err: Exception | None = None

        for candidate in chain:
            t0 = time.perf_counter()
            try:
                text, in_tok, out_tok = await asyncio.wait_for(
                    self.providers[candidate](prompt), timeout=timeout_s
                )
                return LLMResult(
                    text=text,
                    model_tier=candidate,
                    input_tokens=in_tok,
                    output_tokens=out_tok,
                    cost_usd=round(estimate_cost(candidate, in_tok, out_tok), 6),
                    latency_ms=round((time.perf_counter() - t0) * 1000, 1),
                )
            except Exception as exc:
                last_err = exc
                continue  # thử provider dự phòng ngay lập tức
        raise RuntimeError(f"Tất cả model đều thất bại: {last_err}")
```

**5 chiến thuật cắt giảm chi phí 50–80% trong thực tế:**
1. **Model Routing:** Dùng model nhỏ phân loại độ khó — 80% câu dễ đi qua model rẻ, 20% câu khó mới đẩy lên model đắt.
2. **Prompt Caching:** Đặt system prompt & tool schema cố định lên đầu.
3. **Exact + Semantic Cache:** Không trả tiền 2 lần cho cùng một câu hỏi phổ biến.
4. **Rút ngắn output & context:** Output đắt gấp 3–8× input — đừng đưa 20 chunk thừa và đừng bắt model *"giải thích dài dòng"* khi chỉ cần JSON ngắn!
5. **Batch API (tác vụ offline):** Các job tóm tắt/phân loại hàng đêm không cần gấp dùng **Batch API** → **giảm thẳng 50% chi phí!**

---

### Giải thích chi tiết từng hàm trong `LLMGateway`

| Lớp / Hàm | Đầu vào → Đầu ra | Tác dụng & Giá trị Production |
|---|---|---|
| `LLMResult` (`dataclass`) | — | Chuẩn hóa kết quả trả về từ mọi nhà cung cấp (nội dung, tier đã dùng, số token, **chi phí USD**, `latency_ms`) để log/dashboard thống nhất. |
| `estimate_cost(tier, in_tok, out_tok)` | Số token vào/ra + bảng giá → `float` (USD) | Tính chính xác chi phí từng request ngay thời gian thực (tách riêng giá input và output vì output luôn đắt hơn 3–8×!). |
| `LLMGateway.complete(prompt, tier, timeout_s)` | Prompt + tier ưu tiên → `LLMResult` | Thực thi **timeout cứng (`asyncio.wait_for`)** và **chuỗi Fallback** (`chính → backup`): khi model chính gặp `5xx`, `429` hoặc treo mạng thì tự động chuyển sang provider dự phòng trong tích tắc! |

> **Mở rộng Production (Circuit Breaker & Routing):** Trong thực tế bạn thêm: (1) `route_tier(prompt)` đẩy 80% câu dễ sang model rẻ / 20% câu khó sang model mạnh; (2) bộ đếm lỗi liên tiếp (`failures[tier] >= 2` → tạm ngắt không gọi model đang sập để khỏi tốn timeout cho mọi request); và (3) lớp Redis Exact/Semantic Cache đứng ngay trước `complete()`.

---

## 4. Vòng đời MLOps / LLMOps & Giám sát Production

### 4.1. CI/CD/CT cho ứng dụng AI
- **Mọi Pull Request:** `ruff` + `mypy` + `pytest` (unit test mock) + `docker build`.
- **Thay đổi Prompt / Chunking / Embedding / Model:** **Tự động chạy Eval Suite (Golden Set)** → chỉ cho phép merge nếu không tụt điểm `Recall@5`, `Faithfulness` và `Latency P95`.
- **Canary / Shadow Deployment:** Đẩy bản mới nhận 5–10% traffic thật (hoặc *shadow mode*: chạy ngầm bản mới không trả về cho user để so sánh log!), ổn định mới nâng lên 100%. **Luôn chuẩn bị nút Rollback trong 1 phút** (pin cứng version model, vd `gpt-4o-2024-11-20`, không dùng alias `latest` có thể đổi hành vi bất ngờ!).

### 4.2. Bộ chỉ số (Metrics) bắt buộc có trên Dashboard Grafana/Prometheus
- **Hệ thống:** RPS (requests/s), Error rate (`429`, `5xx`, timeout), **TTFT P50/P95/P99**, **E2E Latency P95**, GPU VRAM & Utilization (nếu self-host).
- **Kinh doanh & Chi phí:** Tổng token in/out theo ngày, **Cost/request**, Cost theo từng `tenant_id`/feature, Cache Hit Rate (%).
- **Chất lượng (Drift):** Tỉ lệ từ chối trả lời (nếu tăng đột biến → hỏng sync tài liệu!), tỉ lệ parse JSON lỗi, tỉ lệ `👎` theo thời gian.

---

## 5. Bảng khắc phục sự cố thường gặp (Troubleshooting)

| Sự cố | Nguyên nhân | Cách khắc phục |
|---|---|---|
| Self-host vLLM báo `OOM` khi nhiều người hỏi cùng lúc | Chiều dài context quá lớn làm KV Cache tràn VRAM | Hạ `--max-model-len`, dùng quantization `AWQ/FP8`, bật `--kv-cache-dtype fp8`, giới hạn `max_num_seqs` |
| TTFT tăng vọt từ 0.4s lên 8s vào giờ cao điểm | Hàng đợi prefill bị tắc bởi vài prompt cực dài | Tách pool request ngắn và dài, giới hạn `max_input_tokens`, bật prefix caching, auto-scale theo **queue depth** (không chỉ CPU!) |
| Đổi prompt/model xong bỗng dưng toàn hệ thống chập chờn | Dùng alias `latest` hoặc không qua eval/canary | **Pin cứng version model & prompt**, deploy canary 5%, giữ khả năng rollback nhanh |
| 1 khách hàng spam làm cả hệ thống hết quota OpenAI | Thiếu rate limit theo tenant | Đặt token-bucket rate limit **per-user / per-tenant** ở tầng LLM Gateway |
| Bill cloud cuối tháng gấp 5× dự kiến | Vòng lặp Agent lỗi, không có cap budget/alert | Đặt hard budget alert ở provider & Gateway, đặt `max_tokens` và `max_steps` |

---

## 6. Bài tập thực hành (Lab 8)

1. Chạy `docker-compose.yml` gồm 3 service: `api` (FastAPI có Gateway fallback), `redis` (exact cache + rate limit), và `ollama` (hoặc vLLM nếu có GPU).
2. Giả lập provider chính bị lỗi timeout → chứng minh Gateway tự động chuyển sang provider dự phòng trong `<1s` và log rõ `model_tier="backup"`.
3. Viết script load test ngắn (gửi 50 request đồng thời bằng `asyncio`/`locust`) để đo **P50, P95 latency** và **cache hit rate**.

---

## 7. Câu hỏi phỏng vấn nhanh

1. **PagedAttention của vLLM giải quyết vấn đề gì?**
   → Giải quyết sự phân mảnh và cấp phát dư thừa bộ nhớ của **KV Cache** bằng cách chia KV Cache thành các khối (blocks/pages) không liên tục, giúp tăng mạnh batch size hiệu dụng và throughput trên cùng 1 GPU.
2. **Continuous Batching khác Static Batching thế nào?**
   → Static batching đợi mọi request trong batch sinh xong mới nhận batch mới (lãng phí GPU vì request ngắn phải ngồi chờ request dài). Continuous batching lập lịch ở mức từng bước sinh token (iteration-level), request nào xong thì nhả slot cho request mới ngay.
3. **Khi nào một hệ thống RAG cần scale GPU self-host bằng metric nào?**
   → Dựa vào **GPU KV Cache usage**, **số request đang chờ trong queue**, **TTFT P95** và **TPOT P95** — **không phải CPU utilization**!

---
⬅️ [Bài 7 – Evaluation, Observability & Guardrails](../07-evals-observability-and-guardrails/README.md) · ➡️ [Bài 9 – AI System Design & Architecture](../09-ai-system-design/README.md)
