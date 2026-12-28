# Bài 8. SERVING, INFERENCE OPTIMIZATION & MLOps / LLMOps

> **Mục tiêu:** Hiểu cách vận hành hệ thống AI **nhanh, tối ưu chi phí và có độ sẵn sàng cao** trên production: lượng tử hóa (Quantization), **vLLM / PagedAttention / Continuous Batching**, **LLM Gateway (routing, retry, circuit breaker, fallback, cost control)**, CI/CD/CT, và giám sát drift.
>
> ⬅️ [Bài 7 – Evaluation, Observability & Guardrails](../07-evals-observability-and-guardrails/README.md) · ➡️ [Bài 9 – AI System Design & Architecture](../09-ai-system-design/README.md)

---

## 1. Self-host Model vs Dùng API thương mại — Chọn thế nào?

| Tiêu chí | Commercial API (OpenAI / Anthropic / Gemini) | Self-host Open-weight (vLLM / SGLang + Qwen/Llama) |
|---|---|---|
| **Thời gian ra sản phẩm** | Vài giờ | Vài ngày – vài tuần |
| **Chi phí lúc traffic thấp** | **Rất rẻ** (trả theo token) | Đắt (thuê GPU 24/7 dù không có khách!) |
| **Chi phí lúc traffic cực lớn / ổn định** | Tăng tuyến tính rất cao | **Thường rẻ hơn đáng kể** (tùy GPU utilization & chi phí vận hành) |
| **Quyền riêng tư / Tuân thủ (Ngân hàng, Y tế)** | Phụ thuộc SLA/DPA (ZDR) | **Kiểm soát dữ liệu nội bộ (on-prem/VPC)** |
| **Model nhỏ sau khi fine-tune (Distillation)** | Fine-tune đắt/giới hạn | **Tối ưu cực mạnh** (chạy 1–2 GPU phục vụ hàng nghìn req/phút) |

> **Lời khuyên thực chiến:** Khởi đầu bằng **API thương mại** để xác minh giá trị sản phẩm & xây Golden Dataset → khi traffic lớn, yêu cầu bảo mật nội bộ, hoặc đã fine-tune model nhỏ → chuyển dần các tác vụ phù hợp sang **self-host**!

---

## 2. 5 kỹ thuật tối ưu Inference LLM bắt buộc phải biết

1. **Quantization (Lượng tử hóa):** Giảm độ chính xác số của trọng số từ `FP16` (16-bit) xuống `FP8`, `INT8`, `INT4`.
   - **FP8:** Gần như không mất chất lượng trên GPU H100/L40S/4090, tăng throughput mạnh.
   - **AWQ / GPTQ (4-bit):** Chuẩn cho GPU server (vLLM, SGLang) — giảm **~3.5–4× VRAM**, giảm tốc độ đọc bộ nhớ!
   - **GGUF (`Q4_K_M`):** Chuẩn cho CPU / Apple Silicon / máy cá nhân (`llama.cpp`, Ollama).
2. **PagedAttention (vLLM):** Thay vì cấp phát bộ nhớ KV Cache liên tục cho độ dài tối đa (gây phân mảnh bộ nhớ lớn), PagedAttention chia KV Cache thành các "trang" cố định giống bộ nhớ ảo của hệ điều hành → tăng mạnh số request đồng thời *(mức tăng phụ thuộc độ dài prompt/output và tải thực tế; xem Kwon et al., SOSP 2023)*.
3. **Continuous (In-flight) Batching:** Thay vì đợi cả batch 16 câu xong câu dài nhất mới nhả chỗ (static batching), Continuous Batching chèn ngay request mới vào GPU ở **mỗi bước token** khi 1 request cũ vừa chạm `<EOS>`.
4. **Prefix Caching (Automatic Prefix Caching):** Tái sử dụng KV Cache cho phần system prompt / tài liệu chung lặp lại giữa nhiều request.
5. **Speculative Decoding:** Dùng 1 model nháp siêu nhỏ (*draft model*) đoán nhanh vài token, rồi model lớn kiểm chứng cả nhóm trong **1 lượt forward song song** → giảm độ trễ decode đáng kể (tùy mức độ khớp phân phối giữa draft và target model) mà **bảo toàn phân phối đầu ra của target model** về mặt toán học.

### 2.1. Toán học & Ví dụ tính tay: PagedAttention và Speculative Decoding

1. **Giảm lãng phí phân mảnh nội (Internal Fragmentation) trong PagedAttention (Kwon et al., SOSP 2023):**
   - *Cấp phát liên tục truyền thống:* Mỗi request phải giữ trước $L_{\max}$ slot KV Cache. Nếu độ dài thực tế là $L_{\text{act}}$, tỉ lệ bộ nhớ bị giữ thừa là $\frac{L_{\max} - L_{\text{act}}}{L_{\max}}$.
   - *PagedAttention với kích thước trang $B_{\text{page}}$ token (thường $B_{\text{page}} = 16$):* Số trang cấp phát đúng theo nhu cầu là $N_{\text{pages}} = \lceil L_{\text{act}} / B_{\text{page}} \rceil$, nên lãng phí phân mảnh nội chỉ xảy ra ở **trang cuối cùng** ($\le B_{\text{page}} - 1$ token!).
   - **Ví dụ tính tay:** Cho `max_model_len` $= L_{\max} = 4{,}096$, một request thực tế dùng $L_{\text{act}} = 520$ token, $B_{\text{page}} = 16$:
     - Cấp phát liên tục: giữ `4.096` slot → lãng phí $4{,}096 - 520 = \mathbf{3{,}576\text{ slot}}$ (**87.3% VRAM của request đó bị bỏ trống!**).
     - PagedAttention: cấp $\lceil 520 / 16 \rceil = 33$ trang $= 33 \times 16 = 528$ slot → chỉ dư đúng $528 - 520 = \mathbf{8\text{ slot}}$ (**lãng phí 1.5%**, cho phép nhét nhiều gấp ~7× số request độ dài tương đương vào cùng ngân sách KV Cache!).

2. **Số token kỳ vọng sinh ra mỗi bước kiểm chứng trong Speculative Decoding (Leviathan et al., ICML 2023):**
   Nếu draft model đề xuất $\gamma$ token với tỉ lệ chấp nhận trung bình mỗi bước là $\alpha \in [0, 1]$, số token hợp lệ kỳ vọng thu được sau **1 lượt forward song song** của target model là:
   $$\mathbb{E}[\text{tokens/step}] = \frac{1 - \alpha^{\gamma + 1}}{1 - \alpha} \quad (\text{khi } \alpha < 1)$$
   và hệ số tăng tốc lý thuyết (khi chi phí 1 bước draft bằng $c \ll 1$ lần chi phí 1 bước target) xấp xỉ $\text{Speedup} \approx \frac{1 - \alpha^{\gamma + 1}}{(1 - \alpha)(\gamma c + 1)}$.
   - **Ví dụ tính tay:** Với $\gamma = 4$, tỉ lệ khớp $\alpha = 0.80$, tỷ số chi phí $c = 0.05$:
     - $\mathbb{E}[\text{tokens/step}] = \frac{1 - 0.8^5}{1 - 0.8} = \frac{1 - 0.32768}{0.2} = \mathbf{3.3616}$ token / lượt kiểm chứng.
     - Chi phí thời gian tương đối mỗi lượt: $4 \times 0.05 + 1 = 1.20 \Rightarrow \text{Speedup} \approx \frac{3.3616}{1.20} \approx \mathbf{2.80\times}$. *(Ngược lại nếu draft model đoán kém $\alpha = 0.20$, $\mathbb{E}[\text{tokens}] \approx 1.25 / 1.20 \approx 1.04\times$ — hầu như không tăng tốc, thậm chí chậm hơn nếu batch đang lớn và bị compute-bound!)*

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

### Code mẫu Python: `LLMGateway` rút gọn (Timeout + Transient Retry + Circuit Breaker + Fallback + Cost Tracker)

> **Phạm vi minh họa (đã hiệu đính sau Audit `H5`):** Đoạn code dưới đây cài thật **timeout, retry lỗi tạm thời (có jitter), circuit breaker tối giản, chuỗi fallback và tính chi phí** để chạy kiểm thử độc lập với mock provider. Các lớp **rate limit per-tenant (Redis token-bucket)**, **model routing bằng classifier**, và **exact/semantic cache** không nằm trong class rút gọn này — cần tách thành middleware/service riêng khi đưa lên production.

```python
import asyncio
import random
import time
from dataclasses import dataclass

# Đơn giá MINH HỌA (USD / 1M tokens) tại thời điểm biên soạn (12/2026) —
# luôn đọc từ config & kiểm tra lại bảng giá hiện hành của từng nhà cung cấp!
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
    def __init__(
        self,
        providers: dict,
        failure_threshold: int = 2,
        cooldown_s: float = 30.0,
        max_retries_per_tier: int = 1,
    ):
        """providers: {"fast": async_fn, "smart": async_fn, "backup": async_fn}"""
        self.providers = providers
        self.failure_threshold = failure_threshold
        self.cooldown_s = cooldown_s
        self.max_retries_per_tier = max_retries_per_tier
        self._failures: dict[str, int] = {}
        self._open_until: dict[str, float] = {}

    def _is_circuit_open(self, tier: str) -> bool:
        return time.monotonic() < self._open_until.get(tier, 0.0)

    def _record_success(self, tier: str) -> None:
        self._failures[tier] = 0
        self._open_until.pop(tier, None)

    def _record_failure(self, tier: str) -> None:
        cnt = self._failures.get(tier, 0) + 1
        self._failures[tier] = cnt
        if cnt >= self.failure_threshold:
            self._open_until[tier] = time.monotonic() + self.cooldown_s

    async def complete(
        self,
        prompt: str,
        tier: str = "fast",
        timeout_s: float = 20.0,
    ) -> LLMResult:
        chain = [tier, "backup"] if tier != "backup" else ["backup"]
        last_err: Exception | None = None

        for candidate in chain:
            if candidate not in self.providers:
                continue
            if self._is_circuit_open(candidate):
                last_err = RuntimeError(f"Circuit open for tier={candidate}")
                continue

            for attempt in range(self.max_retries_per_tier + 1):
                t0 = time.perf_counter()
                try:
                    text, in_tok, out_tok = await asyncio.wait_for(
                        self.providers[candidate](prompt), timeout=timeout_s
                    )
                    self._record_success(candidate)
                    return LLMResult(
                        text=text,
                        model_tier=candidate,
                        input_tokens=in_tok,
                        output_tokens=out_tok,
                        cost_usd=round(estimate_cost(candidate, in_tok, out_tok), 6),
                        latency_ms=round((time.perf_counter() - t0) * 1000, 1),
                    )
                except (TimeoutError, RuntimeError, ConnectionError) as exc:
                    last_err = exc
                    if attempt < self.max_retries_per_tier:
                        await asyncio.sleep(0.05 * (2 ** attempt) + random.uniform(0.0, 0.03))
                    else:
                        self._record_failure(candidate)
                except Exception as exc:
                    # Lỗi không phải transient (vd 400 Bad Request / payload sai) không retry mù quáng
                    last_err = exc
                    break
        raise RuntimeError(f"Tất cả model đều thất bại: {last_err}")
```

**5 chiến thuật cắt giảm chi phí (hiệu quả thực tế phụ thuộc đặc thù traffic & prompt):**
1. **Model Routing:** Dùng model nhỏ phân loại độ khó — phần lớn câu dễ đi qua model rẻ, câu khó mới đẩy lên model đắt.
2. **Prompt Caching:** Đặt system prompt & tool schema cố định lên đầu.
3. **Exact + Semantic Cache:** Tránh trả tiền 2 lần cho cùng một câu hỏi lặp lại.
4. **Rút ngắn output & context:** Output thường đắt gấp nhiều lần input — tránh nhồi chunk thừa và yêu cầu súc tích khi chỉ cần JSON ngắn.
5. **Batch API (tác vụ offline):** Các job tóm tắt/phân loại hàng đêm không cần gấp dùng **Batch API** (nhiều nhà cung cấp chiết khấu đáng kể, ví dụ ~50% cho batch không đồng bộ).

---

### Giải thích chi tiết từng hàm trong `LLMGateway`

| Lớp / Hàm | Đầu vào → Đầu ra | Tác dụng & Giá trị kỹ thuật |
|---|---|---|
| `LLMResult` (`dataclass`) | — | Chuẩn hóa kết quả trả về (nội dung, tier đã dùng, số token, chi phí ước tính USD, `latency_ms`). |
| `estimate_cost(tier, in_tok, out_tok)` | Số token vào/ra + bảng giá → `float` (USD) | Tính chi phí ước tính theo bảng giá minh họa (tách riêng đơn giá input và output). |
| `_is_circuit_open` / `_record_success` / `_record_failure` | `tier` → trạng thái breaker | Triển khai **Circuit Breaker tối giản**: nếu 1 provider lỗi liên tiếp `failure_threshold` lần, tạm ngắt trong `cooldown_s` giây để chuyển thẳng sang provider dự phòng thay vì tốn timeout ở mọi request. |
| `LLMGateway.complete(prompt, tier, timeout_s)` | Prompt + tier ưu tiên → `LLMResult` | Thực thi **timeout (`asyncio.wait_for`)**, **retry lỗi tạm thời có jitter**, **circuit breaker** và **chuỗi Fallback** (`chính → backup`); không retry lỗi không phải transient. |

#### Pseudocode Máy trạng thái Circuit Breaker & Đối chiếu `LLMGateway` vs Hệ thống Production (`LiteLLM Proxy` / `Envoy AI Gateway`)

```text
ALGORITHM GatewayCompleteWithBreaker(prompt, chain, threshold, cooldown_s):
  FOR tier IN chain:
    IF NowMonotonic() < open_until[tier]: CONTINUE   // trạng thái OPEN -> nhảy sang backup ngay!
    FOR attempt = 0 TO max_retries:
      TRY:
        res <- AwaitWithTimeout(CallProvider(tier, prompt), timeout_s)
        failures[tier] <- 0; DELETE open_until[tier] // hồi phục về CLOSED
        RETURN res
      CATCH TransientError:
        IF attempt < max_retries: SleepAsync(BackoffWithJitter(attempt))
        ELSE:
          failures[tier] <- failures[tier] + 1
          IF failures[tier] >= threshold: open_until[tier] <- NowMonotonic() + cooldown_s
      CATCH NonTransientError:
        BREAK                                        // lỗi 400/schema -> không retry vô ích
  RAISE AllProvidersFailed
```

| Khía cạnh | `LLMGateway` rút gọn (trong bài) | `LiteLLM Proxy` / `Portkey` / `Envoy AI Gateway` |
|---|---|---|
| Phạm vi trạng thái Breaker | Biến `dict` cục bộ trong 1 worker process | Chia sẻ trạng thái tập trung/phân tán + cơ chế **Half-Open probe** chuẩn (chỉ cho 1 request thăm dò đi qua sau khi hết `cooldown_s`) |
| Quản lý hạn mức & Bảo mật | Chưa gồm rate limit / auth | Virtual API Keys, giới hạn RPM/TPM & ngân sách USD theo `team_id`/`user_id` trên Redis + Postgres, tích hợp PII Guardrails và OpenTelemetry |
| Hỗ trợ Streaming | Minh họa `complete()` trả trọn gói | Hỗ trợ fallback trước first-token cho luồng SSE `chat/completions` chuẩn OpenAI trên hơn 100 provider |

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

## 8. Đánh giá năng lực & Tài liệu tham khảo gốc

- 📝 **Bài tập tự luyện (Tính tay + Code + Phân tích lỗi):** [exercises/exercises.md](exercises/exercises.md)
- ✅ **Lời giải chi tiết & Giải thích đáp án nhiễu:** [solutions/solutions.md](solutions/solutions.md)
- 📚 **Danh mục bài báo gốc & Tài liệu chính thống:** [references.md](references.md)

---
⬅️ [Bài 7 – Evaluation, Observability & Guardrails](../07-evals-observability-and-guardrails/README.md) · ➡️ [Bài 9 – AI System Design & Architecture](../09-ai-system-design/README.md)
