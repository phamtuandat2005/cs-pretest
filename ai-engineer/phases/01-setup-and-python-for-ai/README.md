# Bài 1. NỀN TẢNG KỸ THUẬT PHẦN MỀM & PYTHON CHO AI ENGINEER

> **Mục tiêu:** Chuyển từ tư duy *"chạy code trong Jupyter Notebook"* sang tư duy *"kỹ sư phần mềm xây dựng hệ thống AI ổn định, dễ test, dễ deploy"*.
>
> ⬅️ [Mục lục khóa học](../../README.md) · ➡️ [Bài 2 – LLM Foundations & Prompt Engineering](../02-llm-foundations-and-prompting/README.md)

---

## 1. Vì sao nhiều bạn giỏi ML nhưng vẫn trượt phỏng vấn AI Engineer?

Ở công ty thực tế, mô hình AI chỉ chiếm ~10–20% tổng lượng code. Phần còn lại là **API, xử lý I/O bất đồng bộ, validate dữ liệu, retry khi API bên thứ ba lỗi, logging, cấu hình, Docker, kiểm thử tự động và giám sát**. Một AI Engineer giỏi luôn viết code để người khác đọc được, bảo trì được và hệ thống không sập lúc 2 giờ sáng.

---

## 2. Tư duy cấu trúc dự án chuẩn Production

Không bao giờ nhét toàn bộ code vào 1 file `app.py` dài 1.000 dòng hoặc để bí mật API key trực tiếp trong code.

```text
my-ai-service/
├── pyproject.toml           # Quản lý dependency (uv / poetry) & linter (ruff)
├── .env.example             # Mẫu biến môi trường (commit lên git; KHÔNG commit .env)
├── Dockerfile               # Đóng gói môi trường chạy đồng nhất
├── src/
│   └── my_ai/
│       ├── config.py        # Load & validate settings bằng pydantic-settings
│       ├── schemas.py       # Pydantic models cho request/response/LLM output
│       ├── clients/         # Wrapper gọi LLM API, Vector DB (có retry, timeout)
│       ├── services/        # Business logic (RAG, Agent, Extraction)
│       ├── prompts/         # Lưu prompt tách riêng, có version (v1, v2)
│       └── api.py           # FastAPI routes + health check + streaming SSE
└── tests/
    ├── unit/                # Test nhanh với mock LLM (không tốn tiền API)
    └── evals/               # Bộ đánh giá chất lượng đầu ra (golden set)
```

---

## 3. Các kỹ thuật Python bắt buộc trong công việc hàng ngày

### 3.1. Type Hints & Pydantic (Xương sống của AI Engineering)

Mọi dữ liệu đi vào API, đi ra từ API và **đặc biệt là output của LLM** đều phải được kiểm tra kiểu chặt chẽ bằng Pydantic.

```python
from datetime import datetime
from typing import Literal
from pydantic import BaseModel, Field, field_validator


class Citation(BaseModel):
    doc_id: str = Field(..., description="Mã tài liệu nguồn")
    page: int = Field(..., ge=1, description="Số trang (bắt đầu từ 1)")
    snippet: str = Field(..., min_length=1, max_length=500)


class RagResponse(BaseModel):
    answer: str
    confidence: Literal["high", "medium", "low"]
    citations: list[Citation] = Field(default_factory=list)
    latency_ms: float = Field(..., ge=0)
    created_at: datetime = Field(default_factory=datetime.utcnow)

    @field_validator("answer")
    @classmethod
    def answer_not_blank(cls, v: str) -> str:
        if not v.strip():
            raise ValueError("answer không được để trống")
        return v.strip()


# Quản lý cấu hình an toàn từ biến môi trường (pip install pydantic-settings)
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    openai_api_key: str
    model_name: str = "gpt-4o-mini"
    request_timeout_s: float = 30.0
    max_retries: int = 3
    log_level: str = "INFO"
```

> **Lỗi thường gặp:** Dùng `dict` lỏng lẻo (`res["choices"][0]["message"]["content"]`) khắp nơi → chỉ cần LLM trả sai 1 tên key hoặc thiếu field là cả backend crash với `KeyError`.

### 3.2. Async I/O (`asyncio`) — Vũ khí tăng tốc 10 lần khi gọi LLM

Ứng dụng AI là **I/O-bound** (chủ yếu ngồi chờ mạng từ OpenAI/Anthropic/Vector DB/OCR). Nếu gọi 20 câu tuần tự mất 20 × 2s = **40 giây**, gọi song song có kiểm soát chỉ mất **~2–4 giây**.

![So sánh Async và Sync](../../../images/ai_async_vs_sync.png)

```python
import asyncio
import random
from typing import Awaitable, Callable, TypeVar

T = TypeVar("T")


async def retry_with_backoff(
    fn: Callable[[], Awaitable[T]],
    max_retries: int = 3,
    base_delay: float = 0.5,
) -> T:
    """Retry với exponential backoff + jitter (bắt buộc khi gọi LLM API)."""
    for attempt in range(max_retries + 1):
        try:
            return await fn()
        except Exception as exc:  # thực tế nên bắt cụ thể RateLimitError, TimeoutError
            if attempt == max_retries:
                raise
            delay = base_delay * (2 ** attempt) + random.uniform(0, 0.3)
            print(f"[retry {attempt + 1}/{max_retries}] {exc} -> chờ {delay:.2f}s")
            await asyncio.sleep(delay)


async def process_batch(items: list[str], worker: Callable[[str], Awaitable[T]], concurrency: int = 5) -> list[T]:
    """Chạy song song nhưng GIỚI HẠN số request đồng thời bằng Semaphore để tránh lỗi 429."""
    sem = asyncio.Semaphore(concurrency)

    async def _run(item: str) -> T:
        async with sem:
            return await retry_with_backoff(lambda: worker(item))

    return await asyncio.gather(*(_run(x) for x in items))
```

> **Lưu ý sống còn:**
> 1. **Không** gọi hàm chặn luồng (`time.sleep`, `requests.get`, đọc file nặng) bên trong `async def` — nó đóng băng toàn bộ event loop! Dùng `httpx.AsyncClient` và `asyncio.sleep`.
> 2. Luôn dùng `asyncio.Semaphore(N)` — nếu bắn 500 request cùng lúc sẽ dính `429 Too Many Requests` (rate limit).
> 3. **Jitter** (cộng ngẫu nhiên vài trăm ms) giúp tránh hiện tượng *thundering herd* (tất cả request lỗi cùng lúc lại retry đè lên nhau đúng 1 giây).

### 3.3. NumPy / Vectorization cơ bản cho AI Engineer

Khi xử lý embedding trong RAM (ví dụ tìm top-k cosine similarity trên vài chục nghìn vector), **không bao giờ** dùng vòng lặp `for` thuần Python:

```python
import numpy as np


def cosine_top_k(query: np.ndarray, matrix: np.ndarray, k: int = 5) -> list[tuple[int, float]]:
    """
    query: (d,)
    matrix: (N, d)
    Nhanh hơn vòng lặp Python thuần hàng trăm lần.
    """
    q_norm = query / (np.linalg.norm(query) + 1e-12)
    m_norms = matrix / (np.linalg.norm(matrix, axis=1, keepdims=True) + 1e-12)
    scores = m_norms @ q_norm  # (N,)
    k = min(k, len(scores))
    # argpartition O(N) nhanh hơn argsort O(N log N) khi N lớn
    idx = np.argpartition(-scores, k - 1)[:k]
    idx = idx[np.argsort(-scores[idx])]
    return [(int(i), float(scores[i])) for i in idx]
```

---

## 4. Xây dựng API AI chuẩn Production bằng FastAPI + Streaming (SSE)

Người dùng ghét chờ 8 giây màn hình trắng rồi mới thấy cả đoạn văn. Với LLM, **streaming token theo thời gian thực** qua **Server-Sent Events (SSE)** giúp cảm nhận độ trễ (TTFT – *Time To First Token*) giảm từ 8 giây xuống còn **~0.5 giây**.

```python
import json
import logging
import time
import uuid
from typing import AsyncGenerator

from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field

logging.basicConfig(
    level=logging.INFO,
    format='{"time":"%(asctime)s","level":"%(levelname)s","msg":%(message)s}',
)
logger = logging.getLogger("ai-api")

app = FastAPI(title="AI Service Template", version="1.0.0")


class ChatRequest(BaseModel):
    query: str = Field(..., min_length=1, max_length=4000)
    session_id: str | None = None


@app.middleware("http")
async def add_request_id_and_timing(request: Request, call_next):
    req_id = request.headers.get("x-request-id", str(uuid.uuid4()))
    t0 = time.perf_counter()
    response = await call_next(request)
    elapsed_ms = (time.perf_counter() - t0) * 1000
    response.headers["x-request-id"] = req_id
    logger.info(json.dumps({
        "request_id": req_id,
        "path": request.url.path,
        "status": response.status_code,
        "latency_ms": round(elapsed_ms, 2),
    }))
    return response


@app.get("/health")
async def health():
    return {"status": "ok"}


async def fake_llm_stream(query: str) -> AsyncGenerator[str, None]:
    """Thay bằng client.responses.create(..., stream=True) hoặc AsyncOpenAI stream thực tế."""
    for token in f"Đang trả lời câu hỏi: {query}".split():
        yield token + " "


@app.post("/v1/chat/stream")
async def chat_stream(payload: ChatRequest):
    if not payload.query.strip():
        raise HTTPException(status_code=400, detail="query rỗng")

    async def event_generator() -> AsyncGenerator[str, None]:
        try:
            async for chunk in fake_llm_stream(payload.query):
                yield f"data: {json.dumps({'token': chunk}, ensure_ascii=False)}\n\n"
            yield "data: [DONE]\n\n"
        except Exception as exc:
            logger.error(json.dumps({"error": str(exc)}))
            yield f"data: {json.dumps({'error': 'internal_error'})}\n\n"

    return StreamingResponse(
        event_generator(),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )
```

> **Lưu ý cực hay khi deploy sau Nginx:** Phải thêm header `X-Accel-Buffering: no`, nếu không Nginx sẽ gom hết stream lại rồi mới trả về một cục làm mất tác dụng streaming!

---

## 5. Docker, Testing & Quản lý dependency hiện đại

### 5.1. Dockerfile gọn, an toàn, cache tốt

```dockerfile
FROM python:3.11-slim

WORKDIR /app

# Cài dependency trước để tận dụng Docker layer cache
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Chạy bằng user thường (không chạy root trong production)
RUN useradd -m appuser
COPY src/ ./src/
USER appuser

ENV PYTHONPATH=/app/src PYTHONUNBUFFERED=1
EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=5s CMD python -c "import urllib.request; urllib.request.urlopen('http://localhost:8000/health')" || exit 1

CMD ["uvicorn", "my_ai.api:app", "--host", "0.0.0.0", "--port", "8000", "--workers", "2"]
```

### 5.2. Unit Test cho hệ thống AI (Không tốn tiền API khi chạy CI)

```python
import numpy as np
import pytest
from my_ai.vector import cosine_top_k


def test_cosine_top_k_ordering():
    docs = np.array([[1.0, 0.0], [0.0, 1.0], [0.8, 0.6]])
    res = cosine_top_k(np.array([1.0, 0.0]), docs, k=2)
    assert res[0][0] == 0
    assert res[0][1] == pytest.approx(1.0)
    assert res[1][0] == 2
    assert res[1][1] == pytest.approx(0.8)


def test_cosine_zero_vector_does_not_nan():
    docs = np.array([[0.0, 0.0], [1.0, 0.0]])
    res = cosine_top_k(np.array([1.0, 0.0]), docs, k=2)
    assert all(np.isfinite(score) for _, score in res)
```

> **Nguyên tắc vàng:** Unit test **phải nhanh, xác định (deterministic) và miễn phí** → luôn mock cuộc gọi LLM. Việc kiểm tra chất lượng câu trả lời của LLM thật thuộc về **Evaluation Suite** (xem [Bài 7](../07-evals-observability-and-guardrails/README.md)).

### 5.3. Lệnh Git, Linux & Công cụ thiết yếu

- **Quản lý môi trường:** **`uv`** (nhanh gấp 10–100× pip/poetry, chuẩn mới 2025–2026) hoặc `poetry`.
- **Lint & Format:** `ruff check .` và `ruff format .` + `mypy src/`.
- **Kiểm soát bí mật:** Luôn dùng `.env` (thêm vào `.gitignore`) và cài `pre-commit` hook (`detect-secrets` / `gitleaks`). **Không bao giờ** đẩy API key lên GitHub (bot quét key chỉ trong vài giây!).
- **SQL cơ bản:** `JOIN`, `GROUP BY`, `CTE`, `INDEX`, JSONB (vì PostgreSQL + `pgvector` là stack thực tế phổ biến nhất).

---

### Giải thích chi tiết từng hàm & tác dụng thực tế

| Hàm / Lớp | Đầu vào → Đầu ra | Dùng để làm gì & Vì sao cần trong production? |
|---|---|---|
| `Citation`, `RagResponse` (`BaseModel`) | JSON/dict → object đã validate | Ép kiểu chặt chẽ cho dữ liệu vào/ra API và output LLM. Thiếu trường hoặc sai kiểu sẽ báo lỗi rõ ràng thay vì crash `KeyError`. |
| `answer_not_blank()` (`@field_validator`) | `str` → `str` đã cắt khoảng trắng | Chặn trường hợp LLM trả về `"   "` (chuỗi rỗng nhưng qua được check `str`). |
| `Settings` (`BaseSettings`) | Biến môi trường `.env` → cấu hình typed | Không hardcode API key trong code; nếu quên cấu hình `OPENAI_API_KEY` thì app báo lỗi ngay lúc khởi động. |
| `retry_with_backoff(fn, max_retries, base_delay)` | Hàm async `fn` → kết quả `T` | Tự thử lại khi API gặp lỗi tạm thời (`429`, `503`, timeout), thời gian chờ tăng gấp đôi (`base * 2^attempt`) + **jitter** ngẫu nhiên để tránh các client đâm lại cùng một giây. |
| `process_batch(items, worker, concurrency)` | Danh sách task + giới hạn `N` → danh sách kết quả | Chạy song song bằng `asyncio.gather` nhưng khóa tối đa `N` request cùng lúc qua **`asyncio.Semaphore`**, tăng tốc gấp 3–10× mà không bị chặn `429`. |
| `cosine_top_k(query, matrix, k)` | Vector `(d,)` & ma trận `(N, d)` → top `k` `(index, score)` | Chuẩn hóa L2 (cộng `1e-12` tránh chia 0 khi gặp vector rỗng), nhân ma trận vector hóa NumPy, dùng `np.argpartition` độ phức tạp $O(N)$ nhanh hơn `argsort` khi `N` lớn. |
| `add_request_id_and_timing()` (middleware) | `Request` → `Response` kèm `x-request-id` | Gắn ID duy nhất cho từng request & log JSON có `latency_ms` để truy vết nhanh khi khách báo chậm/lỗi. |
| `chat_stream()` + `event_generator()` | `ChatRequest` → luồng SSE `text/event-stream` | Đẩy từng token ngay khi sinh (giảm cảm giác chờ **TTFT**); header `X-Accel-Buffering: no` ngăn Nginx gom hết response lại. |
| `test_cosine_*()` (`pytest`) | Dữ liệu giả lập → `assert` | Kiểm chứng logic thuần nhanh & miễn phí trong CI (không gọi LLM thật). |

---

## 6. Bảng khắc phục sự cố thường gặp (Troubleshooting)

| Sự cố | Nguyên nhân gốc | Cách khắc phục |
|---|---|---|
| FastAPI bị chậm/treo dù dùng `async def` | Gọi thư viện đồng bộ (`requests`, `time.sleep`, CPU nặng) trong `async def` | Đổi sang `httpx.AsyncClient`; việc nặng CPU thì dùng hàm thường `def` (FastAPI tự chạy trên threadpool) hoặc `asyncio.to_thread` / Celery worker |
| Lỗi `429 Too Many Requests` khi chạy batch | Bắn quá nhiều request song song vượt RPM/TPM | Dùng `asyncio.Semaphore` + retry exponential backoff có jitter |
| Streaming SSE trả về một cục cuối cùng | Reverse proxy (Nginx / CloudFront) buffer response | Thêm header `X-Accel-Buffering: no`, `Cache-Control: no-cache` |
| Docker build lại từ đầu mất 5 phút mỗi lần sửa 1 dòng code | Đặt `COPY . .` trước `RUN pip install` | Copy `requirements.txt` / `pyproject.toml` và cài trước, copy `src/` sau |
| Vector cosine bị `NaN` | Vector toàn số `0` làm mẫu số norm = 0 | Cộng `1e-12` vào mẫu số norm trước khi chia |
| Lộ API key trên GitHub | Commit nhầm `.env` hoặc hardcode trong notebook | Thu hồi (revoke) & tạo key mới **ngay lập tức** (`git rm` là chưa đủ vì key vẫn nằm trong git history!) |

---

## 7. Bài tập thực hành (Lab 1)

1. Khởi tạo repo `ai-service-template` theo đúng cấu trúc mục 2, dùng `uv` hoặc `venv`.
2. Viết endpoint `POST /v1/extract` dùng Pydantic validate input & output, gọi song song 5 item qua `process_batch` (mock độ trễ bằng `asyncio.sleep`).
3. Thêm middleware log JSON có `request_id` và `latency_ms`.
4. Viết 3 unit test với `pytest` (case đúng, case input lỗi 422, case retry thành công ở lần thử thứ 2).
5. Đóng gói bằng `Dockerfile`, chạy `docker build` + `docker run -p 8000:8000` và test bằng `curl` hoặc `/docs`.

---

## 8. Câu hỏi phỏng vấn nhanh

1. **Khi nào nên dùng `async def` vs `def` trong FastAPI?**
   → `async def` cho tác vụ I/O bất đồng bộ (gọi LLM API, DB async); `def` cho code đồng bộ/CPU nhẹ vì FastAPI tự đẩy vào threadpool tránh chặn event loop. CPU rất nặng (OCR, embedding local lớn) nên đẩy sang background worker/queue riêng.
2. **Tại sao exponential backoff cần thêm jitter?**
   → Khi nhiều client lỗi rate limit cùng thời điểm, nếu cùng chờ đúng $1s, 2s, 4s$ sẽ lại đâm vào API cùng lúc; jitter phân tán thời điểm retry.
3. **Làm sao test CI khi code gọi LLM vốn không tất định và tốn tiền?**
   → Tách 2 tầng: Unit/Integration test dùng mock/record-replay (chạy mọi PR); Eval test gọi LLM thật trên golden dataset (chạy theo lịch hoặc trước khi release).

---
⬅️ [Mục lục khóa học](../../README.md) · ➡️ [Bài 2 – LLM Foundations & Prompt Engineering](../02-llm-foundations-and-prompting/README.md)
