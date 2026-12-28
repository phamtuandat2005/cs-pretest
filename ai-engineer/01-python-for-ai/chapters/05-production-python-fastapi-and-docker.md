# Chương 5. Production Python: FastAPI Streaming, Logging, Testing và Docker

> **Tóm tắt chương:** Đưa logic AI từ notebook thành **một microservice đáng tin cậy** có cấu trúc thư mục rõ ràng, cấu hình an toàn, phản hồi **streaming SSE** giảm TTFT cảm nhận, log JSON truy vết theo `request_id`, unit test miễn phí trong CI (`pytest`) và đóng gói Docker gọn nhẹ bảo mật. *(Chương này kế thừa và nâng cấp từ `phases/01` cũ.)*

⬅️ [Chương 4](04-numpy-and-pandas-for-ai.md) · ➡️ [Bài tập Module 01](../exercises/module-01-exercises.md)

---

## 1. Bản chất và động cơ hình thành

Ở công ty thực tế, mã mô hình AI chỉ chiếm khoảng 10–20% repository. 80–90% còn lại là **API contract, xử lý lỗi, timeout, streaming, logging, cấu hình bí mật, test tự động và container hóa**. Nếu không làm chủ lớp kỹ thuật này, ngay cả mô hình xuất sắc nhất cũng không thể phục vụ người dùng ổn định.

---

## 2. Cấu trúc Repository AI Service chuẩn Production

```text
my-ai-service/
├── pyproject.toml           # Dependency (uv / poetry), ruff, mypy, pytest config
├── .env.example             # Mẫu biến môi trường (commit được; TUYỆT ĐỐI KHÔNG commit .env)
├── Dockerfile               # Đóng gói môi trường đồng nhất, chạy non-root user
├── src/my_ai/
│   ├── config.py            # pydantic-settings: validate .env ngay khi startup
│   ├── schemas.py           # Pydantic v2 models cho API input/output
│   ├── clients/             # Wrapper gọi LLM API / Vector DB (timeout, retry, semaphore)
│   ├── services/            # Business logic thuần (RAG, Agent, Extraction)
│   ├── prompts/             # Prompt tách riêng có phiên bản (v1.md, v2.md)
│   └── api.py               # FastAPI routes, middleware, /health, SSE streaming
└── tests/
    ├── unit/                # Test nhanh với mock LLM (0$ API, chạy mọi PR)
    └── evals/               # Bộ golden eval đo chất lượng model thật
```

---

## 3. Cơ chế Streaming SSE và Quản lý tài nguyên HTTP

- **Tại sao phải Stream?** Với câu trả lời 300 token mất 6 giây để sinh xong, trả một cục HTTP thường bắt người dùng nhìn màn hình trắng 6 giây. Với **Server-Sent Events (`text/event-stream`)**, token đầu tiên hiện sau ~0.4 giây (cải thiện mạnh **TTFT** cảm nhận).
- **Quản lý vòng đời trong FastAPI (`lifespan`):** Khởi tạo `httpx.AsyncClient` / connection pool Database **đúng 1 lần** khi server bật và đóng sạch khi server tắt (tránh tạo TCP/TLS handshake mới cho mỗi request gây chậm & rò rỉ socket!).
- **Bẫy Nginx Buffering:** Khi deploy sau reverse proxy (Nginx, CloudFront), phải trả thêm header `X-Accel-Buffering: no` và `Cache-Control: no-cache`, nếu không proxy sẽ gom hết token lại rồi mới gửi 1 lần.

---

## 4. Triển khai (Implementation)

### 4.1. FastAPI Streaming SSE + Structured JSON Logging + Middleware

> **Phạm vi & Trạng thái kiểm thử (theo Audit `H4`):** Đây là **template học thuật tối giản** — chưa gồm TLS termination, xác thực JWT/API key, rate limiting, graceful shutdown drain, hay Prometheus metrics. Phần chạy FastAPI với `httpx` và build Docker **chưa được kiểm thử runtime** trong môi trường kiểm định (thiếu `httpx`/Docker; phần `JsonFormatter` đã được kiểm thử độc lập với stdlib `logging`).

```python
from __future__ import annotations

from collections.abc import AsyncGenerator
from contextlib import asynccontextmanager
import json
import logging
import time
import uuid

from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import StreamingResponse
import httpx
from pydantic import BaseModel, Field


class JsonFormatter(logging.Formatter):
    """Đảm bảo MỌI log record (kể cả chuỗi văn bản thường từ thư viện ngoài) đều là JSON hợp lệ."""

    def format(self, record: logging.LogRecord) -> str:
        payload: dict[str, object] = {
            "time": self.formatTime(record, self.datefmt),
            "level": record.levelname,
            "logger": record.name,
        }
        msg = record.getMessage()
        extra_fields = getattr(record, "fields", None)
        if isinstance(extra_fields, dict):
            payload.update(extra_fields)
        payload["msg"] = msg
        if record.exc_info:
            payload["exc_info"] = self.formatException(record.exc_info)
        return json.dumps(payload, ensure_ascii=False, default=str)


handler = logging.StreamHandler()
handler.setFormatter(JsonFormatter())
logger = logging.getLogger("ai-api")
logger.setLevel(logging.INFO)
logger.handlers.clear()
logger.addHandler(handler)
logger.propagate = False


@asynccontextmanager
async def lifespan(app: FastAPI):
    app.state.http = httpx.AsyncClient(timeout=httpx.Timeout(30.0, connect=5.0))
    yield
    await app.state.http.aclose()


app = FastAPI(title="AI Service Template", version="1.0.0", lifespan=lifespan)


class ChatRequest(BaseModel):
    query: str = Field(..., min_length=1, max_length=4000)
    session_id: str | None = None


@app.middleware("http")
async def request_id_and_timing(request: Request, call_next):
    req_id = request.headers.get("x-request-id", str(uuid.uuid4()))
    t0 = time.perf_counter()
    response = await call_next(request)
    elapsed_ms = (time.perf_counter() - t0) * 1000
    response.headers["x-request-id"] = req_id
    logger.info(
        "http_request",
        extra={
            "fields": {
                "request_id": req_id,
                "method": request.method,
                "path": request.url.path,
                "status": response.status_code,
                "latency_ms": round(elapsed_ms, 2),
            }
        },
    )
    return response


@app.get("/health")
async def health() -> dict[str, str]:
    return {"status": "ok"}


async def token_stream(query: str) -> AsyncGenerator[str, None]:
    for word in f"Đang trả lời: {query}".split():
        yield word + " "


@app.post("/v1/chat/stream")
async def chat_stream(payload: ChatRequest) -> StreamingResponse:
    if not payload.query.strip():
        raise HTTPException(status_code=400, detail="query không được rỗng")

    async def event_generator() -> AsyncGenerator[str, None]:
        try:
            async for tok in token_stream(payload.query):
                yield f"data: {json.dumps({'token': tok}, ensure_ascii=False)}\n\n"
            yield "data: [DONE]\n\n"
        except Exception:
            logger.exception("stream_error")
            yield f"data: {json.dumps({'error': 'internal_error'})}\n\n"

    return StreamingResponse(
        event_generator(),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )
```

> **Lưu ý quan trọng về HTTP status khi streaming SSE:** Khi server đã bắt đầu gửi header và chunk đầu tiên của `StreamingResponse`, **HTTP status code đã cố định là `200 OK`**. Nếu `token_stream` phát sinh lỗi ở giữa chừng, không thể đổi status sang `500` được nữa — do đó **client bắt buộc phải kiểm tra payload từng SSE event** (ví dụ nhận diện trường `{"error": ...}`) chứ không chỉ kiểm tra `response.status_code == 200`.

### 4.2. Dockerfile an toàn & tối ưu layer cache

```dockerfile
FROM python:3.11-slim

WORKDIR /app

# Cài dependency trước để tận dụng Docker layer cache khi sửa code src/
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Chạy bằng user thường (không chạy root trong production)
RUN useradd -m appuser
COPY src/ ./src/
USER appuser

ENV PYTHONPATH=/app/src PYTHONUNBUFFERED=1
EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=5s \
  CMD python -c "import urllib.request; urllib.request.urlopen('http://localhost:8000/health')" || exit 1

CMD ["uvicorn", "my_ai.api:app", "--host", "0.0.0.0", "--port", "8000", "--workers", "2"]
```

### 4.3. Unit Test với `pytest` (Mock, không tốn phí API)

```python
import numpy as np
import pytest


def test_cosine_top_k_ordering() -> None:
    from my_ai.vector import cosine_top_k

    docs = np.array([[1.0, 0.0], [0.0, 1.0], [0.8, 0.6]], dtype=np.float32)
    res = cosine_top_k(np.array([1.0, 0.0], dtype=np.float32), docs, k=2)
    assert res[0][0] == 0
    assert res[0][1] == pytest.approx(1.0)
    assert res[1][0] == 2
    assert res[1][1] == pytest.approx(0.8)
```

---

## 5. Phân tích chi tiết từng thành phần (Code Analysis)

| Thành phần | Tác dụng & Lý do kỹ thuật |
|---|---|
| `lifespan` (`@asynccontextmanager`) | Quản lý kết nối HTTP tái sử dụng keep-alive pool thay vì mở mới mỗi request (thay cho `@app.on_event` cũ đã deprecated trong FastAPI) |
| `request_id_and_timing` middleware | Tương quan log xuyên suốt API → RAG → LLM Gateway → Vector DB bằng `x-request-id` |
| `ensure_ascii=False` khi `json.dumps` | Giữ nguyên ký tự tiếng Việt có dấu đọc được trong log và SSE payload, giảm kích thước byte truyền qua mạng |
| `PYTHONUNBUFFERED=1` | Đẩy stdout/log ra ngay lập tức cho Docker/Kubernetes thu thập thay vì kẹt trong buffer |
| `useradd -m appuser` + `USER appuser` | Giảm thiểu thiệt hại nếu container bị khai thác lỗ hổng RCE (nguyên tắc *least privilege*) |

---

## 6. Bảng khắc phục sự cố thường gặp (Troubleshooting)

| Sự cố | Nguyên nhân gốc | Cách khắc phục |
|---|---|---|
| FastAPI treo/chậm dù dùng `async def` | Gọi hàm chặn luồng (`requests`, `time.sleep`, CPU nặng) trong `async def` | Đổi sang `httpx.AsyncClient` / `asyncio.sleep`; tác vụ đồng bộ nhẹ viết bằng `def` thường; tác vụ CPU nặng đẩy sang worker queue |
| Streaming SSE dồn về 1 cục ở cuối | Reverse proxy (Nginx / CDN) buffer response | Thêm header `X-Accel-Buffering: no`, `Cache-Control: no-cache` |
| Docker build mất 5 phút mỗi lần sửa 1 dòng code | Đặt `COPY . .` trước `RUN pip install` | Copy file dependency & cài trước, `COPY src/` sau |
| Lộ API key lên GitHub | Commit nhầm `.env` hoặc hardcode trong notebook | **Thu hồi (revoke) key ngay lập tức** (`git rm` là chưa đủ vì key còn trong git history!), dùng `gitleaks` pre-commit hook |
| Log thiếu trong `docker logs` | Python buffer stdout khi không gắn TTY | Đặt `ENV PYTHONUNBUFFERED=1` |

---

## 7. Công cụ nền tảng nên dùng kèm

- **`uv`:** Quản lý virtual env và lockfile cực nhanh (thay `pip` / `poetry`).
- **`ruff` + `mypy`:** Linter/formatter tốc độ Rust và kiểm tra kiểu tĩnh trước khi merge PR.
- **SQL nền tảng:** `JOIN`, `GROUP BY`, `CTE`, `INDEX`, `JSONB` (cần trực tiếp khi làm PostgreSQL + `pgvector`).

---

## 8. Câu hỏi phỏng vấn nhanh

1. **Khi nào dùng `async def` vs `def` trong FastAPI?**
   → `async def` cho tác vụ I/O bất đồng bộ (gọi LLM API, DB async); `def` cho code đồng bộ vì FastAPI tự chạy trên threadpool tránh khóa event loop; CPU rất nặng nên đẩy sang background worker riêng.
2. **Tại sao Unit Test trong CI không nên gọi OpenAI/Gemini API thật?**
   → Không tất định (flaky), chậm và tốn tiền mỗi lần push code. Tách 2 tầng: Unit Test (mock, chạy mọi PR) và Eval Suite (gọi LLM thật trên golden set, chạy có kiểm soát).

---

## 9. Tài liệu tham khảo

Xem danh mục nguồn chính thống tại [references.md](../references.md).

---
⬅️ [Chương 4](04-numpy-and-pandas-for-ai.md) · ➡️ [Bài tập Module 01](../exercises/module-01-exercises.md)
