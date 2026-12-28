# Chương 5. Thiết kế Dịch vụ Python cho AI: FastAPI, Cơ chế Event Loop, SSE Streaming và Docker

> **Mục tiêu học thuật & kỹ thuật:** Hiểu sâu mô hình thực thi bất đồng bộ của **ASGI / FastAPI / Starlette** (sự khác biệt bên trong giữa `async def` trên Event Loop và `def` trên Worker Threadpool); nắm vững vòng đời giao thức **Server-Sent Events (SSE)** và phân biệt chính xác **thời gian khởi tạo đối tượng Response (`headers_ms`)**, **thời gian tới chunk đầu tiên (`first_chunk_ms` / TTFT)** với **tổng thời gian truyền hết luồng (`stream_total_ms`)**; thiết kế JSON logging an toàn, kiểm thử tự động không tốn phí API và đóng gói container theo nguyên tắc đặc quyền tối thiểu.

⬅️ [Chương 4](04-numpy-and-pandas-for-ai.md) · ➡️ [Bài tập Module 01](../exercises/module-01-exercises.md)

---

## 1. Bản chất và phạm vi kiến trúc

Trong một hệ thống AI thực tế, mô hình hoặc thuật toán truy xuất chỉ là hạt nhân tính toán; người dùng cuối tương tác với hạt nhân đó thông qua một tiến trình dịch vụ mạng phải duy trì hàng trăm kết nối mở đồng thời trong nhiều giây để truyền dòng token.

> **Lưu ý trung thực về phạm vi kỹ thuật:** Mã nguồn trong chương này là **mẫu kiến trúc giảng dạy đã kiểm chứng cơ chế lõi (*verified architectural teaching template*)**, **KHÔNG phải bản *production-ready* trọn gói để bê nguyên ra Internet**. Một dịch vụ vận hành thương mại thực sự còn bắt buộc bổ sung các lớp nằm ngoài phạm vi chương nền tảng Python này: tầng chấm dứt TLS/mTLS, xác thực & phân quyền (JWT/OAuth2), giới hạn tốc độ phân tán trên Redis, rút cạn kết nối êm ái khi tắt pod (*graceful shutdown drain*), xuất chỉ số OpenTelemetry/Prometheus, quét lỗ hổng image container và giới hạn tài nguyên cgroups (`--memory`, `--cpus`).

---

## 2. Mô hình thực thi bên trong của FastAPI / Starlette (ASGI)

### 2.1. Điều gì thực sự xảy ra khi bạn khai báo `async def` so với `def`?

Theo tài liệu chính thức của FastAPI (*Concurrency and async / await*), mỗi tiến trình worker Uvicorn chạy **một Event Loop `asyncio` duy nhất trên luồng chính (Main Thread)** kèm theo **một hồ luồng phụ (AnyIO Worker Threadpool, mặc định tối đa `40` OS threads)**:

```mermaid
flowchart TB
    REQ["Kết nối HTTP / SSE đến Uvicorn Worker"] --> EL["Main Thread: asyncio Event Loop (1 luồng duy nhất)"]
    EL -->|"Endpoint / Dependency là async def"| DIRECT["Chạy TRỰC TIẾP trên Main Event Loop<br/>• Tối ưu cho await I/O không chặn (httpx.AsyncClient, asyncpg)<br/>• CẢNH BÁO: Gọi time.sleep / requests.get / CPU nặng ở đây sẽ ĐÓNG BĂNG toàn bộ worker!"]
    EL -->|"Endpoint / Dependency là def thường"| POOL["Đẩy sang AnyIO Threadpool (mặc định 40 OS threads)<br/>• An toàn cho thư viện I/O đồng bộ cũ chưa hỗ trợ async<br/>• GIỚI HẠN: Code Python thuần vẫn tranh chấp khóa GIL; >40 tác vụ chậm sẽ gây đói threadpool!"]
```

**Hệ quả thiết kế sống còn:**
1. Với endpoint `async def`, lập trình viên ký một "hợp đồng bất thành văn" với Event Loop: **mọi thao tác chờ bên trong phải nhường quyền điều khiển qua `await`**. Chỉ một dòng `requests.post(...)` đồng bộ chờ LLM 8 giây sẽ khiến `/health` bị treo 8 giây và Kubernetes có thể tưởng pod chết rồi khởi động lại pod!
2. Dùng `def` thường **không biến Python thành song song đa nhân cho tác vụ CPU thuần** (vì cả 40 thread trong cùng tiến trình vẫn phải thay phiên nhau xin khóa GIL trên bản CPython chuẩn). Các tác vụ nặng như OCR PDF hay băm/nén tệp lớn phải đẩy sang tiến trình/hàng đợi worker riêng.
3. **Quản lý vòng đời tài nguyên qua `lifespan` (`@asynccontextmanager`):** Tuyệt đối không khởi tạo `httpx.AsyncClient()` hay connection pool DB mới bên trong từng hàm xử lý request (gây tốn bắt tay TCP + TLS mới cho mỗi lượt gọi và làm cạn cổng socket `TIME_WAIT`). Khởi tạo **1 lần duy nhất** khi ứng dụng bật trong `lifespan`, gắn vào `app.state`, và đóng sạch sau lệnh `yield`.

---

## 3. Giải phẫu Vòng đời `StreamingResponse` (SSE) và Bẫy Đo Độ Trễ Middleware

### 3.1. Tại sao Middleware `@app.middleware("http")` đo sai hoàn toàn thời gian của SSE Stream?

Nhiều tài liệu hướng dẫn viết middleware đo độ trễ FastAPI như sau:
```python
# CẢNH BÁO: ĐO SAI ĐỘ TRỄ ĐỐI VỚI STREAMINGRESPONSE!
t0 = time.perf_counter()
response = await call_next(request)
elapsed_ms = (time.perf_counter() - t0) * 1000
```

**Thực nghiệm đối chiếu trên FastAPI `0.115.0` / Starlette `0.38.6`:**
Khi endpoint trả về `StreamingResponse(event_generator(), media_type="text/event-stream")` mà `event_generator()` mất `275 ms` (hoặc `15.000 ms` với LLM thật) để truyền xong toàn bộ các mảnh `data: ...\n\n`:
- Lệnh `await call_next(request)` hoàn tất chỉ sau **`~1.5 – 2.0 ms`**!
- **Nguyên nhân:** Hàm route `chat_stream` chỉ làm nhiệm vụ **khởi tạo đối tượng `StreamingResponse`** gói bên ngoài async generator (lúc này các chunk phía sau chưa hề được sinh hết!). Trong giao thức **ASGI 3.0**, một phản hồi HTTP gồm hai pha tách rời qua hàm callback `await send(message)`:
  1. **Pha 1 (`http.response.start`):** Gửi mã trạng thái (`200 OK`) và danh sách HTTP Headers.
  2. **Pha 2 (Chuỗi $N$ thông điệp `http.response.body`):** Starlette lặp qua `async for chunk in body_iterator:` và gọi `send({"type": "http.response.body", "body": chunk, "more_body": True})` cho từng token, kết thúc bằng thông điệp có `"more_body": False`.

Do đó, trong dịch vụ AI có streaming, bạn bắt buộc phải phân biệt và đo **3 mốc thời gian hoàn toàn khác nhau** bằng một **Pure ASGI Middleware** bọc trực tiếp hàm `send`:
1. **`headers_ms` (Thời gian khởi tạo phản hồi):** Từ lúc nhận request tới khi phát sự kiện `http.response.start`.
2. **`first_chunk_ms` (Server-side TTFB / TTFT):** Từ lúc nhận request tới khi byte dữ liệu token đầu tiên được đẩy vào `http.response.body` — quyết định cảm nhận độ nhạy của giao diện chat!
3. **`stream_total_ms` (Tổng thời gian hoàn tất luồng):** Từ lúc nhận request tới khi thông điệp kết thúc (`more_body=False`) rời khỏi ứng dụng (hoặc kết nối bị ngắt trong khối `finally`).

### 3.2. Hai hệ quả giao thức bắt buộc phải nhớ khi làm SSE
1. **Không thể đổi HTTP Status Code sau khi đã gửi chunk đầu tiên:** Vì `http.response.start` mang mã `200 OK` đã rời khỏi socket trước chunk đầu tiên, nếu ở token thứ 50 upstream LLM gặp lỗi, server **không thể** sửa ngược HTTP status thành `500`. Cách duy nhất đúng chuẩn là bắt ngoại lệ trong generator, ghi log server, phát một khung sự kiện lỗi có cấu trúc (ví dụ `event: error\ndata: {"error": "upstream_interrupted"}\n\n`) rồi đóng luồng; phía frontend bắt buộc kiểm tra từng khung SSE và kiểm tra xem đã nhận tín hiệu kết thúc `[DONE]` hay chưa.
2. **Chống gom đệm ở Reverse Proxy:** Nginx và một số proxy mặc định gom đủ buffer (4–8 KB) mới xả xuống client, làm mất hiệu ứng chữ chạy từng từ. Cần gắn header `Cache-Control: no-cache` và `X-Accel-Buffering: no`.

---

## 4. Triển khai Mẫu Kiến trúc Dịch vụ AI & Kiểm thử Trực tiếp qua Giao thức ASGI

> **Trạng thái kiểm thử thực tế:**
> - Toàn bộ mã Python dưới đây (`JsonFormatter`, `PureASGITimingMiddleware`, `lifespan`, endpoint `/health`, endpoint `/v1/chat/stream` cả luồng thành công lẫn luồng lỗi giữa chừng) **đã được chạy thực thi và kiểm chứng trực tiếp** trên **CPython `3.13.6` + FastAPI `0.115.0` + Starlette `0.38.6` + Pydantic `2.9.2`** thông qua bộ điều khiển ASGI 3.0 nội bộ (`_verify_asgi_streaming_behavior`).
> - Môi trường hiện tại **chưa cài `httpx` và chưa chạy Docker daemon**, nên lớp kết nối mạng ra ngoài được trừu tượng hóa qua `UpstreamStreamer(Protocol)` (ghi chú rõ cách cắm `httpx.AsyncClient` trong `lifespan`), và `Dockerfile` ở Mục 4.2 chưa được chạy `docker build` thực tế trên máy này.

### 4.1. Ứng dụng FastAPI với Pure ASGI Streaming Telemetry & Structured JSON Formatter

```python
from __future__ import annotations

import asyncio
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
import io
import json
import logging
import time
from typing import Any, Protocol
import uuid

from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field


class JsonFormatter(logging.Formatter):
    """Định dạng mọi bản ghi log (kể cả chuỗi có dấu ngoặc kép hay traceback) thành JSON hợp lệ."""

    def format(self, record: logging.LogRecord) -> str:
        payload: dict[str, Any] = {
            "time": self.formatTime(record, self.datefmt),
            "level": record.levelname,
            "logger": record.name,
            "msg": record.getMessage(),
        }
        extra_fields = getattr(record, "fields", None)
        if isinstance(extra_fields, dict):
            payload.update(extra_fields)
        if record.exc_info:
            payload["exc_info"] = self.formatException(record.exc_info)
        return json.dumps(payload, ensure_ascii=False, default=str)


def build_json_logger(name: str = "ai-service", stream: Any = None) -> logging.Logger:
    lg = logging.getLogger(name)
    lg.setLevel(logging.INFO)
    lg.handlers.clear()
    handler = logging.StreamHandler(stream)
    handler.setFormatter(JsonFormatter())
    lg.addHandler(handler)
    lg.propagate = False
    return lg


class UpstreamStreamer(Protocol):
    def stream_tokens(self, query: str) -> AsyncIterator[str]: ...
    async def aclose(self) -> None: ...


class DemoLocalStreamer:
    """Bộ sinh token giả lập I/O bất đồng bộ để kiểm thử không cần API trả phí hay httpx."""

    async def stream_tokens(self, query: str) -> AsyncIterator[str]:
        if "CRASH_MID_STREAM" in query:
            yield "Phần_đầu "
            await asyncio.sleep(0.01)
            raise ConnectionError("Mất kết nối tới upstream LLM ở giữa luồng")
        for tok in ("Xin ", "chào, ", f"đã nhận: {query}"):
            await asyncio.sleep(0.015)
            yield tok

    async def aclose(self) -> None:
        return None


class PureASGITimingMiddleware:
    """Middleware ASGI thuần: tách bạch headers_ms, first_chunk_ms (TTFT) và stream_total_ms.

    Tránh hạn chế của `@app.middleware('http')` (BaseHTTPMiddleware) vốn trả `call_next`
    trước khi toàn bộ các chunk của `StreamingResponse` truyền xong.
    """

    def __init__(self, app: Any, logger: logging.Logger) -> None:
        self.app = app
        self.logger = logger

    async def __call__(self, scope: dict[str, Any], receive: Any, send: Any) -> None:
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return

        t0 = time.perf_counter()
        raw_headers: list[tuple[bytes, bytes]] = scope.get("headers", [])
        req_id = next(
            (v.decode("latin1") for k, v in raw_headers if k.lower() == b"x-request-id"),
            str(uuid.uuid4()),
        )
        scope.setdefault("state", {})["request_id"] = req_id

        status_code: int | None = None
        headers_ms: float | None = None
        first_chunk_ms: float | None = None
        chunks_sent = 0
        bytes_sent = 0
        stream_completed = False

        async def timed_send(message: dict[str, Any]) -> None:
            nonlocal status_code, headers_ms, first_chunk_ms, chunks_sent, bytes_sent, stream_completed
            now_ms = (time.perf_counter() - t0) * 1000.0

            if message["type"] == "http.response.start":
                status_code = message["status"]
                headers_ms = round(now_ms, 2)
                out_headers = list(message.get("headers", []))
                out_headers.append((b"x-request-id", req_id.encode("latin1")))
                message = {**message, "headers": out_headers}
            elif message["type"] == "http.response.body":
                body: bytes = message.get("body", b"")
                if body:
                    chunks_sent += 1
                    bytes_sent += len(body)
                    if first_chunk_ms is None:
                        first_chunk_ms = round(now_ms, 2)
                if not message.get("more_body", False):
                    stream_completed = True

            await send(message)

        try:
            await self.app(scope, receive, timed_send)
        finally:
            total_ms = round((time.perf_counter() - t0) * 1000.0, 2)
            self.logger.info(
                "http_access",
                extra={
                    "fields": {
                        "request_id": req_id,
                        "method": scope.get("method"),
                        "path": scope.get("path"),
                        "status": status_code,
                        "headers_ms": headers_ms,
                        "first_chunk_ms": first_chunk_ms,
                        "stream_total_ms": total_ms,
                        "chunks_sent": chunks_sent,
                        "bytes_sent": bytes_sent,
                        "stream_completed": stream_completed,
                    }
                },
            )


class ChatRequest(BaseModel):
    query: str = Field(..., min_length=1, max_length=4000)


def create_app(
    streamer: UpstreamStreamer | None = None,
    log_stream: Any = None,
) -> tuple[FastAPI, logging.Logger]:
    logger = build_json_logger("ai-api", stream=log_stream)

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        # Trong dịch vụ gọi API ngoài (khi đã cài httpx), khởi tạo 1 pool duy nhất tại đây:
        # app.state.http = httpx.AsyncClient(timeout=httpx.Timeout(30.0, connect=5.0))
        app.state.streamer = streamer if streamer is not None else DemoLocalStreamer()
        try:
            yield
        finally:
            await app.state.streamer.aclose()

    fastapi_app = FastAPI(title="AI Service Teaching Template", version="1.1.0", lifespan=lifespan)

    @fastapi_app.get("/health")
    async def health() -> dict[str, str]:
        return {"status": "ok"}

    @fastapi_app.post("/v1/chat/stream")
    async def chat_stream(payload: ChatRequest, request: Request) -> StreamingResponse:
        cleaned = payload.query.strip()
        if not cleaned:
            raise HTTPException(status_code=422, detail="query không được chỉ chứa khoảng trắng")

        upstream: UpstreamStreamer = request.app.state.streamer

        async def sse_event_generator() -> AsyncIterator[str]:
            try:
                async for tok in upstream.stream_tokens(cleaned):
                    data = json.dumps({"token": tok}, ensure_ascii=False)
                    yield f"data: {data}\n\n"
                yield "data: [DONE]\n\n"
            except Exception:
                # Lưu ý giao thức: tại đây HTTP status 200 OK đã gửi rồi, PHẢI báo lỗi qua khung SSE!
                logger.exception("sse_midstream_failure")
                err_payload = json.dumps({"error": "stream_interrupted"}, ensure_ascii=False)
                yield f"event: error\ndata: {err_payload}\n\n"

        return StreamingResponse(
            sse_event_generator(),
            media_type="text/event-stream",
            headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
        )

    fastapi_app.add_middleware(PureASGITimingMiddleware, logger=logger)
    return fastapi_app, logger


async def _invoke_asgi_for_test(app: FastAPI, method: str, path: str, json_body: dict[str, Any] | None = None) -> tuple[int, bytes]:
    """Bộ gọi ASGI 3.0 tối giản bằng thư viện chuẩn để kiểm thử thật 100% mà không cần cài httpx."""
    raw_body = json.dumps(json_body).encode("utf-8") if json_body is not None else b""
    headers = [(b"content-type", b"application/json")] if json_body is not None else []
    scope = {
        "type": "http",
        "asgi": {"version": "3.0"},
        "http_version": "1.1",
        "method": method,
        "scheme": "http",
        "path": path,
        "raw_path": path.encode("ascii"),
        "query_string": b"",
        "headers": headers,
        "client": ("127.0.0.1", 50000),
        "server": ("testserver", 80),
    }
    delivered = False
    done = asyncio.Event()
    status_holder = [0]
    chunks: list[bytes] = []

    async def receive() -> dict[str, Any]:
        nonlocal delivered
        if not delivered:
            delivered = True
            return {"type": "http.request", "body": raw_body, "more_body": False}
        await done.wait()
        return {"type": "http.disconnect"}

    async def send(msg: dict[str, Any]) -> None:
        if msg["type"] == "http.response.start":
            status_holder[0] = msg["status"]
        elif msg["type"] == "http.response.body":
            chunks.append(msg.get("body", b""))
            if not msg.get("more_body", False):
                done.set()

    await app(scope, receive, send)
    return status_holder[0], b"".join(chunks)


async def _verify_asgi_streaming_behavior() -> None:
    log_buf = io.StringIO()
    streamer = DemoLocalStreamer()
    app, _ = create_app(streamer=streamer, log_stream=log_buf)

    # Kích hoạt lifespan đúng chuẩn
    async with app.router.lifespan_context(app):
        st_ok, body_ok = await _invoke_asgi_for_test(app, "POST", "/v1/chat/stream", {"query": "Kiểm thử SSE"})
        text_ok = body_ok.decode("utf-8")
        assert st_ok == 200 and "data: [DONE]\n\n" in text_ok

        # Kiểm chứng lỗi giữa luồng: HTTP status VẪN LÀ 200, lỗi nằm trong khung `event: error`!
        st_err, body_err = await _invoke_asgi_for_test(app, "POST", "/v1/chat/stream", {"query": "CRASH_MID_STREAM"})
        text_err = body_err.decode("utf-8")
        assert st_err == 200
        assert "Phần_đầu" in text_err and "event: error" in text_err and "[DONE]" not in text_err

    logs = [json.loads(line) for line in log_buf.getvalue().strip().splitlines()]
    access_logs = [x for x in logs if x.get("msg") == "http_access"]
    assert len(access_logs) == 2
    first_req = access_logs[0]
    # Tổng thời gian truyền hết 3 chunk (3 x 15ms >= 40ms) lớn hơn hẳn thời gian gửi chunk đầu tiên!
    assert first_req["stream_total_ms"] > first_req["first_chunk_ms"]
    assert first_req["chunks_sent"] >= 4 and first_req["stream_completed"] is True


if __name__ == "__main__":
    asyncio.run(_verify_asgi_streaming_behavior())
    print("FastAPI ASGI streaming & telemetry verification passed!")
```

### 4.2. Mẫu `Dockerfile` phân lớp Cache và User không đặc quyền

*(Ghi chú: Mẫu Dockerfile dưới đây tuân thủ hướng dẫn chính thức của Docker — `https://docs.docker.com/build/building/best-practices/` — nhưng **chưa chạy `docker build` thực tế** trên môi trường kiểm định này).*

```dockerfile
FROM python:3.12-slim

WORKDIR /app

# 1. Sao chép tệp khai báo phụ thuộc TRƯỚC mã nguồn để tận dụng Docker layer cache
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# 2. Tạo tài khoản hệ thống không có quyền root (nguyên tắc Least Privilege)
RUN useradd --create-home --shell /usr/sbin/nologin appuser
COPY src/ ./src/
USER appuser

# 3. Tắt đệm stdout/stderr để log JSON đẩy ra container runtime tức thời
ENV PYTHONPATH=/app/src \
    PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1

EXPOSE 8000

# Lưu ý: với kết nối SSE kéo dài, cân nhắc cờ --timeout-graceful-shutdown để không cắt ngang luồng đang truyền
CMD ["uvicorn", "my_ai.api:app", "--host", "0.0.0.0", "--port", "8000", "--timeout-graceful-shutdown", "30"]
```

---

## 5. Phân tích chi tiết Mã nguồn & Những lỗi vận hành thường gặp

### 5.1. Giải thích vai trò của từng thành phần cốt lõi

| Thành phần | Đầu vào → Đầu ra | Tại sao triển khai theo cách này? |
|---|---|---|
| `PureASGITimingMiddleware` | Giao thức ASGI `(scope, receive, send)` | Bọc trực tiếp `send(message)` giúp đo chính xác cả 3 đại lượng vật lý của luồng AI: `headers_ms`, `first_chunk_ms` (TTFT phía server) và `stream_total_ms`, đồng thời tránh overhead `TaskGroup` của `BaseHTTPMiddleware` |
| `JsonFormatter` | `logging.LogRecord` → 1 dòng JSON hợp lệ | Dùng `json.dumps(..., default=str)` cho toàn bộ bản ghi nên không bao giờ vỡ cú pháp JSON khi thông điệp chứa dấu `"` hoặc xuống dòng `\n` |
| `UpstreamStreamer(Protocol)` + `lifespan` | Tiêm phụ thuộc (Dependency Injection) qua `app.state` | Cho phép chạy toàn bộ bộ kiểm thử tự động trong vài chục mili-giây bằng `DemoLocalStreamer` với chi phí API `$0`, trong khi khi chạy thật chỉ cần truyền client bọc `httpx.AsyncClient` giữ kết nối bền vững |
| `event: error\ndata: ...` trong `sse_event_generator` | Ngoại lệ giữa chừng → Khung sự kiện lỗi SSE tường minh | Vì status `200 OK` đã chốt ở `http.response.start`, khung `event: error` (kèm việc không gửi `[DONE]`) là tín hiệu chuẩn để client phát hiện câu trả lời bị cắt ngang |

### 5.2. Bảng chẩn đoán sự cố thực tế

| Hiện tượng quan sát được | Nguyên nhân kỹ thuật bên trong | Giải pháp khắc phục chuẩn |
|---|---|---|
| Dashboard báo độ trễ API trung bình `2 ms` nhưng người dùng chờ `12 giây` mới nhận xong câu trả lời | Đo thời gian ngay sau `await call_next(request)` trên endpoint `StreamingResponse` (chỉ đo thời gian khởi tạo response!) | Chuyển sang **Pure ASGI Middleware** bọc `send()` để tách riêng `first_chunk_ms` (TTFT) và `stream_total_ms` |
| Một request xử lý lâu làm toàn bộ `/health` và các người dùng khác đứng hình theo | Gọi hàm chặn đồng bộ (`requests`, `time.sleep`, đọc/parse PDF nặng) bên trong `async def` | Dùng thư viện I/O bất đồng bộ (`httpx.AsyncClient`), bọc hàm đồng bộ ngắn qua `asyncio.to_thread`, hoặc tách CPU-bound sang worker process |
| Client nhận `HTTP 200 OK` với câu trả lời đứt nửa chừng và tưởng là câu trả lời hoàn chỉnh | Upstream LLM đứt giữa luồng sau khi header `200` đã flush; client chỉ kiểm tra `res.ok` mà không kiểm tra `event: error` hay dấu kết thúc `[DONE]` | Bắt buộc thiết kế giao thức phía client kiểm tra khung lỗi SSE và coi mọi luồng đóng mà thiếu `[DONE]` là lỗi truyền tải chưa hoàn tất |
| Sửa 1 dòng code nhỏ trong `src/` nhưng `docker build` tải và cài lại toàn bộ thư viện mất vài phút | Viết `COPY . .` đứng trước `RUN pip install ...` làm mất hiệu lực layer cache của Docker | Tách `COPY requirements.txt .` + `RUN pip install` lên các layer phía trên `COPY src/ ./src/` |

---

## 6. Bài tập & Câu hỏi phỏng vấn chuyên sâu

- Thực hành tại [exercises/module-01-exercises.md](../exercises/module-01-exercises.md) và đối chiếu lời giải tại [solutions/module-01-solutions.md](../solutions/module-01-solutions.md).
- **Câu hỏi phỏng vấn 1:** *Giải thích sự khác biệt giữa việc đặt một đoạn code gọi SDK đồng bộ tốn 500 ms bên trong `async def endpoint()` so với bên trong `def endpoint()` của FastAPI. Có trường hợp nào `def endpoint()` cũng bị nghẽn không?*
  → Trong `async def`, lời gọi đồng bộ `500 ms` chặn trực tiếp luồng Event Loop duy nhất của worker, nên `20` request đến cùng lúc sẽ phải xếp hàng nối tiếp mất `10 giây` dù chỉ là chờ mạng! Trong `def` thường, FastAPI tự động đưa hàm vào AnyIO Threadpool (mặc định `40` thread) nên `20` request I/O đồng bộ vẫn chạy chồng lấp xong trong `~500 ms`. Tuy nhiên `def` vẫn nghẽn trong hai trường hợp: (1) số request đồng thời vượt quá `40` làm cạn threadpool; hoặc (2) `500 ms` đó là tính toán bytecode Python thuần khiến cả 40 thread tranh chấp chung một khóa GIL.
- **Câu hỏi phỏng vấn 2:** *Khi giám sát một endpoint LLM Streaming SSE, tại sao bạn không thể dùng một con số `latency_ms` duy nhất? Bạn cần log tối thiểu những chỉ số nào?*
  → Một con số duy nhất làm lẫn lộn độ trễ chờ từ đầu tiên với độ dài câu trả lời (câu trả lời 800 token tự nhiên mất nhiều giây hơn câu 20 token dù hệ thống rất khỏe). Bắt buộc phải tách ít nhất: (1) **TTFT / `first_chunk_ms`** (phản ánh độ trễ Prefill & hàng đợi), (2) **`stream_total_ms`** và số lượng chunk/token (để suy ra tốc độ sinh **TPOT / TPS**), và (3) cờ **`stream_completed`** (phát hiện tỉ lệ luồng bị ngắt giữa chừng vẫn mang mã HTTP `200`).

---

## 7. Tài liệu tham khảo

Xem danh mục nguồn chính thức đã kiểm chứng tại [references.md](../references.md) (*FastAPI Concurrency and async / await*, *FastAPI Lifespan Events*, *FastAPI Custom Response – StreamingResponse*, *FastAPI / Starlette Middleware*, *Python `logging`*, và *Docker Best Practices*).

---
⬅️ [Chương 4](04-numpy-and-pandas-for-ai.md) · ➡️ [Bài tập Module 01](../exercises/module-01-exercises.md)
