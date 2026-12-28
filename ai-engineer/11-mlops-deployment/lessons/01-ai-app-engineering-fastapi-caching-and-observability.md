# Bài 01. AI Application Engineering: Caching (`LRU/TTL`), SQLite Logging & `p50/p95/p99`

> **Một câu tóm tắt cốt lõi:** Độ trễ trung bình (`mean latency`) là con số che giấu sự cố tệ nhất — một dịch vụ có `mean = 180 ms` vẫn có thể khiến `5%` người dùng phải chờ **`4.500 ms` (`p99`)**; AI Backend chuẩn luôn đo **phân vị `p50/p95/p99`**, gắn **`TTLCache`** chặn gọi LLM trùng lặp và lưu **trace kiểm toán** bền vững!

- **Mục tiêu học tập (Learning Objectives):**
  - Tự cài đặt **`ExactTTLCache`** (`OrderedDict` giới hạn dung lượng LRU + hạn sử dụng TTL) giảm chi phí gọi LLM lặp lại.
  - Tính đúng các phân vị **`p50`, `p95`, `p99`** và hiểu vì sao các endpoint tải file lên (`UploadFile`) bắt buộc kiểm tra **kích thước byte trần** & **MIME/extension allow-list** chống tấn công DoS / Path Traversal!
  - Ghi log suy luận (*inference audit log*) chuẩn cấu trúc vào `SQLite` (ánh xạ sang `PostgreSQL` ở production).
- **Kiến thức tiên quyết (Prerequisites):** [Module 01 – Chương 05 (FastAPI Pure ASGI SSE)](../../01-python-for-ai/chapters/05-production-python-fastapi-and-docker.md).
- **Thời lượng tự học ước tính:** ~70 phút.

---

## 1. Triển khai Từ Đầu: `ExactTTLCache`, `Percentiles` & `SQLite Inference Log`

```python
from __future__ import annotations
from collections import OrderedDict
import hashlib
import sqlite3
import time
import numpy as np


class ExactLRUTTLCache:
    """Bộ nhớ đệm kết quả suy luận theo khóa SHA-256 (giới hạn kích thước LRU + hết hạn TTL)."""

    def __init__(self, max_size: int = 128, ttl_seconds: float = 300.0) -> None:
        self.max_size = max_size
        self.ttl_seconds = ttl_seconds
        self._store: OrderedDict[str, tuple[float, str]] = OrderedDict()

    @staticmethod
    def make_key(model_name: str, prompt: str) -> str:
        raw = f"{model_name}::{prompt.strip()}".encode("utf-8")
        return hashlib.sha256(raw).hexdigest()

    def get(self, key: str, now: float | None = None) -> str | None:
        ts = time.monotonic() if now is None else now
        item = self._store.get(key)
        if item is None:
            return None
        expires_at, val = item
        if ts >= expires_at:
            del self._store[key]
            return None
        self._store.move_to_end(key)
        return val

    def set(self, key: str, value: str, now: float | None = None) -> None:
        ts = time.monotonic() if now is None else now
        if key in self._store:
            self._store.move_to_end(key)
        self._store[key] = (ts + self.ttl_seconds, value)
        while len(self._store) > self.max_size:
            self._store.popitem(last=False)


def latency_summary(samples_ms: list[float]) -> dict[str, float]:
    arr = np.asarray(samples_ms, dtype=np.float64)
    return {
        "mean_ms": round(float(np.mean(arr)), 2),
        "p50_ms": round(float(np.percentile(arr, 50)), 2),
        "p95_ms": round(float(np.percentile(arr, 95)), 2),
        "p99_ms": round(float(np.percentile(arr, 99)), 2),
    }


if __name__ == "__main__":
    # 1. Kiểm chứng LRU eviction + TTL expiration
    cache = ExactLRUTTLCache(max_size=2, ttl_seconds=10.0)
    k1 = cache.make_key("qwen", "Xin chao")
    k2 = cache.make_key("qwen", "RAG la gi")
    k3 = cache.make_key("qwen", "LoRA la gi")
    cache.set(k1, "A1", now=0.0)
    cache.set(k2, "A2", now=1.0)
    assert cache.get(k1, now=2.0) == "A1"   # k1 mới được truy cập -> k2 trở thành ít dùng nhất!
    cache.set(k3, "A3", now=3.0)
    assert cache.get(k2, now=4.0) is None   # k2 bị đẩy ra!
    assert cache.get(k1, now=12.0) is None  # k1 hết hạn TTL (> 10s)!

    # 2. Kiểm chứng sự thật mean vs p99 khi có đuôi trễ nặng
    latencies = [50.0] * 95 + [120.0] * 4 + [3500.0]
    stats = latency_summary(latencies)
    assert stats["p50_ms"] == 50.0 and stats["p99_ms"] > 100.0

    # 3. Kiểm chứng Audit Log vào SQLite
    conn = sqlite3.connect(":memory:")
    conn.execute("CREATE TABLE inference_logs (id INTEGER PRIMARY KEY, model TEXT, latency_ms REAL, cache_hit INTEGER);")
    conn.execute("INSERT INTO inference_logs (model, latency_ms, cache_hit) VALUES (?, ?, ?);", ("qwen-7b", 48.2, 1))
    assert conn.execute("SELECT COUNT(*) FROM inference_logs;").fetchone()[0] == 1
    conn.close()
    print("Lesson 01 AI App Caching, Logging & Latency verified!", stats)
```

---
⬅️ [Mục lục Module 11](../README.md) · ➡️ [Bài 02 – MLOps / LLMOps: Registry, `vLLM` & Phát hiện Drift (`PSI`)](02-mlops-llmops-registry-drift-and-serving.md)
