# Module 11 – AI Application Engineering, MLOps & LLMOps

> **Định hướng sư phạm:** Một mô hình chạy xuất sắc trong Jupyter Notebook chưa tạo ra giá trị cho tới khi được đóng gói thành **dịch vụ backend ổn định** (FastAPI REST, File Upload, SSE Streaming, Caching, Database Logging) và **vận hành bền vững** (Experiment Tracking, Model Registry, Docker, CI/CD, **`vLLM` Continuous Batching / PagedAttention**, và **Giám sát Drift `PSI` / `p95 Latency`**).

- **Kiến thức tiên quyết:** [Module 01 – Chương 05 (FastAPI Pure ASGI & Docker)](../01-python-for-ai/chapters/05-production-python-fastapi-and-docker.md), [Module 05 – PyTorch Engineering](../05-pytorch-engineering/README.md) và [Module 08 – LLMs](../08-generative-ai-llm/README.md).
- **Thời lượng tự học ước tính:** ~40–48 giờ (~4–5 tuần với tốc độ 10 giờ/tuần).
- **Liên kết điều hướng:** ⬅️ [Module 10 – Agentic AI](../10-agentic-ai/README.md) · [Trang chủ](../README.md) · [Roadmap](../ROADMAP.md) · ➡️ [Module 12 – AI Research & Responsible AI](../12-ai-research/README.md)

---

## Mục lục Học tập Module 11

### Phần 1 — Bài học Cốt lõi Tự cài đặt từ Đầu

| Bài | Tiêu đề bài học | Trọng tâm Kỹ thuật & Kiểm chứng Thực tế |
|---|---|---|
| **[Bài 01](lessons/01-ai-app-engineering-fastapi-caching-and-observability.md)** | AI App Engineering: **Caching (`LRU/TTL`)**, **SQLite Logging**, **`p50/p95/p99`** & File Upload | Tự cài **`TTLCache`**, nhật ký truy vấn **SQLite**, đo độ trễ phân vị **`p95`/`p99`**, kiểm định upload an toàn |
| **[Bài 02](lessons/02-mlops-llmops-registry-drift-and-serving.md)** | MLOps & LLMOps: **Registry, Docker, CI/CD, `vLLM` Serving** & Phát hiện **Drift (`PSI`)** | Quy trình MLflow/Registry; **Continuous Batching & PagedAttention**; tự cài chỉ số **`PSI` (*Population Stability Index*)** phát hiện lệch phân phối đầu vào |
| **[Bài 03](lessons/03-llm-evals-g-eval-red-teaming-compression-and-observability.md)** | **LLM Compression**, **`vLLM` vs `LitServe`**, **`G-Eval`**, **Arena-as-a-Judge** & **Observability** | 2 sơ đồ PNG trực quan; tự cài **`G-Eval` weighted scorer**, **Position-Debiased Arena Judge** & **Magnitude Pruning** |

### Phần 2 — Chuyên sâu Thực chiến Đã Kiểm định (`phases/08`)

- 📘 **[Chuyên đề Serving, Quantization, `vLLM` Inference Gateway & LLMOps](../phases/08-serving-inference-and-llmops/README.md)** · [Bài tập](../phases/08-serving-inference-and-llmops/exercises/exercises.md) · [Lời giải](../phases/08-serving-inference-and-llmops/solutions/solutions.md)
- 📚 **[Tài liệu Tham khảo Chính thức](references.md)**
