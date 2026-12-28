# Project Challenges — 4 Dự án Portfolio có tiêu chí nghiệm thu

> Hoàn thành **2–3 trong 4 dự án** dưới đây (đạt đủ Acceptance Criteria và có bảng số đo thực nghiệm tái lập được) sẽ giúp hồ sơ GitHub của bạn thể hiện rõ năng lực kỹ thuật thực tế.
>
> ⬅️ [Về trang chủ AI Engineer](../README.md) · Chi tiết CV & demo: [Phase 10](../phases/10-capstone-and-interviews/README.md)

---

## Challenge 1: Enterprise Hybrid RAG Copilot (Cấp độ: Cơ bản → Vừa)

- **Bài toán:** Hỏi đáp chính sách/tài liệu nội bộ (PDF có bảng biểu) có phân quyền phòng ban và trích dẫn chính xác.
- **Stack gợi ý:** `FastAPI` + `PostgreSQL/pgvector` (hoặc `Qdrant`) + `Docling` + `bge-m3` + `bge-reranker-v2-m3` + `Docker Compose`.
- **Acceptance Criteria:**
  - [ ] Upload lại file không đổi → bỏ qua (`SHA-256` dedup); sửa file → xóa sạch chunk cũ rồi index lại.
  - [ ] Có **Pre-filter ACL** (`staff` tuyệt đối không retrieve được tài liệu `admin`).
  - [ ] Có chat nhiều lượt (**Query Rewriting**) + SSE streaming + citation đã kiểm chứng ID.
  - [ ] Có **bảng benchmark ≥ 50 câu**: `Dense-only` vs `BM25-only` vs `Hybrid RRF` vs `Hybrid+Rerank` (`Recall@5`, `MRR`, `Faithfulness`).
  - [ ] Chạy được bằng 1 lệnh `docker compose up --build`.

## Challenge 2: Safe Ops / Support Agent with HITL (Cấp độ: Vừa → Khá)

- **Bài toán:** Agent tra cứu đơn hàng, hỏi FAQ, tạo ticket, và hoàn tiền tự động dưới 500k (trên 500k chờ người duyệt).
- **Stack gợi ý:** Python / `LangGraph` + `PostgreSQL` checkpointer + `Pydantic` + `Langfuse`.
- **Acceptance Criteria:**
  - [ ] `user_id` & `role` inject từ JWT/session (không nằm trong tool JSON schema).
  - [ ] Chống lặp vô hạn (`max_steps`, loop detector, budget token, truncate output).
  - [ ] Có `idempotency_key` cho tool hoàn tiền + tạm dừng/resume được khi duyệt HITL.
  - [ ] Có ≥ 15 test tự động (gồm ít nhất 5 test *prompt injection* & *IDOR*).

## Challenge 3: Domain Distillation với QLoRA (Cấp độ: Khá)

- **Bài toán:** Chưng cất 1 tác vụ hẹp (trích xuất JSON hóa đơn tiếng Việt / Text-to-SQL / phân loại) từ model API lớn sang model nhỏ 3B–8B.
- **Stack gợi ý:** `Unsloth` / `PEFT` + `TRL` + `vLLM` (hoặc `Ollama` AWQ/GGUF).
- **Acceptance Criteria:**
  - [ ] Dataset sạch có dedup, tách train/val/test không leakage, bật **completion-only loss**.
  - [ ] Merge adapter vào base BF16 gốc (không merge thẳng vào 4-bit!).
  - [ ] Bảng so sánh rõ ràng: **Base Zero-shot vs Frontier API vs QLoRA Fine-tuned** (Exact Match/F1, JSON validity, Latency P95, Cost/1k req).

## Challenge 4: Multi-Provider LLM Gateway (Cấp độ: Khá → Nâng cao)

- **Bài toán:** Cổng API tập trung cho nhiều ứng dụng nội bộ: routing, fallback, caching, rate limit, cost tracking.
- **Stack gợi ý:** `FastAPI` async + `Redis` + `Prometheus/Grafana` (hoặc `LiteLLM`).
- **Acceptance Criteria:**
  - [ ] Route tự động câu dễ → model rẻ, câu khó → model mạnh.
  - [ ] Circuit breaker tự chuyển sang provider dự phòng theo ngưỡng timeout/lỗi đã cấu hình (và bỏ qua ngay provider đang mở mạch trong thời gian cooldown).
  - [ ] Exact cache + token-bucket rate limit per-tenant trên Redis.
  - [ ] Kịch bản load test 50–100 concurrent requests kèm báo cáo **P50/P95 latency & Cache hit rate**.
