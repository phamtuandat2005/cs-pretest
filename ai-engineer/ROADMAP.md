# ROADMAP — Lộ trình 16 tuần từ Nền tảng đến AI Engineer đi làm

⬅️ [Về trang chủ AI Engineer](README.md) · [Chọn lộ trình rút gọn](learning-paths/README.md)

| Giai đoạn | Tuần | Nội dung cần học | Milestone / Artifact giữ lại |
|---|---|---|---|
| **GĐ 1: Nền móng** | 1–3 | Ôn [`../docs/`](../docs/) (Xác suất, ML, DL) + [Phase 01](phases/01-setup-and-python-for-ai/README.md) | Tự dựng 1 repo FastAPI + Pydantic + Docker + `pytest` chạy xanh |
| **GĐ 2: LLM Internals** | 4–5 | [Phase 02](phases/02-llm-foundations-and-prompting/README.md) | Hiểu BPE/sampling, làm bộ trích xuất JSON có Structured Outputs |
| **GĐ 3: Search & RAG** | 6–8 | [Phase 03](phases/03-embeddings-vectordb-and-search/README.md) + [Phase 04](phases/04-rag-production-end-to-end/README.md) | **Capstone 1:** Hybrid RAG Copilot có ACL + Citations |
| **GĐ 4: Agents & Evals** | 9–11 | [Phase 05](phases/05-agents-tools-and-mcp/README.md) + [Phase 07](phases/07-evals-observability-and-guardrails/README.md) | **Capstone 2:** Safe Agent HITL + Golden Eval CI |
| **GĐ 5: Fine-tune & Ops** | 12–13 | [Phase 06](phases/06-finetuning-peft-and-post-training/README.md) + [Phase 08](phases/08-serving-inference-and-llmops/README.md) | **Capstone 3 hoặc 4** (QLoRA / LLM Gateway) |
| **GĐ 6: System Design & Xin việc** | 14–16 | [Phase 09](phases/09-ai-system-design/README.md) + [Phase 10](phases/10-capstone-and-interviews/README.md) + [Interviews](interviews/README.md) | CV 1 trang định lượng + tự vẽ 4 case study + sẵn sàng phỏng vấn |

## Cách tự đánh giá "Đã sẵn sàng đi làm chưa?"

- [ ] Giải thích rõ tác dụng từng hàm cốt lõi trong cả 8 Phase (async retry, BPE/sampling, BM25/RRF, RAG sync/ACL, safe ReAct loop, LoRA merge, eval runner, LLM gateway).
- [ ] Có tối thiểu **2 dự án Capstone** hoàn chỉnh trên GitHub với `docker compose up`, sơ đồ kiến trúc và bảng số liệu Eval thật.
- [ ] Trả lời lưu loát 30+ câu hỏi trong [Phase 10](phases/10-capstone-and-interviews/README.md) và [Glossary](glossary/README.md) mà không cần đọc tài liệu.
- [ ] Tự vẽ và ước lượng được **QPS / RAM / VRAM / Cost** cho 1 bài AI System Design bất kỳ trong 30 phút.
