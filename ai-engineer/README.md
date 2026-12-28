# AI Engineering — Giáo trình đầy đủ từ nền tảng đến sẵn sàng đi làm

> Học bản chất. Hiểu từng hàm code. Nắm cách debug production. Tự tin ứng tuyển AI Engineer.

*Được tổ chức theo phong cách mạch lạc kiểu `phases/` (lấy cảm hứng từ [`rohitg00/ai-engineering-from-scratch`](https://github.com/rohitg00/ai-engineering-from-scratch)): **tất cả lý thuyết, sơ đồ minh họa, code mẫu và bảng giải thích chi tiết từng hàm đều nằm trọn trong các file Markdown**, không cần tải hay cài file code rời.*

**[Bắt đầu học (Phase 01)](phases/01-setup-and-python-for-ai/README.md)** · **[Chọn lộ trình](learning-paths/README.md)** · **[Roadmap 16 tuần](ROADMAP.md)** · **[Dự án Portfolio](projects/README.md)** · **[Cheatsheets](cheatsheets/README.md)** · **[Glossary](glossary/README.md)** · **[Phỏng vấn](interviews/README.md)**

---

## Cấu trúc mỗi bài học (4 bước dễ nắm bắt)

```mermaid
flowchart LR
    S1["1. Vấn đề thực tế<br/>Hệ thống hay gãy ở đâu?"] --> S2["2. Khái niệm & Trực giác<br/>Sơ đồ PNG / Mermaid<br/>& bảng so sánh"]
    S2 --> S3["3. Code mẫu ngay trong bài<br/>Kèm bảng giải thích rõ<br/>từng hàm dùng làm gì"]
    S3 --> S4["4. Thực chiến & Xin việc<br/>Troubleshooting + Lab<br/>+ Câu hỏi phỏng vấn"]
```

---

## AI Engineer khác gì Data Scientist & ML Engineer?

![So sánh trọng tâm kỹ năng giữa các vai trò AI](../images/ai_role_matrix.png)

> **Thực tế tuyển dụng:** Đa số tin tuyển dụng **AI Engineer** đánh giá khả năng biến Foundation Model (LLM/VLM) thành sản phẩm **ổn định, đo lường được chất lượng, an toàn và tối ưu chi phí/độ trễ** — không chỉ chạy thử trong notebook.

---

## Toàn bộ chương trình học (10 Phases)

| Phase | Chủ đề | Nội dung code & giải thích hàm nổi bật trong bài | Tài liệu |
|---|---|---|---|
| **00** *(Nền tảng)* | Toán, Xác suất, Thống kê, Nhận dạng mẫu, ML & DL | — *(có đề thi thử 51 câu ở `../quiz/`)* | [`../docs/`](../docs/) |
| **01** | **Setup & Python for AI** | Pydantic, `retry_with_backoff`, `process_batch` (`Semaphore`), `cosine_top_k`, FastAPI SSE, Dockerfile & `pytest` | [Phase 01](phases/01-setup-and-python-for-ai/README.md) |
| **02** | **LLM Foundations & Prompt/Context Engineering** | BPE Tokenizer & Sampling (`Temperature`/`Top-p`) từ đầu, Structured Outputs (`extract_ticket`), Prompt Caching | [Phase 02](phases/02-llm-foundations-and-prompting/README.md) |
| **03** | **Embeddings, Vector DB & Semantic Search** | `SimpleBM25`, Dense Cosine, `reciprocal_rank_fusion` (RRF), HNSW, Chunking & Reranker | [Phase 03](phases/03-embeddings-vectordb-and-search/README.md) |
| **04** | **RAG Production End-to-End** | `recursive_chunk`, `upsert_document` (`SHA-256`), `retrieve` (ACL pre-filter + RRF), `answer` (verify citations) | [Phase 04](phases/04-rag-production-end-to-end/README.md) |
| **05** | **AI Agents, Tool Calling & MCP** | `ToolDef`, `AgentState`, `run_agent` (ReAct an toàn: loop detector, budget, HITL, JWT injection), MCP | [Phase 05](phases/05-agents-tools-and-mcp/README.md) |
| **06** | **Fine-Tuning, PEFT & Post-Training** | QLoRA `SFTTrainer` + lớp `LoRALinear` bằng NumPy thuần (`forward`, `step_mse`, `merge`), DPO/RLHF/GRPO | [Phase 06](phases/06-finetuning-peft-and-post-training/README.md) |
| **07** | **Evals, Observability & Guardrails** | `EvalCase`, `recall_at_k`, `reciprocal_rank`, `run_eval_suite`, LLM-as-a-Judge, Tracing & OWASP Top 10 | [Phase 07](phases/07-evals-observability-and-guardrails/README.md) |
| **08** | **Serving, Inference & LLMOps** | Quantization, vLLM (PagedAttention/Continuous Batching), `LLMGateway` (fallback, timeout, cost tracker) | [Phase 08](phases/08-serving-inference-and-llmops/README.md) |
| **09** | **AI System Design & Architecture** | Khung 6 bước + công thức nhẩm QPS/RAM/VRAM/Cost + 4 Case Study thực chiến | [Phase 09](phases/09-ai-system-design/README.md) |
| **10** | **Capstone Projects, CV & Phỏng vấn** | 4 dự án Portfolio + công thức viết CV định lượng + 37 câu hỏi phỏng vấn kèm đáp án mẫu | [Phase 10](phases/10-capstone-and-interviews/README.md) |

---

## Cấu trúc thư mục

```text
ai-engineer/
├── README.md                 # Trang chủ khóa học (bản đồ & mục lục 10 phases)
├── ROADMAP.md                # Lộ trình chi tiết 16 tuần & checklist sẵn sàng đi làm
├── LESSON_TEMPLATE.md        # Khuôn mẫu bài học thuần Markdown
├── learning-paths/           # 3 lộ trình: Fresher / Backend→AI / ML→LLM
├── phases/                   # 10 phase giáo trình (lý thuyết + code mẫu + giải thích từng hàm)
├── cheatsheets/              # Bảng tra cứu nhanh 1 trang (Cost/VRAM/Sampling/Debug/LoRA)
├── glossary/                 # Từ điển 20 thuật ngữ (Hiểu lầm phổ biến vs Định nghĩa đúng)
├── projects/                 # 4 đề bài Capstone/Portfolio kèm Acceptance Criteria
└── interviews/               # Hướng dẫn luyện phỏng vấn 4 vòng & đề Take-home
```

---

⬅️ [Về giáo trình CS Pretest gốc](../README.md)
