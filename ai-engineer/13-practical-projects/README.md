# Module 13 – Thiết kế Hệ thống AI & 7 Dự án Tổng hợp (Capstone Projects)

> **Định hướng sư phạm:** Module cuối cùng kết nối toàn bộ kiến thức từ `Module 00 → Module 12` thành **kiến trúc hệ thống có khả năng mở rộng** (*Scalable AI System Design*: chọn mô hình, phân tầng *Model Cascade*, caching, batch vs online inference, trade-off chất lượng–tốc độ–chi phí–độ tin cậy) cùng **7 Dự án Capstone tăng dần độ khó** có đủ **yêu cầu chức năng, kiến trúc, dữ liệu mẫu, kiểm thử & rubric chấm điểm**!

- **Kiến thức tiên quyết:** Tùy dự án (xem cột tiên quyết ở bảng dưới).
- **Liên kết điều hướng:** ⬅️ [Module 12 – AI Research & Safety](../12-ai-research/README.md) · [Trang chủ](../README.md) · [Roadmap](../ROADMAP.md) · 📘 [4 Case Study System Design (`phases/09`)](../phases/09-ai-system-design/README.md) · [Phỏng vấn (`phases/10`)](../phases/10-capstone-and-interviews/README.md)

---

## 1. Bảng Trade-off Cốt lõi trong AI System Design

| Quyết định kiến trúc | Ưu tiên Tốc độ & Chi phí thấp | Ưu tiên Chất lượng Tối đa | Giải pháp Cân bằng (Production) |
|---|---|---|---|
| **Chọn Mô hình** | SLM / Distilled Model / GBDT / Embedding | Frontier LLM / Cross-Encoder | **Model Cascade (Router):** 80% câu dễ → model rẻ; 20% câu khó → model lớn! |
| **Chế độ Suy luận** | **Batch Offline Inference** (rẻ ~2×, thông lượng cao) | **Online Streaming SSE** (TTFT thấp) | Chạy trước kết quả nóng (*precompute*), chỉ online cho câu mới |
| **Cập nhật Tri thức** | Fine-Tuning định kỳ (tốn GPU, khó xóa PII) | Tìm kiếm Web trực tiếp (trễ cao) | **Hybrid RAG + ACL** (cập nhật & xóa tức thì trong `ms`) |

---

## 2. Danh mục 7 Dự án Tổng hợp Tăng dần Độ khó (Capstone Portfolio)

| # | Tên dự án | Kiến trúc & Yêu cầu Chức năng Cốt lõi | Tiên quyết | Tiêu chí Nghiệm thu & Rubric Kiểm thử |
|---|---|---|---|---|
| **1** | **Semantic Search Engine (Từ đầu)** | Cài đặt không framework: BPE/Tokenizer → Embedding Cosine + **Okapi BM25** → **Hybrid RRF** → FastAPI `/search` | `M01, M02, M09` | `Recall@5 >= 0.85` trên 30 truy vấn mẫu; xử lý truy vấn rỗng, mã lỗi chính xác (`ERR_xxx`) & `p95 < 50 ms` |
| **2** | **Document Question Answering (Doc QA)** | Ingestion PDF/MD → **Chunking with Overlap** → trích dẫn `[chunk_id]` + **Refusal** khi thiếu bằng chứng + `pytest` tự động | `M09` | `0%` bịa nguồn trích dẫn không tồn tại; `100%` pass test câu hỏi ngoài phạm vi (*out-of-domain refusal*) |
| **3** | **Enterprise Hybrid RAG Assistant** *(mở rộng [Challenge 1](../projects/README.md))* | PostgreSQL + **`pgvector` HNSW**, lọc **ACL `tenant_id/role` trước truy xuất**, Reranker & **CI Eval Gate** | `M03, M09, M11` | `0` ca rò rỉ chéo phòng ban (*ACL leakage*); báo cáo `Recall@5`, `MRR`, `Faithfulness` & Dockerfile chạy được |
| **4** | **Recommendation System (Two-Stage RecSys)** | Giai đoạn 1: *Candidate Generation* (Vector/Item-KNN/PCA) → Giai đoạn 2: *Ranking* (**GBDT/Logistic** chống Temporal Leakage) | `M02, M03, M09` | Đánh giá `NDCG@10` và `HitRate@10` trên **Time-based Split** thắng baseline *Most Popular*! |
| **5** | **AI Matching System (Resume ↔ Job / Pair Matching)** | **Bi-Encoder** lấy top-50 ứng viên + **Cross-Encoder / Feature Scorer** xếp hạng có giải thích *Matched/Missing Skills* + kiểm tra **Fairness Gap** | `M03, M07, M09, M12` | Đo `MRR`, `NDCG@5`, ẩn danh PII trước khi đưa vào LLM, và `Demographic Parity Gap < 0.05` trên dữ liệu kiểm thử |
| **6** | **LLM-Powered Application & Gateway** *(mở rộng [Challenge 3 & 4](../projects/README.md))* | FastAPI **Pure ASGI SSE Streaming**, **LRU/TTL Cache**, **Token-Bucket Rate Limiter**, **Circuit Breaker Fallback** & SQLite/PG Log | `M01, M08, M11` | Đo tách bạch `TTFT` vs `stream_total_ms`; xử lý mượt khi provider chính trả `HTTP 429/500`; `pytest` load & fallback |
| **7** | **Safe AI Agent Workflow** *(mở rộng [Challenge 2](../projects/README.md))* | Graph Workflow + **Safe ReAct Loop**, **MCP Tool Server**, **`Idempotency Key`**, **`HITL Approval`** & **OWASP Prompt Injection Suite** | `M10, M11, M12` | `0` ca thực thi trùng side-effect; `100%` chặn prompt injection khi thiếu HITL; ngân sách `max_steps` & `token_budget` cứng |

### Khung Kiểm chứng Tự động Chung cho Đánh giá Capstone
Mọi dự án từ `1 → 7` phải kèm tối thiểu: (a) `README.md` có sơ đồ kiến trúc Mermaid & ước tính chi phí/độ trễ; (b) dữ liệu mẫu tối thiểu 20–50 bản ghi tổng hợp (`synthetic`, không chứa PII thật); (c) lệnh chạy test tái lập được bằng `pytest` không bắt buộc người chấm có GPU hay API key trả phí (dùng *mock adapter*!).

---

## 3. Tài liệu Thực chiến Kế thừa & Nâng cấp (`phases/09`, `phases/10`, `projects/`)

- 📘 **[4 Case Study Thiết kế Hệ thống AI (`phases/09`)](../phases/09-ai-system-design/README.md)** · [Bài tập](../phases/09-ai-system-design/exercises/exercises.md) · [Lời giải](../phases/09-ai-system-design/solutions/solutions.md)
- 📘 **[Phỏng vấn & Đề cương Capstone (`phases/10`)](../phases/10-capstone-and-interviews/README.md)** · [Bài tập](../phases/10-capstone-and-interviews/exercises/exercises.md) · [Lời giải](../phases/10-capstone-and-interviews/solutions/solutions.md)
- 🏆 **[4 Challenge Thực chiến Cốt lõi (`projects/`)](../projects/README.md)** · 📚 [Tài liệu tham khảo](references.md)
