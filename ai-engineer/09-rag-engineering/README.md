# Module 09 – Embeddings, Tìm kiếm Ngữ nghĩa & RAG Engineering

> **Định hướng sư phạm:** Trước khi cài bất kỳ framework nào (`LangChain` / `LlamaIndex`), Module này yêu cầu bạn **tự xây trọn vẹn hệ thống Hybrid Search (`Dense + Okapi BM25 + RRF`)** và **RAG Pipeline không dùng framework** (chunking, lọc phân quyền `ACL`, tạo trích dẫn `citation`, kiểm thử `Recall@k` / `MRR` / `Faithfulness`), sau đó mới liên kết tới các kiến trúc production chuyên sâu tại `phases/03` và `phases/04`!

- **Kiến thức tiên quyết:** [Module 02 – Bài 01 (Cosine Similarity)](../02-mathematics-for-ml/README.md), [Module 03 – Bài 01 & 06 (SQL & Ranking Metrics)](../03-advanced-machine-learning/README.md), [Module 08 – LLMs](../08-generative-ai-llm/README.md).
- **Thời lượng tự học ước tính:** ~40–45 giờ (~4–4.5 tuần với tốc độ 10 giờ/tuần).
- **Liên kết điều hướng:** ⬅️ [Module 08 – Generative AI & LLM](../08-generative-ai-llm/README.md) · [Trang chủ](../README.md) · [Roadmap](../ROADMAP.md) · ➡️ [Module 10 – Agentic AI](../10-agentic-ai/README.md)

---

## Mục lục Học tập Module 09

### Phần 1 — Bài học Cốt lõi Tự cài đặt từ Đầu (Không dùng Framework)

| Bài | Tiêu đề bài học | Trọng tâm Kỹ thuật & Kiểm chứng Thực tế |
|---|---|---|
| **[Bài 01](lessons/01-semantic-search-bm25-rrf-and-hnsw-from-scratch.md)** | Tìm kiếm Ngữ nghĩa: **Dense + Okapi BM25 + Hybrid RRF**, **ANN / HNSW** & **`pgvector`** | So sánh *Bi-Encoder* vs *Cross-Encoder Reranker*; tự cài **`Okapi BM25` + `Dense Cosine` + `Reciprocal Rank Fusion (RRF)`**; lược đồ SQL **PostgreSQL + `pgvector`** |
| **[Bài 02](lessons/02-rag-without-frameworks-and-evaluation.md)** | Xây dựng **RAG Không Framework** & Đánh giá (`Grounding`, `Faithfulness`, `Recall@k`) | Cắt đoạn có chồng lấp (*Chunking with Overlap*), lọc **ACL**, lắp ghép prompt có trích dẫn `[doc_id]`, tự kiểm thử **Hallucination / Grounding** & bộ metric **`Recall@k`, `MRR`** |
| **[Bài 03](lessons/03-modern-rag-architectures-hyde-cag-refrag-and-context-engineering.md)** | **RAG Hiện đại (`HyDE`, `CAG`, `REFRAG`)**, **5 Chunking** & **Context Engineering (6 Lớp)** | 3 sơ đồ PNG trực quan; khung chọn *Prompt/CAG/RAG/LoRA*; tự cài **Semantic Chunking** & mô phỏng tiết kiệm token **REFRAG** |

### Phần 2 — Chuyên sâu Thực chiến Đã Kiểm định (`phases/03` & `phases/04`)

- 📘 **[Chuyên đề Embeddings, Vector DB, HNSW/IVF & Hybrid Search](../phases/03-embeddings-vectordb-and-search/README.md)** · [Bài tập](../phases/03-embeddings-vectordb-and-search/exercises/exercises.md) · [Lời giải](../phases/03-embeddings-vectordb-and-search/solutions/solutions.md)
- 📘 **[Chuyên đề RAG Production End-to-End (Chunking, ACL, Citations)](../phases/04-rag-production-end-to-end/README.md)** · [Bài tập](../phases/04-rag-production-end-to-end/exercises/exercises.md) · [Lời giải](../phases/04-rag-production-end-to-end/solutions/solutions.md)
- 📚 **[Tài liệu Tham khảo Chính thức](references.md)**
