# Tài liệu tham khảo — Bài 4: RAG Production End-to-End

⬅️ [Quay lại Bài 4](README.md) · 📝 [Bài tập](exercises/exercises.md) · ✅ [Lời giải](solutions/solutions.md)

---

## Bài báo nghiên cứu gốc (Original Research Papers)

1. **Lewis et al. (2020)** — *Retrieval-Augmented Generation for Knowledge-Intensive NLP Tasks* (NeurIPS 2020)
   - https://arxiv.org/abs/2005.11401
   - Bài báo đặt nền móng cho kiến trúc **RAG**: kết hợp bộ nhớ tham số (*parametric memory* — trọng số LLM) và bộ nhớ phi tham số (*non-parametric memory* — kho văn bản truy xuất động) giúp cập nhật tri thức và kiểm chứng nguồn gốc.
2. **Gao et al. (2022)** — *Precise Zero-Shot Dense Retrieval without Relevance Labels* (ACL 2023 — **HyDE**)
   - https://arxiv.org/abs/2212.10496
   - Cơ chế sinh văn bản trả lời giả định (*Hypothetical Document Embeddings*) để thu hẹp khoảng cách phân phối văn phong giữa câu hỏi ngắn và tài liệu dài.
3. **Liu et al. (2023)** — *Lost in the Middle: How Language Models Use Long Contexts* (TACL 2024)
   - https://arxiv.org/abs/2307.03172
   - Giải thích vì sao nhồi Top 50 chunk thô vào prompt thường kém hiệu quả hơn lọc gọn Top 5 chunk chất lượng cao qua Cross-Encoder Reranker.

## Tài liệu kỹ thuật & Công cụ chính thống (Official Documentation)

4. **Docling — Document Parsing for Generative AI (IBM Research GitHub)**
   - https://github.com/DS4SD/docling
   - Công cụ phân tích bố cục PDF, phục hồi cấu trúc bảng biểu và tiêu đề phân cấp ra Markdown/JSON cho pipeline RAG.
5. **`pgvector` Official Repository**
   - https://github.com/pgvector/pgvector
   - Tích hợp lưu trữ vector cùng bảng metadata quan hệ, cho phép cập nhật/xóa chunk theo `doc_id` trong cùng một ACID transaction.
6. **Qdrant Documentation — Filtering & Payload Indexing**
   - https://qdrant.tech/documentation/
   - Thực thi Pre-filter RBAC/ACL trực tiếp trong quá trình duyệt đồ thị HNSW.
