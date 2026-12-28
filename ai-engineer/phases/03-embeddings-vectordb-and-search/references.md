# Tài liệu tham khảo — Bài 3: Embeddings, Vector DB & Semantic Search

⬅️ [Quay lại Bài 3](README.md) · 📝 [Bài tập](exercises/exercises.md) · ✅ [Lời giải](solutions/solutions.md)

---

## Bài báo nghiên cứu gốc (Original Research Papers)

1. **Malkov & Yashunin (2018)** — *Efficient and robust approximate nearest neighbor search using Hierarchical Navigable Small World graphs* (IEEE TPAMI)
   - https://arxiv.org/abs/1603.09320
   - Bài báo nền tảng của cấu trúc đồ thị nhiều tầng **HNSW**, giải thích vai trò của tham số bậc kề $M$, `efConstruction` và `efSearch`.
2. **Kusupati et al. (2022)** — *Matryoshka Representation Learning* (NeurIPS 2022)
   - https://arxiv.org/abs/2205.13147
   - Huấn luyện hàm mất mát đa tiền tố chiều giúp cắt ngắn vector embedding (ví dụ `3072 → 512`) mà giữ được cấu trúc lân cận tốt.
3. **Chen et al. (2024)** — *BGE M3-Embedding: Multi-Linguality, Multi-Functionality, Multi-Granularity Text Embeddings Through Self-Knowledge Distillation*
   - https://arxiv.org/abs/2402.03216
   - Mô hình embedding đa ngôn ngữ hợp nhất tìm kiếm Dense, Sparse (lexical weights) và Multi-vector (kiểu ColBERT).
4. **Robertson & Zaragoza (2009)** — *The Probabilistic Relevance Framework: BM25 and Beyond* (*Foundations and Trends in Information Retrieval*, Vol. 3, No. 4, pp. 333–389).
   - Cơ sở xác suất của **Okapi BM25**, bão hòa tần suất từ $k_1$ và chuẩn hóa chiều dài văn bản $b$.
5. **Cormack, Clarke & Büttcher (2009)** — *Reciprocal Rank Fusion outperforms Condorcet and individual Rank Learning Methods* (ACM SIGIR 2009).
   - Đề xuất công thức $\text{RRF}(d) = \sum_r \frac{1}{k + \text{rank}_r(d)}$ với hằng số $k = 60$.

## Tài liệu kỹ thuật & Hệ thống chính thống (Official Documentation)

6. **`pgvector` — Open-source Vector Similarity Search for Postgres**
   - https://github.com/pgvector/pgvector
   - Tài liệu chính thức về chỉ mục `hnsw` / `ivfflat`, toán tử khoảng cách (`<=>`, `<#>`, `<->`), scalar/binary quantization và iterative scan cho filtered search.
7. **Qdrant Official Documentation**
   - https://qdrant.tech/documentation/
   - Kiến trúc filterable HNSW, payload indexing, hybrid dense + sparse query và quantization.
