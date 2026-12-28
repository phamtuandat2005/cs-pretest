# Bài 01. Tìm kiếm Ngữ nghĩa: Dense + Okapi BM25 + Hybrid RRF, HNSW & `pgvector`

> **Một câu tóm tắt cốt lõi:** Tìm kiếm ngữ nghĩa thuần vector (**Dense**) rất giỏi hiểu từ đồng nghĩa nhưng hay trượt **mã lỗi, tên riêng, số hiệu hợp đồng (`ERR_5042`)**; tìm kiếm từ khóa (**Sparse `Okapi BM25`**) bắt chính xác từng mã ký tự nhưng mù đồng nghĩa. Ghép cả hai bằng **Reciprocal Rank Fusion (`RRF`)** rồi xếp lại bằng **Cross-Encoder** là kiến trúc chuẩn vàng của RAG thực chiến!

- **Mục tiêu học tập (Learning Objectives):**
  - Tự cài đặt **Okapi BM25**, **Dense Cosine Search** và **`Reciprocal Rank Fusion (RRF)`** từ đầu bằng Python/NumPy.
  - Phân biệt chính xác **`Bi-Encoder`** (mã hóa độc lập để tìm nhanh $O(\log N)$ qua **HNSW**) với **`Cross-Encoder`** (đọc chéo `[Query, Doc]` chính xác cao nhưng chậm hơn — chỉ chạy Rerank top-50!).
  - Nắm lược đồ SQL **PostgreSQL + `pgvector`** kết hợp chỉ mục **`HNSW`** và lọc siêu dữ liệu quyền truy cập.
- **Kiến thức tiên quyết (Prerequisites):** [Module 02 – Bài 01 (Cosine)](../../02-mathematics-for-ml/lessons/01-vectors-norms-inner-products-and-geometric-intuition.md), [Module 03 – Bài 01 (SQL)](../../03-advanced-machine-learning/lessons/01-data-engineering-cleaning-feature-pipelines-and-sql.md).
- **Thời lượng tự học ước tính:** ~80 phút.

---

## 1. Công thức `RRF` & Lược đồ SQL `PostgreSQL + pgvector`

$$\operatorname{RRF}(d) = \sum_{r \in \{\text{Dense}, \text{BM25}\}} \frac{1}{k + \operatorname{rank}_r(d)}, \qquad (k = 60,\; \operatorname{rank} \ge 1)$$

Tại sao dùng **RRF dựa trên thứ hạng** thay vì cộng điểm thô? Vì điểm Cosine nằm trong `[-1, 1]` còn điểm BM25 không bị chặn `[0, +∞)` — cộng trực tiếp điểm thô sẽ bị thang điểm của BM25 nuốt trọn! RRF miễn nhiễm hoàn toàn với chênh lệch thang đo.

```sql
-- Lược đồ PostgreSQL + extension pgvector chuẩn (tham khảo sản xuất, yêu cầu cài pgvector):
CREATE EXTENSION IF NOT EXISTS vector;

CREATE TABLE doc_chunks (
    chunk_id      BIGSERIAL PRIMARY KEY,
    doc_id        TEXT NOT NULL,
    tenant_id     TEXT NOT NULL,
    content       TEXT NOT NULL,
    embedding     vector(1024) NOT NULL
);

CREATE INDEX idx_chunks_hnsw_cosine
    ON doc_chunks USING hnsw (embedding vector_cosine_ops)
    WITH (m = 16, ef_construction = 64);

-- Truy vấn Top-10 có lọc tenant_id:
-- SELECT chunk_id, content, 1 - (embedding <=> $1::vector) AS cosine_sim
-- FROM doc_chunks WHERE tenant_id = $2 ORDER BY embedding <=> $1::vector LIMIT 10;
```

---

## 2. Triển khai Từ Đầu: Hybrid Search (`Okapi BM25` + `Dense Cosine` + `RRF`)

```python
from __future__ import annotations
from collections import Counter
import math
import numpy as np


class OkapiBM25Scratch:
    def __init__(self, docs: list[str], k1: float = 1.5, b: float = 0.75) -> None:
        self.k1 = k1
        self.b = b
        self.tokens = [d.lower().split() for d in docs]
        self.doc_lens = [len(t) for t in self.tokens]
        self.avg_dl = sum(self.doc_lens) / max(len(self.doc_lens), 1)
        self.tfs = [Counter(t) for t in self.tokens]
        df: Counter[str] = Counter()
        for tf in self.tfs:
            for term in tf:
                df[term] += 1
        N = len(docs)
        self.idf = {t: math.log((N - c + 0.5) / (c + 0.5) + 1.0) for t, c in df.items()}

    def search_ranks(self, query: str) -> list[int]:
        q_terms = query.lower().split()
        scores = np.zeros(len(self.tokens), dtype=np.float64)
        for i, tf in enumerate(self.tfs):
            dl = self.doc_lens[i]
            denom_norm = self.k1 * (1.0 - self.b + self.b * (dl / max(self.avg_dl, 1e-9)))
            s = 0.0
            for term in q_terms:
                f = tf.get(term, 0)
                if f > 0:
                    s += self.idf.get(term, 0.0) * (f * (self.k1 + 1.0)) / (f + denom_norm)
            scores[i] = s
        return [int(i) for i in np.argsort(-scores, kind="mergesort")]


def reciprocal_rank_fusion(ranked_lists: list[list[int]], k: int = 60) -> list[tuple[int, float]]:
    fused: dict[int, float] = {}
    for rlist in ranked_lists:
        for rank_idx, doc_id in enumerate(rlist, start=1):
            fused[doc_id] = fused.get(doc_id, 0.0) + 1.0 / (k + rank_idx)
    return sorted(fused.items(), key=lambda item: item[1], reverse=True)


if __name__ == "__main__":
    docs = [
        "huong dan sua loi err_5042 ket noi database timeout",
        "chinh sach nghi phep nam cua cong ty cho nhan vien",
        "tai lieu bao mat xac thuc hai lop mfa cho he thong",
        "so do kien truc database postgresql va pgvector hnsw",
    ]
    bm25 = OkapiBM25Scratch(docs)
    bm25_rank = bm25.search_ranks("ma loi err_5042 database")
    assert bm25_rank[0] == 0  # BM25 bắt chính xác mã err_5042!

    # Giả sử Dense retriever xếp doc 3 đứng đầu (hiểu ngữ nghĩa database) và doc 0 đứng nhì
    dense_rank = [3, 0, 2, 1]
    hybrid = reciprocal_rank_fusion([bm25_rank, dense_rank], k=60)
    # Doc 0 đạt top-1 BM25 + top-2 Dense -> thắng chung cuộc với điểm RRF cao nhất!
    assert hybrid[0][0] == 0
    print("Lesson 01 Hybrid BM25 + RRF verified! Top fused:", hybrid[:2])
```

- **Đọc tiếp chuyên sâu:** Phân tích chi tiết **HNSW graph (`M`, `ef_construction`, `ef_search`)** và **IVF** tại [Chuyên đề Phase 03](../../phases/03-embeddings-vectordb-and-search/README.md).

---
⬅️ [Mục lục Module 09](../README.md) · ➡️ [Bài 02 – Xây dựng RAG Không Framework & Đánh giá](02-rag-without-frameworks-and-evaluation.md)
