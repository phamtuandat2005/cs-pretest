# Bài 3. EMBEDDINGS, VECTOR DB & SEMANTIC SEARCH

> **Mục tiêu:** Hiểu sâu bản chất của tìm kiếm ngữ nghĩa (Dense), tìm kiếm từ khóa (Sparse/BM25), tìm kiếm lai (**Hybrid Search + RRF**), **Reranking**, cấu trúc chỉ mục **ANN (HNSW/IVF)**, chiến lược **Chunking** và cách chọn Vector Database thực chiến.
>
> ⬅️ [Bài 2 – LLM Foundations & Prompt Engineering](../02-llm-foundations-and-prompting/README.md) · ➡️ [Bài 4 – RAG Production End-to-End](../04-rag-production-end-to-end/README.md)

---

## 1. Tại sao chỉ tìm bằng Vector (Dense) là CHƯA ĐỦ?

Rất nhiều hệ thống RAG thất bại vì tin mù quáng rằng *"chỉ cần nhúng vào Vector DB là xong"*.

| Loại tìm kiếm | Cách hoạt động | Mạnh ở đâu | Yếu ở đâu |
|---|---|---|---|
| **Sparse (BM25 / Lexical)** | Khớp chính xác từ khóa có trọng số TF–IDF | **Mã sản phẩm (`ERR-4019`), tên riêng, viết tắt, số hợp đồng, từ hiếm** | Đồng nghĩa (*"điện thoại"* vs *"smartphone"*), diễn đạt khác ý |
| **Dense (Bi-Encoder Embedding)** | Biến văn bản thành vector đặc $d$ chiều, so độ gần ngữ nghĩa | **Ý nghĩa tương đồng, câu hỏi tự nhiên, đa ngôn ngữ** | Khớp mã hiệu chính xác, tên người hiếm, thuật ngữ nội bộ mới |
| **Hybrid (BM25 + Dense + RRF)** | Kết hợp kết quả cả hai bằng thuật toán hợp nhất hạng | **Cân bằng cả chính xác lẫn ngữ nghĩa — CHUẨN PRODUCTION** | Thêm 1 chút độ phức tạp index |
| **Reranker (Cross-Encoder)** | Đưa đồng thời cặp `(query, doc)` vào mô hình để chấm điểm sâu | **Độ chính xác xếp hạng cực cao** | Chậm — chỉ chạy trên top 20–50 ứng viên đã lọc sẵn! |

```mermaid
flowchart LR
    Q[User Query] --> BM["BM25 (Top 30)"]
    Q --> DE["Dense Vector (Top 30)"]
    BM --> RRF["Reciprocal Rank Fusion (RRF)<br/>Gộp → Top 30"]
    DE --> RRF
    RRF --> RR["Cross-Encoder Reranker<br/>Chấm lại sâu → Top 5"]
    RR --> LLM[LLM Context]
```

> **Mẹo phỏng vấn:** Kiến trúc 2 tầng (**Retrieve nhanh Top 30–50 → Rerank chính xác Top 5**) là tiêu chuẩn vàng của mọi hệ thống tìm kiếm hiện đại (Search & RAG).

![Hybrid RRF và HNSW](../../../images/ai_rrf_hnsw.png)

---

## 2. Embedding Models & Độ đo khoảng cách

### 2.1. Chọn độ đo đúng

| Độ đo | Công thức | Khi nào dùng |
|---|---|---|
| **Cosine Similarity** | $\dfrac{\mathbf u^\top \mathbf v}{\lVert \mathbf u \rVert \lVert \mathbf v \rVert} \in [-1, 1]$ | Mặc định phổ biến nhất cho text embedding (không phụ thuộc độ dài vector) |
| **Dot Product (Inner Product)** | $\mathbf u^\top \mathbf v$ | Nhanh nhất; **tương đương Cosine nếu vector đã L2-normalize** ($\lVert \mathbf u \rVert = 1$) |
| **Euclidean (L2)** | $\lVert \mathbf u - \mathbf v \rVert_2$ | Dữ liệu không chuẩn hóa; cũng tương đương thứ tự Cosine khi vector đã L2-normalize vì $\lVert u-v \rVert^2 = 2 - 2u^\top v$ |

### 2.2. Lưu ý thực chiến về Embedding Models

- **Không bao giờ trộn vector từ 2 model khác nhau** (hoặc 2 phiên bản model khác nhau) trong cùng 1 collection — không gian vector của chúng không tương thích! Khi đổi embedding model, **bắt buộc re-index toàn bộ dữ liệu**.
- **Đa ngôn ngữ / Tiếng Việt:** Ưu tiên các model hỗ trợ tốt tiếng Việt (`text-embedding-3-large`, `BAAI/bge-m3`, `multilingual-e5-large`, `jina-embeddings-v3`). *Đặc biệt `bge-m3` hỗ trợ cả Dense + Sparse + Multi-vector!*
- **Matryoshka Representation Learning (MRL):** Nhiều model mới cho phép cắt ngắn vector (ví dụ từ `3072 → 1024` hoặc `512` chiều) để giảm mạnh RAM/lưu trữ mà vẫn giữ ~95–99% chất lượng tìm kiếm.
- **Query vs Passage prefix:** Một số model (như `E5`, `BGE`) yêu cầu thêm tiền tố khác nhau lúc embed tài liệu (`"passage: ..."`) và lúc embed câu hỏi (`"query: ..."`) — **quên bước này có thể làm giảm 10–20% Recall!**

---

## 3. Chiến lược Chunking (Quyết định sống còn đến chất lượng RAG)

*"Garbage chunks in → Garbage answers out."*

![So sánh các chiến lược Chunking](../../../images/ai_chunking_strategies.png)

| Chiến lược | Cách cắt | Ưu điểm | Nhược điểm / Khi nào dùng |
|---|---|---|---|
| **Fixed-size + Overlap** | Cắt mỗi `512` token, chồng lấn `50–100` token | Đơn giản, nhanh | Hay cắt ngang câu/bảng; làm baseline ban đầu |
| **Recursive Character / Token** | Ưu tiên cắt theo `\n\n` → `\n` → `. ` → khoảng trắng | Giữ nguyên đoạn/câu tự nhiên | **Mặc định nên dùng** cho hầu hết văn bản |
| **Document / Structure-aware** | Cắt theo tiêu đề Markdown `#`, `##`, mục điều khoản luật, hàm/class code | **Rất tốt cho tài liệu kỹ thuật, hợp đồng, code** | Cần parser tốt (Docling, Marker, Unstructured, AST) |
| **Semantic Chunking** | Tính embedding từng câu, cắt tại điểm độ tương đồng giữa 2 câu liên tiếp tụt mạnh | Ranh giới chủ đề mượt | Chậm hơn khi ingest |
| **Parent–Child (Small-to-Big)** | Embed **chunk nhỏ** (150–250 token) để tìm kiếm sắc nét, nhưng lúc đưa vào LLM thì trả về **chunk cha** (800–1200 token) | **Vừa tìm chính xác vừa đủ ngữ cảnh!** | Rất hiệu quả trong thực tế |
| **Contextual Retrieval** | Nhờ LLM rẻ viết 1–2 câu ngữ cảnh gắn vào đầu mỗi chunk (vd: *"Trích từ Điều 4 Hợp đồng A..."*) trước khi embed + BM25 | Giảm mạnh lỗi chunk bị "mồ côi ngữ cảnh" | Tốn thêm chi phí 1 lần lúc ingest |

**Quy tắc vàng khi Chunking:**
- Kích thước khởi đầu tốt: **`300–600 tokens`**, overlap **`10–15%`**.
- **Luôn giữ Metadata** đi kèm mỗi chunk: `doc_id`, `title`, `section`, `page`, `source_url`, `updated_at`, `tenant_id` / `access_role` (phục vụ lọc quyền RBAC!).
- **Bảng (Tables):** Không bao giờ cắt đôi 1 bảng! Chuyển bảng sang Markdown hoặc mô tả tóm tắt + giữ header trên từng phần.

---

## 4. Bản chất chỉ mục ANN (Approximate Nearest Neighbor) trong Vector DB

So sánh vét cạn (*Exact Search / Flat*) có độ phức tạp $O(N \cdot d)$ — nhanh khi $N < 50{,}000$, nhưng chậm dần khi lên hàng triệu vector. Vector DB dùng **ANN** để đánh đổi *"mất 1–2% Recall đổi lấy nhanh hơn 100×"*.

| Thuật toán | Nguyên lý trực quan | Đặc điểm thực chiến |
|---|---|---|
| **HNSW** *(mặc định của hầu hết Vector DB)* | Xây đồ thị nhiều tầng (*skip-list* trong không gian vector): tầng trên nhảy xa, tầng dưới tinh chỉnh | **Recall cao nhất, latency rất thấp (~ms)**. Nhược: **tốn RAM** ($M$ lớn, `efConstruction` cao → index chậm & nặng RAM hơn). Chỉnh `efSearch` lúc query để cân bằng tốc độ ↔ Recall |
| **IVF (Inverted File)** | Gom cụm K-Means thành `nlist` cụm; khi tìm chỉ quét `nprobe` cụm gần nhất | Tiết kiệm RAM hơn HNSW, dễ kết hợp nén vector |
| **PQ / SQ (Product / Scalar Quantization)** | Nén vector `float32` (4 byte/chiều) → `int8` (1 byte) hoặc mã codebook | **Giảm 4–16× bộ nhớ RAM!** (Hay kết hợp: search nhanh bằng vector nén → *rescore* top-k bằng vector gốc `float32`) |

### So sánh nhanh các Vector Database thực tế

| Công cụ | Điểm mạnh | Khi nào nên chọn |
|---|---|---|
| **PostgreSQL + `pgvector`** | Dùng chung DB quan hệ có sẵn, hỗ trợ **ACID, JOIN, filter quyền RBAC cực chuẩn**, không phải nuôi thêm hạ tầng | **Lựa chọn mặc định #1** cho 80% dự án dưới ~5–10 triệu vector! |
| **Qdrant** | Rust rất nhanh, **filtering cực tốt**, hỗ trợ sẵn **sparse + dense**, quantization, self-host dễ | Cần hiệu năng cao, hybrid search gốc, multi-tenant |
| **Elasticsearch / OpenSearch** | Vua **BM25**, nay hỗ trợ tốt cả kNN vector | Công ty đã có sẵn ELK stack |
| **Milvus** | Mở rộng phân tán hàng trăm triệu–tỷ vector | Quy mô doanh nghiệp cực lớn |
| **Pinecone / Weaviate** | Managed cloud ít phải vận hành (serverless) | Đội nhỏ muốn zero-ops, không ngại chi phí cloud |
| **Chroma / FAISS** | Siêu nhẹ, nhúng trực tiếp trong Python | Prototype, nghiên cứu, test local |

---

## 5. Code mẫu Python: Hybrid Search (BM25 + Dense + RRF) hoàn chỉnh

```python
from dataclasses import dataclass
import math
import re
from collections import Counter
import numpy as np


@dataclass
class Chunk:
    id: str
    text: str
    metadata: dict


class SimpleBM25:
    """BM25 gọn nhẹ (chuẩn Okapi BM25) để hiểu bản chất & dùng cho tập nhỏ/vừa."""

    def __init__(self, docs: list[str], k1: float = 1.5, b: float = 0.75):
        self.k1, self.b = k1, b
        self.tokens = [self._tokenize(d) for d in docs]
        self.N = len(docs)
        self.avgdl = sum(len(t) for t in self.tokens) / max(self.N, 1)
        self.tf = [Counter(t) for t in self.tokens]
        df: Counter[str] = Counter()
        for t in self.tokens:
            for w in set(t):
                df[w] += 1
        self.idf = {
            w: math.log((self.N - freq + 0.5) / (freq + 0.5) + 1.0)
            for w, freq in df.items()
        }

    @staticmethod
    def _tokenize(text: str) -> list[str]:
        # Hỗ trợ chữ cái Unicode (bao gồm tiếng Việt có dấu) và mã hiệu số
        return re.findall(r"[\w\-]+", text.lower())

    def search(self, query: str, top_k: int = 20) -> list[tuple[int, float]]:
        q_tokens = self._tokenize(query)
        scores = np.zeros(self.N, dtype=np.float64)
        for i in range(self.N):
            dl = len(self.tokens[i])
            denom_norm = self.k1 * (1 - self.b + self.b * dl / max(self.avgdl, 1e-9))
            for w in q_tokens:
                if w not in self.idf:
                    continue
                f = self.tf[i].get(w, 0)
                if f > 0:
                    scores[i] += self.idf[w] * (f * (self.k1 + 1)) / (f + denom_norm)
        top_idx = np.argsort(-scores)[:top_k]
        return [(int(i), float(scores[i])) for i in top_idx if scores[i] > 0]


def reciprocal_rank_fusion(
    ranked_lists: list[list[str]],
    k: int = 60,
    weights: list[float] | None = None,
) -> list[tuple[str, float]]:
    """
    RRF: gộp nhiều bảng xếp hạng mà KHÔNG cần chuẩn hóa thang điểm khác nhau.
    score(d) = sum_r w_r / (k + rank_r(d))   (rank bắt đầu từ 1)
    """
    if weights is None:
        weights = [1.0] * len(ranked_lists)
    scores: dict[str, float] = {}
    for w, rlist in zip(weights, ranked_lists):
        for rank, doc_id in enumerate(rlist, start=1):
            scores[doc_id] = scores.get(doc_id, 0.0) + w / (k + rank)
    return sorted(scores.items(), key=lambda x: x[1], reverse=True)


# Ví dụ sử dụng
if __name__ == "__main__":
    bm25_ids = ["doc_err", "doc_auth", "doc_faq"]     # từ BM25 (bắt chuẩn mã ERR-4019)
    dense_ids = ["doc_auth", "doc_guide", "doc_err"]  # từ Dense (bắt ngữ nghĩa)
    fused = reciprocal_rank_fusion([bm25_ids, dense_ids], k=60, weights=[1.0, 1.0])
    print("Hybrid RRF:", fused)
```

> **Tại sao RRF cực kỳ được ưa chuộng?** Vì điểm BM25 nằm trong `[0, ∞)` còn điểm Cosine nằm trong `[-1, 1]` — cộng trực tiếp hai điểm thô là sai hoàn toàn! RRF chỉ dựa vào **thứ hạng (`rank`)**, miễn nhiễm với chênh lệch thang điểm.

---

### Giải thích chi tiết từng hàm trong code Hybrid Search

| Lớp / Hàm | Đầu vào → Đầu ra | Tác dụng & Vì sao cần? |
|---|---|---|
| `SimpleBM25._tokenize(text)` | Chuỗi text → `list[str]` | Tách từ hỗ trợ Unicode tiếng Việt và giữ nguyên dấu gạch ngang để không làm vỡ mã lỗi kiểu `ERR-4019`. |
| `SimpleBM25.__init__(docs, k1, b)` | Kho tài liệu → bảng `tf`, `idf`, `avgdl` | Tiền tính toán tần suất từ trong từng doc (`tf`), độ dài trung bình tài liệu (`avgdl`) và trọng số từ hiếm (`idf` — từ càng hiếm điểm càng cao). |
| `SimpleBM25.search(query, top_k)` | Câu truy vấn → top `k` `(doc_idx, score)` | Chấm điểm Okapi BM25 có **bão hòa tần suất** (`k1`) và **chuẩn hóa độ dài tài liệu** (`b`) để tài liệu dài không thắng oan. |
| `reciprocal_rank_fusion(ranked_lists, k, weights)` | Nhiều danh sách xếp hạng ID → bảng xếp hạng gộp | Cộng điểm `w / (k + rank)` theo **thứ hạng** thay vì điểm thô → gộp công bằng giữa BM25 `[0, ∞)` và Cosine `[-1, 1]` mà không cần chuẩn hóa thang đo. Hằng số `k=60` làm mượt sự chênh lệch giữa hạng 1 và hạng 2. |

---

## 6. Bảng khắc phục sự cố thường gặp (Troubleshooting)

| Sự cố | Nguyên nhân phổ biến | Cách khắc phục |
|---|---|---|
| Tìm mã lỗi / tên sản phẩm không ra | Chỉ dùng Dense vector | Bật **Hybrid Search (BM25 + Dense + RRF)** |
| Kết quả đúng nằm ở hạng 12 thay vì Top 3 | Bi-encoder chỉ so vector nén, thiếu tương tác sâu giữa query và doc | Lấy Top 30–50 rồi thêm **Cross-Encoder Reranker** (như `bge-reranker-v2-m3`, Cohere Rerank) |
| **Pre-filter vs Post-filter** trả về ít hơn `k` kết quả (hoặc 0 kết quả!) | Vector DB lấy top `k` toàn cục trước rồi mới lọc theo `tenant_id` | Dùng **Filtered ANN Search / Pre-filtering** (với `pgvector` dùng iterative scan hoặc partial index theo tenant) |
| Recall tụt bất thường sau khi đổi model embedding | Chưa re-index hoặc quên prefix `query:` / `passage:` | Re-index toàn bộ collection; kiểm tra tài liệu model về prefix & chuẩn hóa L2 |
| Câu hỏi tiếng Việt tìm không trúng | Dùng model embedding tối ưu riêng tiếng Anh (`bge-small-en`, `all-MiniLM`) | Đổi sang model đa ngôn ngữ (`bge-m3`, `text-embedding-3-large`, `multilingual-e5`) |
| RAM server Vector DB bùng nổ | HNSW giữ toàn bộ `float32` trong RAM | Bật **Scalar/Binary Quantization** (`int8`), cắt chiều MRL, hoặc chuyển sang DiskANN / `pgvector` |

---

## 7. Bài tập thực hành (Lab 3)

1. Tạo tập dữ liệu 50 đoạn văn tiếng Việt về quy định công ty (có chèn mã chính sách như `HR-204`, `IT-99`).
2. Cài đặt **Dense-only**, **BM25-only**, và **Hybrid (BM25 + Dense + RRF)**.
3. Viết 15 câu truy vấn (5 câu hỏi ngữ nghĩa diễn đạt khác, 5 câu hỏi chứa mã chính sách, 5 câu mơ hồ).
4. Đo **`Recall@5`** và **`MRR`** cho cả 3 phương pháp để tự thấy Hybrid thắng rõ rệt!

---

## 8. Câu hỏi phỏng vấn nhanh

1. **Khác nhau giữa Bi-Encoder và Cross-Encoder?**
   → Bi-Encoder mã hóa query và doc **độc lập** nên có thể embed trước toàn bộ kho tài liệu và search trong vài ms. Cross-Encoder đưa **`[query, doc]` vào cùng một lượt self-attention** → chính xác hơn nhiều nhưng phải chạy lại cho từng cặp nên chỉ dùng để rerank top 20–50.
2. **Tại sao RRF tốt hơn cộng trọng số trực tiếp điểm BM25 và Cosine?**
   → Do hai độ đo khác thang và phân phối; RRF dùng nghịch đảo thứ hạng `1/(k + rank)` nên ổn định, không cần hiệu chỉnh min-max nhạy ngoại lai.
3. **Làm sao đảm bảo user phòng ban A không bao giờ tìm ra tài liệu mật của phòng ban B trong Vector DB?**
   → Bắt buộc áp dụng **metadata filtering / ACL** (`role`, `tenant_id`, `department`) **ngay ở bước truy vấn Vector DB** (tầng backend lấy quyền từ JWT token, **không bao giờ** để LLM tự lọc!).

---
⬅️ [Bài 2 – LLM Foundations & Prompt Engineering](../02-llm-foundations-and-prompting/README.md) · ➡️ [Bài 4 – RAG Production End-to-End](../04-rag-production-end-to-end/README.md)
