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
| **Hybrid (BM25 + Dense + RRF)** | Kết hợp kết quả cả hai bằng thuật toán hợp nhất hạng | **Cân bằng cả khớp chính xác lẫn ngữ nghĩa — lựa chọn phổ biến trong production** | Thêm độ phức tạp vận hành 2 chỉ mục |
| **Reranker (Cross-Encoder)** | Đưa đồng thời cặp `(query, doc)` vào mô hình để chấm điểm sâu | **Độ chính xác xếp hạng thường cao hơn Bi-Encoder** | Chậm — chỉ phù hợp chạy trên top 20–50 ứng viên đã lọc sẵn |

```mermaid
flowchart LR
    Q[User Query] --> BM["BM25 (Top 30)"]
    Q --> DE["Dense Vector (Top 30)"]
    BM --> RRF["Reciprocal Rank Fusion (RRF)<br/>Gộp → Top 30"]
    DE --> RRF
    RRF --> RR["Cross-Encoder Reranker<br/>Chấm lại sâu → Top 5"]
    RR --> LLM[LLM Context]
```

> **Mẹo phỏng vấn:** Kiến trúc 2 tầng (**Retrieve nhanh Top 30–50 → Rerank sâu Top 5**) là mẫu thiết kế rất phổ biến trong các hệ thống Search & RAG hiện đại khi cần cân bằng giữa độ trễ truy vấn và độ chính xác xếp hạng.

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
- **Matryoshka Representation Learning (MRL):** Nhiều model mới cho phép cắt ngắn vector (ví dụ từ `3072 → 1024` hoặc `512` chiều) để giảm đáng kể RAM/lưu trữ với mức suy giảm chất lượng nhỏ (tùy tập dữ liệu và số chiều giữ lại; luôn đo lại `Recall@k` trên tập eval của bạn).
- **Query vs Passage prefix:** Một số model bất đối xứng (như họ `E5`, một số bản `BGE`) được huấn luyện với tiền tố khác nhau lúc embed tài liệu (`"passage: ..."`) và lúc embed câu hỏi (`"query: ..."`) — **quên tiền tố theo đúng model card có thể làm tụt Recall đáng kể**.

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

So sánh vét cạn (*Exact Search / Flat*) có độ phức tạp $O(N \cdot d)$ — đủ nhanh khi $N$ nhỏ (ví dụ vài chục nghìn vector trong RAM), nhưng độ trễ tăng tuyến tính khi lên hàng triệu vector. Vector DB dùng **ANN** để đánh đổi một phần nhỏ **Recall** lấy tốc độ truy vấn dưới vài chục mili-giây *(mức đánh đổi phụ thuộc phân phối dữ liệu, số chiều $d$ và siêu tham số chỉ mục)*.

| Thuật toán | Nguyên lý trực quan | Đặc điểm thực chiến |
|---|---|---|
| **HNSW** *(phổ biến trên hầu hết Vector DB)* | Xây đồ thị nhiều tầng (*skip-list* trong không gian vector): tầng trên nhảy xa, tầng dưới tinh chỉnh | **Thường đạt Recall cao với latency thấp (~ms)**. Nhược: **tốn RAM** ($M$ lớn, `efConstruction` cao → index chậm & nặng RAM hơn). Chỉnh `efSearch` lúc query để cân bằng tốc độ ↔ Recall |
| **IVF (Inverted File)** | Gom cụm K-Means thành `nlist` cụm; khi tìm chỉ quét `nprobe` cụm gần nhất | Tiết kiệm RAM hơn HNSW, dễ kết hợp nén vector |
| **PQ / SQ (Product / Scalar Quantization)** | Nén vector `float32` (4 byte/chiều) → `int8` (1 byte, giảm ~4× phần vector thô) hoặc mã codebook PQ (có thể giảm 8–32× tùy cấu hình sub-vectors) | Giảm mạnh RAM nhưng có sai số lượng tử hóa; thường kết hợp *oversampling + rescore* bằng vector gốc `float32` |

### So sánh nhanh các Vector Database thực tế

| Công cụ | Điểm mạnh | Khi nào nên chọn |
|---|---|---|
| **PostgreSQL + `pgvector`** | Dùng chung DB quan hệ có sẵn, hỗ trợ **ACID, JOIN, filter quyền RBAC chuẩn**, không phải vận hành thêm hệ lưu trữ riêng | **Lựa chọn khởi đầu rất thực dụng** cho các dự án quy mô nhỏ đến vừa (vài trăm nghìn – vài triệu vector, tùy RAM & QPS) |
| **Qdrant** | Viết bằng Rust, **metadata filtering tốt**, hỗ trợ sẵn **sparse + dense**, quantization, self-host gọn | Cần hiệu năng cao, hybrid search gốc, multi-tenant |
| **Elasticsearch / OpenSearch** | Mạnh về **BM25 / full-text**, đồng thời hỗ trợ kNN vector | Hệ thống đã vận hành sẵn cụm ELK / OpenSearch |
| **Milvus** | Mở rộng phân tán hàng trăm triệu–tỷ vector | Quy mô doanh nghiệp cực lớn |
| **Pinecone / Weaviate** | Managed cloud ít phải vận hành (serverless) | Đội nhỏ muốn zero-ops, không ngại chi phí cloud |
| **Chroma / FAISS** | Siêu nhẹ, nhúng trực tiếp trong Python | Prototype, nghiên cứu, test local |

---

## 5. Toán học, Ví dụ tính tay, Pseudocode & Triển khai Hybrid Search (BM25 + Dense + RRF)

### 5.1. Công thức toán học & Giải thích ký hiệu

1. **Tương đương thứ tự giữa Cosine, Dot Product và khoảng cách Euclid ($L_2$) trên vector đơn vị:**
   Khi các vector đã chuẩn hóa $\lVert \mathbf{u} \rVert_2 = \lVert \mathbf{v} \rVert_2 = 1$:
   $$\lVert \mathbf{u} - \mathbf{v} \rVert_2^2 = \lVert \mathbf{u} \rVert_2^2 + \lVert \mathbf{v} \rVert_2^2 - 2\mathbf{u}^\top \mathbf{v} = 2 - 2\cos(\mathbf{u}, \mathbf{v})$$
   Do hàm $g(c) = 2 - 2c$ nghịch biến nghiêm ngặt, cực tiểu hóa $\lVert \mathbf{u} - \mathbf{v} \rVert_2$ cho **cùng thứ tự xếp hạng** với cực đại hóa $\mathbf{u}^\top \mathbf{v}$ hay $\cos(\mathbf{u}, \mathbf{v})$ (nhưng tích vô hướng $\mathbf{u}^\top \mathbf{v}$ tốn ít phép toán nhất!).
2. **Okapi BM25 (Robertson & Zaragoza, 2009):** Với truy vấn $Q = \{q_1, \dots, q_m\}$ trên kho $N$ tài liệu có độ dài trung bình $\text{avgdl}$:
   $$\text{BM25}(D, Q) = \sum_{q \in Q} \text{IDF}(q) \cdot \frac{f(q, D)\cdot (k_1 + 1)}{f(q, D) + k_1 \cdot \left(1 - b + b \cdot \dfrac{\lvert D \rvert}{\text{avgdl}}\right)}, \qquad \text{IDF}(q) = \ln\!\left(\frac{N - \text{df}(q) + 0.5}{\text{df}(q) + 0.5} + 1\right)$$
   - $f(q, D)$: số lần từ $q$ xuất hiện trong $D$; $\text{df}(q)$: số tài liệu chứa $q$.
   - $k_1 \in [1.2, 2.0]$ điều khiển **độ bão hòa tần suất** (khi $f \to \infty$, thừa số TF bị chặn trên bởi $k_1 + 1$, không tăng tuyến tính vô hạn như TF–IDF cổ điển!).
   - $b \in [0, 1]$ (thường $0.75$) điều khiển mức **phạt tài liệu dài** ($\lvert D \rvert > \text{avgdl}$).
3. **Reciprocal Rank Fusion (RRF — Cormack et al., SIGIR 2009):** Hợp nhất $R$ danh sách xếp hạng:
   $$\text{RRF}(d) = \sum_{r=1}^{R} \frac{w_r}{k + \text{rank}_r(d)}, \qquad k = 60\ (\text{hằng số làm mượt phổ biến})$$
   *(Nếu tài liệu $d$ không xuất hiện trong danh sách $r$, hạng đóng góp của danh sách $r$ bằng $0$.)*

### 5.2. Ví dụ tính tay từng bước (BM25 + RRF)

Cho kho $N = 3$ tài liệu:
- $D_0$: `"lỗi err-404 api"` ($\lvert D_0 \rvert = 3$)
- $D_1$: `"lỗi mạng lỗi kết nối api chậm"` ($\lvert D_1 \rvert = 7$)
- $D_2$: `"hướng dẫn đổi mật khẩu"` ($\lvert D_2 \rvert = 5$)
$\Rightarrow \text{avgdl} = \frac{3 + 7 + 5}{3} = 5.0$. Chọn $k_1 = 1.5, b = 0.75$. Xét truy vấn $Q = \text{"lỗi err-404"}$:
1. **Tính IDF:**
   - Từ `"lỗi"` xuất hiện ở $D_0, D_1 \Rightarrow \text{df} = 2$: $\text{IDF}(\text{"lỗi"}) = \ln\!\left(\frac{3 - 2 + 0.5}{2 + 0.5} + 1\right) = \ln(1.6) \approx 0.4700$.
   - Từ `"err-404"` chỉ có ở $D_0 \Rightarrow \text{df} = 1$: $\text{IDF}(\text{"err-404"}) = \ln\!\left(\frac{3 - 1 + 0.5}{1 + 0.5} + 1\right) = \ln(2.6667) \approx 0.9808$ *(cao hơn gấp đôi từ phổ biến `"lỗi"`!)*.
2. **Tính điểm BM25:**
   - Với $D_0$ ($\lvert D_0 \rvert = 3$): hệ số mẫu $K_0 = 1.5 \times (1 - 0.75 + 0.75 \times \frac{3}{5}) = 1.5 \times 0.70 = 1.05$.
     - Đóng góp `"lỗi"` ($f=1$): $0.4700 \times \frac{1 \times 2.5}{1 + 1.05} \approx 0.5732$.
     - Đóng góp `"err-404"` ($f=1$): $0.9808 \times \frac{1 \times 2.5}{1 + 1.05} \approx 1.1961$.
     - Tổng $\text{BM25}(D_0, Q) \approx \mathbf{1.7693}$.
   - Với $D_1$ ($\lvert D_1 \rvert = 7$, chỉ có `"lỗi"` với $f=2$): $K_1 = 1.5 \times (0.25 + 0.75 \times \frac{7}{5}) = 1.95 \Rightarrow \text{BM25}(D_1, Q) = 0.4700 \times \frac{2 \times 2.5}{2 + 1.95} \approx \mathbf{0.5949}$ *(dù lặp từ `"lỗi"` 2 lần, $D_1$ vẫn thấp hơn hẳn $D_0$ nhờ IDF của mã hiếm `"err-404"` và chuẩn hóa độ dài!)*.
3. **Hợp nhất RRF ($k = 60, w_1 = w_2 = 1$):** Giả sử bảng hạng BM25 là $[D_0, D_1]$ và Dense là $[D_1, D_2, D_0]$ (Dense xếp $D_0$ tận hạng 3):
   - $\text{RRF}(D_0) = \frac{1}{60 + 1} + \frac{1}{60 + 3} = \frac{1}{61} + \frac{1}{63} \approx 0.01639 + 0.01587 = \mathbf{0.03227}$.
   - $\text{RRF}(D_1) = \frac{1}{60 + 2} + \frac{1}{60 + 1} = \frac{1}{62} + \frac{1}{61} \approx 0.01613 + 0.01639 = \mathbf{0.03252}$.
   - $\text{RRF}(D_2) = 0 + \frac{1}{60 + 2} \approx \mathbf{0.01613}$.
   → Cả $D_1$ và $D_0$ đều được kéo lên Top 2 để đưa vào tầng Cross-Encoder Reranker chấm chính xác!

### 5.3. Pseudocode Hybrid Search

```text
ALGORITHM HybridSearchRRF(query, index_bm25, index_dense, k_cand=30, k_rrf=60):
  bm25_top  <- index_bm25.TopK(query, k_cand)      // danh sách doc_id theo điểm BM25 giảm dần
  q_vec     <- NormalizeL2(EmbedQuery(query))
  dense_top <- index_dense.ANN_TopK(q_vec, k_cand) // danh sách doc_id từ HNSW / IVF
  rrf_score <- EmptyMap(default=0.0)
  FOR rlist IN [bm25_top, dense_top]:
    FOR rank = 1 TO len(rlist):
      doc_id <- rlist[rank]
      rrf_score[doc_id] <- rrf_score[doc_id] + 1.0 / (k_rrf + rank)
  RETURN SortByValueDescending(rrf_score)
```

### 5.4. Code mẫu Python: Hybrid Search (BM25 + Dense + RRF) hoàn chỉnh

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

> **Tại sao RRF rất được ưa chuộng?** Vì điểm BM25 không bị chặn trên (`[0, ∞)`) còn điểm Cosine nằm trong `[-1, 1]` — cộng trực tiếp hai điểm thô mà không hiệu chỉnh phân phối sẽ làm điểm BM25 lấn át Cosine! RRF chỉ dựa vào **thứ hạng (`rank`)**, nên không nhạy với sự khác biệt thang đo (đổi lại nó bỏ qua độ lớn khoảng cách điểm giữa hạng 1 và hạng 2).

---

### Giải thích chi tiết từng hàm trong code Hybrid Search

| Lớp / Hàm | Đầu vào → Đầu ra | Tác dụng & Vì sao cần? |
|---|---|---|
| `SimpleBM25._tokenize(text)` | Chuỗi text → `list[str]` | Tách từ hỗ trợ Unicode tiếng Việt và giữ nguyên dấu gạch ngang để không làm vỡ mã lỗi kiểu `ERR-4019`. |
| `SimpleBM25.__init__(docs, k1, b)` | Kho tài liệu → bảng `tf`, `idf`, `avgdl` | Tiền tính toán tần suất từ trong từng doc (`tf`), độ dài trung bình tài liệu (`avgdl`) và trọng số từ hiếm (`idf` — từ càng hiếm điểm càng cao). |
| `SimpleBM25.search(query, top_k)` | Câu truy vấn → top `k` `(doc_idx, score)` | Chấm điểm Okapi BM25 có **bão hòa tần suất** (`k1`) và **chuẩn hóa độ dài tài liệu** (`b`) để tài liệu dài không thắng oan. |
| `reciprocal_rank_fusion(ranked_lists, k, weights)` | Nhiều danh sách xếp hạng ID → bảng xếp hạng gộp | Cộng điểm `w / (k + rank)` theo **thứ hạng** thay vì điểm thô → gộp công bằng giữa BM25 `[0, ∞)` và Cosine `[-1, 1]` mà không cần chuẩn hóa thang đo. Hằng số `k=60` làm mượt sự chênh lệch giữa hạng 1 và hạng 2. |

### 5.5. Đối chiếu bản tự cài (`SimpleBM25`) vs Thư viện & Hệ cơ sở dữ liệu chuyên dụng

| Tiêu chí | `SimpleBM25` (Python thuần ở trên) | `rank_bm25` / `bm25s` (Python/NumPy/Scipy) | `PostgreSQL FTS` / `Qdrant Sparse` / `Elasticsearch` |
|---|---|---|---|
| Cấu trúc lưu trữ | Mảng `Counter` từng tài liệu → quét tuyến tính $O(N \cdot \lvert Q \rvert)$ mỗi truy vấn | Ma trận thưa CSR / mảng phẳng (`bm25s` tiền tính điểm vào sparse matrix) | **Inverted Index** trên đĩa + nén posting list + thuật toán cắt tỉa **WAND / Block-Max WAND** (chỉ thăm các tài liệu chứa từ truy vấn, dưới vài ms trên hàng chục triệu doc!) |
| Xử lý ngôn ngữ | Regex tách từ cơ bản `[\w\-]+` | Cần tự cắm tokenizer ngoài | Tích hợp analyzer, stemming, stopword filter, từ đồng nghĩa (tiếng Việt có thể kết hợp tách từ hoặc n-gram) |
| Phù hợp khi | Học thuật, unit test, kho rất nhỏ (< 5.000 chunk trong RAM) | Prototype / benchmark offline cỡ 10k–500k chunk | Dịch vụ production đa người dùng, cần persistence, ACID/filter ACL và cập nhật theo thời gian thực |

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

## 9. Đánh giá năng lực & Tài liệu tham khảo gốc

- 📝 **Bài tập tự luyện (Tính tay + Code + Phân tích lỗi):** [exercises/exercises.md](exercises/exercises.md)
- ✅ **Lời giải chi tiết & Giải thích đáp án nhiễu:** [solutions/solutions.md](solutions/solutions.md)
- 📚 **Danh mục bài báo gốc & Tài liệu chính thống:** [references.md](references.md)

---
⬅️ [Bài 2 – LLM Foundations & Prompt Engineering](../02-llm-foundations-and-prompting/README.md) · ➡️ [Bài 4 – RAG Production End-to-End](../04-rag-production-end-to-end/README.md)
