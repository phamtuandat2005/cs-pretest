# Bài 03. Kiến trúc RAG Hiện đại (`HyDE`, `CAG`, `REFRAG`), 5 Chiến lược Chunking & Context Engineering

> **Một câu tóm tắt cốt lõi:** RAG cơ bản (*Naive RAG*) chỉ giải quyết tốt bài toán tra cứu đơn giản; các hệ thống hiện đại cần **chọn đúng chiến lược Chunking**, biết khi nào kết hợp **`HyDE`**, **`CAG`** (*Cache-Augmented Generation*), **`REFRAG`**, hay **Fine-tuning**, và coi **Context Engineering (6 lớp ngữ cảnh)** là kiến trúc lõi thay vì một chuỗi prompt rời rạc!

- **Mục tiêu học tập (Learning Objectives):**
  - Phân biệt **5 chiến lược Chunking** (*Fixed-Size + Overlap, Recursive, Document Structure, Semantic, LLM-based*) và chọn đúng theo loại tài liệu & ngân sách.
  - So sánh **8 kiến trúc RAG**, nắm rõ bản chất và tự cài đặt mô phỏng **`HyDE`**, **`CAG`**, và **`REFRAG`** (nén chunk thành vector rồi mở rộng chọn lọc!).
  - Vận dụng khung quyết định **Prompting vs RAG vs LoRA vs Full Fine-tuning**.
  - Thiết kế **6 lớp ngữ cảnh (*Context Engineering*)** cho AI Agent và phân biệt *Manual RAG Pipeline* với *Agentic Context Engineering*.
- **Kiến thức tiên quyết (Prerequisites):** [Bài 01 – BM25 + RRF & pgvector](01-semantic-search-bm25-rrf-and-hnsw-from-scratch.md), [Bài 02 – RAG Không Framework](02-rag-without-frameworks-and-evaluation.md).
- **Thời lượng tự học ước tính:** ~85 phút.
- **Nguồn tham khảo bổ sung:** Biên soạn mở rộng từ *AI Engineering (2025 Edition)* — Akshay Pachaar & Avi Chawla (*Daily Dose of Data Science*, tr. 118–172).

---

## 1. Năm Chiến lược Chia đoạn (*Chunking*) trong RAG

![5 Chiến lược Chia đoạn Văn bản (Chunking) trong RAG](../../../images/ai_gb_03_five_chunking_strategies.png)

- **Lời khuyên thực hành:** Đừng nhảy ngay sang LLM-based Chunking tốn tiền! Hãy bắt đầu với **`Recursive Splitting`** kết hợp **`Document Structure`** (tôn trọng tiêu đề Markdown/PDF + giữ kèm metadata đường dẫn mục `[Chương > Mục]`), sau đó đo `Recall@5` trên bộ Golden Set; chỉ nâng cấp lên *Semantic* hoặc *Parent–Child* khi có số liệu chứng minh ranh giới đoạn làm mất ngữ cảnh!

---

## 2. Bốn Kiến trúc Hiện đại: `RAG` · `HyDE` · `CAG` · `REFRAG`

![So sánh 8 Kiến trúc RAG hiện đại](../../../images/ai_gb_02_rag_architectures.png)

### Tóm tắt 8 kiến trúc RAG phổ biến
1. **Naive RAG:** Embed câu hỏi → Vector DB Top-K → LLM trả lời.
2. **Multimodal RAG:** Truy xuất chéo giữa văn bản, bảng, biểu đồ và hình ảnh.
3. **HyDE (*Hypothetical Document Embeddings*):** Nhờ LLM viết trước 1 "đoạn trả lời giả" rồi embed đoạn giả đó để tìm tài liệu thật (vì câu trả lời giống *văn phong tài liệu* hơn là câu hỏi ngắn!). *Cảnh báo:* tốn thêm 1 lượt gọi LLM và có thể bị lệch nếu câu hỏi chứa mã riêng hiếm mà LLM không biết!
4. **Hybrid RAG:** Kết hợp Dense Vector + Sparse **Okapi BM25** bằng **RRF** + Cross-Encoder Rerank.
5. **Corrective / Self-RAG:** Tự kiểm tra độ liên quan của tài liệu truy xuất; nếu điểm thấp thì viết lại truy vấn hoặc chuyển sang tìm kiếm web.
6. **Adaptive RAG:** Bộ phân loại định tuyến câu dễ đi thẳng LLM, câu tra cứu đi RAG 1 bước, câu đa bước đi Agentic RAG.
7. **GraphRAG:** Xây đồ thị tri thức (thực thể + quan hệ) để trả lời câu hỏi tổng hợp toàn cục (*"Chủ đề chính xuyên suốt 200 hợp đồng này là gì?"* — thứ Top-K RAG thường bó tay!).
8. **Agentic RAG:** Agent tự lên kế hoạch, gọi nhiều lượt truy xuất, tự đọc lại và tổng hợp.

### Khi nào chọn `Prompting` vs `CAG` vs `RAG` vs `LoRA / Full Fine-tuning`?

| Tiêu chí | **Prompting / `CAG` (KV Cache)** | **RAG / Hybrid RAG** | **LoRA / Full Fine-tuning** |
|---|---|---|---|
| **Dữ liệu cập nhật liên tục (giờ/ngày)** | Kém nếu KB lớn | **Xuất sắc (cập nhật/xóa tức thì)** | Rất kém (phải train lại!) |
| **Cần trích dẫn `[doc_id]` & phân quyền ACL** | Hạn chế | **Xuất sắc** | Không hỗ trợ gốc |
| **Đổi phong cách, định dạng hoặc kỹ năng suy luận** | Trung bình (few-shot) | Kém | **Xuất sắc** |
| **KB tĩnh, nhỏ gọn (`< ~30K tokens`) lặp lại nhiều** | **`CAG` cực nhanh & rẻ (0 bước Retrieval!)** | Tốt nhưng tốn bước tìm lặp | Không cần thiết |

---

## 3. Context Engineering: 6 Lớp Ngữ cảnh cho AI Agent

Một mô hình nhỏ với ngữ cảnh sạch, đầy đủ thường giải quyết công việc tốt hơn một mô hình rất mạnh bị nhồi nhét ngữ cảnh nhiễu hoặc thiếu!

![Context Engineering: 6 Lớp Ngữ cảnh của một AI Agent](../../../images/ai_gb_04_context_six_types.png)

- **Manual RAG Pipeline vs Agentic Context Engineering:** Pipeline thủ công luôn chạy cứng đúng 1 truy vấn vector duy nhất; ngược lại *Agentic Context Engineering* chủ động chọn nguồn (Documents, Memory, SQL/API, Web), nén phần thông tin cũ dài dòng, và sắp xếp lại 6 lớp trên trong ngân sách *token budget*!

---

## 4. Triển khai Từ Đầu: Mô phỏng `Semantic Chunking` & So sánh Token `RAG` vs `REFRAG`

```python
from __future__ import annotations
import numpy as np


def cosine_sim(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.dot(a, b) / max(float(np.linalg.norm(a) * np.linalg.norm(b)), 1e-12))


def semantic_chunk_sentences(
    sentences: list[str], embeddings: np.ndarray, sim_threshold: float = 0.70
) -> list[list[str]]:
    """Tách đoạn theo ngữ nghĩa: khi Cosine Similarity giữa câu kế và trung bình chunk tụt < threshold → mở chunk mới!"""
    assert len(sentences) == len(embeddings) and len(sentences) > 0
    chunks: list[list[str]] = [[sentences[0]]]
    cur_vecs: list[np.ndarray] = [embeddings[0]]

    for sent, vec in zip(sentences[1:], embeddings[1:]):
        centroid = np.mean(cur_vecs, axis=0)
        if cosine_sim(centroid, vec) >= sim_threshold:
            chunks[-1].append(sent)
            cur_vecs.append(vec)
        else:
            chunks.append([sent])
            cur_vecs = [vec]
    return chunks


def refrag_token_budget_saving(
    num_chunks: int, tokens_per_chunk: int, expand_top_k: int
) -> dict[str, float]:
    """Ước lượng tiết kiệm token prefill của REFRAG (chỉ giải nén top-k chunk, phần còn lại nén 1 vector/chunk!)."""
    standard_rag_tokens = num_chunks * tokens_per_chunk
    refrag_tokens = expand_top_k * tokens_per_chunk + (num_chunks - expand_top_k) * 1
    saving_pct = (1.0 - refrag_tokens / max(standard_rag_tokens, 1)) * 100.0
    return {
        "standard_tokens": float(standard_rag_tokens),
        "refrag_tokens": float(refrag_tokens),
        "saving_pct": round(saving_pct, 2),
    }


if __name__ == "__main__":
    # 1. Kiểm chứng Semantic Chunking tách đúng ranh giới 2 chủ đề (tài chính vs nấu ăn)
    sents = [
        "Lai suat tiet kiem ngan hang tang.",
        "Chi phi vay von doanh nghiep cung tang theo.",
        "Hom nay troi mua nen nau pho bo.",
        "Nuoc dung pho can ninh xuong bo 6 tieng.",
    ]
    embs = np.array([
        [0.95, 0.05, 0.0],
        [0.92, 0.08, 0.0],
        [0.02, 0.05, 0.99],
        [0.01, 0.09, 0.98],
    ])
    groups = semantic_chunk_sentences(sents, embs, sim_threshold=0.75)
    assert len(groups) == 2 and len(groups[0]) == 2 and len(groups[1]) == 2

    # 2. Kiểm chứng tiết kiệm token REFRAG trên 20 chunk × 256 token (chỉ giải nén top-4 chunk liên quan nhất)
    savings = refrag_token_budget_saving(num_chunks=20, tokens_per_chunk=256, expand_top_k=4)
    assert savings["saving_pct"] > 79.0
    print("Lesson 03 Semantic Chunking & REFRAG verified! Groups=", len(groups), "| Savings=", savings)
```

---
⬅️ [Bài 02 – RAG Không Framework & Đánh giá](02-rag-without-frameworks-and-evaluation.md) · 📘 [Chuyên sâu RAG Production tại Phase 04](../../phases/04-rag-production-end-to-end/README.md)
