# Bài 02. Xây dựng RAG Không Framework & Đánh giá (`Grounding`, `Faithfulness`, `Recall@k`)

> **Một câu tóm tắt cốt lõi:** Xây dựng một hệ thống **RAG (*Retrieval-Augmented Generation*)** hoàn chỉnh thực ra chỉ cần 50 dòng Python sạch sẽ (cắt đoạn → lọc phân quyền **ACL** → truy xuất → ghép prompt trích dẫn `[chunk_id]` → sinh trả lời); giá trị lớn nhất của kỹ sư nằm ở **bộ kiểm thử tách bạch 2 tầng**: tầng Truy xuất (`Recall@k`, `MRR`) và tầng Sinh câu trả lời (`Grounding / Faithfulness` chống ảo giác!).

- **Mục tiêu học tập (Learning Objectives):**
  - Tự xây **RAG Pipeline đầy đủ không dùng framework** gồm: `chunk_text_with_overlap`, **lọc quyền truy cập `allowed_roles` TRƯỚC KHI trả ngữ cảnh**, tạo prompt bắt buộc trích dẫn và cơ chế **từ chối trả lời (*Refusal*)** khi không tìm thấy bằng chứng!
  - Tự cài đặt kiểm chứng thước đo **`Recall@k`**, **`MRR`** (xử lý chính xác trường hợp câu hỏi không có tài liệu đích!).
- **Kiến thức tiên quyết (Prerequisites):** [Bài 01 – Hybrid Search](01-semantic-search-bm25-rrf-and-hnsw-from-scratch.md), [Module 03 – Bài 06 (Ranking Metrics)](../../03-advanced-machine-learning/lessons/06-model-evaluation-data-leakage-bias-variance-and-hyperparameter-tuning.md).
- **Thời lượng tự học ước tính:** ~75 phút.

---

## 1. Triển khai Từ Đầu: Framework-Free RAG + ACL Filtering + Eval Metrics

```python
from __future__ import annotations
from dataclasses import dataclass
import math
import re


@dataclass
class Chunk:
    chunk_id: str
    doc_id: str
    role_required: str
    text: str


def chunk_text_with_overlap(text: str, max_words: int = 80, overlap_words: int = 20) -> list[str]:
    if overlap_words >= max_words:
        raise ValueError("overlap_words phải nhỏ hơn max_words")
    words = text.split()
    if not words:
        return []
    chunks: list[str] = []
    step = max_words - overlap_words
    for start in range(0, len(words), step):
        part = words[start : start + max_words]
        chunks.append(" ".join(part))
        if start + max_words >= len(words):
            break
    return chunks


def retrieve_with_acl(
    chunks: list[Chunk], query: str, user_roles: set[str], top_k: int = 2
) -> list[Chunk]:
    """Lọc phân quyền ACL TRƯỚC khi xếp hạng (chống rò rỉ dữ liệu mật giữa các phòng ban!)."""
    q_words = set(re.findall(r"\w+", query.lower()))
    scored: list[tuple[int, Chunk]] = []
    for ch in chunks:
        if ch.role_required not in user_roles:
            continue
        c_words = set(re.findall(r"\w+", ch.text.lower()))
        overlap = len(q_words & c_words)
        if overlap > 0:
            scored.append((overlap, ch))
    scored.sort(key=lambda x: x[0], reverse=True)
    return [c for _, c in scored[:top_k]]


def build_grounded_prompt(query: str, retrieved: list[Chunk]) -> str:
    if not retrieved:
        return "REFUSAL: Không tìm thấy tài liệu phù hợp hoặc bạn không có quyền truy cập."
    ctx_lines = [f"[{c.chunk_id}] {c.text}" for c in retrieved]
    context_block = "\n".join(ctx_lines)
    return (
        "Chỉ trả lời dựa trên CÁC ĐOẠN TRÍCH dẫn bên dưới. Mọi khẳng định phải ghi [chunk_id].\n"
        "Nếu thông tin không đủ, hãy nói rõ 'Không đủ dữ liệu'.\n\n"
        f"{context_block}\n\nCâu hỏi: {query}"
    )


def eval_retrieval_metrics(
    cases: list[tuple[list[str], set[str]]], k: int = 3
) -> dict[str, float]:
    """Đánh giá Recall@k và MRR trên RIÊNG các câu hỏi có tài liệu đích (không chia cho câu từ chối!)."""
    retrieval_cases = [(pred, gold) for pred, gold in cases if len(gold) > 0]
    if not retrieval_cases:
        return {"recall_at_k": 0.0, "mrr": 0.0, "counted": 0.0}
    recalls, rrs = [], []
    for pred, gold in retrieval_cases:
        top = pred[:k]
        recalls.append(len(set(top) & gold) / len(gold))
        rr = 0.0
        for rank_idx, cid in enumerate(top, start=1):
            if cid in gold:
                rr = 1.0 / rank_idx
                break
        rrs.append(rr)
    return {
        "recall_at_k": sum(recalls) / len(recalls),
        "mrr": sum(rrs) / len(rrs),
        "counted": float(len(retrieval_cases)),
    }


if __name__ == "__main__":
    # 1. Kiểm chứng chunking với overlap bảo toàn câu giáp ranh
    sample = " ".join(f"w{i}" for i in range(100))
    chs = chunk_text_with_overlap(sample, max_words=40, overlap_words=10)
    assert len(chs) == 3 and chs[0].split()[-10:] == chs[1].split()[:10]

    # 2. Kiểm chứng lọc ACL ngăn nhân viên thường đọc tài liệu lương mật của HR!
    kb = [
        Chunk("c1", "d1", "employee", "chinh sach nghi phep 12 ngay moi nam"),
        Chunk("c2", "d2", "hr_admin", "bang luong mat cua giam doc va chinh sach thuong"),
    ]
    res_emp = retrieve_with_acl(kb, "chinh sach luong mat", user_roles={"employee"})
    assert all(c.chunk_id != "c2" for c in res_emp)
    prompt = build_grounded_prompt("chinh sach nghi phep", res_emp)
    assert "[c1]" in prompt

    # 3. Kiểm chứng Recall@k & MRR không bị kéo tụt bởi câu hỏi từ chối (gold rỗng)
    metrics = eval_retrieval_metrics([(["c1", "c2"], {"c1"}), (["c3", "c1"], {"c1"}), (["c9"], set())], k=3)
    assert metrics["counted"] == 2.0 and math.isclose(metrics["recall_at_k"], 1.0) and math.isclose(metrics["mrr"], 0.75)
    print("Lesson 02 Framework-Free RAG & Eval verified!", metrics)
```

- **Đọc tiếp chuyên sâu:** Kiến trúc Production đầy đủ (**Ingestion, Parsing bảng PDF, Citations verifier, Hybrid Okapi BM25**) xem tại [Chuyên đề Phase 04](../../phases/04-rag-production-end-to-end/README.md).

---
⬅️ [Bài 01 – Hybrid Search & pgvector](01-semantic-search-bm25-rrf-and-hnsw-from-scratch.md) · 📘 [Tiếp tục Deep-Dive tại Phase 04](../../phases/04-rag-production-end-to-end/README.md)
