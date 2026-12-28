# Lời giải chi tiết — Bài 7: Evaluation, Observability & Guardrails

⬅️ [Đề bài tập](../exercises/exercises.md) · 📖 [Quay lại Bài 7](../README.md) · 📚 [Tài liệu tham khảo](../references.md)

---

### Lời giải Bài 7.1 — Tính tay `NDCG@4` & Khử Position Bias

1. **Tính `NDCG@4` cho thứ tự trả về $[d_2, d_4, d_1, d_3]$ có mức liên quan $[2, 0, 3, 1]$:**
   - Các mẫu số $\log_2(i+1)$ với $i = 1, 2, 3, 4$: $\log_2 2 = 1.0000$, $\log_2 3 \approx 1.5850$, $\log_2 4 = 2.0000$, $\log_2 5 \approx 2.3219$.
   - Các tử số $2^{rel} - 1$: với $rel = 3 \Rightarrow 7$; $rel = 2 \Rightarrow 3$; $rel = 1 \Rightarrow 1$; $rel = 0 \Rightarrow 0$.
   - $\text{DCG}@4 = \frac{3}{1} + \frac{0}{1.5850} + \frac{7}{2} + \frac{1}{2.3219} = 3 + 0 + 3.5 + 0.4307 = \mathbf{6.9307}$.
   - Thứ tự lý tưởng $[d_1, d_2, d_3, d_4]$ có $rel = [3, 2, 1, 0]$:
     $$\text{IDCG}@4 = \frac{7}{1} + \frac{3}{1.5850} + \frac{1}{2} + \frac{0}{2.3219} \approx 7 + 1.8928 + 0.5 + 0 = \mathbf{9.3928}$$
   - $\Rightarrow \text{NDCG}@4 = \frac{6.9307}{9.3928} \approx \mathbf{0.7379}$.

2. **Quy trình Position-Swapped Pairwise Evaluation:**
   - Lượt 1: Đưa `Slot_1 = A, Slot_2 = B` cho Judge chấm (ở `temperature = 0`).
   - Lượt 2: Đảo vị trí `Slot_1 = B, Slot_2 = A` trong một request độc lập.
   - Quy tắc hợp nhất tất định:
     - **A thắng** chỉ khi Lượt 1 chọn `Slot_1 (A)` **VÀ** Lượt 2 chọn `Slot_2 (A)`.
     - **B thắng** chỉ khi Lượt 1 chọn `Slot_2 (B)` **VÀ** Lượt 2 chọn `Slot_1 (B)`.
     - Nếu cả hai lượt đều chọn `Slot_1` (hoặc đều chọn `Slot_2`), ca đó bị thiên lệch vị trí → gán **`Tie / Inconsistent`** (không tính thắng cho bên nào, hoặc đẩy sang người chấm tay).

---

### Lời giải Bài 7.2 — `ndcg_at_k` (chống gian lận trùng ID) và `cohens_kappa_binary`

```python
from __future__ import annotations
import math


def ndcg_at_k(retrieved_ids: list[str], relevance_map: dict[str, int], k: int = 5) -> float:
    if k < 1:
        raise ValueError("k phải >= 1")
    if any(v < 0 for v in relevance_map.values()):
        raise ValueError("Điểm liên quan phải >= 0")

    # Khử trùng giữ nguyên vị trí xuất hiện đầu tiên để ngăn trả lặp 1 doc điểm cao làm NDCG > 1.0!
    dedup_retrieved: list[str] = list(dict.fromkeys(retrieved_ids))[:k]

    dcg = 0.0
    for rank, doc_id in enumerate(dedup_retrieved, start=1):
        rel = relevance_map.get(doc_id, 0)
        if rel > 0:
            dcg += (2 ** rel - 1) / math.log2(rank + 1)

    ideal_rels = sorted((v for v in relevance_map.values() if v > 0), reverse=True)[:k]
    if not ideal_rels:
        return 0.0
    idcg = sum((2 ** rel - 1) / math.log2(rank + 1) for rank, rel in enumerate(ideal_rels, start=1))
    return dcg / idcg


def cohens_kappa_binary(human_labels: list[int], judge_labels: list[int]) -> float:
    n = len(human_labels)
    if n == 0 or n != len(judge_labels):
        raise ValueError("Hai danh sách nhãn phải khác rỗng và cùng độ dài")
    if any(x not in (0, 1) for x in human_labels) or any(y not in (0, 1) for y in judge_labels):
        raise ValueError("Nhãn chỉ được nhận giá trị nhị phân 0 hoặc 1")

    agree = sum(1 for h, j in zip(human_labels, judge_labels) if h == j)
    p_o = agree / n
    p_h1 = sum(human_labels) / n
    p_j1 = sum(judge_labels) / n
    p_e = p_h1 * p_j1 + (1.0 - p_h1) * (1.0 - p_j1)

    if abs(1.0 - p_e) < 1e-12:
        return 1.0 if abs(1.0 - p_o) < 1e-12 else 0.0
    return (p_o - p_e) / (1.0 - p_e)


if __name__ == "__main__":
    rel_map = {"d1": 3, "d2": 2, "d3": 1, "d4": 0}
    assert round(ndcg_at_k(["d2", "d4", "d1", "d3"], rel_map, k=4), 4) == 0.7379
    # Kiểm chứng chống ăn gian lặp ["d1", "d1", "d1", "d1"]: không bao giờ vượt 1.0
    assert ndcg_at_k(["d1", "d1", "d1", "d1"], rel_map, k=4) <= 1.0

    # Kiểm chứng ví dụ 50 mẫu ở mục 3.1 Bài 7: 41 (1,1), 4 (0,0), 2 (1,0), 3 (0,1)
    h = [1] * 41 + [0] * 4 + [1] * 2 + [0] * 3
    j = [1] * 41 + [0] * 4 + [0] * 2 + [1] * 3
    assert round(cohens_kappa_binary(h, j), 4) == 0.5583
```

---

### Lời giải Bài 7.3 — Trắc nghiệm lỗ hổng Improper Output Handling (XSS qua LLM)

- **Đáp án đúng: B.**
- **Giải thích bản chất:** Đầu ra của LLM không bao giờ được hưởng đặc quyền tin cậy cao hơn đầu vào của người dùng. Gán trực tiếp `innerHTML` cho phép bất kỳ payload HTML/JS nào lọt qua LLM thực thi ngay trong origin của trang quản trị. Phòng thủ chiều sâu chuẩn gồm: (1) render mặc định dưới dạng plain text hoặc Markdown renderer đã tắt raw HTML + `DOMPurify`; (2) đặt cờ `HttpOnly` trên session cookie để JavaScript không đọc được `document.cookie`; (3) bật `Content-Security-Policy` chặn `connect-src` / inline script trái phép.
- **Phân tích các đáp án nhiễu sai:**
  - *A sai:* L2-normalization không liên quan gì đến việc trình duyệt thực thi mã JavaScript trong DOM.
  - *C sai:* Kẻ tấn công dễ dàng biến tấu hàng trăm vector XSS khác nhau (`<svg onload=...>`, `<a href="javascript:...">`), không thể chặn bảo mật web chỉ bằng lời dặn trong prompt.
  - *D sai:* HTTPS chỉ mã hóa đường truyền, không ngăn trình duyệt chạy mã JS nhúng trong chính trang HTML hợp lệ mà server trả về.

---

### Lời giải Bài 7.4 — Phân tích câu hỏi phỏng vấn chuyên sâu

1. **Faithful 100% nhưng Irrelevant 100%:**
   - *Ví dụ:* Người dùng hỏi *"Phí hủy gói Enterprise trước hạn là bao nhiêu?"*. Tầng retrieval lấy nhầm đoạn nói về *"Phí nâng cấp lên gói Enterprise là 2.000.000đ [1]"*. LLM trả lời trung thực tuyệt đối theo đúng đoạn đó: *"Theo tài liệu [1], phí nâng cấp lên gói Enterprise là 2.000.000đ."*
   - Câu trả lời này **không bịa đặt bất kỳ chữ nào ngoài context** (`Faithfulness = 1.0`) và ID `[1]` hoàn toàn có thật (`Citation Validity = 1.0`), nhưng **lạc đề hoàn toàn** so với câu hỏi *phí hủy trước hạn*!
   - Các chỉ số phát hiện được lỗi này là **Answer Relevance** (câu trả lời không giải quyết câu hỏi) và **Context Recall** (context lấy về không chứa thông tin đáp án cần thiết — lẽ ra trường hợp này mô hình phải từ chối trả lời do thiếu thông tin về phí hủy!).
2. **Vì sao phải che PII trước khi gửi sang hệ thống Tracing:**
   - Hệ thống Observability (Langfuse, LangSmith, Datadog, ClickHouse log) thường cho phép nhiều kỹ sư, QA và data analyst truy cập để debug, đồng thời lưu trữ dài hạn hàng tháng. Nếu không che số thẻ tín dụng, CCCD, SĐT, hồ sơ bệnh án hay Bearer token trước khi tạo Span, chính kho log debug sẽ trở thành **điểm tập trung dữ liệu nhạy cảm dễ bị rò rỉ nhất** và vi phạm các quy định bảo vệ dữ liệu cá nhân (GDPR / Nghị định 13/2023/NĐ-CP).
