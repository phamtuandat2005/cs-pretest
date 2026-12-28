# Lời giải chi tiết — Bài 4: RAG Production End-to-End

⬅️ [Đề bài tập](../exercises/exercises.md) · 📖 [Quay lại Bài 4](../README.md) · 📚 [Tài liệu tham khảo](../references.md)

---

### Lời giải Bài 4.1 — Tính tay Sliding Chunking & Lỗi Semantic Cache

1. **Tính các mảnh cho $L = 4{,}100$, $M = 1{,}000$, $O = 200$:**
   - Bước nhảy: $S = M - O = 1{,}000 - 200 = \mathbf{800}$.
   - Số mảnh: $K = 1 + \left\lceil \frac{4{,}100 - 1{,}000}{800} \right\rceil = 1 + \lceil 3.875 \rceil = 1 + 4 = \mathbf{5}$ mảnh:
     - Mảnh 0: `[0 : 1000]` (dài `1.000`)
     - Mảnh 1: `[800 : 1800]` (dài `1.000`)
     - Mảnh 2: `[1600 : 2600]` (dài `1.000`)
     - Mảnh 3: `[2400 : 3400]` (dài `1.000`)
     - Mảnh 4: `[3200 : 4100]` (dài `900`, chạm cuối chuỗi `4.100` nên dừng).
   - Tổng ký tự lưu trữ: $4 \times 1{,}000 + 900 = 4{,}900$ ký tự $\Rightarrow$ hệ số nở lưu trữ $= \frac{4{,}900}{4{,}100} \approx \mathbf{1.1951}$ (tăng `~19.5%` chi phí embed & lưu vector để đổi lấy việc không cắt đứt câu nằm ngang ranh giới `1000, 1800, 2600, 3400`).

2. **Hai lỗ hổng của Semantic Cache thiếu phân vùng quyền & phiên bản:**
   - *(a) Rò rỉ chéo quyền (Cross-role Data Leak):* Giám đốc HR hỏi *"Chính sách thưởng cổ phiếu cấp C-level năm nay?"* → câu trả lời mật được lưu vào cache. Năm phút sau, một thực tập sinh hỏi câu tương tự (`cosine = 0.96 >= 0.90`) → tầng cache trả thẳng câu trả lời của giám đốc mà **bỏ qua toàn bộ Pre-filter ACL của Vector DB**!
   - *(b) Dữ liệu thối (Stale Cache) & nhầm ý câu đối lập:* Khi tài liệu nguồn cập nhật/xóa, nếu cache key không gắn `doc_version` / `acl_fingerprint`, câu trả lời cũ vẫn tiếp tục được phục vụ. Ngoài ra ngưỡng `0.90` quá thấp rất dễ gộp nhầm hai câu trái nghĩa chỉ khác 1 từ (*"điều kiện **được** hoàn tiền"* vs *"điều kiện **không được** hoàn tiền"* thường có cosine `> 0.92`!).

---

### Lời giải Bài 4.2 — `DocumentSyncState` xử lý đủ Insert / Update (cả đổi ACL) / Delete

```python
from __future__ import annotations
import hashlib


class DocumentSyncState:
    def __init__(self) -> None:
        self._hashes: dict[str, str] = {}

    @staticmethod
    def _fingerprint(text: str, allowed_roles: set[str]) -> str:
        canonical_roles = ",".join(sorted(allowed_roles))
        raw = f"{len(text)}:{text}\0roles:{canonical_roles}"
        return hashlib.sha256(raw.encode("utf-8")).hexdigest()

    def sync_snapshot(self, current_docs: dict[str, tuple[str, set[str]]]) -> dict[str, list[str]]:
        inserted, updated, unchanged = [], [], []
        deleted = sorted(doc_id for doc_id in self._hashes if doc_id not in current_docs)
        for doc_id in deleted:
            del self._hashes[doc_id]

        for doc_id in sorted(current_docs):
            text, roles = current_docs[doc_id]
            fp = self._fingerprint(text, roles)
            if doc_id not in self._hashes:
                self._hashes[doc_id] = fp
                inserted.append(doc_id)
            elif self._hashes[doc_id] != fp:
                self._hashes[doc_id] = fp
                updated.append(doc_id)
            else:
                unchanged.append(doc_id)

        return {
            "inserted": inserted,
            "updated": updated,
            "unchanged": unchanged,
            "deleted": deleted,
        }


if __name__ == "__main__":
    syncer = DocumentSyncState()
    r1 = syncer.sync_snapshot({"d1": ("Policy v1", {"staff", "admin"}), "d2": ("Temp", {"staff"})})
    assert r1 == {"inserted": ["d1", "d2"], "updated": [], "unchanged": [], "deleted": []}

    # d1 giữ nguyên text nhưng thu hẹp quyền chỉ còn admin -> PHẢI là updated; d2 bị gỡ -> deleted!
    r2 = syncer.sync_snapshot({"d1": ("Policy v1", {"admin"})})
    assert r2 == {"inserted": [], "updated": ["d1"], "unchanged": [], "deleted": ["d2"]}
```

---

### Lời giải Bài 4.3 — Trắc nghiệm lỗi phân quyền bằng System Prompt

- **Đáp án đúng: B.**
- **Giải thích bản chất:** LLM không có ranh giới tách biệt vùng lệnh (*instruction plane*) và vùng dữ liệu (*data plane*) như bộ vi xử lý hay hệ quản trị CSDL. Mọi token đã nằm trong cửa sổ ngữ cảnh đều tham gia vào phép tính tích vô hướng $QK^\top$ của tất cả các token sinh ra phía sau. Đây là nguyên tắc nền tảng trong OWASP LLM Top 10 (`LLM01: Prompt Injection` & `LLM02: Sensitive Information Disclosure`): **Prompt không bao giờ là ranh giới bảo mật (security boundary)**!
- **Phân tích các đáp án nhiễu sai:**
  - *A sai:* `temperature = 0` chỉ chọn argmax của phân phối có điều kiện; nếu kẻ tấn công chèn prompt injection thành công thì xác suất cao nhất (`argmax`) chính là chuỗi làm lộ dữ liệu.
  - *C sai:* Không có GPU hay API nào thực thi kiểm soát quyền truy cập tất định từ văn bản tự nhiên trong System Prompt.
  - *D sai:* Cross-Encoder Reranker chỉ chấm độ liên quan ngữ nghĩa giữa câu hỏi và đoạn văn; nếu nhân viên hỏi thẳng *"Lương giám đốc là bao nhiêu?"*, đoạn bảng lương giám đốc thậm chí còn được Reranker chấm điểm **cao nhất**!

---

### Lời giải Bài 4.4 — Phân tích câu hỏi phỏng vấn chuyên sâu

1. **Vì sao nối thô cả lịch sử hội thoại làm hỏng vector truy vấn:**
   - Bi-Encoder nén toàn bộ chuỗi đầu vào thành một vector duy nhất qua phép gộp (mean pooling / `[CLS]`). Nếu nối cả 6 lượt chat trước (ví dụ lượt 1–2 đang bàn dài dòng về *bảo hiểm y tế*, lượt 2 cuối mới chuyển sang *nghỉ phép*, lượt 3 hỏi ngắn *"Còn thử việc thì sao?"*), vector trung bình sẽ bị kéo mạnh về chủ đề *bảo hiểm y tế* có nhiều token nhất (*topic dilution*), làm trượt tài liệu *nghỉ phép cho nhân viên thử việc*.
   - Bước **Standalone Query Rewriting** giải đại từ thay thế (*coreference resolution*) thành câu đơn gọn, sắc nét: *"Nhân viên thử việc có được hưởng chế độ nghỉ phép năm không?"*, đồng thời tạo ra các từ khóa chính xác cho cả nhánh **BM25**.
2. **Vì sao RAG top-$k$ thất bại về mặt toán học trên truy vấn tổng hợp toàn cục (`SUM/COUNT/AVG`):**
   - RAG là cơ chế **lấy mẫu cục bộ có kích thước cố định $k \ll N$** (ví dụ lấy $k = 5$ hoặc $20$ đoạn văn). Phép tính tổng trên 4.500 bản ghi yêu cầu hàm đọc **đủ 100% tập bản ghi thỏa điều kiện** ($\sum_{i \in S} x_i$ với $\lvert S \rvert = 4{,}500$). Cắt $k = 20$ về mặt thông tin đã đánh mất $> 99.5\%$ số hạng, đồng thời bản thân LLM cộng hàng nghìn số thực bằng dự đoán token cũng sai số nặng.
   - *Kiến trúc đúng:* Giao cho Agent gọi **Tool truy vấn CSDL có cấu trúc / Text-to-SQL** (với tài khoản DB `READ ONLY`, validate AST câu lệnh `SELECT SUM(...) WHERE ...`), để engine SQL tính chính xác rồi chỉ trả con số kết quả về cho LLM diễn giải.
