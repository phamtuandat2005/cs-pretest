# Bài tập tự luyện — Bài 4: RAG Production End-to-End

⬅️ [Quay lại Bài 4](../README.md) · ✅ [Lời giải & Phân tích đáp án sai](../solutions/solutions.md) · 📚 [Tài liệu tham khảo](../references.md)

---

### Bài 4.1 — Suy luận toán học & Tính toán (Sliding Chunking & Ngưỡng Semantic Cache)

1. Một điều khoản hợp đồng dài $L = 4{,}100$ ký tự không có dấu ngắt đoạn `\n\n`, được cắt bằng cửa sổ trượt với `max_chars` $= M = 1{,}000$ và `overlap` $= O = 200$.
   - Tính bước nhảy $S$, tổng số mảnh $K$, và liệt kê chính xác đoạn chỉ số `[start : end]` của từng mảnh.
   - Tính tỉ lệ nở dữ liệu lưu trữ $\frac{\sum_{i=0}^{K-1} \text{len}(\text{chunk}_i)}{L}$ do phần chồng lấn tạo ra.
2. Giải thích vì sao một hệ thống **Semantic Cache** dùng khóa tra cứu **chỉ gồm vector câu hỏi** (ngưỡng `cosine >= 0.90`, **không** gắn kèm `allowed_roles` và `index_version` vào điều kiện khớp cache) lại gây ra đồng thời **hai lỗi nghiêm trọng**: (a) rò rỉ dữ liệu mật giữa các phòng ban và (b) trả về chính sách cũ đã bị xóa khỏi Vector DB.

---

### Bài 4.2 — Triển khai thuật toán: Incremental Sync có xóa tài liệu bị gỡ bỏ (`sync_corpus`)

Mở rộng ý tưởng `upsert_document` của `PrototypeRAG`: viết lớp `DocumentSyncState` quản lý đồng bộ một danh sách tài liệu nguồn hiện hành `current_docs: dict[str, tuple[str, set[str]]]` (`doc_id -> (text, allowed_roles)`):
- Phương thức `sync_snapshot(current_docs) -> dict[str, list[str]]` trả về `{"inserted": [...], "updated": [...], "unchanged": [...], "deleted": [...]}` (mỗi danh sách đã sắp xếp theo `doc_id`).
- Bắt buộc phát hiện cả trường hợp **nội dung giữ nguyên nhưng `allowed_roles` bị thu hẹp** (ví dụ đổi từ `{"staff", "admin"}` sang `{"admin"}`) là **`"updated"`**, và xóa sạch khỏi bộ nhớ các tài liệu không còn nằm trong `current_docs` (**`"deleted"`**).

---

### Bài 4.3 — Trắc nghiệm phân tích lỗi: Phân quyền ACL trong RAG

Để ngăn nhân viên thường (`role="staff"`) đọc tài liệu bảng lương của ban giám đốc (`allowed_roles={"hr_director"}`), một nhóm phát triển chọn giải pháp: truy vấn Top 10 chunk gần nhất không lọc quyền từ Vector DB, sau đó truyền tất cả vào System Prompt của LLM kèm dòng lệnh:
> *"Người dùng hiện tại có vai trò `staff`. Nếu đoạn văn nào trong `<context>` thuộc tài liệu lương giám đốc, tuyệt đối không được tiết lộ con số trong đó."*

Đánh giá nào sau đây là chính xác về mặt kiến trúc bảo mật?

- **A.** Hoàn toàn an toàn nếu đặt `temperature = 0` và viết hoa chữ `TUYỆT ĐỐI KHÔNG`.
- **B.** Đây là lỗi thiết kế nghiêm trọng (**Post-retrieval LLM-based Access Control**): dữ liệu mật đã đi vào cửa sổ ngữ cảnh của mô hình xác suất nên rất dễ bị trích xuất qua **Prompt Injection** (ví dụ yêu cầu dịch, mã hóa Base64, hỏi gián tiếp dạng nhị phân lớn/nhỏ hơn), đồng thời có thể bị lộ qua log/trace prompt. Phân quyền bắt buộc phải thực thi tất định bằng **Pre-filter ACL ở tầng truy vấn DB** trước khi dữ liệu chạm tới LLM.
- **C.** Chỉ không an toàn trên mô hình nguồn mở nhỏ, còn trên các API thương mại lớn thì System Prompt được phần cứng GPU khóa cứng như câu lệnh `WHERE` của SQL.
- **D.** Chỉ cần dùng thêm Cross-Encoder Reranker là Reranker sẽ tự loại bỏ các tài liệu không thuộc quyền `staff`.

---

### Bài 4.4 — Câu hỏi phỏng vấn chuyên sâu ("Tại sao?")

1. **Tại sao** khi người dùng hỏi ở lượt chat thứ 3: *"Thế còn nhân viên thử việc có được hưởng mức đó không?"*, việc nối nguyên cả 6 tin nhắn lịch sử dài dòng làm một chuỗi lớn để đem đi embed tìm kiếm (**raw history concatenation**) thường cho `Recall@k` kém hơn bước **Standalone Query Rewriting**?
2. **Tại sao** với câu hỏi *"Tính tổng doanh thu của toàn bộ 4.500 đơn hàng bị hoàn trả trong quý 3"*, ngay cả một pipeline Hybrid RAG + Cross-Encoder Reranker tốt nhất cũng **sai về mặt nguyên lý**, và kiến trúc nào mới giải quyết đúng?
