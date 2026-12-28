# Bài tập tự luyện — Bài 9: AI System Design & Architecture

⬅️ [Quay lại Bài 9](../README.md) · ✅ [Lời giải & Phân tích đáp án sai](../solutions/solutions.md) · 📚 [Tài liệu tham khảo](../references.md)

---

### Bài 9.1 — Bài toán Ước lượng Back-of-the-Envelope (Cascade Cost Optimization)

Một hệ thống xử lý tự động **$N = 100{,}000$ hóa đơn PDF mỗi ngày** (`3.000.000` hóa đơn/tháng, SLA hoàn tất trong 6 giờ nên được phép dùng Batch API).
- **Phương án 1 (Ngây thơ):** Đẩy toàn bộ 100% hóa đơn vào một Frontier Vision LLM đồng bộ có chi phí trung bình `USD 0.012 / hóa đơn`.
- **Phương án 2 (Kiến trúc phân tầng Cascade 3 lớp):**
  - *Tầng 1 (Parser văn bản + Regex/kiểm tra tổng tiền `subtotal + tax == total`):* Chi phí hạ tầng không đáng kể (`~USD 0.00005 / hóa đơn`), giải quyết gọn **`65%`** lượng hóa đơn điện tử chuẩn.
  - *Tầng 2 (Small Vision LLM qua Batch API chiết khấu 50%):* Xử lý **`35%`** lượng hóa đơn còn lại với đơn giá Batch `USD 0.0008 / hóa đơn`.
  - *Tầng 3 (Escalation lên Frontier Model + Human Review):* Chỉ **`5%` tổng lượng hóa đơn gốc** (những ca không khớp kiểm tra toán học hoặc độ tự tin thấp ở Tầng 2) mới phải gọi Frontier Model (`USD 0.012 / hóa đơn`).

1. Tính tổng chi phí hàng tháng (USD) của **Phương án 1** và **Phương án 2**, cùng tỉ lệ tiết kiệm phần trăm.
2. Tính QPS trung bình nếu dồn toàn bộ `100.000` hóa đơn chạy gọn trong cửa sổ đêm `4 giờ`.

---

### Bài 9.2 — Triển khai thuật toán: Bộ máy dự toán Tài nguyên Hệ thống (`estimate_system_capacity`)

Viết hàm `estimate_system_capacity(...) -> dict` giúp kiến trúc sư tính nhanh cấu hình phần cứng:
- Tham số đầu vào: `dau: int`, `reqs_per_user: float`, `peak_factor: float`, `n_vectors: int`, `dim: int`, `hnsw_m: int`, `n_layers: int`, `n_kv_heads: int`, `head_dim: int`, `seq_len: int`, `concurrent_batch: int`, `kv_bytes: int = 2`.
- Trả về `dict` gồm:
  - `"qps_avg"` và `"qps_peak"`
  - `"vector_raw_gib"` ($N \times d \times 4 / 1024^3$) và `"hnsw_est_gib"` (cộng thêm ước lượng đồ thị $N \times (8 \cdot M + 32) / 1024^3$, trong đó `32 B` là overhead ID/metadata tối giản mỗi nút)
  - `"kv_cache_gib"` ($2 \times n_{\text{layers}} \times n_{\text{kv\_heads}} \times d_{\text{head}} \times L_{\text{seq}} \times B_{\text{batch}} \times \text{kv\_bytes} / 1024^3$)

---

### Bài 9.3 — Trắc nghiệm phân tích lỗi kiến trúc: Xử lý PDF Scan đồng bộ trong HTTP Request

Trong buổi phỏng vấn System Design cho hệ thống Enterprise RAG, một ứng viên vẽ luồng Upload tài liệu như sau:
> *"Người dùng bấm nút Upload file PDF scan dài 200 trang → FastAPI endpoint `/upload` giữ mở kết nối HTTP để chạy tuần tự Vision OCR 200 trang → cắt chunk → gọi API tạo 1.500 vector embedding → ghi vào Vector DB → trả HTTP `200 OK` cho trình duyệt."*

Nhận xét nào của hội đồng phỏng vấn chỉ đúng điểm gãy nghiêm trọng nhất của thiết kế này?

- **A.** Thiết kế này rất tốt vì đảm bảo tính nhất quán tức thời mà không cần Database.
- **B.** Thiết kế **xử lý đồng bộ tác vụ nặng trong chu kỳ HTTP request** sẽ gây **HTTP Gateway Timeout (`504`)** ở reverse proxy/load balancer (thường cắt ở `30–60s` trong khi OCR 200 trang mất nhiều phút), làm nghẽn worker API khi có vài người upload cùng lúc, và không thể retry từng trang lỗi mà phải làm lại từ trang 1. Chuẩn thiết kế phải tách **Async Ingestion Pipeline**: API `/upload` chỉ lưu file vào Object Storage (S3/MinIO), tạo bản ghi trạng thái `PENDING`, đẩy `job_id` vào Message Queue (SQS/Kafka/Redis) và trả ngay `202 Accepted`; dàn Background Workers xử lý theo từng trang có checkpoint và cập nhật tiến độ qua WebSocket/polling.
- **C.** Chỉ cần đổi từ `POST /upload` sang `GET /upload` là Load Balancer sẽ cho phép giữ kết nối 3 tiếng.
- **D.** Chỉ cần tắt kiểm tra `SHA-256` là OCR 200 trang sẽ luôn chạy xong dưới `50 ms`.

---

### Bài 9.4 — Câu hỏi phỏng vấn chuyên sâu ("Tại sao?")

1. **Tại sao** trong hệ thống RAG đa phòng ban có chính sách tài liệu thay đổi liên tục, khóa của tầng **Exact / Semantic Cache** bắt buộc phải bao gồm tổ hợp `(normalized_query, acl_scope_fingerprint, index_version)` chứ không thể chỉ là `hash(query)`? Bạn xử lý bài toán xóa cache (*cache invalidation*) như thế nào khi chỉ có 1 tài liệu `doc_id = "HR-12"` vừa cập nhật để không phải xóa trắng toàn bộ Redis cache?
2. **Tại sao** trong bài toán trích xuất hóa đơn tài chính yêu cầu độ chính xác `> 99%`, việc kết hợp **kiểm tra bất biến nghiệp vụ tất định bằng code** (ví dụ `sum(line_items) + tax - discount == grand_total`) lại hiệu quả và đáng tin hơn nhiều so với việc gọi thêm một LLM thứ hai hỏi *"Bạn có chắc con số vừa trích xuất đúng không?"*?
