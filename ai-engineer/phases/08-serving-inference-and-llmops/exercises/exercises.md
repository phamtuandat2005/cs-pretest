# Bài tập tự luyện — Bài 8: Serving, Inference Optimization & LLMOps

⬅️ [Quay lại Bài 8](../README.md) · ✅ [Lời giải & Phân tích đáp án sai](../solutions/solutions.md) · 📚 [Tài liệu tham khảo](../references.md)

---

### Bài 8.1 — Suy luận toán học & Tính tay (Điểm hòa vốn Self-host GPU vs Commercial API & KV Cache Concurrency)

1. Một máy chủ GPU có `80 GiB` VRAM chạy mô hình `8B` lượng tử hóa `AWQ 4-bit` (trọng số + CUDA/activation overhead chiếm tổng cộng `12 GiB`; giữ lại `90%` tổng VRAM cho engine, tức tổng ngân sách khả dụng là `72 GiB` → phần dành riêng cho **KV Cache** là `72 - 12 = 60 GiB`).
   - Mô hình có `n_layers = 32`, `n_kv_heads = 8`, `d_head = 128`, lưu KV Cache ở `FP16 (2 bytes)`. Tính dung lượng KV Cache (theo `MiB`, chia cho $1024^2$) cho **1 request** có độ dài `4.096` token.
   - Từ đó tính số request dài `4.096` token tối đa có thể phục vụ **đồng thời trong VRAM** mà không bị tràn sang CPU/preemption. Nếu bật `--kv-cache-dtype fp8` (`1 byte`), con số đồng thời tối đa này tăng lên bao nhiêu?
2. Chi phí thuê máy chủ GPU trên là `USD 1.50 / giờ` (`720 giờ/tháng` = `USD 1,080 / tháng`). Giả sử gọi API thương mại tương đương tốn trung bình `USD 0.90 / 1.000 requests`. Tìm **số request tối thiểu mỗi tháng** (điểm hòa vốn phần cứng thô, chưa tính công vận hành kỹ sư) để self-host bắt đầu rẻ hơn gọi API, và nêu 2 yếu tố thực tế thường làm điểm hòa vốn thật cao hơn con số lý thuyết này.

---

### Bài 8.2 — Triển khai thuật toán: Token-Bucket Rate Limiter theo Tenant (`TenantTokenBucket`)

Ở tầng LLM Gateway, nếu chỉ giới hạn theo số request/phút (RPM), một tenant gửi 10 request dài `100.000` token vẫn làm nghẽn toàn bộ GPU/quota. Hãy viết lớp `TenantTokenBucket` giới hạn theo **số token (TPM)** trong bộ nhớ (thuật toán Token Bucket chuẩn, truyền `now: float` để kiểm thử tất định không phụ thuộc `sleep`):
- Khởi tạo `TenantTokenBucket(capacity_tokens: int, refill_tokens_per_sec: float)`.
- Phương thức `consume(tenant_id: str, tokens: int, now: float) -> tuple[bool, float]`:
  - Nạp thêm token tích lũy theo khoảng thời gian `(now - last_ts) * refill_tokens_per_sec`, không vượt quá `capacity_tokens` (lần đầu gặp `tenant_id`, bình bắt đầu đầy ở `capacity_tokens`).
  - Nếu đủ `>= tokens`: trừ số token, trả `(True, 0.0)`.
  - Nếu thiếu: **không trừ** bình, trả `(False, retry_after_seconds)` trong đó `retry_after_seconds` là số giây tối thiểu cần chờ để bình nạp đủ lượng còn thiếu!

---

### Bài 8.3 — Trắc nghiệm phân tích lỗi: Autoscaling GPU LLM Server bằng CPU Utilization

Một đội DevOps triển khai cụm `vLLM` trên Kubernetes và cài đặt Horizontal Pod Autoscaler (HPA) với quy tắc truyền thống của web backend: *"Chỉ mở rộng thêm Pod GPU mới khi `CPU Utilization > 75%`"*. Vào giờ cao điểm, người dùng phàn nàn `TTFT` tăng từ `0.4s` lên `18s` và nhiều request bị timeout, nhưng HPA **không hề tạo thêm bất kỳ Pod nào** vì `CPU Utilization` chỉ đứng ở `14%`! Giải thích nào sau đây là chính xác?

- **A.** Kubernetes HPA không hỗ trợ đọc metric từ container chạy Python.
- **B.** Tiến trình Python của `vLLM` chủ yếu điều phối vòng lặp bất đồng bộ và đẩy các phép nhân ma trận / attention xuống **GPU**; khi quá tải, hàng đợi prefill và bộ nhớ **GPU KV Cache** đã đầy cứng (`100%`) khiến các request phải xếp hàng chờ hoặc bị swap/recompute, trong khi CPU host gần như nhàn rỗi (`14%`). Autoscaling cho LLM serving bắt buộc phải dựa trên **độ sâu hàng đợi request (`num_requests_waiting`)**, **tỉ lệ sử dụng KV Cache (`gpu_cache_usage_perc`)**, hoặc **TTFT / TPOT P95**.
- **C.** Chỉ cần tăng `--workers 16` cho Uvicorn trên cùng 1 GPU là `TTFT` tự giảm từ `18s` về `0.4s`.
- **D.** Do lượng tử hóa `AWQ 4-bit` tắt toàn bộ nhân CPU của máy chủ.

---

### Bài 8.4 — Câu hỏi phỏng vấn chuyên sâu ("Tại sao?")

1. **Tại sao** **Speculative Decoding** giúp giảm mạnh độ trễ cho 1 người dùng đơn lẻ (batch size nhỏ, *memory-bandwidth-bound*), nhưng khi máy chủ đang chạy ở **batch size rất lớn** (*compute-bound*), bật Speculative Decoding đôi khi lại làm **giảm thông lượng tổng thể**?
2. **Tại sao** trong `LLMGateway`, ta cần kết hợp **Circuit Breaker** với **Half-Open Probe** thay vì chỉ dùng `timeout + fallback` cho từng request độc lập?
