# Lời giải chi tiết — Bài 8: Serving, Inference Optimization & LLMOps

⬅️ [Đề bài tập](../exercises/exercises.md) · 📖 [Quay lại Bài 8](../README.md) · 📚 [Tài liệu tham khảo](../references.md)

---

### Lời giải Bài 8.1 — Tính tay KV Cache Concurrency & Điểm hòa vốn Self-host

1. **Dung lượng KV Cache cho 1 request dài $L = 4{,}096$ token ở `FP16` (`2 bytes`):**
   - Số byte trên mỗi token:
     $$2 \times n_{\text{layers}} \times n_{\text{kv\_heads}} \times d_{\text{head}} \times 2 = 2 \times 32 \times 8 \times 128 \times 2 = 131{,}072\text{ bytes} = 128\text{ KiB/token}$$
   - Cho `4.096` token: $4{,}096 \times 128\text{ KiB} = 524{,}288\text{ KiB} = \mathbf{512\text{ MiB}} = \mathbf{0.50\text{ GiB/request}}$.
   - Với ngân sách KV Cache khả dụng `60 GiB`:
     - Ở `FP16`: tối đa $\lfloor 60 / 0.50 \rfloor = \mathbf{120\text{ requests đồng thời}}$.
     - Ở `FP8` (`1 byte` → `0.25 GiB/request`): tăng gấp đôi lên $\lfloor 60 / 0.25 \rfloor = \mathbf{240\text{ requests đồng thời}}$ *(cần kiểm tra trên bộ eval của bạn rằng lượng tử hóa KV Cache sang FP8 không làm suy giảm độ chính xác trên các tác vụ trích xuất chi tiết dài)*.

2. **Điểm hòa vốn phần cứng thô (Break-even Point):**
   - Gọi $N$ là số request/tháng: $N \times \frac{0.90}{1{,}000} = 1{,}080 \implies N = \frac{1{,}080 \times 1{,}000}{0.90} = \mathbf{1{,}200{,}000\text{ requests/tháng}}$ ($\approx 40{,}000$ req/ngày).
   - **2 yếu tố thực tế đẩy điểm hòa vốn thật lên cao hơn nhiều:**
     1. *Hệ số nhàn rỗi theo chu kỳ ngày/đêm (bursty traffic):* Bạn phải thuê đủ số GPU cho đỉnh tải `QPS_peak` (hoặc tối thiểu $\ge 2$ GPU ở 2 zone để đảm bảo High Availability không có single point of failure), khiến hiệu suất sử dụng GPU trung bình cả ngày thường chỉ đạt `20–40%`.
     2. *Chi phí kỹ thuật ẩn (Total Cost of Ownership):* Thời gian kỹ sư vận hành on-call, nâng cấp driver/CUDA/vLLM, lưu lượng mạng egress, monitoring và lưu trữ image lớn.

---

### Lời giải Bài 8.2 — `TenantTokenBucket` tất định

```python
from __future__ import annotations


class TenantTokenBucket:
    def __init__(self, capacity_tokens: int, refill_tokens_per_sec: float) -> None:
        if capacity_tokens <= 0 or refill_tokens_per_sec <= 0.0:
            raise ValueError("capacity_tokens và refill_tokens_per_sec phải > 0")
        self.capacity = float(capacity_tokens)
        self.rate = float(refill_tokens_per_sec)
        # tenant_id -> (available_tokens, last_timestamp)
        self._buckets: dict[str, tuple[float, float]] = {}

    def consume(self, tenant_id: str, tokens: int, now: float) -> tuple[bool, float]:
        if tokens <= 0:
            raise ValueError("tokens phải > 0")
        if tokens > self.capacity:
            # Lớn hơn sức chứa tối đa của bình -> không bao giờ nạp đủ trong 1 lần
            return False, float("inf")

        avail, last_ts = self._buckets.get(tenant_id, (self.capacity, now))
        elapsed = max(0.0, now - last_ts)
        avail = min(self.capacity, avail + elapsed * self.rate)

        if avail >= tokens:
            self._buckets[tenant_id] = (avail - tokens, now)
            return True, 0.0

        # Không đủ token -> giữ mức hiện có (cập nhật thời điểm nạp) và báo số giây cần đợi
        self._buckets[tenant_id] = (avail, now)
        deficit = tokens - avail
        return False, deficit / self.rate


if __name__ == "__main__":
    limiter = TenantTokenBucket(capacity_tokens=1000, refill_tokens_per_sec=100.0)
    ok1, w1 = limiter.consume("team_a", 700, now=0.0)
    assert ok1 is True and w1 == 0.0
    # Tại t=0.0 còn 300, xin 500 -> thiếu 200 -> cần chờ 2.0s!
    ok2, w2 = limiter.consume("team_a", 500, now=0.0)
    assert ok2 is False and abs(w2 - 2.0) < 1e-9
    # Tại t=2.0 đã nạp thêm 200 -> đủ 500!
    ok3, w3 = limiter.consume("team_a", 500, now=2.0)
    assert ok3 is True and w3 == 0.0
    # Tenant khác có bình độc lập
    ok_b, _ = limiter.consume("team_b", 1000, now=0.0)
    assert ok_b is True
```

---

### Lời giải Bài 8.3 — Trắc nghiệm lỗi Autoscaling bằng CPU cho GPU Inference

- **Đáp án đúng: B.**
- **Giải thích bản chất:** Khác với dịch vụ web xử lý logic trên CPU, máy chủ suy luận LLM bị giới hạn bởi **băng thông bộ nhớ GPU HBM, năng lực tính toán Tensor Cores và dung lượng KV Cache trên VRAM**. Khi đầy KV Cache, scheduler của `vLLM` buộc phải giữ request mới ở hàng đợi `WAITING` (làm vọt `TTFT`) hoặc tạm dừng/đuổi (*preempt*) request đang chạy dở. Trong suốt thời gian đó, luồng Python trên CPU chỉ làm nhiệm vụ quản lý bảng trang nhẹ nhàng nên CPU hầu như không tăng! Do đó phải xuất custom metrics từ `/metrics` Prometheus của `vLLM` sang Kubernetes HPA / KEDA.
- **Phân tích các đáp án nhiễu sai:**
  - *A sai:* HPA đọc tốt mọi custom/external Prometheus metric từ bất kỳ ngôn ngữ nào.
  - *C sai:* Sinh nhiều tiến trình worker mở nhiều bản sao model lên **cùng 1 GPU** sẽ gây `CUDA Out Of Memory` ngay lập tức chứ không làm tăng VRAM hay tốc độ GPU.
  - *D sai:* AWQ chỉ là định dạng lượng tử hóa trọng số trên GPU, không can thiệp CPU host.

---

### Lời giải Bài 8.4 — Phân tích câu hỏi phỏng vấn chuyên sâu

1. **Giới hạn của Speculative Decoding ở Batch Size lớn:**
   - Khi batch nhỏ ($B = 1$), pha Decode bị **memory-bandwidth-bound**: GPU phải đọc hàng chục GB trọng số chỉ để nhân với 1 vector kích hoạt, khiến các đơn vị tính toán (Tensor Cores) bị bỏ đói. Kiểm chứng song song $\gamma + 1 = 5$ token nháp dùng chung chính lần đọc trọng số đó nên gần như "miễn phí" về thời gian bộ nhớ → tăng tốc lớn.
   - Khi batch đã rất lớn (ví dụ $B = 128$ request đồng thời qua Continuous Batching), các Tensor Cores đã bão hòa (**compute-bound**). Lúc này kiểm chứng $\gamma + 1$ token cho mỗi request làm tổng số phép toán FLOPs tăng gấp $\gamma + 1$ lần, trong khi những token nháp bị từ chối trở thành **FLOPs tính toán lãng phí hoàn toàn**, ditambah chi phí chạy bản thân draft model → làm giảm tổng thông lượng (tokens/s toàn hệ thống)!
2. **Tại sao `Timeout + Fallback` không có Circuit Breaker gây sập dây chuyền (*Cascading Latency*):**
   - Giả sử `timeout_s = 15s` và provider chính bị treo toàn diện trong 10 phút. Nếu không có **Circuit Breaker**, **mọi request** của người dùng đến hệ thống đều phải ngồi chờ đủ `15 giây` vô ích ở provider chính rồi mới nhảy sang backup → độ trễ tối thiểu của toàn hệ thống bị cộng cứng thêm `+15s`, đồng thời hàng nghìn coroutine giữ kết nối chờ làm cạn kiệt connection pool/RAM của chính Gateway!
   - Khi có **Circuit Breaker**, chỉ 2–3 request đầu tiên chịu timeout để phát hiện sự cố và gạt cầu dao sang `OPEN`; toàn bộ các request tiếp theo nhảy sang `backup` trong **`0 ms`**! Sau hết `cooldown_s`, trạng thái **`HALF-OPEN`** cho đúng 1 request thăm dò đi qua: nếu thành công mới đóng mạch (`CLOSED`) trở lại, nếu vẫn lỗi thì mở mạch tiếp mà không làm ảnh hưởng đám đông.
