# Lời giải chi tiết — Bài 9: AI System Design & Architecture

⬅️ [Đề bài tập](../exercises/exercises.md) · 📖 [Quay lại Bài 9](../README.md) · 📚 [Tài liệu tham khảo](../references.md)

---

### Lời giải Bài 9.1 — Tính tay Chi phí Kiến trúc Cascade & QPS Cửa sổ Đêm

1. **So sánh chi phí trên `3.000.000` hóa đơn/tháng:**
   - **Phương án 1 (100% Frontier Model):**
     $$\text{Cost}_1 = 3{,}000{,}000 \times 0.012 = \mathbf{\text{USD } 36{,}000.00 / \text{tháng}}$$
   - **Phương án 2 (Cascade 3 tầng):**
     - Tầng 1 chạy trên toàn bộ `3.000.000` hóa đơn (lọc xong 65%, đẩy 35% đi tiếp):
       $$C_{T1} = 3{,}000{,}000 \times 0.00005 = \text{USD } 150.00$$
     - Tầng 2 chạy trên `35%` $= 1{,}050{,}000$ hóa đơn qua Batch API:
       $$C_{T2} = 1{,}050{,}000 \times 0.0008 = \text{USD } 840.00$$
     - Tầng 3 chạy trên `5%` $= 150{,}000$ hóa đơn khó lên Frontier Model:
       $$C_{T3} = 150{,}000 \times 0.012 = \text{USD } 1{,}800.00$$
     - Tổng $\text{Cost}_2 = 150 + 840 + 1{,}800 = \mathbf{\text{USD } 2{,}790.00 / \text{tháng}}$.
   - **Mức tiết kiệm:** $\frac{36{,}000 - 2{,}790}{36{,}000} \times 100\% = \mathbf{92.25\%}$ *(rẻ hơn `~12.9×` mà các ca khó/bất thường vẫn được thẩm định ở tầng cao nhất + Human Review!)*.

2. **QPS xử lý trong cửa sổ đêm `4 giờ` (`4 × 3.600 = 14.400 giây`):**
   - Toàn pipeline: $\frac{100{,}000}{14{,}400} \approx \mathbf{6.94\text{ hóa đơn/giây}}$.
   - Riêng phần phải gọi LLM (35%): chỉ còn $0.35 \times 6.94 \approx \mathbf{2.43\text{ req/giây}}$ — mức tải rất nhẹ, hoàn toàn tránh nghẽn rate limit!

---

### Lời giải Bài 9.2 — `estimate_system_capacity` (theo đơn vị nhị phân `GiB` chuẩn xác)

```python
from __future__ import annotations

GIB = float(1024 ** 3)


def estimate_system_capacity(
    *,
    dau: int,
    reqs_per_user: float,
    peak_factor: float,
    n_vectors: int,
    dim: int,
    hnsw_m: int,
    n_layers: int,
    n_kv_heads: int,
    head_dim: int,
    seq_len: int,
    concurrent_batch: int,
    kv_bytes: int = 2,
) -> dict[str, float]:
    if dau < 0 or n_vectors < 0 or dim <= 0 or hnsw_m <= 0:
        raise ValueError("Tham số quy mô phải hợp lệ")

    qps_avg = (dau * reqs_per_user) / 86_400.0
    qps_peak = qps_avg * peak_factor

    vec_raw_bytes = n_vectors * dim * 4
    graph_and_meta_bytes = n_vectors * (8 * hnsw_m + 32)

    kv_total_bytes = (
        2 * n_layers * n_kv_heads * head_dim * seq_len * concurrent_batch * kv_bytes
    )

    return {
        "qps_avg": round(qps_avg, 4),
        "qps_peak": round(qps_peak, 4),
        "vector_raw_gib": round(vec_raw_bytes / GIB, 2),
        "hnsw_est_gib": round((vec_raw_bytes + graph_and_meta_bytes) / GIB, 2),
        "kv_cache_gib": round(kv_total_bytes / GIB, 2),
    }


if __name__ == "__main__":
    cap = estimate_system_capacity(
        dau=10_000,
        reqs_per_user=10.0,
        peak_factor=4.0,
        n_vectors=10_000_000,
        dim=1024,
        hnsw_m=16,
        n_layers=32,
        n_kv_heads=8,
        head_dim=128,
        seq_len=8192,
        concurrent_batch=16,
        kv_bytes=2,
    )
    assert cap["vector_raw_gib"] == 38.15
    assert cap["kv_cache_gib"] == 16.0
    assert cap["hnsw_est_gib"] > cap["vector_raw_gib"]
```

---

### Lời giải Bài 9.3 — Trắc nghiệm lỗi Kiến trúc Upload Đồng bộ

- **Đáp án đúng: B.**
- **Giải thích bản chất:** Tác vụ Ingestion tài liệu dài có thời gian thực thi biến thiên từ vài giây đến hàng chục phút và tiêu tốn nhiều CPU/GPU/API gọi ngoài. Đặt nó trong luồng HTTP request trực tiếp phá vỡ tính phản hồi của tầng web, gây mất trạng thái dở dang khi đứt mạng và không thể điều tiết áp lực ngược (*backpressure*). Tách qua Queue + Object Storage + trạng thái theo từng trang giúp hệ thống chịu được đột biến hàng nghìn file upload cùng lúc mà API online query vẫn giữ độ trễ ổn định.
- **Phân tích các đáp án nhiễu sai:**
  - *A sai:* Nếu lỗi ở trang 199, toàn bộ 198 trang trước đó chưa kịp commit hoặc rơi vào trạng thái nửa vời khó dọn dẹp.
  - *C sai:* `GET` không được phép dùng để gửi body file lớn thay đổi trạng thái server, và proxy timeout áp dụng cho mọi phương thức HTTP.
  - *D sai:* Băm `SHA-256` một file vài chục MB chỉ mất vài mili-giây; nút thắt thật sự nằm ở Vision OCR và mạng gọi Embedding API.

---

### Lời giải Bài 9.4 — Phân tích câu hỏi phỏng vấn chuyên sâu

1. **Thiết kế Cache Invalidation theo tài liệu mà không cần xóa trắng toàn bộ Redis:**
   - Khi lưu một mục trả lời vào Redis với khóa `cache_key = H(norm_query + acl_scope)`, ta đồng thời lưu **danh sách `cited/retrieved doc_ids`** đã tạo ra câu trả lời đó và ghi một **chỉ mục ngược (reverse index set)** trong Redis: `doc_cache_keys:{doc_id} -> Set[cache_key]`.
   - Khi webhook báo chỉ riêng tài liệu `HR-12` vừa được sửa hoặc xóa, worker đồng bộ chỉ cần đọc `SMEMBERS doc_cache_keys:HR-12`, xóa chính xác các `cache_key` từng sử dụng `HR-12` (`UNLINK`), rồi xóa set đó! Toàn bộ hàng chục nghìn câu hỏi cache của các tài liệu khác vẫn được giữ nguyên hit rate cao.
2. **Kiểm chứng bất biến tất định (Deterministic Invariants) vs LLM Self-Verification:**
   - LLM thứ hai vẫn chịu cùng loại điểm mù số học và tokenization như LLM thứ nhất (*correlated errors*), đồng thời làm tăng gấp đôi chi phí và độ trễ mà không đưa ra bảo đảm toán học nào.
   - Ngược lại, các bất biến kế toán (`sum(items) == subtotal`, `subtotal + vat == total`, checksum mã số thuế, định dạng ngày hợp lệ) chạy bằng Python trong `< 0.1 ms` với chi phí `$0` và **bắt chính xác 100% mọi trường hợp sai lệch tổng số học**, đóng vai trò tín hiệu định tuyến cực sạch để chỉ đẩy những hóa đơn có bất일치 sang con người kiểm duyệt.
