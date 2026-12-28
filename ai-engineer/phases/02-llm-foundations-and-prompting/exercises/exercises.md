# Bài tập tự luyện — Bài 2: LLM Foundations & Context Engineering

> Tự giải đầy đủ ra giấy và chạy thử code trước khi đối chiếu lời giải.
>
> ⬅️ [Quay lại Bài 2](../README.md) · ✅ [Lời giải & Phân tích đáp án sai](../solutions/solutions.md) · 📚 [Tài liệu tham khảo](../references.md)

---

### Bài 2.1 — Suy luận toán học & Tính tay (Sampling + E2E Latency)

1. Cho vector logits trên 4 token $V = \{A, B, C, D\}$ là $\mathbf{z} = [3.0, 2.0, 1.0, -1.0]$.
   - Tính phân phối xác suất $\mathbf{p}(T)$ tại $T = 0.5$ và $T = 1.0$ (làm tròn 4 chữ số thập phân, trình bày rõ bước dịch chuẩn hóa $z_i/T - m$).
   - Áp dụng **Top-$p$ (Nucleus Sampling)** với $p = 0.85$ trên phân phối tại $T = 1.0$: những token nào được giữ lại và xác suất sau chuẩn hóa lại $\tilde{\mathbf{p}}$ bằng bao nhiêu?
2. Một hệ thống RAG có `TTFT = 350 ms` cho prompt `4.000` token (chưa cache) và `120 ms` khi trúng **Prefix Cache**; tốc độ sinh là `TPS = 50 tokens/s`. Tính **E2E Latency** khi sinh câu trả lời `200` token ở hai chế độ (miss vs hit cache) và giải thích vì sao Prefix Cache hầu như không làm giảm phần thời gian sinh 200 token đầu ra.

---

### Bài 2.2 — Triển khai thuật toán & Xử lý biên (`top_k_top_p_logits`)

Viết hàm Python thuần (hoặc NumPy) `sample_distribution_from_logits(logits: list[float], temperature: float = 1.0, top_k: int | None = None, top_p: float = 1.0) -> list[float]` thỏa mãn đồng thời các điều kiện biên sau:
- Kiểm tra `len(logits) > 0`, `0 < top_p <= 1.0`, và `top_k is None or top_k >= 1` (ném `ValueError` nếu vi phạm).
- Nếu `temperature <= 0`: trả về phân phối one-hot tại token có logit lớn nhất (nếu hòa điểm, chọn chỉ số nhỏ nhất).
- Nếu có cả `top_k` và `top_p`: lọc **Top-$k$ trước** trên logits, sau đó tính Softmax theo `temperature`, rồi lọc **Top-$p$** và chuẩn hóa lại sao cho tổng xác suất bằng `1.0` (sai số $< 10^{-9}$), **luôn giữ ít nhất 1 token đứng đầu** ngay cả khi `p` rất nhỏ.

---

### Bài 2.3 — Trắc nghiệm phân tích lỗi (Chọn 1 đáp án đúng & giải thích các đáp án nhiễu)

Một backend xây dựng System Prompt như sau cho 100.000 lượt gọi/ngày (phần hướng dẫn nghiệp vụ + JSON schema dài `3.800` token cố định, câu hỏi khách hàng dài `120` token):

```python
system_prompt = (
    f"[Request-ID: {uuid.uuid4()} | Server-Time: {datetime.now(timezone.utc).isoformat()}]\n"
    + STATIC_POLICY_3800_TOKENS
)
```

Sau 1 tuần vận hành, dashboard ghi nhận **Prompt Cache Hit Rate = 0%** và TTFT cao bất thường. Nguyên nhân gốc rễ và cách sửa chuẩn là gì?

- **A.** Prefix Cache chỉ hoạt động khi prompt dài trên `32.768` token; cần nhồi thêm ví dụ few-shot cho đủ `32k` token.
- **B.** Prefix Cache so khớp **chính xác từng token từ đầu chuỗi (exact prefix matching)**; việc gắn `uuid4()` và `Server-Time` ngay dòng đầu làm khác biệt từ những token đầu tiên khiến toàn bộ `3.800` token phía sau mất cache. Cần đưa phần tĩnh `STATIC_POLICY_3800_TOKENS` lên đầu, đẩy metadata động (`Server-Time`) xuống cuối tin nhắn `user` (và truyền `request_id` qua HTTP header / metadata log thay vì nhét vào prompt).
- **C.** Do `datetime.now(timezone.utc)` sinh chuỗi ISO có dấu `:` làm vỡ bộ phân tách BPE khiến model phải chuyển sang fallback character-level không hỗ trợ KV Cache.
- **D.** Chỉ cần đặt `temperature = 0` thì nhà cung cấp API sẽ tự động bỏ qua `uuid4()` ở đầu câu khi tra cứu KV Cache.

---

### Bài 2.4 — Câu hỏi phỏng vấn chuyên sâu ("Tại sao?")

1. **Tại sao** khi dùng Structured Outputs (`response_format` ép JSON Schema) cho bài toán phân loại phức tạp trên mô hình non-reasoning, việc đặt trường `"reasoning": str` **đứng sau** trường `"label": Literal[...]` trong class Pydantic lại hầu như **không giúp tăng độ chính xác** của `"label"`, trong khi đặt `"reasoning"` **đứng trước** `"label"` lại giúp cải thiện rõ rệt? Giải thích dựa trên phân phối xác suất tự hồi quy $P(y_t \mid y_{<t}, x)$ và causal attention mask.
2. **Tại sao** tiếng Việt có dấu thường làm giảm chiều dài văn bản thực tế nhét vừa cùng một context window và làm tăng chi phí API hơn tiếng Anh trên nhiều bộ BPE đa ngôn ngữ? Khi nào chênh lệch này thu hẹp lại?
