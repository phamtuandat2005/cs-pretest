# Bài 9. AI SYSTEM DESIGN & ARCHITECTURE

> **Mục tiêu:** Thành thạo khung tư duy thiết kế hệ thống AI (thường xuất hiện trong vòng phỏng vấn **Mid/Senior** và công việc kiến trúc thực tế), nắm công thức **ước lượng nhanh Cost / Latency / VRAM**, và đi sâu **4 Case Study thực chiến**.
>
> ⬅️ [Bài 8 – Serving, Inference & LLMOps](../08-serving-inference-and-llmops/README.md) · ➡️ [Bài 10 – Dự án Portfolio & Phỏng vấn](../10-capstone-and-interviews/README.md)

---

## 1. Khung trả lời phỏng vấn AI System Design (6 bước trong 40 phút)

```mermaid
flowchart LR
    B1["1. Làm rõ yêu cầu<br/>& Ràng buộc (5')"] --> B2["2. Ước lượng<br/>QPS / Cost / Latency (5')"]
    B2 --> B3["3. Kiến trúc tổng thể<br/>(Sơ đồ khối) (10')"]
    B3 --> B4["4. Đi sâu Data, Model<br/>& Retrieval/Agent (10')"]
    B4 --> B5["5. Eval, Bảo mật<br/>& Guardrails (5')"]
    B5 --> B6["6. Bottlenecks, Scale<br/>& Fallback (5')"]
```

**Những câu hỏi mở đầu bạn PHẢI hỏi người phỏng vấn trước khi vẽ sơ đồ:**
1. *Quy mô:* Bao nhiêu người dùng hoạt động (DAU), bao nhiêu request/giây (QPS) lúc cao điểm?
2. *Dữ liệu:* Bao nhiêu tài liệu/trang, định dạng gì (PDF scan, bảng, code, SQL), tần suất cập nhật ra sao?
3. *Độ trễ:* Streaming hay batch? Mục tiêu TTFT và P95 là bao nhiêu (vd `<1s` hay `<30s`)?
4. *Độ chính xác & Rủi ro:* Nếu trả lời sai thì hậu quả lớn không (y tế/pháp lý/tài chính cần HITL & citation)?
5. *Bảo mật & Ngân sách:* Dữ liệu có được phép gọi API cloud không (hay bắt buộc on-prem/VPC)? Có yêu cầu phân quyền ACL giữa các phòng ban không? Ngân sách tháng khoảng bao nhiêu?

---

## 2. Công thức ước lượng nhanh (Back-of-the-envelope)

Nắm thuộc 4 phép nhẩm này sẽ giúp bạn nổi bật hoàn toàn trong phòng phỏng vấn:

1. **QPS trung bình & cao điểm:**
   $$\text{QPS}_{avg} = \frac{\text{DAU} \times \text{req/user/ngày}}{86{,}400}, \qquad \text{QPS}_{peak} \approx 3\text{–}5 \times \text{QPS}_{avg}$$
2. **Chi phí LLM API hàng tháng (với đơn giá minh họa giả định):**
   $$\text{Cost/tháng} = N_{req} \times \left(\frac{T_{in} \cdot P_{in} + T_{out} \cdot P_{out}}{10^6}\right) \times (1 - \text{cache\_discount})$$
   *Ví dụ tính tay:* `1.000.000 req/tháng`, mỗi req `3.000 in` + `300 out`:
   - Giá giả định `$0.15 / $0.60` trên 1M token → `(3000 × 0.15 + 300 × 0.60) / 10^6 = $0.00063/req` → **`$630/tháng`**.
   - Giá giả định `$2.50 / $10.00` trên 1M token → `(3000 × 2.50 + 300 × 10.00) / 10^6 = $0.0105/req` → **`$10.500/tháng`**.
   - Tỉ số chính xác: `10.500 / 630 = 16.67×` *(không phải 16× tròn!)*.
3. **RAM cho Vector DB (HNSW `float32` — tách rõ phần vector và overhead đồ thị):**
   - Phần lưu vector thô: $N \times d \times 4\text{ bytes}$.
   - Overhead đồ thị HNSW **phụ thuộc tham số `M`** (số cạnh trung bình mỗi nút, xấp xỉ `~8 × M` bytes/node cho danh sách kề + metadata/alignment; riêng hệ số `1.5×` chỉ là xấp xỉ thô khi `d` nhỏ/trung bình!).
   *Ví dụ cụ thể:* `10^7` vector `1024` chiều `float32`:
   - Vector thô: `10^7 × 1024 × 4 = 40.96 GB` (hệ thập phân SI) `= 38.15 GiB` (hệ nhị phân `/ 1024^3`).
   - Nếu nhân hệ số thô `1.5×`: `61.44 GB` (SI) `= 57.22 GiB` (nhị phân). Thực tế với `M = 16` thì riêng link graph HNSW khoảng `10^7 × ~128 B ≈ 1.28 GB` + layer/ID/metadata/payload thực tế sẽ nhỏ hơn nhiều so với `20 GB` chênh lệch, trong khi với `d = 128` thì tỉ lệ overhead đồ thị so với vector lại cao hơn nhiều!
   - Nén `int8` (scalar quantization) giảm phần vector thô còn **`10.24 GB` (SI) / `9.54 GiB` (nhị phân)** (+ metadata).
4. **VRAM để self-host model (gồm công thức KV Cache đầy đủ!):**
   $$\text{VRAM} \approx \text{Weights} + \text{KV Cache} + \text{overhead (activations/CUDA kernels, khoảng 10–20\%)}$$
   - Weights nhẩm nhanh: `FP16/BF16 ≈ 2 × B` GB; `INT4 ≈ 0.5–0.7 × B` GB (`B` = số tỷ tham số).
   - **KV Cache (bytes):**
     $$\text{KV Cache} = 2 \times n_{\text{layers}} \times n_{\text{kv\_heads}} \times d_{\text{head}} \times L_{\text{seq}} \times B_{\text{batch}} \times \text{bytes\_per\_elem}$$
     trong đó hệ số `2` là lưu cả **K** và **V**.
   *Ví dụ tính tay:* Mô hình dạng GQA có `n_layers = 32`, `n_kv_heads = 8`, `d_head = 128`, `FP16 (2 bytes)`, `L_seq = 8.192`, `B_batch = 16`:
   `2 × 32 × 8 × 128 × 8.192 × 16 × 2 ≈ 17.18 GB` (SI) = **`16.00 GiB`** — **xấp xỉ bằng luôn cả trọng số FP16 của một model 8B!** Nếu context dài hoặc batch lớn, KV Cache dễ dàng vượt quá weights.

---

## 3. Case Study 1: Enterprise Internal Knowledge RAG Copilot (10.000 nhân viên)

**Yêu cầu:** Hỏi đáp chính sách HR, tài liệu kỹ thuật (Confluence, PDF, Google Drive); **phân quyền nghiêm ngặt theo phòng ban**; bắt buộc trích dẫn nguồn; TTFT `< 1.2s`; dữ liệu cập nhật hàng giờ.

```mermaid
flowchart TB
    subgraph Sync["Async Ingestion (Queue + Workers)"]
        S1["Confluence / Drive / PDF"] --> S2["CDC / Webhook / Hash SHA-256"]
        S2 --> S3["Parser (Docling / Vision OCR cho bảng)"]
        S3 --> S4["Parent-Child Chunk + Gắn ACL tags"]
        S4 --> S5["Batch Embedder → Qdrant / pgvector (Dense + BM25)"]
    end

    subgraph Query["Online Query Path"]
        U["User + JWT (role, dept)"] --> GW["API Gateway + Rate Limit + PII Scrub"]
        GW --> C["Redis Cache (key: hash + role + doc_ver)"]
        C -->|Miss| QR["Fast LLM: Standalone Query Rewrite"]
        QR --> R["Hybrid Search (Pre-filter ACL!) → Top 40"]
        R --> RR["Cross-Encoder Reranker → Top 5"]
        RR --> LLM["LLM (Prompt Cache + Stream SSE)"]
        LLM --> CV["Verify Citation IDs → Trả lời + Nguồn"]
    end
```

- **Quyết định thiết kế then chốt & Trade-off:**
  - *Tại sao chọn Pre-filter ACL ở DB thay vì tách mỗi phòng 1 index?* Vì nhân viên có thể thuộc nhiều nhóm; pre-filter theo mảng `allowed_groups` trên cùng index tránh nhân bản tài liệu chung.
  - *Tài liệu mới sửa xong làm sao xóa cache cũ?* Đưa `index_version` vào cache key hoặc invalidate theo `doc_id` khi sync hoàn tất.
  - *Kiểm soát chất lượng:* Chạy Golden Set 200 câu mỗi khi đổi parser/chunk/model; theo dõi tỉ lệ `👎` và `refusal_rate`.
  - *Điểm nghẽn:* PDF scan nặng → tách worker queue riêng (Celery/SQS), không bao giờ xử lý đồng bộ trong API upload!

---

## 4. Case Study 2: Customer Support AI Agent (Đa kênh Web / Zalo / Email)

**Yêu cầu:** Tự động tra cứu đơn hàng, giải đáp FAQ, tạo ticket, **hoàn tiền `< 500k` tự động**, **`>= 500k` bắt buộc chuyển nhân viên duyệt (HITL)**; chống prompt injection; chịu được lưu lượng tăng gấp 5× vào dịp sale.

- **Kiến trúc:**
  - **Orchestrator (LangGraph + PostgreSQL Checkpointer):** Lưu state bền vững để tạm dừng chờ nhân viên bấm *Approve/Reject* trong dashboard rồi resume đúng bước!
  - **Tách quyền công cụ:** Tool chỉ đọc (`get_order`, `search_faq`) chạy thẳng; tool thay đổi trạng thái (`refund_order`, `cancel_order`) bắt buộc kiểm tra **rule cứng bằng code** (không để LLM tự quyết hạn mức 500k!) + `idempotency_key` chống hoàn tiền 2 lần khi retry!
  - **Xử lý khi LLM sập/chậm:** Fallback model dự phòng → nếu vẫn lỗi thì tự động đẩy thẳng sang hàng đợi nhân viên hỗ trợ (*graceful degradation*, không bao giờ bỏ rơi khách!).
  - **An toàn:** `user_id` inject từ JWT/session webhook đã xác thực, không bao giờ đọc từ text khách gửi.

---

## 5. Case Study 3: Hệ thống trích xuất dữ liệu hàng loạt (100.000 hóa đơn/PDF mỗi ngày)

**Yêu cầu:** Không cần realtime (SLA hoàn tất trong 6 giờ), **độ chính xác trường số tiền/mã số thuế > 99%**, tối ưu chi phí tối đa.

- **Kiến trúc thông minh (Cascade / Tiered Pipeline):**
  1. **Tầng 1 (Rẻ/Nhanh):** Parse text gốc / OCR nhẹ + Regex/rule kiểm tra (`tổng tiền == sum(dòng)` và `MST` hợp lệ). ~60–70% hóa đơn đẹp pass thẳng!
  2. **Tầng 2 (LLM nhỏ + Structured Outputs):** Đẩy các hóa đơn còn lại qua **Batch API (giảm 50% giá!)** hoặc model vision nhỏ (Gemini Flash / GPT-4o-mini).
  3. **Tầng 3 (Kiểm chứng toán học + Con người):** Mọi hóa đơn mà **`subtotal + tax != total`** hoặc logprob độ tự tin thấp → tự động route vào **Human Review Queue** (Active Learning: dùng dữ liệu người sửa để tạo tập fine-tune QLoRA cho vòng sau!).
- **Kinh nghiệm thực chiến:** Đây là mẫu thiết kế **được nhà tuyển dụng đánh giá cực cao** vì biết kết hợp **rule tất định + model rẻ + batch API + kiểm chứng tự động + HITL**, rẻ hơn 10× so với ném toàn bộ 100.000 ảnh vào GPT-4o!

---

## 6. Case Study 4: Multi-Tenant LLM Gateway & Cost Router

**Yêu cầu:** Cung cấp cổng gọi LLM duy nhất cho 20 đội sản phẩm nội bộ, kiểm soát ngân sách từng đội, bảo vệ PII, failover khi OpenAI/Anthropic outage, gom log trace tập trung.

- **Các module lõi theo thứ tự request đi qua:**
  1. **Auth & Quota Middleware:** Kiểm tra virtual API key → map sang `team_id`, áp Redis Token-Bucket rate limit (RPM/TPM) và kiểm tra `monthly_budget_left`.
  2. **PII Scrubber:** Che email/CCCD/số thẻ trước khi rời khỏi VPC (giữ mapping cục bộ nếu cần hoàn nguyên ở response).
  3. **Cache Layer:** Exact cache (Redis) + optional Semantic cache (ngưỡng cao `>= 0.96`).
  4. **Model Router:** Routing theo cấu hình đội hoặc classifier độ khó (câu đơn giản → model rẻ/self-host vLLM, câu phức tạp → frontier model).
  5. **Circuit Breaker & Fallback:** Nếu provider A lỗi liên tục `> 20%` trong 30s → tự động ngắt tạm thời chuyển 100% sang provider B, định kỳ dò lại provider A (*half-open*).
  6. **Async Telemetry Queue:** Đẩy trace, token count, latency, cost vào Kafka/ClickHouse/Langfuse theo luồng nền (không làm chậm user!).

---

## 7. Checklist trước khi kết thúc một bài System Design

- [ ] Có **sơ đồ rõ ràng** tách **Offline/Ingestion** và **Online/Serving**?
- [ ] Đã đưa ra ít nhất **1 phép ước lượng số** (QPS, RAM, VRAM, hoặc $/tháng)?
- [ ] Đã nói rõ **chiến lược Evaluation** (offline golden set + online feedback)?
- [ ] Đã xử lý **lỗi & suy giảm mềm** (timeout, 429, fallback, HITL, graceful degradation)?
- [ ] Đã nhắc **bảo mật & quyền truy cập** (ACL pre-filter, PII, prompt injection, rate limit)?
- [ ] Đã trình bày rõ **trade-off** vì sao chọn phương án này thay vì phương án khác?

---

## 8. Đánh giá năng lực & Tài liệu tham khảo gốc

- 📝 **Bài tập tự luyện (Ước lượng + Code + Phân tích lỗi kiến trúc):** [exercises/exercises.md](exercises/exercises.md)
- ✅ **Lời giải chi tiết & Giải thích đáp án nhiễu:** [solutions/solutions.md](solutions/solutions.md)
- 📚 **Danh mục bài báo gốc & Tài liệu chính thống:** [references.md](references.md)

---
⬅️ [Bài 8 – Serving, Inference & LLMOps](../08-serving-inference-and-llmops/README.md) · ➡️ [Bài 10 – Dự án Portfolio & Phỏng vấn](../10-capstone-and-interviews/README.md)
