# Bài 10. DỰ ÁN PORTFOLIO, VIẾT CV & BỘ CÂU HỎI PHỎNG VẤN AI ENGINEER

> **Mục tiêu:** Chuyển hóa toàn bộ kiến thức từ Bài 1–9 thành **bằng chứng năng lực cụ thể trên GitHub**, một **CV đánh trúng bộ lọc nhà tuyển dụng**, và sự chuẩn bị vững chắc khi bước vào vòng phỏng vấn kỹ thuật & System Design.
>
> ⬅️ [Bài 9 – AI System Design & Architecture](../09-ai-system-design/README.md) · 🏠 [Mục lục khóa học](../../README.md)

---

## 1. 4 Dự án Portfolio "ăn tiền" nhất (Thay vì làm thêm 1 chatbot cơ bản!)

> **Cảnh báo:** Rất nhiều ứng viên nộp CV ghi *"Chatbot hỏi đáp PDF dùng LangChain + OpenAI + Streamlit"*. Bạn chỉ cần **2–3 dự án sâu, có số liệu đo lường thật, có Docker & Eval Suite** là đã tạo được khác biệt rõ rệt.
>
> **⚠️ `[SỐ LIỆU MẪU GIẢ ĐỊNH]`:** Toàn bộ con số hiệu năng/chi phí trong bảng Portfolio và 2 dòng CV mẫu bên dưới (ví dụ `0.62 → 0.89`, `0.74 → 0.93`, `96.4%`, `88%`, `41%`, `55%`, `12×`, `3×`) **CHỈ LÀ MẪU MINH HỌA CÁCH TRÌNH BÀY** — *không phải kết quả benchmark thật của giáo trình*. Khi đưa vào CV/README của bạn, hãy **thay hoàn toàn bằng số đo thật từ thí nghiệm có thể tái lập**!

| Dự án | Điểm nhấn kỹ thuật (phải có trong README) | Chỉ số gợi ý cần tự benchmark & báo cáo |
|---|---|---|
| **1. Hybrid RAG Copilot** *(từ Lab 4 + 7)* | Docling parse PDF giữ bảng · Parent–Child chunk · `pgvector` + BM25 + RRF · Cross-Encoder rerank · ACL pre-filter · Incremental sync (`SHA-256`) · SSE streaming + verified citations · GitHub Actions eval gate | Bảng so sánh `Dense` vs `BM25` vs `Hybrid` vs `Hybrid+Rerank`: **Recall@5** *(vd mẫu: `0.62 → 0.89`)*, **Faithfulness** *(vd mẫu: `0.74 → 0.93`)*, **TTFT P95** *(vd mẫu: `< 600ms`)* |
| **2. Safe Ops / Support Agent (HITL)** *(từ Lab 5 + 7)* | Python/LangGraph state machine + Postgres checkpointer · Pydantic tool validation · Idempotency · HITL duyệt hoàn tiền > 500k · Loop/budget guardrail · Langfuse tracing · Bộ test adversarial prompt injection | **Task success rate**, **Tool-call accuracy**, **Tỉ lệ chặn trên bộ test adversarial đã biết** *(lưu ý: không tồn tại biện pháp chặn tuyệt đối 100% trước tấn công zero-day mới!)*, **Cost/task** |
| **3. Domain Model Distillation (QLoRA)** *(từ Lab 6)* | Dataset curation (dedup + loss masking + synthetic filter) · Fine-tune QLoRA `Qwen2.5-7B` · Merge & deploy vLLM/Ollama AWQ INT4 · So sánh trực tiếp với model lớn | Exact Match / JSON validity so với baseline, kèm chi phí và latency đo trên **cùng phần cứng và cùng tập test** *(tránh tuyên bố "rẻ hơn 12× / nhanh hơn 3×" nếu không ghi rõ điều kiện đo!)* |
| **4. Multi-Provider LLM Gateway** *(từ Lab 8)* | FastAPI async · LiteLLM/custom router · Circuit breaker fallback · Redis exact/semantic cache · Per-tenant rate limit · Prometheus/Grafana dashboard | Load test `N` concurrent reqs, **Cache hit rate**, **Failover recovery time**, P95 latency |

### Cấu trúc `README.md` chuẩn tuyển dụng cho mỗi dự án
1. **Bài toán thực tế** (2–3 câu) + **Demo GIF/video ngắn 30–60 giây**.
2. **Sơ đồ kiến trúc Mermaid** (nhìn 5 giây hiểu ngay trình độ!).
3. **Bảng kết quả Evaluation & Trade-off** (dẫn chứng số thật — *điểm cộng lớn nhất!*).
4. **Quyết định thiết kế** (*"Tại sao chọn pgvector thay vì Pinecone? Vì sao Hybrid RRF thay vì Dense-only?"*).
5. **Cách chạy lại bằng 1 lệnh** (`docker compose up --build` + `.env.example`).
6. **Những điểm đã fail & cách mình sửa** (nhà tuyển dụng cực kỳ mê đọc phần này!).

---

## 2. Cách viết CV khiến Tech Lead dừng lại đọc

**Công thức:** `[Động từ mạnh] + [Kỹ thuật cụ thể] + [Bài toán/Quy mô] + [Kết quả ĐỊNH LƯỢNG]`.

- ❌ *Viết yếu:* `"Làm chatbot hỏi đáp tài liệu bằng LangChain và OpenAI API."`
- ✅ *Viết mạnh **`[MẪU — thay số đo thật của bạn]`**:* `"Xây dựng hệ thống Hybrid RAG nội bộ (FastAPI, pgvector, BM25+RRF, bge-reranker) xử lý <X> tài liệu PDF kèm phân quyền ACL; thiết lập bộ eval <N> câu trên CI giúp tăng Recall@5 từ <A> lên <B>, giảm tỉ lệ bịa thông tin <C>% và cắt <D>% chi phí nhờ Prompt Caching + Semantic Cache."` *(Ví dụ điền giả định: 1.200+ PDF, 120 câu, `0.64 → 0.88`, `41%`, `55%`.)*

- ❌ *Viết yếu:* `"Fine-tune LLM bằng LoRA."`
- ✅ *Viết mạnh **`[MẪU — thay số đo thật của bạn]`**:* `"Chưng cất tác vụ trích xuất JSON hóa đơn tiếng Việt từ <model lớn> sang <model nhỏ> bằng QLoRA (<N> mẫu đã kiểm duyệt), đạt <X>% JSON validity/F1, giảm chi phí suy luận <Y>% và độ trễ P95 xuống <Z>ms khi deploy vLLM AWQ 4-bit trên <loại GPU>."` *(Ví dụ điền giả định: 1.500 mẫu, `96.4%`, `88%`, `420ms`.)*

---

## 3. Bộ 35+ câu hỏi phỏng vấn AI Engineer kèm đáp án mẫu súc tích

### Nhóm A — Nền tảng Python, ML/DL & LLM
1. **Kể ngắn gọn hành trình từ 1 câu text đến 1 token output của LLM?** → Tokenize (BPE → IDs) → Embedding + Positional (RoPE) → Qua $N$ khối Transformer (RMSNorm, Causal Multi-Head Self-Attention + KV Cache, FFN/SwiGLU) → Linear projection (`vocab_size`) → chia Temperature / Top-p → Softmax → Sample token mới → lặp đến `<EOS>`.
2. **Tại sao `temperature=0` vẫn có thể cho 2 kết quả khác nhau?** → Sai số cộng floating-point không kết hợp khi batch động, hoặc cơ chế routing không tất định trên các mô hình MoE.
3. **Prefill vs Decode khác nhau ở điểm nào? Bottleneck mỗi pha là gì?** → Prefill song song, *compute-bound* (quyết định TTFT). Decode tuần tự từng token, *memory-bandwidth-bound* (quyết định TPOT/TPS).
4. **Tại sao output token thường đắt hơn input token nhiều lần?** → Pha prefill tận dụng tối đa tính toán song song của GPU cho cả prompt; pha decode phải đọc lại toàn bộ trọng số model & KV cache từ HBM VRAM cho **mỗi** token sinh ra.
5. **Overfitting vs Underfitting khắc phục khác nhau ra sao?** → Underfitting (high bias): thêm đặc trưng, tăng độ phức tạp, giảm regularization. Overfitting (high variance): thêm dữ liệu/augmentation, tăng L1/L2/dropout, early stopping, giảm độ phức tạp *(xem [`../docs/04_Machine_Learning.md`](../../../docs/04_Machine_Learning.md))*.
6. **Tại sao `async def` trong FastAPI bị chậm khi gọi `requests.get()`?** → `requests` chặn luồng duy nhất của event loop khiến toàn bộ request khác phải xếp hàng chờ; phải dùng `httpx.AsyncClient`.
7. **Precision vs Recall ưu tiên cái nào khi phát hiện gian lận ngân hàng / lọc spam?** → Gian lận/bệnh nặng: ưu tiên **Recall** (tránh bỏ sót). Lọc spam/gửi thông báo tự động: ưu tiên **Precision** (tránh chặn nhầm email quan trọng).
8. **Sự khác nhau giữa BatchNorm và LayerNorm? Transformer dùng cái nào?** → BatchNorm chuẩn hóa theo batch (hỏng khi batch nhỏ/chuỗi độ dài khác nhau). LayerNorm/RMSNorm chuẩn hóa trên các đặc trưng của **từng mẫu độc lập** — Transformer dùng LayerNorm/RMSNorm.
9. **Structured Outputs có loại bỏ hoàn toàn hallucination không?** → Không, chỉ đảm bảo đúng cú pháp JSON/schema, không đảm bảo tính đúng sự thật của nội dung.
10. **Lost-in-the-Middle là gì?** → LLM chú ý tốt hơn ở đầu và cuối context dài và dễ bỏ sót dữ kiện nằm giữa; khắc phục bằng rerank gọn Top 3–8 thay vì nhồi cả trăm chunk.

### Nhóm B — Embeddings, Vector DB & RAG
11. **Khi nào Hybrid Search thắng Dense-only?** → Khi câu hỏi chứa mã lỗi, SKU, số hợp đồng, tên riêng, thuật ngữ hiếm hoặc từ viết tắt nội bộ (BM25 bắt chính xác).
12. **Vì sao dùng RRF thay vì cộng trực tiếp điểm BM25 và Cosine?** → Khác thang đo & phân phối; RRF dùng nghịch đảo thứ hạng `1/(k+rank)` ổn định và không nhạy ngoại lai.
13. **Bi-Encoder vs Cross-Encoder?** → Bi-Encoder nhanh, tiền xử lý trước (dùng Retrieve); Cross-Encoder đọc chung `(query, doc)` chính xác cao nhưng chậm (dùng Rerank Top 20–50).
14. **HNSW mạnh gì và đánh đổi gì?** → Recall cao & tìm rất nhanh, nhưng tốn nhiều RAM và build index chậm; chỉnh `efSearch` cân bằng tốc độ/recall.
15. **Parent–Child chunking giải quyết vấn đề gì?** → Giải quyết mâu thuẫn giữa *chunk nhỏ tìm chính xác* vs *chunk lớn giữ đủ ngữ cảnh trả lời*.
16. **Bạn xử lý tài liệu PDF có nhiều bảng và trang scan thế nào?** → Route theo từng trang: text thuần dùng parser nhanh; trang bảng/scan dùng Docling/Marker hoặc Vision LLM chuyển sang Markdown giữ header + số trang.
17. **Tài liệu nguồn bị sửa hoặc xóa thì RAG làm sao không trả thông tin cũ?** → Quản lý `doc_id` + `content_hash` (SHA-256) trong DB; khi đổi hash xóa sạch chunk cũ rồi insert chunk mới (hoặc version flag atomic), đồng thời invalidate cache liên quan.
18. **RAG trả lời sai — bạn chẩn đoán thế nào?** → Tuần tự: (1) File sau parse có đúng nội dung không? (2) Đã lọt Top 30 retrieval (`Recall@30`) chưa? (3) Có lên Top 5 sau rerank (`Recall@5`) chưa? (4) Cuối cùng mới sửa prompt/generation (`Faithfulness`).
19. **Làm sao phân quyền tài liệu trong hệ thống RAG đa phòng ban?** → Pre-filter metadata ACL (`allowed_roles`/`tenant_id`) ngay trong truy vấn Vector DB bằng quyền lấy từ JWT — không bao giờ để LLM tự lọc!
20. **Khi nào KHÔNG nên dựng RAG?** → Kho tài liệu nhỏ vừa context (< 50k–100k token, dùng long-context + prompt caching), hoặc câu hỏi dạng đếm/tổng hợp toàn bảng (`SUM/COUNT/GROUP BY` → dùng Text-to-SQL).

### Nhóm C — Agents, Tool Calling, MCP & Bảo mật
21. **Workflow vs Autonomous Agent khác gì nhau?** → Workflow do code điều phối luồng định sẵn (tin cậy, rẻ); Agent để LLM tự quyết gọi tool và số bước (linh hoạt cho bài toán mở, nhưng khó dự đoán & dễ lỗi hơn).
22. **Kể 4 chốt chặn an toàn bắt buộc cho 1 Agent loop?** → `max_steps`, token/cost budget, phát hiện lặp cuộc gọi sau khi chuẩn hóa JSON (`sort_keys=True`), Pydantic validation + cắt ngắn tool output, và **HITL** cho hành động có tác động phụ.
23. **Vì sao không nên để `user_id` trong JSON schema của tool?** → Nguy cơ Prompt Injection/IDOR; luôn inject `user_id` và `role` từ token xác thực phía server.
24. **Nếu tool bị lỗi validation tham số, bạn nên trả về gì cho LLM?** → Trả JSON lỗi chi tiết, dễ hiểu chỉ rõ field sai & định dạng đúng để model tự sửa ở lượt gọi kế tiếp (không throw làm crash vòng lặp).
25. **MCP là gì và giải quyết bài toán nào?** → Model Context Protocol — giao thức chuẩn hóa kết nối AI app với nguồn dữ liệu/tool (`Tools`, `Resources`, `Prompts`), giảm tích hợp từ $M\times N$ xuống $M+N$.
26. **Indirect Prompt Injection là gì và phòng chống ra sao?** → Chỉ thị độc ẩn trong dữ liệu ngoài (web, email, PDF) lừa agent thực hiện hành động sai. Phòng thủ: phân tách delimiter, Rule of Two, chặn egress, kiểm quyền ở code & bắt duyệt HITL.
27. **Tại sao cần checkpointer DB cho Agent production?** → Để tạm dừng chờ người duyệt (HITL) trong nhiều giờ/ngày và resume chính xác state khi pod/server restart.

### Nhóm D — Fine-Tuning, Evals, LLMOps & System Design
28. **So sánh Prompting vs RAG vs Fine-Tuning?** → RAG cho kiến thức mới/thay đổi; Fine-tuning cho văn phong, format, kỹ năng hẹp hoặc distillation giảm chi phí/latency xuống model nhỏ; thường kết hợp cả RAG + Fine-tuning.
29. **Giải thích cơ chế LoRA, DoRA & QLoRA?** → LoRA đóng băng $W_0$, chỉ học cập nhật hạng thấp $\frac{\alpha}{r}BA$ (khởi tạo $B=0$, $A$ ngẫu nhiên). DoRA tách thêm vector biên độ $\mathbf{m}$ và hướng $V + \Delta V$ để cập nhật độc lập như full fine-tuning. QLoRA nén thêm $W_0$ xuống 4-bit NF4 → fine-tune 7B–8B thường cần ~8–14 GB VRAM (tùy context và batch).
30. **Catastrophic forgetting khi fine-tune là gì và tránh ra sao?** → Mất năng lực tổng quát cũ do học quá mức vào dataset hẹp; tránh bằng LR nhỏ, ít epoch (1–3), LoRA và trộn replay data tổng quát.
31. **DPO khác gì RLHF (PPO)?** → DPO bỏ bước train Reward Model và vòng lặp RL phức tạp, tối ưu trực tiếp trên cặp `(chosen, rejected)` bằng hàm loss ổn định hơn nhiều.
32. **Faithfulness vs Answer Relevance?** → Faithful = không bịa ngoài context; Relevant = trả lời đúng trọng tâm câu hỏi (có thể trung thực nhưng lạc đề!).
33. **Kể 3 bias của LLM-as-a-Judge và cách giảm?** → Position bias (chấm đảo A/B), Verbosity bias (rubric phạt dài dòng), Self-enhancement (dùng judge khác họ) + hiệu chỉnh độ đồng thuận với nhãn người chấm (Cohen's Kappa).
34. **Kể 4 cách cắt giảm chi phí LLM API mà không hy sinh chất lượng?** → Model routing (rẻ cho câu dễ, đắt cho câu khó), Prompt caching, Exact/Semantic caching, rút ngắn context & output, dùng Batch API cho việc offline (-50%), hoặc distill sang model 7B self-host.
35. **PagedAttention & Continuous Batching trong vLLM giúp gì?** → PagedAttention chống phân mảnh KV Cache (tăng mạnh batch đồng thời); Continuous Batching nhét request mới ngay từng bước token khi request cũ kết thúc (tối đa GPU utilization).
36. **Shadow vs Canary deployment khác nhau thế nào?** → **Shadow** chạy ngầm model mới trên bản sao traffic để log/so sánh chất lượng mà chưa trả kết quả cho user; *lưu ý không "an toàn tuyệt đối"* vì vẫn tốn thêm chi phí/quota API, tranh chấp tài nguyên GPU/rate limit, và có thể gây tác dụng phụ nghiêm trọng nếu các **write tool** (gửi email, hoàn tiền, sửa DB) không được mock/chặn ở chế độ shadow. **Canary** đẩy một phần nhỏ traffic thật (vd 5–10%) cho user để đo phản ứng thực tế trước khi mở rộng.
37. **Câu hỏi hành vi: *"Hãy kể về 1 lần hệ thống AI của bạn chạy sai ngoài dự đoán và cách bạn xử lý?"*** → Luôn trả lời theo cấu trúc **STAR**: Tình huống & triệu chứng đo được → Cách tách lớp debug (data/retrieval/prompt/model) → Giải pháp gốc rễ + **bổ sung case đó vào Golden Eval Set** để phát hiện sớm nếu lỗi tái diễn!

---

## 4. Kế hoạch 30 ngày sẵn sàng nộp đơn & đi phỏng vấn

- **Tuần 1:** Hoàn thiện **Dự án 1 (Hybrid RAG)** có bảng benchmark + Docker + CI eval suite chạy xanh.
- **Tuần 2:** Hoàn thiện **Dự án 2 (Safe Agent + HITL + Tracing)** hoặc **Dự án 3 (QLoRA Distillation)** — quay video demo 45 giây gắn lên README & LinkedIn.
- **Tuần 3:** Chốt CV 1 trang chuẩn công thức số liệu định lượng → bắt đầu gửi đơn mỗi ngày **5–10 công ty phù hợp** (tránh rải CV mù quáng, chỉnh nhẹ keyword theo JD).
- **Tuần 4:** Luyện trả lời thành tiếng **37 câu hỏi ở mục 3** (mỗi câu ~60–90 giây) + tự vẽ lại **4 sơ đồ System Design ở Bài 9** trên giấy trắng trong 30 phút không nhìn tài liệu!

---

> **Lời kết:** Đừng đợi *"học hết mọi thứ"* mới dám nộp CV — ngay cả Senior AI Engineer cũng tra tài liệu hàng ngày. Chỉ cần bạn hiểu chắc bản chất, có **2–3 dự án thực sự chạy được với số liệu đánh giá rõ ràng**, biết thẳng thắn thừa nhận giới hạn và giải thích mạch lạc các **trade-off**, bạn hoàn toàn tự tin chinh phục vị trí AI Engineer! Chúc bạn học tốt và phỏng vấn thành công! 🚀

---

## 5. Đánh giá năng lực tổng hợp & Tài liệu tham khảo gốc

- 📝 **Bài tập tổng hợp (Ablation Study + Release Gate Code + Phân tích lỗi thực nghiệm):** [exercises/exercises.md](exercises/exercises.md)
- ✅ **Lời giải chi tiết & Giải thích đáp án nhiễu:** [solutions/solutions.md](solutions/solutions.md)
- 📚 **Danh mục chuẩn mực & Tài liệu chính thống:** [references.md](references.md)

---
⬅️ [Bài 9 – AI System Design & Architecture](../09-ai-system-design/README.md) · 🏠 [Mục lục khóa học](../../README.md)
