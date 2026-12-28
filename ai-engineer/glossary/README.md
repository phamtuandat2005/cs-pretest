# Glossary — Từ điển thuật ngữ AI Engineer (Hiểu lầm vs Thực tế)

> Học theo format **Key Terms** của `ai-engineering-from-scratch`: *mọi người hay nói sai thế nào ↔ thực chất nó có nghĩa gì*.
>
> ⬅️ [Về trang chủ AI Engineer](../README.md)

| Thuật ngữ | Hiểu lầm phổ biến | Ý nghĩa chính xác thực tế |
|---|---|---|
| **Token** | "1 token = 1 từ" | Một mảnh ký tự/byte do tokenizer (BPE/Unigram) cắt ra; tiếng Việt có dấu thường tốn nhiều token hơn tiếng Anh cùng số từ (mức chênh lệch phụ thuộc bộ từ vựng của từng model). |
| **TTFT** | "Tốc độ chạy của chatbot" | *Time To First Token* — thời gian chờ từ lúc gửi đến khi hiện chữ đầu tiên (chịu ảnh hưởng bởi **Prefill**). |
| **TPOT / TPS** | Giống TTFT | Thời gian giữa 2 token liên tiếp / số token sinh mỗi giây (chịu ảnh hưởng bởi **Decode** & băng thông VRAM). |
| **Temperature = 0** | "Chắc chắn 100% giống hệt nhau mọi lúc" | Gần greedy nhất, nhưng vẫn có thể lệch nhẹ do phép cộng song song FP và kiến trúc MoE trên GPU. |
| **Prompt Caching** | "Lưu lại câu trả lời cũ" | Lưu **KV Cache** của *tiền tố prompt tĩnh* để bỏ qua tính toán prefill lặp lại (khác với Semantic/Exact Cache!). |
| **Structured Outputs** | "Hết hallucination hoàn toàn" | Chỉ ép đúng **cú pháp/schema JSON** (constrained decoding), **không** đảm bảo sự thật bên trong. |
| **Hybrid Search** | "Gọi 2 Vector DB khác nhau" | Kết hợp tìm kiếm từ khóa (**BM25/Sparse**) + ngữ nghĩa (**Dense**) rồi gộp hạng (thường bằng **RRF**). |
| **Reranker** | "Một model embedding xịn hơn" | **Cross-Encoder** đọc đồng thời `(query, doc)` để chấm điểm tương tác sâu trên top 20–50 ứng viên. |
| **Lost in the Middle** | "Model quên đoạn cuối" | LLM chú ý tốt ở **đầu và cuối** context nhưng hay bỏ sót dữ liệu nằm ở **giữa** prompt dài. |
| **Context Engineering** | "Mẹo viết câu lệnh dài hơn" | Kỹ thuật chọn lọc, sắp xếp, nén & kiểm soát toàn bộ thông tin đưa vào cửa sổ ngữ cảnh cho từng request. |
| **AI Agent** | "Cứ gọi OpenAI API là Agent" | Hệ thống dùng LLM **tự quyết định vòng lặp hành động/tool** cho tới khi đạt mục tiêu (khác Workflow cố định). |
| **MCP** | "Một framework agent giống LangChain" | *Model Context Protocol* — giao thức chuẩn kết nối AI host với `Tools`, `Resources`, `Prompts` bên ngoài. |
| **HITL** | "Con người làm hết" | *Human-in-the-Loop* — tạm dừng ở các thao tác rủi ro cao để con người bấm duyệt rồi hệ thống resume. |
| **LoRA / QLoRA** | "Train lại toàn bộ LLM trên laptop" | Đóng băng trọng số gốc $W_0$ (QLoRA nén thêm 4-bit NF4) và chỉ học ma trận cập nhật hạng thấp $\frac{\alpha}{r}BA$. |
| **DoRA** | "Một biến thể lượng tử hóa giống QLoRA" | Tách trọng số thành **biên độ ($\mathbf{m}$)** và **hướng ($V$)** rồi gắn LoRA vào thành phần hướng để tiệm cận hành vi cập nhật của Full Fine-Tuning (có thể kết hợp 4-bit thành QDoRA). |
| **DPO** | "Thay thế hoàn toàn SFT" | Thường chạy **sau** SFT để căn chỉnh theo sở thích trên cặp `(chosen, rejected)` mà không cần huấn luyện Reward Model riêng hay vòng lặp PPO. |
| **Faithfulness** | "Câu trả lời đúng ý user" | Mọi khẳng định trong câu trả lời **được hỗ trợ bởi context truy xuất** (khác *Answer Relevance*!). |
| **LLM-as-a-Judge** | "Chấm điểm khách quan tuyệt đối" | Dễ chịu các thiên lệch (*position, verbosity, self-enhancement*) → cần kiểm định và hiệu chỉnh độ đồng thuận với mẫu người chấm tay. |
| **PagedAttention** | "Nén model xuống 4-bit" | Kỹ thuật quản lý **KV Cache** dạng trang không liên tục trong vLLM để chống phân mảnh VRAM. |
| **Continuous Batching** | "Tăng batch size cố định lên 64" | Chèn request mới ngay ở **từng bước token** khi request cũ xong, tránh GPU ngồi chờ câu dài nhất. |
| **Indirect Prompt Injection** | "User gõ bậy vào ô chat" | Lệnh độc ẩn **bên trong dữ liệu ngoài** (web, PDF, email) mà LLM/Agent vô tình đọc phải và làm theo. |
