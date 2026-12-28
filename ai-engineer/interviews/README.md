# Interviews Hub — Luyện phỏng vấn AI Engineer theo từng vòng

> Toàn bộ **37 câu hỏi kỹ thuật kèm đáp án mẫu** nằm trong [Phase 10](../phases/10-capstone-and-interviews/README.md#3-bộ-35-câu-hỏi-phỏng-vấn-ai-engineer-kèm-đáp-án-mẫu-súc-tích). Trang này giúp bạn luyện theo **đúng cấu trúc 4 vòng tuyển dụng thực tế**.
>
> ⬅️ [Về trang chủ AI Engineer](../README.md)

## Cấu trúc 4 vòng phỏng vấn chuẩn

| Vòng | Thời lượng | Mục tiêu nhà tuyển dụng | Tài liệu ôn tập trọng tâm |
|---|---|---|---|
| **1. Screening** | 20–30' | Xem bạn hiểu đúng vai trò & dự án thật hay chỉ dùng wrapper bề nổi | [README – Vai trò AI Engineer](../README.md) · [Projects](../projects/README.md) |
| **2. Live Coding / Practical** | 45–60' | Python sạch, async/retry, BM25/RRF, eval runner, debug bug RAG/Agent | Code mẫu & giải thích hàm trong [Phase 01–08](../README.md#toàn-bộ-chương-trình-học-10-phases) |
| **3. AI System Design** | 45–60' | Vẽ kiến trúc end-to-end, ước lượng QPS/Cost/VRAM, nêu rõ trade-off & safety | [Phase 09](../phases/09-ai-system-design/README.md) · [Cheatsheets](../cheatsheets/README.md) |
| **4. Deep Dive & Behavioral** | 30–45' | Cách bạn xử lý sự cố production (STAR), đo lường tác động, làm việc nhóm | [Phase 07](../phases/07-evals-observability-and-guardrails/README.md) · [Phase 10](../phases/10-capstone-and-interviews/README.md) |

## Rubric tự chấm khi Mock Interview

- [ ] **Nói rõ giả định trước khi giải** (quy mô, latency, bảo mật, ngân sách)?
- [ ] **Tự viết được bản từ đầu** thay vì chỉ kể tên framework?
- [ ] **Gắn metric định lượng phù hợp với bài toán** (`Recall@5`, `Faithfulness`, `TTFT P95`, `USD/1k req`) kèm điều kiện đo?
- [ ] **Nêu được ít nhất 2 failure modes & cách khắc phục** cho thiết kế của mình?
- [ ] **Nói rõ trade-off** (*được gì — mất gì*) cho mỗi lựa chọn kiến trúc?
- [ ] **Đề cập bảo mật** (ACL pre-filter, PII, prompt injection, HITL)?

## 5 đề bài Take-home thường gặp để tự luyện trong 4 giờ

1. Dựng FastAPI service nhận câu hỏi + stream SSE, có retry/backoff & unit test mock.
2. Cho 20 tài liệu có mã sản phẩm + bảng biểu → xây Hybrid RAG (BM25+Dense+RRF) + báo cáo `Recall@5`.
3. Viết agent loop an toàn 3 tool (có 1 tool rủi ro cần HITL) + chặn prompt injection cơ bản.
4. Thiết kế bộ eval 30 câu (gồm câu ngoài phạm vi phải từ chối) chạy được trong 1 lệnh CLI.
5. So sánh Prompting vs Fine-tune QLoRA trên 1 tác vụ trích xuất JSON (bảng F1 / latency / cost).
