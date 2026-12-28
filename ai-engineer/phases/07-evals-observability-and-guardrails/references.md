# Tài liệu tham khảo — Bài 7: Evaluation, Observability & Guardrails

⬅️ [Quay lại Bài 7](README.md) · 📝 [Bài tập](exercises/exercises.md) · ✅ [Lời giải](solutions/solutions.md)

---

## Bài báo nghiên cứu gốc (Original Research Papers)

1. **Es et al. (2023)** — *Ragas: Automated Evaluation of Retrieval Augmented Generation* (EACL 2024)
   - https://arxiv.org/abs/2309.15217
   - Định nghĩa bộ độ đo tách lớp Retrieval và Generation cho RAG: *Context Precision*, *Context Recall*, *Faithfulness* (tách câu trả lời thành các mệnh đề nguyên tử rồi kiểm chứng trên context) và *Answer Relevance*.
2. **Zheng et al. (2023)** — *Judging LLM-as-a-Judge with MT-Bench and Chatbot Arena* (NeurIPS 2023 Datasets & Benchmarks)
   - https://arxiv.org/abs/2306.05685
   - Phân tích hệ thống 3 thiên lệch lớn của LLM-as-a-Judge (*Position Bias*, *Verbosity Bias*, *Self-Enhancement Bias*) và quy trình đối chiếu với giám khảo con người.
3. **Järvelin & Kekäläinen (2002)** — *Cumulated gain-based evaluation of IR techniques* (*ACM Transactions on Information Systems*, 20(4), 422–446).
   - Công thức chuẩn của **DCG** và **NDCG** cho đánh giá xếp hạng đa mức liên quan.
4. **Cohen (1960)** — *A Coefficient of Agreement for Nominal Scales* (*Educational and Psychological Measurement*, 20(1), 37–46).
   - Hệ số **Cohen's Kappa** ($\kappa$) hiệu chỉnh xác suất trùng khớp ngẫu nhiên khi đo độ đồng thuận giữa hai người chấm (hoặc giữa người và LLM Judge).

## Tiêu chuẩn bảo mật & Giám sát chính thống (Official Standards & Docs)

5. **OWASP Top 10 for Large Language Model Applications**
   - https://genai.owasp.org/llm-top-10/
   - Danh mục chuẩn ngành về các lỗ hổng bảo mật ứng dụng LLM (`Prompt Injection`, `Sensitive Information Disclosure`, `Improper Output Handling`, `Excessive Agency`, `Unbounded Consumption`).
6. **OpenTelemetry Official Documentation**
   - https://opentelemetry.io/docs/
   - Chuẩn mở về phân tách `Trace` và `Span`, truyền ngữ cảnh phân tán (*context propagation*) cho hệ thống microservice và AI observability.
