# Tài liệu tham khảo — Bài 10: Dự án Portfolio, Kiểm chứng Thực nghiệm & Phỏng vấn

⬅️ [Quay lại Bài 10](README.md) · 📝 [Bài tập tổng hợp](exercises/exercises.md) · ✅ [Lời giải](solutions/solutions.md)

---

## Chuẩn mực đánh giá, Bảo mật & Tài liệu kỹ thuật cốt lõi

1. **OWASP Top 10 for Large Language Model Applications**
   - https://genai.owasp.org/llm-top-10/
   - Khung kiểm định an toàn bắt buộc khi báo cáo chỉ số phòng thủ Adversarial / Prompt Injection trong các dự án RAG và Agent (tránh khẳng định bảo mật tuyệt đối 100%).
2. **Es et al. (2023)** — *Ragas: Automated Evaluation of Retrieval Augmented Generation*
   - https://arxiv.org/abs/2309.15217
   - Cơ sở định nghĩa và báo cáo bảng benchmark tách lớp Retrieval (`Context Recall`, `Context Precision`) và Generation (`Faithfulness`, `Answer Relevance`) trong Portfolio README.
3. **Zheng et al. (2023)** — *Judging LLM-as-a-Judge with MT-Bench and Chatbot Arena*
   - https://arxiv.org/abs/2306.05685
   - Phương pháp thiết kế thí nghiệm so sánh A/B có khử thiên lệch vị trí và hiệu chỉnh với người chấm.
4. **Anthropic Engineering — Building Effective Agents**
   - https://www.anthropic.com/engineering/building-effective-agents
   - Nguyên tắc lựa chọn độ phức tạp kiến trúc vừa đủ để giải thích quyết định thiết kế (*Design Decisions & Trade-offs*) trước hội đồng tuyển dụng.
5. **FastAPI & Docker Best Practices**
   - https://fastapi.tiangolo.com/advanced/custom-response/#streamingresponse
   - https://docs.docker.com/build/building/best-practices/
   - Tiêu chuẩn đóng gói dự án Portfolio tái lập được bằng một lệnh container hóa an toàn.
