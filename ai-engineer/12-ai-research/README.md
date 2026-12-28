# Module 12 – Nghiên cứu AI, Thiết kế Thực nghiệm & AI Có Trách nhiệm

> **Định hướng sư phạm:** Khi bước sang trình độ Senior / Researcher, thách thức lớn nhất không còn là *làm sao để chạy code*, mà là **biết cách đọc phản biện một bài báo khoa học mới trong 30 phút**, **thiết kế thực nghiệm Ablation Study công bằng**, **kiểm định xem chênh lệch `+0.8%` là cải tiến thật hay chỉ là nhiễu hạt giống ngẫu nhiên (*seed noise*)**, và xây dựng hệ thống **tôn trọng quyền riêng tư, công bằng và an toàn AI (*Responsible AI*)**!

- **Kiến thức tiên quyết:** [Module 03 – Bài 06 (Evaluation & Leakage)](../03-advanced-machine-learning/README.md) và [Module 08 – LLMs](../08-generative-ai-llm/README.md).
- **Thời lượng tự học ước tính:** ~25–30 giờ (~2.5–3 tuần với tốc độ 10 giờ/tuần).
- **Liên kết điều hướng:** ⬅️ [Module 11 – MLOps & LLMOps](../11-mlops-deployment/README.md) · [Trang chủ](../README.md) · [Roadmap](../ROADMAP.md) · ➡️ [Module 13 – AI System Design & 7 Capstone Projects](../13-practical-projects/README.md)

---

## Mục lục 3 Bài học trong Module 12

| Bài | Tiêu đề bài học | Trọng tâm Khoa học & Kiểm chứng |
|---|---|---|
| **[Bài 01](lessons/01-reading-papers-ablation-and-reproducibility.md)** | Đọc Phản biện Paper (3-Pass Method), **Ablation Study** & **Kiểm định Ý nghĩa Thống kê** | Quy trình 3 lượt đọc; thiết kế **Ablation Table** cô lập từng biến; tự cài **Paired Bootstrap Test** chứng minh sự khác biệt giữa cải tiến thật vs may rủi ngẫu nhiên |
| **[Bài 02](lessons/02-ai-safety-privacy-and-responsible-ai.md)** | **AI Safety, Quyền riêng tư (PII Redaction), Bias & Responsible AI** | Quy tắc ẩn danh dữ liệu **PII** trước khi gửi API LLM; đo công bằng nhóm (*Demographic Parity / Equal Opportunity*); rủi ro *Data Contamination* & *Governance* |
| **[Bài tập & Lời giải](exercises/module-12-exercises.md)** | Bài tập Thực hành & [Lời giải Chi tiết](solutions/module-12-solutions.md) | Starter Code kiểm định Bootstrap, PII Redactor & Trắc nghiệm phản biện nghiên cứu |

- 📚 **[Tài liệu Tham khảo Chính thức](references.md)**
