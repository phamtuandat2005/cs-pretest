# Tài liệu tham khảo — Bài 9: AI System Design & Architecture

⬅️ [Quay lại Bài 9](README.md) · 📝 [Bài tập](exercises/exercises.md) · ✅ [Lời giải](solutions/solutions.md)

---

## Bài báo & Tài liệu kiến trúc nền tảng

1. **Kwon et al. (2023)** — *Efficient Memory Management for Large Language Model Serving with PagedAttention* (ACM SOSP 2023)
   - https://arxiv.org/abs/2309.06180
   - Cơ sở tính toán dung lượng KV Cache, thông lượng batching và kiến trúc bộ nhớ cho tầng LLM Serving.
2. **Malkov & Yashunin (2018)** — *Efficient and robust approximate nearest neighbor search using Hierarchical Navigable Small World graphs*
   - https://arxiv.org/abs/1603.09320
   - Cơ sở ước lượng bộ nhớ RAM của đồ thị HNSW theo số chiều $d$ và bậc liên kết $M$.
3. **Lewis et al. (2020)** — *Retrieval-Augmented Generation for Knowledge-Intensive NLP Tasks*
   - https://arxiv.org/abs/2005.11401
   - Tách biệt luồng cập nhật tri thức phi tham số (Ingestion) và luồng sinh câu trả lời có căn cứ (Online Query).
4. **Anthropic Engineering — Building Effective Agents**
   - https://www.anthropic.com/engineering/building-effective-agents
   - Các mẫu thiết kế hệ thống phân tầng (Routing, Cascade, Orchestrator-Workers, Human-in-the-Loop).
5. **OWASP Top 10 for Large Language Model Applications**
   - https://genai.owasp.org/llm-top-10/
   - Khung kiểm tra mô hình mối đe dọa (*threat modeling*) bắt buộc trong mọi thiết kế hệ thống AI doanh nghiệp.
6. **OpenTelemetry Official Documentation**
   - https://opentelemetry.io/docs/
   - Thiết kế telemetry bất đồng bộ cho Multi-Tenant AI Gateway.
