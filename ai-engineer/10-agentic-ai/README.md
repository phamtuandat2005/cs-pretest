# Module 10 – AI Agents, Tool Calling, Workflow & MCP

> **Định hướng sư phạm:** Phần lớn ứng dụng doanh nghiệp không cần một Agent tự trị không đoán trước được hành vi — chúng cần **Deterministic Workflow** (nhanh, rẻ, kiểm soát 100%), và chỉ mở quyền tự chủ **ReAct Agent** ở các bước đòi hỏi lập kế hoạch động. Module này giúp bạn **tự xây Agent Loop không dùng framework** có đầy đủ ngân sách bước/token, kiểm định JSON schema, Idempotency và lớp bảo mật **OWASP**, trước khi đi sâu vào `phases/05` và `phases/07`!

- **Kiến thức tiên quyết:** [Module 01 – Python (`Protocol`, Pydantic v2, `asyncio`)](../01-python-for-ai/README.md), [Module 08 – LLMs](../08-generative-ai-llm/README.md) và [Module 09 – RAG Engineering](../09-rag-engineering/README.md).
- **Thời lượng tự học ước tính:** ~35–42 giờ (~3.5–4 tuần với tốc độ 10 giờ/tuần).
- **Liên kết điều hướng:** ⬅️ [Module 09 – RAG Engineering](../09-rag-engineering/README.md) · [Trang chủ](../README.md) · [Roadmap](../ROADMAP.md) · ➡️ [Module 11 – AI App Engineering, MLOps & LLMOps](../11-mlops-deployment/README.md)

---

## Mục lục Học tập Module 10

### Phần 1 — Bài học Cốt lõi Tự cài đặt từ Đầu (Không dùng Framework)

| Bài | Tiêu đề bài học | Trọng tâm Kỹ thuật & Kiểm chứng Thực tế |
|---|---|---|
| **[Bài 01](lessons/01-chatbot-vs-workflow-vs-agent-and-react-from-scratch.md)** | Phân biệt **Chatbot vs Workflow vs Agent** & Tự Xây **ReAct Loop** An toàn từ Đầu | Bảng tiêu chí chọn kiến trúc; kiểm định **JSON Tool Calling**, **Idempotency key**, trần `max_steps` & **`token_budget`** (tự chạy kiểm chứng 100% không cần API trả phí!) |
| **[Bài 02](lessons/02-memory-multi-agent-mcp-and-owasp-guardrails.md)** | **Memory**, State Machine, **Multi-Agent**, Giao thức **MCP** & Phòng thủ **OWASP** | Bộ nhớ ngắn/dài hạn; *Supervisor vs Handoff*; chu trình JSON-RPC của **Model Context Protocol (`MCP`)**; quy tắc **Rule of Two** chặn *Indirect Prompt Injection* |
| **[Bài 03](lessons/03-agentic-patterns-multi-agent-a2a-agui-and-mcp-deep-dive.md)** | **5 Cấp độ Agent**, **7 Mẫu Multi-Agent**, **`MCP · A2A · AG-UI`** & Chống **Tool Overload** | 2 sơ đồ PNG trực quan; **6 Core Primitives MCP** (*Tools/Resources/Prompts/Roots/Sampling/Elicitation*); tự cài **`DynamicMCPServerManager`** lọc tool theo ngữ cảnh |

### Phần 2 — Chuyên sâu Thực chiến Đã Kiểm định (`phases/05` & `phases/07`)

- 📘 **[Chuyên đề Agents, Tool Calling, HITL & MCP](../phases/05-agents-tools-and-mcp/README.md)** · [Bài tập](../phases/05-agents-tools-and-mcp/exercises/exercises.md) · [Lời giải](../phases/05-agents-tools-and-mcp/solutions/solutions.md)
- 📘 **[Chuyên đề Evaluations, Observability & Guardrails (OWASP)](../phases/07-evals-observability-and-guardrails/README.md)** · [Bài tập](../phases/07-evals-observability-and-guardrails/exercises/exercises.md) · [Lời giải](../phases/07-evals-observability-and-guardrails/solutions/solutions.md)
- 📚 **[Tài liệu Tham khảo Chính thức](references.md)**
