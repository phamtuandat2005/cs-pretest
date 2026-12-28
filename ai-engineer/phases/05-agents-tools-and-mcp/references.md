# Tài liệu tham khảo — Bài 5: AI Agents, Tool Calling & MCP

⬅️ [Quay lại Bài 5](README.md) · 📝 [Bài tập](exercises/exercises.md) · ✅ [Lời giải](solutions/solutions.md)

---

## Bài báo nghiên cứu gốc (Original Research Papers)

1. **Yao et al. (2022)** — *ReAct: Synergizing Reasoning and Acting in Language Models* (ICLR 2023)
   - https://arxiv.org/abs/2210.03629
   - Mô hình hóa vòng lặp đan xen giữa vết suy luận (*Reasoning trace*) và hành động tương tác môi trường (*Action / Observation*), giảm bịa đặt so với Chain-of-Thought thuần túy.
2. **Yao et al. (2023)** — *Tree of Thoughts: Deliberate Problem Solving with Large Language Models* (NeurIPS 2023)
   - https://arxiv.org/abs/2305.10601
   - Mở rộng tìm kiếm không gian trạng thái lập kế hoạch (BFS/DFS + tự đánh giá nhánh) cho các bài toán suy luận đa bước.

## Tài liệu kỹ thuật & Giao thức chính thống (Official Documentation)

3. **Anthropic Engineering — Building Effective Agents**
   - https://www.anthropic.com/engineering/building-effective-agents
   - Phân biệt rõ **Workflows** (Prompt Chaining, Routing, Parallelization, Orchestrator-Workers) với **Autonomous Agents** và nguyên tắc ưu tiên kiến trúc đơn giản nhất đáp ứng bài toán.
4. **Model Context Protocol (MCP) — Official Specification & Introduction**
   - https://modelcontextprotocol.io/introduction
   - Chuẩn giao thức kết nối Host – Client – Server qua `Tools`, `Resources` và `Prompts` trên transport `stdio` và Streamable HTTP.
5. **LangGraph Official Documentation**
   - https://langchain-ai.github.io/langgraph/
   - Thiết kế đồ thị trạng thái bền vững (*durable state machine*), Checkpointer và tạm dừng/khôi phục cho **Human-in-the-Loop (HITL)**.
6. **PydanticAI Official Documentation**
   - https://ai.pydantic.dev/
   - Xác thực tham số tool kiểu mạnh, dependency injection cho ngữ cảnh xác thực (`user_ctx`) và kiểm thử agent tất định.
7. **OWASP Top 10 for Large Language Model Applications**
   - https://genai.owasp.org/llm-top-10/
   - Phân tích rủi ro `LLM01: Prompt Injection` và `LLM06: Excessive Agency` trong hệ thống Agent có quyền gọi công cụ.
