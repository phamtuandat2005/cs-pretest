# Bài 02. Memory, Multi-Agent, Giao thức MCP & Phòng thủ OWASP

> **Một câu tóm tắt cốt lõi:** Khi gắn công cụ thực thi (**Tool Calling**) và đọc dữ liệu bên ngoài (**Web / Email / RAG**) vào cùng một Agent, mối đe dọa lớn nhất không phải câu trả lời sai mà là **Indirect Prompt Injection** (một email độc hại bí mật ra lệnh cho Agent gửi dữ liệu công ty ra ngoài!). **MCP** chuẩn hóa giao tiếp công cụ, còn **Rule of Two & HITL** bảo vệ an toàn hệ thống!

- **Mục tiêu học tập (Learning Objectives):**
  - Phân loại 3 tầng **Memory** cho Agent: *Short-term Working Context*, *Episodic / Conversation Checkpoints*, và *Long-term Semantic Memory*.
  - Hiểu mô hình **Model Context Protocol (`MCP`)** (`Host` $\leftrightarrow$ `Client` $\leftrightarrow$ `Server`) qua bản tin **JSON-RPC 2.0** (`tools/list`, `tools/call`).
  - Áp dụng **OWASP LLM Rule of Two**: một Agent tự động **không bao giờ** đồng thời giữ cả 3 quyền: `(1) đọc đầu vào không tin cậy`, `(2) truy cập dữ liệu mật / công cụ ghi có tác động ngoài`, và `(3) tự hành động không qua con người phê duyệt (HITL)`.
- **Kiến thức tiên quyết (Prerequisites):** [Bài 01 – ReAct Loop](01-chatbot-vs-workflow-vs-agent-and-react-from-scratch.md).
- **Thời lượng tự học ước tính:** ~65 phút.

---

## 1. Kiến trúc `MCP` (Model Context Protocol) & Tự kiểm định Bộ lọc An toàn Tool

```mermaid
flowchart LR
    User["Người dùng"] --> Host["AI Host App (IDE / Chatbot)"]
    Host --> Client["MCP Client"]
    Client -->|"JSON-RPC 2.0: tools/list & tools/call<br/>(stdio hoặc Streamable HTTP)"| ServerA["MCP Server: PostgreSQL (Read-Only)"]
    Client -->|"JSON-RPC 2.0"| ServerB["MCP Server: GitHub / Ticketing"]
    Policy{"HITL & Rule-of-Two Gate<br/>(Chặn công cụ ghi rủi ro cao!)"} --> ServerB
```

```python
from __future__ import annotations


def enforce_tool_policy(
    tool_name: str,
    context_has_untrusted_input: bool,
    tool_is_side_effect_external: bool,
    human_approved: bool,
) -> tuple[bool, str]:
    """Áp dụng Rule-of-Two Guardrail: chặn thực thi tự động nếu vừa đọc nguồn lạ vừa gọi tool ghi ngoài mà thiếu HITL."""
    if context_has_untrusted_input and tool_is_side_effect_external and not human_approved:
        return False, f"BLOCKED_HITL_REQUIRED:{tool_name}"
    return True, "ALLOWED"


def handle_mcp_jsonrpc(request: dict[str, object]) -> dict[str, object]:
    """Mô phỏng trình xử lý tối giản JSON-RPC 2.0 của một MCP Server (tools/list & tools/call)."""
    req_id = request.get("id")
    method = request.get("method")
    if method == "tools/list":
        return {
            "jsonrpc": "2.0",
            "id": req_id,
            "result": {"tools": [{"name": "get_order_status", "inputSchema": {"type": "object"}}]},
        }
    if method == "tools/call":
        params = request.get("params", {})
        if isinstance(params, dict) and params.get("name") == "get_order_status":
            return {"jsonrpc": "2.0", "id": req_id, "result": {"content": [{"type": "text", "text": "SHIPPED"}]}}
    return {"jsonrpc": "2.0", "id": req_id, "error": {"code": -32601, "message": f"Method/Tool not found: {method}"}}


if __name__ == "__main__":
    # 1. Đọc email khách lạ (untrusted) + tự gửi email chuyển khoản ra ngoài -> BẮT BUỘC CHẶN!
    ok, reason = enforce_tool_policy("send_wire_email", context_has_untrusted_input=True, tool_is_side_effect_external=True, human_approved=False)
    assert not ok and "BLOCKED_HITL_REQUIRED" in reason
    # Khi có xác nhận con người (HITL = True) -> cho phép!
    assert enforce_tool_policy("send_wire_email", True, True, True)[0] is True

    # 2. Kiểm chứng MCP JSON-RPC 2.0 tools/list và tools/call
    r1 = handle_mcp_jsonrpc({"jsonrpc": "2.0", "id": 1, "method": "tools/list"})
    r2 = handle_mcp_jsonrpc({"jsonrpc": "2.0", "id": 2, "method": "tools/call", "params": {"name": "get_order_status"}})
    assert r1["result"]["tools"][0]["name"] == "get_order_status"
    assert r2["result"]["content"][0]["text"] == "SHIPPED"
    print("Lesson 02 MCP & Rule-of-Two Guardrail verified!")
```

- **Đọc tiếp chuyên sâu:** Xem trọn bộ **Multi-Agent Handoff / Supervisor, OpenTelemetry Tracing & OWASP Top 10** tại [Chuyên đề Phase 05](../../phases/05-agents-tools-and-mcp/README.md) và [Chuyên đề Phase 07](../../phases/07-evals-observability-and-guardrails/README.md).

---
⬅️ [Bài 01 – ReAct Loop An toàn](01-chatbot-vs-workflow-vs-agent-and-react-from-scratch.md) · 📘 [Tiếp tục Deep-Dive tại Phase 05](../../phases/05-agents-tools-and-mcp/README.md)
