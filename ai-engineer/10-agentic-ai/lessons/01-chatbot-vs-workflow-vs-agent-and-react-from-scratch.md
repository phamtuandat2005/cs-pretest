# Bài 01. Chatbot vs Workflow vs Agent & Tự Xây ReAct Loop An toàn từ Đầu

> **Một câu tóm tắt cốt lõi:** Hãy luôn bắt đầu từ giải pháp **đơn giản và tất định nhất**: chỉ dùng **Agent tự trị** khi *chuỗi bước xử lý thực sự không thể biết trước tại thời điểm viết code* — và mọi vòng lặp Agent đưa ra ngoài môi trường thật bắt buộc phải có **3 chốt phanh cứng**: `max_steps`, `token_budget` và **xác thực Schema + `Idempotency`**.

- **Mục tiêu học tập (Learning Objectives):**
  - Phân biệt rõ 3 cấp độ hệ thống AI: **Chatbot** (1 lượt hỏi–đáp), **Workflow** (đồ thị bước cố định định nghĩa sẵn bằng code) và **Agent** (LLM tự quyết định chọn công cụ, quan sát kết quả và lặp lại tới khi hoàn thành mục tiêu).
  - Tự cài đặt **Safe ReAct Agent Loop từ đầu** (không dùng framework, không cần gọi API trả phí nhờ bộ lập kế hoạch giả lập tất định) kiểm chứng đầy đủ: trích xuất/kiểm định **JSON Tool Call**, chặn vòng lặp vô hạn (`max_steps`), chặn cháy tiền (`token_budget`), và **`idempotency_key`** tránh trừ tiền/tạo đơn trùng lặp!
- **Kiến thức tiên quyết (Prerequisites):** [Module 01 – Chương 01 & 02 (OOP, Pydantic, Exceptions)](../../01-python-for-ai/README.md).
- **Thời lượng tự học ước tính:** ~75 phút.

---

## 1. Bảng Quyết định Kiến trúc: Chatbot vs Workflow vs Agent

| Tiêu chí | **Chatbot** | **Deterministic Workflow** | **Autonomous Agent (ReAct)** |
|---|---|---|---|
| Ai điều khiển luồng chạy? | Không có luồng tool | **Lập trình viên** (`Step A → Step B → if/else`) | **LLM** tự quyết gọi tool nào tiếp theo |
| Chi phí & Độ trễ | Thấp, 1 lần gọi LLM | Ổn định, đoán trước được | Biến thiên mạnh (2–15× lượt gọi LLM!) |
| Độ tin cậy sản xuất | Trung bình | **Rất cao (dễ test & kiểm toán)** | Khó kiểm thử quỹ đạo; dễ mắc kẹt lặp tool |
| Khi nào nên chọn? | Hỏi đáp FAQ / RAG đơn giản | Quy trình có chuẩn rõ (duyệt hóa đơn, tóm tắt email → lưu DB) | Tác vụ mở đa bước (debug code, nghiên cứu tổng hợp tài liệu) |

---

## 2. Triển khai Từ Đầu: `SafeReActAgent` (Mock LLM + Tool Registry + Idempotency + Budget)

```python
from __future__ import annotations
from dataclasses import dataclass, field
import json
from typing import Callable


@dataclass
class AgentState:
    steps_used: int = 0
    tokens_used: int = 0
    executed_keys: set[str] = field(default_factory=set)
    trace: list[dict[str, object]] = field(default_factory=list)


def run_safe_react_agent(
    user_query: str,
    tools: dict[str, Callable[[dict[str, object]], str]],
    llm_step_fn: Callable[[list[dict[str, object]]], tuple[str, int]],
    max_steps: int = 4,
    max_token_budget: int = 500,
) -> tuple[str, AgentState]:
    """Vòng lặp ReAct an toàn không dùng framework: Parse JSON chặt -> Check Schema -> Idempotency -> Budget."""
    state = AgentState()
    messages: list[dict[str, object]] = [{"role": "user", "content": user_query}]

    for _ in range(max_steps):
        state.steps_used += 1
        raw_reply, step_tokens = llm_step_fn(messages)
        state.tokens_used += step_tokens
        if state.tokens_used > max_token_budget:
            return "STOP_TOKEN_BUDGET_EXCEEDED", state

        try:
            action = json.loads(raw_reply)
        except json.JSONDecodeError as exc:
            # Gửi lỗi định dạng ngược lại cho LLM tự sửa ở bước sau (có giới hạn max_steps!)
            messages.append({"role": "tool_error", "content": f"JSON không hợp lệ: {exc}"})
            continue

        if action.get("type") == "final":
            return str(action.get("answer", "")), state

        if action.get("type") == "tool_call":
            tool_name = str(action.get("tool", ""))
            args = action.get("args", {})
            idem_key = str(action.get("idempotency_key", ""))
            if tool_name not in tools or not isinstance(args, dict):
                messages.append({"role": "tool_error", "content": f"Tool không tồn tại hoặc args sai: {tool_name}"})
                continue
            if idem_key and idem_key in state.executed_keys:
                observation = f"SKIPPED_DUPLICATE:{idem_key}"
            else:
                observation = tools[tool_name](args)
                if idem_key:
                    state.executed_keys.add(idem_key)

            state.trace.append({"tool": tool_name, "args": args, "obs": observation})
            messages.append({"role": "observation", "content": observation})
            continue

        messages.append({"role": "tool_error", "content": "Trường 'type' chỉ chấp nhận 'tool_call' hoặc 'final'"})

    return "STOP_MAX_STEPS_REACHED", state


if __name__ == "__main__":
    refund_calls = {"count": 0}
    def issue_refund(args: dict[str, object]) -> str:
        refund_calls["count"] += 1
        return f"REFUNDED {args['amount']} for {args['order_id']}"

    # Kịch bản mô phỏng LLM cố tình gọi lặp cùng 1 giao dịch hoàn tiền 2 lần (có cùng idempotency_key!)
    scripted_replies = [
        (json.dumps({"type": "tool_call", "tool": "refund", "args": {"order_id": "OD9", "amount": 100}, "idempotency_key": "k_od9"}), 60),
        (json.dumps({"type": "tool_call", "tool": "refund", "args": {"order_id": "OD9", "amount": 100}, "idempotency_key": "k_od9"}), 60),
        (json.dumps({"type": "final", "answer": "Đã hoàn tiền thành công cho đơn OD9."}), 40),
    ]
    idx = {"i": 0}
    def mock_llm(_msgs: list[dict[str, object]]) -> tuple[str, int]:
        reply = scripted_replies[idx["i"]]
        idx["i"] += 1
        return reply

    ans, st = run_safe_react_agent("Hoàn tiền đơn OD9", {"refund": issue_refund}, mock_llm, max_steps=5, max_token_budget=300)
    assert ans.startswith("Đã hoàn tiền")
    assert refund_calls["count"] == 1  # Chốt Idempotency chặn thành công hoàn tiền 2 lần!
    assert st.tokens_used == 160 and st.steps_used == 3

    # Kiểm chứng chốt chặn ngân sách Token
    ans_budget, _ = run_safe_react_agent(
        "Test budget", {}, lambda _m: (json.dumps({"type": "final", "answer": "ok"}), 999), max_token_budget=100
    )
    assert ans_budget == "STOP_TOKEN_BUDGET_EXCEEDED"
    print("Lesson 01 Safe ReAct Agent verified! Refund calls=", refund_calls["count"], "Tokens=", st.tokens_used)
```

---
⬅️ [Mục lục Module 10](../README.md) · ➡️ [Bài 02 – Memory, Multi-Agent, MCP & OWASP Guardrails](02-memory-multi-agent-mcp-and-owasp-guardrails.md)
