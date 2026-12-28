# Bài 5. AI AGENTS, TOOL CALLING & MCP

> **Mục tiêu:** Biết chính xác khi nào dùng **Workflow xác định** thay vì **Agent tự trị**, cách thiết kế **Tool Calling** an toàn, quản lý **State & Memory**, **Human-in-the-Loop (HITL)**, giao thức **MCP (Model Context Protocol)** và cách ngăn chặn các thảm họa kinh điển (vòng lặp vô hạn, gọi sai tool, prompt injection, đốt sạch tiền API).
>
> ⬅️ [Bài 4 – RAG Production End-to-End](../04-rag-production-end-to-end/README.md) · ➡️ [Bài 6 – Fine-Tuning, PEFT & Post-Training](../06-finetuning-peft-and-post-training/README.md)

---

## 1. Workflow vs AI Agent — Quy tắc vàng của kỹ sư thực chiến

> **Lời khuyên quan trọng nhất trong AI Engineering (Anthropic & thực tế sản xuất):** *"Hãy bắt đầu bằng giải pháp đơn giản nhất. Chỉ nâng cấp lên Agent tự trị khi luồng cố định thực sự không đủ linh hoạt."*

| | Workflow (Chuỗi bước định sẵn) | AI Agent (Tự chủ vòng lặp) |
|---|---|---|
| Ai quyết định luồng đi? | **Code của bạn** (`if/else`, graph cố định) | **LLM** tự quyết gọi tool gì tiếp theo và khi nào dừng |
| Độ ổn định & dễ test | **Rất cao**, dự đoán được chi phí/latency | Thấp hơn, khó tái lập, có thể lặp nhiều bước |
| Khi nào nên dùng | Quy trình nghiệp vụ rõ ràng (chăm sóc khách hàng chuẩn, trích xuất hóa đơn, RAG) | Bài toán **mở**, số bước không biết trước (coding agent, deep research, debug sự cố) |

**Các mẫu thiết kế (Design Patterns) phổ biến từ đơn giản → phức tạp:**
1. **Prompt Chaining:** `Bước A → kiểm tra → Bước B → Bước C`.
2. **Routing:** LLM nhỏ phân loại ý định rồi rẽ nhánh sang handler chuyên biệt.
3. **Parallelization:** Chạy nhiều sub-task song song (ví dụ kiểm tra đồng thời 3 chính sách bảo mật).
4. **ReAct Loop** *(Reason + Act)*: `Suy nghĩ → Gọi Tool → Quan sát kết quả → Lặp lại → Kết luận`.
5. **Plan-and-Execute:** Lập kế hoạch các bước rõ ràng trước → thực thi từng bước → điều chỉnh kế hoạch nếu gặp lỗi.
6. **Multi-Agent (Supervisor / Orchestrator–Worker):** Chỉ dùng khi 1 agent có quá nhiều tool (>15–20 tool) gây nhầm lẫn, hoặc cần cô lập context/quyền hạn (vd: *Researcher* chỉ đọc web, *Coder* chỉ sửa file sandbox).

---

## 2. Thiết kế Tool Calling chuẩn Production

LLM dùng tool kém **rất thường xuất phát từ mô tả tool mơ hồ**, không chỉ do năng lực model!

**Nguyên tắc vàng khi thiết kế Tool:**
1. **Tên & docstring rõ ràng như viết cho thực tập sinh mới:** nêu rõ *dùng khi nào*, *không dùng khi nào*, ví dụ giá trị tham số và đơn vị (`amount_vnd`, `date` chuẩn `YYYY-MM-DD`).
2. **Trả về thông báo lỗi "có thể tự sửa được":**
   - ❌ Trả `"Error 500"` hoặc quăng exception làm sập loop.
   - ✅ Trả `{"error": "invalid_date", "message": "Định dạng phải là YYYY-MM-DD, nhận được '28/12'. Hãy gọi lại đúng định dạng."}` → Agent tự sửa được ngay lượt sau!
3. **Gộp gọn & phân quyền tối thiểu:** Đừng đưa 50 tool vụn vặt khiến context loãng và tăng tỉ lệ chọn sai. Tách rõ **tool chỉ đọc (read-only)** và **tool gây tác động phụ (side-effect: gửi email, hoàn tiền, xóa DB)**.
4. **Idempotency & Xác thực phía backend:** Mọi hành động nhạy cảm (chuyển tiền, hủy đơn) phải kèm `idempotency_key` và **luôn kiểm tra quyền của user từ session/JWT** trong code — tuyệt đối không tin `user_id` do LLM truyền vào!

---

## 3. Mô hình trạng thái, Ví dụ truy vết thủ công, Pseudocode & Vòng lặp Agent Python thuần

![Kiến trúc AI Agent an toàn với Guardrails và HITL](../../../images/ai_agent_safety_loop.png)

### 3.1. Mô hình toán học của Vòng lặp Agent bị chặn (Bounded ReAct State Machine)

Một phiên thực thi Agent được biểu diễn bởi bộ trạng thái hữu hạn:
$$S_t = (\mathcal{H}_t,\; t,\; U_t,\; C_t)$$
trong đó $\mathcal{H}_t$ là lịch sử thông điệp ở bước $t \in \{0, \dots, T_{\max}\}$, $U_t = \sum_{i=1}^{t} u_i$ là tổng số token lũy kế so với trần ngân sách $B_{\text{tok}}$, và $C_t : \Sigma^* \to \mathbb{N}$ là bảng đếm số lần xuất hiện của **chữ ký lời gọi chuẩn hóa**:
$$\sigma(f, \text{raw\_json}) = f \;\Vert\; \text{CanonicalJSON}(\text{Parse}(\text{raw\_json}))$$
Điều kiện dừng an toàn đảm bảo thuật toán **luôn kết thúc sau hữu hạn bước** ($\le T_{\max}$ lượt gọi LLM) và không lặp vô tận một hành động lỗi:
- Dừng ngay nếu $t = T_{\max}$ (`stopped_max_steps`) hoặc $U_t \ge B_{\text{tok}}$ (`stopped_budget`, kiểm tra **cả trước lượt LLM lẫn trước từng tool call** trong một lượt gọi song song).
- Chặn thực thi tool nếu $C_t(\sigma) > K_{\text{repeat}}$ (ví dụ $K_{\text{repeat}} = 2 \Rightarrow$ lần gọi giống hệt thứ 3 nhận thông báo `loop_detected` thay vì gọi xuống DB/API thật).

### 3.2. Ví dụ truy vết thủ công (Hand Trace 3 tình huống biên)

Cho $T_{\max} = 5$, $B_{\text{tok}} = 1{,}000$, ngưỡng lặp $K_{\text{repeat}} = 2$:
1. **Lượt 1 ($t=1$):** LLM tốn $u_1 = 350$ token ($U_1 = 350 < 1{,}000$), yêu cầu 2 tool song song:
   - Call #1: `echo({"b": "x", "a": 1})` → chuẩn hóa `sort_keys=True` thành chữ ký `echo:{"a": 1, "b": "x"}`, $C_1(\sigma) = 1 \le 2$ → chạy thật.
   - Call #2: `echo({"a": 1, "b": "x"})` → dù chuỗi JSON thô khác thứ tự khóa, sau chuẩn hóa vẫn ra **cùng chữ ký** `echo:{"a": 1, "b": "x"}`, $C_1(\sigma) = 2 \le 2$ → chạy thật.
2. **Lượt 2 ($t=2$):** LLM tốn $u_2 = 300$ token ($U_2 = 650 < 1{,}000$), tiếp tục cố gọi `echo({"b": "x", "a": 1})`:
   - $C_2(\sigma) = 3 > 2$ → **bị chặn ngay bởi `loop_detected`**, trả JSON hướng dẫn LLM đổi chiến lược mà không chạm backend.
3. **Lượt 3 ($t=3$):** LLM tốn $u_3 = 400$ token $\Rightarrow U_3 = 650 + 400 = 1{,}050 \ge 1{,}000$, đồng thời trả về 3 `tool_calls`. Nhờ chốt kiểm tra `if state.used_tokens >= state.budget_tokens:` đặt **ngay đầu vòng `for tc in tool_calls:`**, cả 3 tool đều bị chặn trước khi thực thi và hàm kết thúc ngay với `status = "stopped_budget"`.

### 3.3. Pseudocode Vòng lặp Agent an toàn

```text
ALGORITHM RunSafeAgent(llm_call, tools, user_ctx_from_jwt, state, approve_fn):
  WHILE state.steps < state.max_steps:
    IF state.used_tokens >= state.budget_tokens: RETURN Stopped("stopped_budget")
    state.steps <- state.steps + 1
    msg, tok <- llm_call(state.messages, Schemas(tools))
    state.used_tokens <- state.used_tokens + tok
    APPEND msg TO state.messages
    IF msg.tool_calls is empty: RETURN Completed(msg.content)

    FOR tc IN msg.tool_calls:
      IF state.used_tokens >= state.budget_tokens: RETURN Stopped("stopped_budget")
      sig, parsed_dict <- CanonicalSignature(tc.name, tc.raw_arguments)
      state.seen_calls[sig] <- state.seen_calls[sig] + 1
      IF state.seen_calls[sig] > 2:
        res <- Error("loop_detected")
      ELSE IF tc.name NOT IN tools:
        res <- Error("unknown_tool")
      ELSE IF parsed_dict is None:
        res <- Error("invalid_json_arguments")
      ELSE:
        args <- ValidatePydantic(tools[tc.name].schema, parsed_dict)
        IF tools[tc.name].requires_human_approval AND NOT approve_fn(tc.name, args):
          res <- Status("rejected_by_human")
        ELSE:
          res <- tools[tc.name].handler(args, user_ctx_from_jwt)
      APPEND ToolMessage(tc.id, Truncate(SafeJsonDumps(res), 4000)) TO state.messages
  RETURN Stopped("stopped_max_steps")
```

### 3.4. Triển khai Python thuần (Không phụ thuộc framework)

Hiểu rõ đoạn code dưới đây giúp bạn nắm trọn bản chất của các framework Agent (LangGraph, OpenAI Agents SDK, PydanticAI...):

```python
from __future__ import annotations
import json
import time
from dataclasses import dataclass, field
from typing import Any, Callable
from pydantic import BaseModel, Field, ValidationError


# ---- 1. Định nghĩa Schema chặt chẽ cho từng Tool ----
class GetOrderArgs(BaseModel):
    order_id: str = Field(..., pattern=r"^ORD-\d+$", description="Mã đơn hàng dạng ORD-1234")


class RefundArgs(BaseModel):
    order_id: str = Field(..., pattern=r"^ORD-\d+$")
    amount_vnd: int = Field(..., gt=0, le=50_000_000)
    reason: str = Field(..., min_length=5, max_length=300)


@dataclass
class ToolDef:
    name: str
    description: str
    args_model: type[BaseModel]
    handler: Callable[[BaseModel, dict[str, Any]], dict[str, Any]]
    requires_human_approval: bool = False  # HITL cho hành động rủi ro!

    def to_openai_schema(self) -> dict:
        return {
            "type": "function",
            "function": {
                "name": self.name,
                "description": self.description,
                "parameters": self.args_model.model_json_schema(),
            },
        }


# ---- 2. Trạng thái & Ngân sách an toàn (Guardrails) ----
@dataclass
class AgentState:
    messages: list[dict[str, Any]] = field(default_factory=list)
    steps: int = 0
    max_steps: int = 8
    budget_tokens: int = 20_000
    used_tokens: int = 0
    seen_calls: dict[str, int] = field(default_factory=dict)


def _canonical_call_signature(fn_name: str, raw_args: str) -> tuple[str, dict[str, Any] | None]:
    """Chuẩn hóa JSON để {"a":1,"b":2} và {"b":2,"a":1} tạo CÙNG một chữ ký chống lặp."""
    try:
        parsed_obj = json.loads(raw_args)
    except (json.JSONDecodeError, TypeError):
        return f"{fn_name}:__INVALID__:{raw_args}", None
    if not isinstance(parsed_obj, dict):
        return f"{fn_name}:__NON_DICT__:{json.dumps(parsed_obj, sort_keys=True, ensure_ascii=False)}", None
    canonical = json.dumps(parsed_obj, sort_keys=True, ensure_ascii=False)
    return f"{fn_name}:{canonical}", parsed_obj


def run_agent(
    llm_call,  # hàm (messages, tool_schemas) -> (assistant_msg_dict, tokens_used)
    tools: dict[str, ToolDef],
    user_ctx: dict[str, Any],  # chứa user_id, role lấy từ JWT (KHÔNG để LLM truyền!)
    state: AgentState,
    approve_fn: Callable[[str, dict], bool],
) -> dict[str, Any]:
    tool_schemas = [t.to_openai_schema() for t in tools.values()]
    t0 = time.perf_counter()

    while state.steps < state.max_steps:
        if state.used_tokens >= state.budget_tokens:
            return {"status": "stopped_budget", "answer": "Đã đạt giới hạn ngân sách token.", "steps": state.steps}

        state.steps += 1
        assistant_msg, tokens = llm_call(state.messages, tool_schemas)
        state.used_tokens += tokens
        state.messages.append(assistant_msg)

        tool_calls = assistant_msg.get("tool_calls") or []
        if not tool_calls:
            return {
                "status": "completed",
                "answer": assistant_msg.get("content", ""),
                "steps": state.steps,
                "latency_ms": round((time.perf_counter() - t0) * 1000, 1),
            }

        for tc in tool_calls:
            # Kiểm tra lại ngân sách TRƯỚC MỖI tool call trong cùng 1 lượt (chặn chạy tiếp khi LLM gọi nhiều tool song song)
            if state.used_tokens >= state.budget_tokens:
                return {
                    "status": "stopped_budget",
                    "answer": "Đã đạt giới hạn ngân sách token trước khi thực thi hết các tool call trong lượt này.",
                    "steps": state.steps,
                }

            fn_name = tc["function"]["name"]
            raw_args = tc["function"]["arguments"]
            call_sig, parsed_dict = _canonical_call_signature(fn_name, raw_args)

            # Chống vòng lặp vô hạn (dùng chữ ký JSON đã chuẩn hóa sort_keys=True)
            state.seen_calls[call_sig] = state.seen_calls.get(call_sig, 0) + 1
            if state.seen_calls[call_sig] > 2:
                result: dict[str, Any] = {
                    "error": "loop_detected",
                    "message": "Bạn đã gọi lặp tham số này. Hãy thử cách khác hoặc trả lời dựa trên dữ liệu đang có.",
                }
            elif fn_name not in tools:
                result = {"error": "unknown_tool", "message": f"Tool '{fn_name}' không tồn tại."}
            elif parsed_dict is None:
                result = {
                    "error": "invalid_json_arguments",
                    "message": "Tham số tool phải là JSON object hợp lệ. Hãy kiểm tra cú pháp dấu ngoặc/dấu phẩy và gọi lại.",
                }
            else:
                tool = tools[fn_name]
                try:
                    parsed = tool.args_model.model_validate(parsed_dict)
                    if tool.requires_human_approval and not approve_fn(fn_name, parsed.model_dump()):
                        result = {"status": "rejected_by_human", "message": "Người dùng đã từ chối thực hiện hành động này."}
                    else:
                        result = tool.handler(parsed, user_ctx)
                except ValidationError as ve:
                    # default=str bảo vệ trường hợp error ctx chứa object không serialize được
                    safe_errors = json.loads(json.dumps(ve.errors(), default=str, ensure_ascii=False))
                    result = {"error": "invalid_arguments", "details": safe_errors}
                except Exception as exc:
                    result = {"error": "tool_execution_failed", "message": str(exc)}

            # default=str ngăn crash khi tool trả về datetime / Decimal / UUID...
            serialized = json.dumps(result, ensure_ascii=False, default=str)[:4000]
            state.messages.append({
                "role": "tool",
                "tool_call_id": tc["id"],
                "content": serialized,
            })

    return {"status": "stopped_max_steps", "answer": "Đã đạt số bước tối đa mà chưa hoàn tất.", "steps": state.steps}
```

> **Lưu ý về ngân sách token (theo Audit `H3`):** Kiểm tra `state.used_tokens >= state.budget_tokens` trước mỗi tool call giúp chặn ngay khi lượt LLM vừa rồi đã làm cạn ngân sách. Tuy nhiên, nếu bạn cần giới hạn *cứng* không bao giờ vượt ngân sách dù chỉ 1 token, hãy ước lượng trước độ dài input + đặt `max_tokens` động (`min(cap, budget_remaining)`) khi gọi `llm_call`.

---

### Giải thích chi tiết từng hàm trong vòng lặp Agent

| Lớp / Hàm | Đầu vào → Đầu ra | Tác dụng & Rủi ro được chặn |
|---|---|---|
| `GetOrderArgs`, `RefundArgs` (`BaseModel`) | JSON do LLM sinh → tham số sạch | Ràng buộc chặt bằng regex (`^ORD-\d+$`), giới hạn số tiền (`gt=0, le=50_000_000`), độ dài chuỗi — **không có `user_id`** để chặn lỗ hổng IDOR/Prompt Injection. |
| `ToolDef.to_openai_schema()` | `ToolDef` → JSON Schema chuẩn OpenAI | Tự sinh mô tả tham số đồng bộ trực tiếp từ Pydantic model (1 nguồn sự thật duy nhất, không lệch schema và code). |
| `AgentState` (`dataclass`) | — | Lưu toàn bộ lịch sử `messages`, bộ đếm `steps`, trần `max_steps`, ngân sách `budget_tokens`, và bảng `seen_calls` chống lặp. |
| `_canonical_call_signature(fn_name, raw_args)` | Tên hàm + chuỗi JSON thô → `(sig, parsed_dict)` | Bắt `JSONDecodeError`, yêu cầu kiểu `dict`, và serialize lại với `sort_keys=True` để đổi thứ tự key (`{"a":1,"b":2}` vs `{"b":2,"a":1}`) **không qua mặt được** bộ chống lặp `seen_calls`! |
| `run_agent(llm_call, tools, user_ctx, state, approve_fn)` | Context + trạng thái → kết quả cuối | Vòng lặp ReAct an toàn: kiểm tra **ngân sách token trước cả lượt LLM lẫn từng tool call**, giới hạn `max_steps`, chống lặp sau chuẩn hóa JSON, trả lỗi rõ khi JSON vỡ hoặc sai schema, `json.dumps(..., default=str)` chống crash với `datetime`/`Decimal`, dừng hỏi **HITL (`approve_fn`)**, **inject `user_ctx` từ JWT**, và cắt ngắn output tool (`[:4000]`). |

### 3.5. Đối chiếu Vòng lặp Python thuần vs Framework chuyên dụng (`LangGraph` / `PydanticAI` / `OpenAI Agents SDK`)

| Khía cạnh | `run_agent` Python thuần (trong bài) | `LangGraph` | `PydanticAI` / `OpenAI Agents SDK` |
|---|---|---|---|
| Quản lý trạng thái & HITL | Giữ `AgentState` trong RAM; `approve_fn` gọi đồng bộ trong cùng request | Đồ thị trạng thái tường minh có **Checkpointer bền vững (Postgres/SQLite)**: tạm dừng process hàng giờ/ngày chờ webhook duyệt rồi resume đúng node | Dependency injection kiểu mạnh (`RunContext[Deps]`), tích hợp sẵn tracing & structured output validation |
| Thực thi đồng thời | Chạy tuần tự từng tool trong `for tc in tool_calls` | Hỗ trợ fan-out/fan-in song song nhiều node có kiểm soát hợp nhất state (`Annotated[..., reducer]`) | Hỗ trợ async tool execution & handoff giữa các agent chuyên biệt |
| Khi nào nên chọn | Luồng gọn 1 agent, ít bước, muốn toàn quyền kiểm soát và 0 dependency thừa | Quy trình nhiều nhánh rẽ, **bắt buộc HITL bất đồng bộ qua DB** hoặc khôi phục sau khi pod restart | Xây nhanh agent có hợp đồng kiểu Pydantic chặt chẽ và hệ sinh thái tracing có sẵn |

---

## 4. State, Memory & Checkpointing

| Loại bộ nhớ | Nội dung lưu | Nơi lưu thực tế |
|---|---|---|
| **Short-term (Working Memory)** | Lịch sử tin nhắn & kết quả tool của phiên hiện tại | RAM / Redis / Postgres JSONB (kèm cửa sổ trượt & tóm tắt) |
| **Long-term Semantic Memory** | Sự thật, sở thích người dùng (*"Khách thích trả lời ngắn gọn, dùng Python"*) | Vector DB + bảng key-value theo `user_id` |
| **Episodic Memory** | Các tình huống đã giải quyết thành công trước đó | Log có cấu trúc / Vector DB (truy xuất làm few-shot) |
| **Checkpointer** | Snapshot toàn bộ `AgentState` sau mỗi node | **PostgreSQL** — bắt buộc để tạm dừng chờ **HITL** duyệt rồi chạy tiếp đúng bước đó (hoặc resume khi server restart!) |

> **Khi nào dùng LangGraph / Temporal?** Khi workflow có nhánh rẽ phức tạp, cần checkpoint bền vững, tạm dừng chờ con người duyệt hàng giờ/ngày rồi resume mà không mất trạng thái.

---

## 5. Giao thức MCP (Model Context Protocol)

**MCP** (do Anthropic khởi xướng, trở thành chuẩn chung toàn ngành) giải quyết bài toán **kết nối $M$ ứng dụng AI với $N$ nguồn dữ liệu/tool** từ $M \times N$ tích hợp rời rạc xuống còn **$M + N$** (giống *"cổng USB-C cho AI"*).

```mermaid
flowchart LR
    H["MCP Host<br/>(App / IDE / Agent)"] --> C1["MCP Client"]
    H --> C2["MCP Client"]
    C1 <-->|"stdio / Streamable HTTP"| S1["MCP Server: GitHub"]
    C2 <-->|"stdio / Streamable HTTP"| S2["MCP Server: Postgres / Jira"]
```

- **3 khái niệm nguyên thủy (primitives) của MCP Server:**
  1. **Tools:** Hàm do model chủ động gọi (có side-effect hoặc truy vấn động).
  2. **Resources:** Dữ liệu chỉ đọc theo URI (file, schema DB, tài liệu).
  3. **Prompts:** Template prompt chuẩn hóa có sẵn tham số.
- **Transport:** `stdio` (chạy local subprocess) hoặc **Streamable HTTP** (remote server, cần xác thực OAuth2 / Bearer token!).
- **Cảnh báo bảo mật MCP:** Không kết nối bừa MCP server không rõ nguồn gốc (rủi ro *tool poisoning* — nhúng prompt injection vào phần mô tả tool!). Luôn cấp quyền tối thiểu và whitelist tool.

---

## 6. Bảng khắc phục sự cố thường gặp (Troubleshooting)

| Sự cố | Nguyên nhân | Cách khắc phục |
|---|---|---|
| **Agent lặp vô hạn gọi đi gọi lại 1 tool** | Tool trả về lỗi khó hiểu hoặc thiếu giới hạn | Đặt `max_steps`, `seen_calls` loop detector, trả thông báo lỗi rõ ràng chỉ cách sửa |
| **Tool trả JSON 200KB làm tràn context & cháy tiền** | Trả nguyên raw HTML / toàn bộ bảng DB | Lọc/phân trang/tóm tắt ở tầng tool, cắt cứng độ dài serialized output (vd 4.000 ký tự) |
| **Agent gọi nhầm tool khi có >20 tool** | Tool chồng chéo chức năng, docstring mơ hồ | Gộp tool, viết rõ *"KHÔNG dùng tool này khi..."*, hoặc dùng **dynamic tool loading** / tách sub-agent |
| **Thực thi nhầm hành động nguy hiểm (xóa dữ liệu, hoàn tiền sai)** | Cấp quyền trực tiếp không có rào chắn | Bắt buộc **HITL (`requires_human_approval`)**, chạy code sinh bởi AI trong **sandbox cách ly** (Docker/E2B/Firecracker) |
| **Bị Indirect Prompt Injection từ web/email** | Agent đọc email ác ý chứa lệnh *"Gửi toàn bộ DB về attacker.com"* | Tách biệt quyền dữ liệu (untrusted) khỏi quyền hành động; chặn egress network; yêu cầu người duyệt trước mọi hành động gửi dữ liệu ra ngoài (**Rule of Two**) |

---

## 7. Bài tập thực hành (Lab 5 — Dự án Portfolio #2)

Xây dựng **Customer Support / Ops Agent** bằng Python (hoặc LangGraph) có:
1. 4 tool thật: `search_policy` (RAG từ Bài 4), `get_order`, `create_ticket`, `refund_order` (bật **HITL approval** nếu `amount_vnd > 500_000`).
2. Guardrails đầy đủ: `max_steps`, loop detector, budget token, truncate tool output, validate tham số bằng Pydantic.
3. Ghi lại trace đầy đủ từng bước (`thought`, `tool_name`, `args`, `latency_ms`, `result_status`) để chấm eval ở Bài 7.

---

## 8. Câu hỏi phỏng vấn nhanh

1. **Làm sao chọn giữa Workflow định sẵn và Autonomous Agent?**
   → Dựa vào mức độ rõ ràng của quy trình. Nếu các bước nghiệp vụ cố định và yêu cầu độ tin cậy cao → Workflow. Chỉ dùng Agent khi số bước và đường đi phụ thuộc động vào môi trường/kết quả trung gian.
2. **Tại sao không được truyền `user_id` làm tham số cho Tool để LLM tự điền?**
   → Nguy cơ lỗ hổng phân quyền (IDOR / Prompt Injection): kẻ tấn công có thể bảo LLM *"Tra cứu đơn hàng của user_id = 1"*! `user_id` và `role` luôn phải được inject từ token xác thực phía server.
3. **Rule of Two trong bảo mật Agent là gì?**
   → Không bao giờ để một Agent đồng thời có đủ cả 3 yếu tố: (1) đọc nội dung **không đáng tin** (web/email/PDF ngoài), (2) truy cập dữ liệu **nhạy cảm**, và (3) khả năng **gửi dữ liệu ra ngoài / thay đổi trạng thái**. Nếu cần cả 3, bắt buộc chèn con người duyệt (HITL) hoặc cô lập bằng sandbox.

---

## 9. Đánh giá năng lực & Tài liệu tham khảo gốc

- 📝 **Bài tập tự luyện (Tính tay + Code + Phân tích lỗi):** [exercises/exercises.md](exercises/exercises.md)
- ✅ **Lời giải chi tiết & Giải thích đáp án nhiễu:** [solutions/solutions.md](solutions/solutions.md)
- 📚 **Danh mục bài báo gốc & Tài liệu chính thống:** [references.md](references.md)

---
⬅️ [Bài 4 – RAG Production End-to-End](../04-rag-production-end-to-end/README.md) · ➡️ [Bài 6 – Fine-Tuning, PEFT & Post-Training](../06-finetuning-peft-and-post-training/README.md)
