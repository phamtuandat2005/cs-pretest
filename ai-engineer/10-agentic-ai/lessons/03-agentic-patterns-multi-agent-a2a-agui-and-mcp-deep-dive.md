# Bài 03. Cấp độ Agent, 7 Mẫu Multi-Agent, Hệ sinh thái Giao thức (`MCP · A2A · AG-UI`) & Chống Tool Overload

> **Một câu tóm tắt cốt lõi:** Kiến trúc Agent trưởng thành chuẩn hóa cả ba mặt phẳng giao tiếp: **`MCP`** nối Agent với *Công cụ & Dữ liệu*, **`A2A`** nối Agent với *Agent khác*, và **`AG-UI`** phát luồng sự kiện thời gian thực tới *Giao diện Người dùng* — kết hợp **Server Manager / Tool Filtering** để chặn bệnh **Tool Overload** khi hệ thống có hàng trăm công cụ!

- **Mục tiêu học tập (Learning Objectives):**
  - Xác định chính xác hệ thống của bạn nằm ở cấp độ nào trong **5 Levels of Agentic AI Systems** (từ *Basic Responder* đến *Autonomous Pattern*).
  - Lựa chọn mẫu điều phối ít ma sát nhất trong **7 Patterns of Multi-Agent Systems** (*Parallel, Sequential, Loop, Router, Aggregator, Network, Hierarchical*).
  - Phân biệt rõ **6 Core Primitives của MCP** (3 phía Client: *Sampling, Roots, Elicitation*; 3 phía Server: *Tools, Resources, Prompts*), **`API vs MCP`**, **`MCP vs Function Calling`**, và ranh giới giữa **`MCP`, `A2A` (`AgentCard`) và `AG-UI` (SSE)**.
  - Tự cài đặt **`DynamicServerManager`** lọc công cụ theo ngữ cảnh để khắc phục **Tool Overload** (*ảo giác tên tool, nhầm lẫn tool gần nghĩa, suy giảm chất lượng quyết định*).
- **Kiến thức tiên quyết (Prerequisites):** [Bài 01 – Safe ReAct Loop](01-chatbot-vs-workflow-vs-agent-and-react-from-scratch.md), [Bài 02 – Memory, MCP & OWASP](02-memory-multi-agent-mcp-and-owasp-guardrails.md).
- **Thời lượng tự học ước tính:** ~80 phút.
- **Nguồn tham khảo bổ sung:** Biên soạn mở rộng từ *AI Engineering (2025 Edition)* — Akshay Pachaar & Avi Chawla (*Daily Dose of Data Science*, tr. 199–289).

---

## 1. Năm Cấp độ & 7 Mẫu Điều phối Hệ thống Multi-Agent

- **5 Levels of Agentic AI:**
  1. **Basic Responder:** Con người điều khiển 100% luồng; LLM chỉ nhận prompt và trả văn bản.
  2. **Router Pattern:** Con người định nghĩa sẵn các nhánh; LLM chỉ chọn đường đi.
  3. **Tool Calling:** Con người cấp bộ công cụ; LLM quyết định khi nào gọi & điền tham số.
  4. **Multi-Agent Pattern:** Agent điều phối (*Manager*) giao việc lặp lại cho các chuyên gia con.
  5. **Autonomous Pattern:** LLM tự viết và thực thi code mới độc lập giải quyết mục tiêu mở (đòi hỏi *sandbox cách ly* nghiêm ngặt!).

![7 Mẫu Điều phối Hệ thống Multi-Agent (Orchestration Patterns)](../../../images/ai_gb_06_multi_agent_patterns.png)

---

## 2. Hệ sinh thái 3 Giao thức: `AG-UI` · `A2A` · `MCP`

![Hệ sinh thái Giao thức Agent: AG-UI, A2A và MCP](../../../images/ai_gb_05_agent_protocols.png)

### Giải phẫu 6 Core Primitives của MCP (Giao tiếp 2 chiều!)
Nhiều người lầm tưởng MCP chỉ là một chuẩn Function Calling mới. Thực tế MCP chuẩn hóa **6 thành phần nguyên thủy ở cả hai phía**:
- **Phía Server (3 năng lực cung cấp ra):**
  1. **`Tools`** *(do mô hình điều khiển)*: hàm có tác dụng phụ/thực thi (ghi DB, gửi mail, gọi API).
  2. **`Resources`** *(do ứng dụng điều khiển)*: dữ liệu chỉ đọc (*read-only*: tệp, schema DB, tài liệu).
  3. **`Prompts`** *(do người dùng kích hoạt)*: khuôn mẫu lệnh dựng sẵn có tham số.
- **Phía Client (3 năng lực bảo mật & phối hợp ngược):**
  4. **`Roots`**: khóa chặt phạm vi thư mục/URI mà server được phép truy cập (*sandboxing*).
  5. **`Sampling`**: cho phép server nhờ lại LLM của client sinh suy luận dưới sự kiểm soát quyền hạn của client.
  6. **`Elicitation`**: server chủ động hỏi thêm thông tin có cấu trúc từ người dùng ngay giữa tác vụ (vd: chọn ghế ngồi, xác nhận email trước khi đặt vé!).

| So sánh nhanh | **REST API truyền thống** | **Function Calling gốc** | **MCP** |
|---|---|---|---|
| Ai định nghĩa & kết nối? | Mỗi API 1 hợp đồng riêng, code tích hợp thủ công | Khai báo JSON schema cứng riêng từng nhà cung cấp LLM | **1 giao thức khám phá động chuẩn chung (`tools/list`)** |
| Độ linh hoạt tái sử dụng | Thấp (N app × M API) | Trung bình | **Cao (N app + M server)** |

---

## 3. Cạm bẫy Phổ biến: `Tool Overload` & Giải pháp `Dynamic Server Manager`

Khi kết nối 10 MCP Server với **80–150 công cụ** cùng lúc vào prompt, LLM lập tức gặp 3 lỗi: **(1) Bịa tên tool không tồn tại**, **(2) Nhầm lẫn giữa 2 tool na ná nhau** (`search_docs` vs `search_wiki` vs `query_kb`), và **(3) Tốn hàng nghìn token JSON schema gây loãng chú ý**.

```python
from __future__ import annotations
import re


class DynamicMCPServerManager:
    """Bộ quản lý chọn lọc công cụ MCP theo ngữ cảnh tác vụ (tránh Tool Overload)."""

    def __init__(self, servers: dict[str, list[dict[str, str]]]) -> None:
        # servers: {server_name: [{"name": ..., "desc": ...}, ...]}
        self.servers = servers

    def select_active_tools(self, task_query: str, max_servers: int = 2, max_tools: int = 6) -> list[dict[str, str]]:
        q_tokens = set(re.findall(r"\w+", task_query.lower()))
        server_scores: list[tuple[int, str]] = []
        for s_name, tools in self.servers.items():
            corpus = (s_name + " " + " ".join(t["name"] + " " + t["desc"] for t in tools)).lower()
            s_tokens = set(re.findall(r"\w+", corpus))
            score = len(q_tokens & s_tokens)
            if score > 0:
                server_scores.append((score, s_name))

        server_scores.sort(key=lambda item: item[0], reverse=True)
        chosen: list[dict[str, str]] = []
        for _, s_name in server_scores[:max_servers]:
            for tool in self.servers[s_name]:
                chosen.append({"server": s_name, **tool})
                if len(chosen) >= max_tools:
                    return chosen
        return chosen


if __name__ == "__main__":
    registry = {
        "github_mcp": [
            {"name": "create_pr", "desc": "tao pull request git code review"},
            {"name": "list_issues", "desc": "xem danh sach issue bug repo"},
        ],
        "postgres_mcp": [
            {"name": "run_readonly_sql", "desc": "truy van sql select database doanh thu"},
            {"name": "describe_table", "desc": "xem schema cot bang database"},
        ],
        "calendar_mcp": [
            {"name": "book_meeting", "desc": "dat lich hop phong calendar"},
            {"name": "list_events", "desc": "xem su kien ngay hom nay"},
        ],
        "slack_mcp": [
            {"name": "post_channel", "desc": "gui tin nhan kenh chat thong bao"},
        ],
    }
    mgr = DynamicMCPServerManager(registry)
    active = mgr.select_active_tools("kiem tra doanh thu bang truy van sql database", max_servers=1, max_tools=4)
    assert len(active) == 2 and all(t["server"] == "postgres_mcp" for t in active)
    print("Lesson 03 Dynamic MCP Server Manager verified! Exposed only:", [t["name"] for t in active], "out of 7 total tools.")
```

---
⬅️ [Bài 02 – Memory, MCP & OWASP](02-memory-multi-agent-mcp-and-owasp-guardrails.md) · 📘 [Chuyên sâu Agents & MCP tại Phase 05](../../phases/05-agents-tools-and-mcp/README.md)
