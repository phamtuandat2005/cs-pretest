# Lời giải chi tiết — Bài 2: LLM Foundations & Context Engineering

⬅️ [Đề bài tập](../exercises/exercises.md) · 📖 [Quay lại Bài 2](../README.md) · 📚 [Tài liệu tham khảo](../references.md)

---

### Lời giải Bài 2.1 — Tính tay Sampling & E2E Latency

1. **Tính phân phối $\mathbf{p}(T)$ trên $\mathbf{z} = [3.0, 2.0, 1.0, -1.0]$:**
   - **Tại $T = 1.0$:** $m = 3.0 \Rightarrow \mathbf{z} - m = [0.0, -1.0, -2.0, -4.0]$.
     - Mũ hóa: $[e^0, e^{-1}, e^{-2}, e^{-4}] \approx [1.0000, 0.3679, 0.1353, 0.0183]$.
     - Tổng: $S_1 \approx 1.5215$.
     - $\mathbf{p}(1.0) \approx [0.6572,\; 0.2418,\; 0.0889,\; 0.0120]$.
   - **Tại $T = 0.5$:** $\mathbf{z}/0.5 = [6.0, 4.0, 2.0, -2.0]$, $m = 6.0 \Rightarrow [0.0, -2.0, -4.0, -8.0]$.
     - Mũ hóa: $[1.0000, 0.1353, 0.0183, 0.000335]$, tổng $S_{0.5} \approx 1.1540$.
     - $\mathbf{p}(0.5) \approx [0.8666,\; 0.1173,\; 0.0159,\; 0.0003]$ *(xác suất dồn mạnh vào token $A$)*.
   - **Top-$p$ với $p = 0.85$ trên $\mathbf{p}(1.0)$:**
     - Hạng 1 ($A$): tổng tích lũy $= 0.6572 < 0.85$ → tiếp tục.
     - Hạng 2 ($B$): tổng tích lũy $= 0.6572 + 0.2418 = 0.8990 \ge 0.85$ → **dừng** ($V^{(0.85)} = \{A, B\}$, cắt bỏ $C, D$).
     - Chuẩn hóa lại: $\tilde{p}_A = \frac{0.6572}{0.8990} \approx \mathbf{0.7310}$, $\tilde{p}_B = \frac{0.2418}{0.8990} \approx \mathbf{0.2690}$, $\tilde{p}_C = \tilde{p}_D = 0$.

2. **Tính E2E Latency:**
   - $\text{TPOT} = \frac{1}{\text{TPS}} = \frac{1}{50}\text{ s} = 20\text{ ms/token}$. Thời gian pha Decode cho `200` token: $200 \times 20\text{ ms} = 4{,}000\text{ ms} = 4.00\text{ s}$.
   - Khi **Cache Miss**: $\text{E2E} = 0.35 + 4.00 = \mathbf{4.35\text{ s}}$.
   - Khi **Cache Hit**: $\text{E2E} = 0.12 + 4.00 = \mathbf{4.12\text{ s}}$ (cải thiện mạnh cảm nhận phản hồi đầu tiên TTFT gần `3×`, nhưng tổng thời gian chỉ giảm ~`5.3%`!).
   - *Giải thích bản chất:* Prefix Cache chỉ giúp **bỏ qua phép nhân ma trận Prefill** để nạp sẵn $K, V$ của `3.800` token tĩnh; sang pha **Decode**, tại mỗi bước sinh token mới mô hình vẫn phải đọc toàn bộ trọng số mô hình + toàn bộ KV Cache từ HBM VRAM vào SRAM (*memory-bandwidth-bound*), nên `TPOT` gần như giữ nguyên. Muốn giảm 4 giây Decode, bạn phải **rút ngắn số token output**, dùng model nhỏ hơn/quantized hoặc Speculative Decoding.

---

### Lời giải Bài 2.2 — Hàm lọc `Top-k + Temperature + Top-p` an toàn

```python
from __future__ import annotations
import math


def sample_distribution_from_logits(
    logits: list[float],
    temperature: float = 1.0,
    top_k: int | None = None,
    top_p: float = 1.0,
) -> list[float]:
    n = len(logits)
    if n == 0:
        raise ValueError("logits không được rỗng")
    if not (0.0 < top_p <= 1.0):
        raise ValueError("top_p phải nằm trong (0, 1]")
    if top_k is not None and top_k < 1:
        raise ValueError("top_k phải >= 1 hoặc None")

    if temperature <= 0.0:
        best = max(range(n), key=lambda i: logits[i])
        return [1.0 if i == best else 0.0 for i in range(n)]

    # 1. Áp dụng Top-k trên không gian logits (giữ tối đa k chỉ số lớn nhất)
    active_indices = list(range(n))
    if top_k is not None and top_k < n:
        active_indices = sorted(active_indices, key=lambda i: logits[i], reverse=True)[:top_k]

    # 2. Temperature-scaled Softmax ổn định số học chỉ trên các chỉ số còn sống
    scaled = {i: logits[i] / temperature for i in active_indices}
    m = max(scaled.values())
    exps = {i: math.exp(val - m) for i, val in scaled.items()}
    total_exp = sum(exps.values())
    probs = {i: val / total_exp for i, val in exps.items()}

    # 3. Lọc Top-p (luôn giữ ít nhất 1 token cao nhất vì kiểm tra điều kiện SAU khi cộng)
    ordered = sorted(active_indices, key=lambda i: probs[i], reverse=True)
    kept: dict[int, float] = {}
    cum = 0.0
    for idx in ordered:
        kept[idx] = probs[idx]
        cum += probs[idx]
        if cum >= top_p:
            break

    norm = sum(kept.values())
    return [kept[i] / norm if i in kept else 0.0 for i in range(n)]


if __name__ == "__main__":
    p = sample_distribution_from_logits([3.0, 2.0, 1.0, -1.0], temperature=1.0, top_k=3, top_p=0.85)
    assert abs(sum(p) - 1.0) < 1e-12
    assert p[2] == 0.0 and p[3] == 0.0
    assert round(p[0], 4) == 0.7311
    p_greedy = sample_distribution_from_logits([1.0, 5.0, 5.0], temperature=0.0)
    assert p_greedy == [0.0, 1.0, 0.0]
```

---

### Lời giải Bài 2.3 — Trắc nghiệm phân tích lỗi Prefix Cache

- **Đáp án đúng: B.**
- **Bản chất cơ chế:** Trong Transformer có **causal attention mask** ($A_{ij} = -\infty$ với $j > i$), trạng thái khóa–giá trị $(K_i, V_i)$ tại vị trí $i$ phụ thuộc vào **toàn bộ dãy token đứng trước nó** $(x_1, \dots, x_i)$ (cùng vector vị trí RoPE tại chỉ số $i$). Do đó hệ thống Prefix Cache lưu KV blocks theo cây băm tiền tố (*radix tree / prefix hash*). Chỉ cần thay đổi 1 token ở vị trí $i=1$ (`uuid4()`), mọi vector $K_t, V_t$ phía sau ($t > 1$) đều thay đổi về mặt toán học nên không thể tái sử dụng!
- **Phân tích các đáp án nhiễu sai:**
  - *A sai:* Ngưỡng tối thiểu kích hoạt Prompt Caching của các API thương mại thường chỉ khoảng `1.024–2.048` token (`3.800` token đã thừa đủ điều kiện).
  - *C sai:* Byte-level BPE mã hóa mọi ký tự ASCII/UTF-8 bình thường, dấu `:` không bao giờ vô hiệu hóa KV Cache.
  - *D sai:* `temperature` chỉ tác động ở bước lấy mẫu từ logits đầu ra cuối cùng, hoàn toàn không liên quan đến phép tính ma trận $K, V$ ở pha Prefill hay khóa tra cứu Prefix Cache.

---

### Lời giải Bài 2.4 — Phân tích câu hỏi phỏng vấn chuyên sâu

1. **Thứ tự trường trong Autoregressive Structured Outputs:**
   - Mô hình ngôn ngữ tự hồi quy phân rã xác suất chuỗi đầu ra theo quy tắc dây chuyền từ trái sang phải:
     $$P(y_1, \dots, y_M \mid x) = \prod_{t=1}^{M} P(y_t \mid y_{<t}, x)$$
   - Nếu schema đặt `{"label": ..., "reasoning": ...}`, khi mô hình buộc phải chốt token của `"label"` ở vị trí $t_0$, tập điều kiện $y_{<t_0}$ **chưa hề chứa bất kỳ bước suy luận trung gian nào** — toàn bộ phép suy luận đa bước bị ép nén vào một lượt forward duy nhất tại $t_0$. Phần `"reasoning"` sinh ra ở $t > t_0$ lúc này biến thành **hợp thức hóa hậu kỳ (*post-hoc rationalization*)** cho nhãn đã lỡ chọn!
   - Ngược lại, đặt `{"reasoning": ..., "label": ...}` cho phép mô hình sử dụng các trạng thái ẩn của chuỗi token `"reasoning"` làm bộ nhớ nháp (*scratchpad / working memory*) qua các tầng self-attention trước khi phân bổ xác suất cho `"label"`.
2. **Độ nở token (Fertility) của tiếng Việt trên BPE:**
   - Thuật toán BPE cấp phát ngân sách lượt gộp (`num_merges`) ưu tiên các cặp byte/ký tự có tần suất cao nhất trong tập huấn luyện tokenizer. Nếu corpus huấn luyện chủ yếu là tiếng Anh/code ASCII, các tổ hợp nguyên âm tiếng Việt có dấu tổ hợp UTF-8 nhiều byte (`ậ`, `ữ`, `ệ` — mỗi ký tự chiếm 2–3 byte UTF-8) ít được gộp thành từ nguyên vẹn hơn, dẫn tới **hệ số phân mảnh (*token fertility* = số token / từ)** cao hơn.
   - Chênh lệch này thu hẹp rõ rệt trên các tokenizer từ vựng lớn (`128k–256k` vocab như `o200k_base`, Qwen2.5, Gemma 2/3) được huấn luyện cân bằng đa ngôn ngữ.
