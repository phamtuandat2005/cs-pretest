# Lời giải chi tiết — Bài 6: Fine-Tuning, PEFT & Post-Training

⬅️ [Đề bài tập](../exercises/exercises.md) · 📖 [Quay lại Bài 6](../README.md) · 📚 [Tài liệu tham khảo](../references.md)

---

### Lời giải Bài 6.1 — Tính tay tham số GQA Transformer Block với LoRA & DoRA

1. **Tổng tham số gốc của 1 khối:**
   - Nhóm Attention:
     - `q_proj` + `o_proj`: $2 \times (4{,}096 \times 4{,}096) = 2 \times 16{,}777{,}216 = 33{,}554{,}432$.
     - `k_proj` + `v_proj`: $2 \times (1{,}024 \times 4{,}096) = 2 \times 4{,}194{,}304 = 8{,}388{,}608$.
   - Nhóm SwiGLU FFN (`gate`, `up`, `down`):
     - $3 \times (14{,}336 \times 4{,}096) = 3 \times 58{,}720{,}256 = 176{,}160{,}768$.
   - Tổng gốc 1 khối: $33{,}554{,}432 + 8{,}388{,}608 + 176{,}160{,}768 = \mathbf{218{,}103{,}808}$ tham số ($\approx 218.10\text{M}$).

2. **Tham số LoRA với $r = 16$ trên 7 lớp ($r(d_{\text{out}} + d_{\text{in}})$ cho mỗi lớp):**
   - `q_proj` & `o_proj`: $2 \times 16 \times (4{,}096 + 4{,}096) = 2 \times 131{,}072 = 262{,}144$.
   - `k_proj` & `v_proj`: $2 \times 16 \times (1{,}024 + 4{,}096) = 2 \times 81{,}920 = 163{,}840$.
   - `gate`, `up`, `down`: $3 \times 16 \times (14{,}336 + 4{,}096) = 3 \times 294{,}912 = 884{,}736$.
   - Tổng tham số LoRA 1 khối: $262{,}144 + 163{,}840 + 884{,}736 = \mathbf{1{,}310{,}720}$ tham số ($\approx 1.31\text{M}$).
   - Tỉ lệ phần trăm: $\frac{1{,}310{,}720}{218{,}103{,}808} \times 100\% \approx \mathbf{0.6010\%}$ *(giảm `~99.4%` tham số cần lưu trạng thái AdamW!)*.

3. **Phần tăng thêm khi chuyển sang DoRA ($\mathbf{m} \in \mathbb{R}^{1 \times k}$ với $k = d_{\text{in}}$ cho mỗi lớp):**
   - 6 lớp (`q, k, v, o, gate, up`) có $d_{\text{in}} = 4{,}096 \Rightarrow 6 \times 4{,}096 = 24{,}576$.
   - 1 lớp (`down_proj`) có $d_{\text{in}} = 14{,}336$.
   - Tổng số tham số tăng thêm của DoRA so với LoRA trên cả khối chỉ là: $24{,}576 + 14{,}336 = \mathbf{38{,}912}$ tham số (tăng thêm chưa tới `3%` kích thước adapter LoRA!). *(Ghi chú: nếu thư viện chuẩn hóa theo hàng đầu ra $d_{\text{out}}$ thay vì cột đầu vào $d_{\text{in}}$, con số tương ứng là $2\cdot 4096 + 2\cdot 1024 + 2\cdot 14336 + 4096 = 43{,}008$ tham số — cả hai đều không đáng kể.)*

---

### Lời giải Bài 6.2 — `build_sft_labels` bảo toàn `<EOS>` của Assistant và chặn batch rỗng

```python
from __future__ import annotations

VALID_ROLES = {"system", "user", "assistant"}


def build_sft_labels(
    turns: list[tuple[str, list[int]]],
    eos_token_id: int,
) -> tuple[list[int], list[int]]:
    input_ids: list[int] = []
    labels: list[int] = []

    for role, tok_ids in turns:
        if role not in VALID_ROLES:
            raise ValueError(f"role không hợp lệ: {role}")
        seq = list(tok_ids) + [eos_token_id]
        input_ids.extend(seq)
        if role == "assistant":
            labels.extend(seq)  # PHẢI giữ lại cả eos_token_id ở cuối câu trả lời assistant!
        else:
            labels.extend([-100] * len(seq))

    if not any(lbl != -100 for lbl in labels):
        raise ValueError("Mẫu hội thoại không có token assistant nào để tính loss (nguy cơ NaN loss)!")

    return input_ids, labels


if __name__ == "__main__":
    EOS = 2
    inp, lbl = build_sft_labels(
        [("system", [10, 11]), ("user", [20, 21, 22]), ("assistant", [30, 31])],
        eos_token_id=EOS,
    )
    assert inp == [10, 11, 2, 20, 21, 22, 2, 30, 31, 2]
    assert lbl == [-100, -100, -100, -100, -100, -100, -100, 30, 31, 2]
    try:
        build_sft_labels([("user", [20, 21])], eos_token_id=EOS)
        raise AssertionError("Phải ném ValueError khi thiếu lượt assistant")
    except ValueError:
        pass
```

---

### Lời giải Bài 6.3 — Trắc nghiệm lỗi Merge 4-bit & Bẫy Mask `<EOS>`

- **Đáp án đúng: B.**
- **Giải thích bản chất:**
  1. Trong QLoRA, $W_0^{\text{NF4}}$ chỉ có 16 mức rời rạc trên mỗi khối 64 phần tử, còn $\Delta W = \frac{\alpha}{r}BA$ là hiệu chỉnh tinh vi ở `BF16`/`FP16`. Lúc chạy adapter rời, phép cộng diễn ra trên kết quả kích hoạt ở `BF16`; nếu ép gộp trực tiếp ngược vào định dạng 4-bit, sai số làm tròn lượng tử hóa sẽ nuốt chửng phần lớn $\Delta W$.
  2. Khi dùng chung `pad_token_id == eos_token_id`, câu lệnh ngây thơ `labels[labels == tokenizer.pad_token_id] = -100` xóa luôn nhãn tại vị trí kết thúc câu thật sự của `assistant`. Không có gradient đẩy logit của `<EOS>` lên cao khi kết thúc ý, mô hình sẽ sinh lan man tới hết `max_new_tokens`.
- **Phân tích các đáp án nhiễu sai:**
  - *A sai:* Tăng `r = 512` gây overfit nặng và `temperature = 2.0` chỉ làm văn bản hỗn loạn hơn chứ không dạy model dừng lại.
  - *C sai:* Train 50 epoch trên tập SFT nhỏ gây *catastrophic forgetting* nghiêm trọng.
  - *D sai:* `use_cache` chỉ là cờ bật/tắt lưu bộ đệm KV ở runtime, không thay đổi bất kỳ trọng số nào của mạng.

---

### Lời giải Bài 6.4 — Phân tích câu hỏi phỏng vấn chuyên sâu

1. **Vai trò ổn định siêu tham số của hệ số $\frac{\alpha}{r}$:**
   - Khi khởi tạo $A_{ij} \sim \mathcal{N}(0, \sigma^2)$ độc lập, phương sai của mỗi phần tử tích $(BA)_k$ tỉ lệ tuyến tính với số hạng cộng dồn $r$ (hạng của ma trận trung gian). Tương tự độ lớn bước cập nhật ban đầu tỉ lệ với $r$.
   - Chia cho $r$ trong $\frac{\alpha}{r}BA$ giúp chuẩn hóa biên độ đóng góp của nhánh adapter khi ta thay đổi $r$ (ví dụ thử $r = 8, 16, 32, 64$) mà **không phải dò lại `learning_rate` và `alpha` từ đầu cho từng giá trị $r$**.
2. **Vì sao GRPO bỏ được mạng Critic và hợp với Toán / Code (RLVR):**
   - Trong PPO chuẩn, bạn phải giữ trong VRAM một mô hình **Value / Critic** có kích thước tương đương Policy model để ước lượng baseline $V(s_t)$ ở từng token (cộng thêm Policy, Reference, Reward Model = tới 4 mô hình!).
   - **GRPO** sinh một nhóm $G$ câu trả lời $\{o_1, \dots, o_G\}$ cho cùng một câu hỏi $q$, chấm phần thưởng $\{r_1, \dots, r_G\}$, rồi dùng ngay **trung bình và độ lệch chuẩn trong nhóm** làm lợi thế tương đối: $\hat{A}_i = \frac{r_i - \text{mean}(\mathbf{r})}{\text{std}(\mathbf{r}) + \varepsilon}$. Nhờ đó loại bỏ hoàn toàn mạng Critic! Với Toán và Code, phần thưởng $r_i \in \{0, 1\}$ kiểm chứng được tất định bằng trình biên dịch / unit test / bộ giải ký hiệu (**RLVR — Reinforcement Learning with Verifiable Rewards**), tránh hiện tượng *reward hacking* hay gặp trên Reward Model học xấp xỉ.
