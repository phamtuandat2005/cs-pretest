# Bài tập tự luyện — Bài 6: Fine-Tuning, PEFT & Post-Training

⬅️ [Quay lại Bài 6](../README.md) · ✅ [Lời giải & Phân tích đáp án sai](../solutions/solutions.md) · 📚 [Tài liệu tham khảo](../references.md)

---

### Bài 6.1 — Suy luận toán học & Tính tay (Đếm tham số LoRA vs DoRA & Tỉ lệ Scaling $\alpha / r$)

Xét một khối Transformer có kích thước ẩn $d_{\text{model}} = 4{,}096$, chiều FFN trung gian $d_{\text{ff}} = 14{,}336$, sử dụng **Grouped-Query Attention (GQA)** với 32 query heads ($d_{\text{head}} = 128 \Rightarrow 4{,}096$) và 8 KV heads ($8 \times 128 = 1{,}024$). Một khối gồm 7 ma trận tuyến tính không bias (`out_features × in_features`):
- `q_proj`: $4096 \times 4096$ · `k_proj`: $1024 \times 4096$ · `v_proj`: $1024 \times 4096$ · `o_proj`: $4096 \times 4096$
- `gate_proj`: $14336 \times 4096$ · `up_proj`: $14336 \times 4096$ · `down_proj`: $4096 \times 14336$

1. Tính tổng số tham số gốc của 1 khối này.
2. Khi gắn **LoRA** với hạng $r = 16$ vào toàn bộ 7 lớp (`all-linear`), tính tổng số tham số khả huấn luyện của 1 khối và tỉ lệ phần trăm so với tham số gốc.
3. Nếu chuyển từ **LoRA** sang **DoRA** ($r = 16$, vector biên độ $\mathbf{m} \in \mathbb{R}^{1 \times k}$ theo cột đầu vào $k = \text{in\_features}$), số tham số khả huấn luyện của 1 khối tăng thêm chính xác bao nhiêu tham số?

---

### Bài 6.2 — Triển khai thuật toán: Completion-Only Loss Masking (`build_sft_labels`)

Khi huấn luyện SFT hội thoại, ta chỉ tính Cross-Entropy loss trên các token phản hồi của `assistant` (bao gồm cả token kết thúc `<EOS>` của lượt đó!) và đặt nhãn `-100` cho toàn bộ token thuộc `system` và `user`.
Viết hàm `build_sft_labels(turns: list[tuple[str, list[int]]], eos_token_id: int) -> tuple[list[int], list[int]]`:
- Mỗi phần tử trong `turns` là `(role, token_ids)` với `role` thuộc `{"system", "user", "assistant"}` (`token_ids` chưa gồm `eos_token_id`).
- Hàm nối mỗi lượt kèm đúng 1 `eos_token_id` ở cuối lượt để tạo `input_ids`.
- Mảng `labels` có cùng độ dài với `input_ids`: với lượt `"system"` hoặc `"user"`, toàn bộ vị trí (kể cả `eos_token_id` của lượt đó) mang giá trị `-100`; với lượt `"assistant"`, giữ nguyên `token_ids + [eos_token_id]`!
- Ném `ValueError` nếu không có bất kỳ token huấn luyện nào khác `-100` (tránh lỗi chia cho `0` tạo `NaN` loss khi batch toàn `-100`!).

---

### Bài 6.3 — Trắc nghiệm phân tích lỗi: Merge LoRA trực tiếp vào Base 4-bit & Bẫy Mask mất `<EOS>`

Một kỹ sư fine-tune QLoRA thành công (val loss giảm mượt). Khi đóng gói model để deploy, kỹ sư gặp đồng thời 2 hiện tượng:
- **(Hiện tượng 1)** Gọi `merge_and_unload()` ngay trên đối tượng model đang load ở chế độ `load_in_4bit=True` → độ chính xác trên tập test tụt mạnh so với lúc chạy eval với adapter rời.
- **(Hiện tượng 2)** Khi thử nghiệm, model trả lời đúng nội dung xong nhưng **không dừng lại** mà tiếp tục tự sinh thêm câu hỏi mới và lặp cho đến khi chạm `max_new_tokens`.

Giải thích nào dưới đây chỉ đúng nguyên nhân gốc của **cả hai** hiện tượng?

- **A.** Do hạng `r = 16` quá nhỏ nên sau khi merge ma trận bị suy biến hạng; cần tăng `r = 512` và đặt `temperature = 2.0`.
- **B.** *(Hiện tượng 1)* Trọng số 4-bit NF4 có lưới lượng tử hóa rất thô; gộp $\Delta W$ nhỏ trực tiếp vào tensor 4-bit rồi lượng tử hóa lại ngay làm mất phần lớn thông tin tinh chỉnh — cần load lại **base model ở BF16/FP16 gốc**, gắn adapter, `merge_and_unload()` ở độ chính xác cao (sau đó mới lượng tử hóa AWQ/GGUF nếu cần). *(Hiện tượng 2)* Cấu hình `tokenizer.pad_token = tokenizer.eos_token` kết hợp bước mask toàn bộ vị trí `input_ids == pad_token_id` thành `-100` đã vô tình **xóa luôn nhãn của token `<EOS>` cuối câu trả lời**, khiến model không bao giờ được học xác suất phát tín hiệu kết thúc!
- **C.** Do `DoRA` bắt buộc phải train 50 epoch mới học được token `<EOS>`.
- **D.** Do bật `model.config.use_cache = False` lúc train làm hỏng vĩnh viễn trọng số `k_proj` và `v_proj` sau khi lưu checkpoint.

---

### Bài 6.4 — Câu hỏi phỏng vấn chuyên sâu ("Tại sao?")

1. **Tại sao** trong công thức LoRA $\Delta W = \frac{\alpha}{r} B A$, các tác giả lại nhân thêm hệ số tỉ lệ $\frac{\alpha}{r}$ thay vì chỉ viết $\Delta W = B A$? Điều này giúp ích gì khi bạn thử nghiệm thay đổi hạng từ $r = 8$ lên $r = 32$?
2. **Tại sao** **GRPO** (dùng trong DeepSeekMath / DeepSeek-R1) lại tiết kiệm gần một nửa bộ nhớ huấn luyện RL so với **PPO** truyền thống và đặc biệt phù hợp với các bài toán Toán / Lập trình?
