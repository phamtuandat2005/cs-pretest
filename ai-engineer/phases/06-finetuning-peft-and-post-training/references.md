# Tài liệu tham khảo — Bài 6: Fine-Tuning, PEFT (LoRA / QLoRA / DoRA) & Post-Training

⬅️ [Quay lại Bài 6](README.md) · 📝 [Bài tập](exercises/exercises.md) · ✅ [Lời giải](solutions/solutions.md)

---

## Bài báo nghiên cứu gốc (Original Research Papers)

1. **Hu et al. (2021)** — *LoRA: Low-Rank Adaptation of Large Language Models* (ICLR 2022)
   - https://arxiv.org/abs/2106.09685
   - Bài báo gốc của **LoRA**: đóng băng $W_0$, xấp xỉ cập nhật hạng thấp $\Delta W = \frac{\alpha}{r}BA$, khởi tạo $B=0$ và gộp trọng số không tăng độ trễ suy luận.
2. **Dettmers et al. (2023)** — *QLoRA: Efficient Finetuning of Quantized LLMs* (NeurIPS 2023)
   - https://arxiv.org/abs/2305.14314
   - Đề xuất kiểu dữ liệu phân vị chuẩn **4-bit NormalFloat (NF4)**, **Double Quantization** và **Paged Optimizers**.
3. **Liu et al. (2024)** — *DoRA: Weight-Decomposed Low-Rank Adaptation* (ICML 2024, Oral)
   - https://arxiv.org/abs/2402.09353
   - Phân rã trọng số thành vector biên độ $\mathbf{m}$ và ma trận hướng $V$, gắn LoRA vào thành phần hướng kèm kỹ thuật ngắt gradient mẫu số để giảm VRAM.
4. **Rafailov et al. (2023)** — *Direct Preference Optimization: Your Language Model is Secretly a Reward Model* (NeurIPS 2023)
   - https://arxiv.org/abs/2305.18290
   - Biến đổi bài toán tối ưu RLHF có ràng buộc KL thành hàm mất mát phân loại trực tiếp trên cặp `(chosen, rejected)` (**DPO**).
5. **Shao et al. (2024)** — *DeepSeekMath: Pushing the Limits of Mathematical Reasoning in Open Language Models*
   - https://arxiv.org/abs/2402.03300
   - Giới thiệu thuật toán **GRPO (Group Relative Policy Optimization)**: thay mạng Critic đắt đỏ của PPO bằng đường cơ sở phần thưởng chuẩn hóa theo nhóm mẫu sinh từ cùng một prompt.

## Tài liệu thư viện chính thống (Official Documentation)

6. **Hugging Face PEFT Documentation**
   - https://huggingface.co/docs/peft/index
   - Tham chiếu chính thức về `LoraConfig`, `use_dora=True`, `target_modules="all-linear"` và `merge_and_unload()`.
7. **Hugging Face TRL (Transformer Reinforcement Learning) Documentation**
   - https://huggingface.co/docs/trl/index
   - Hướng dẫn `SFTTrainer`, `SFTConfig`, completion-only loss masking, `DPOTrainer` và `GRPOTrainer`.
