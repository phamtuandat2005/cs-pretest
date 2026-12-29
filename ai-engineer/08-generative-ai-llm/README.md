# Module 08 – Mô hình Ngôn ngữ Lớn & Hậu huấn luyện (LLMs & Post-Training)

> **Định hướng sư phạm:** Sau khi đã tự xây Transformer ở Module 07, Module 08 kết hợp **(1) 2 bài học thực hành từ đầu (*From Scratch*) bằng NumPy** (huấn luyện **Tiny Causal LM** + **Decoding `temperature`/`top-k`/`top-p`**, tính toán **`KV Cache`**, **Quantization `INT8`** và toán học **`LoRA / DoRA / QLoRA`**) với **(2) 2 chương thực chiến chuyên sâu đã qua kiểm định** tại `phases/02` và `phases/06` (bảo toàn 100% kiến thức, bài tập và lời giải!).

- **Kiến thức tiên quyết:** [Module 07 – NLP & Transformer From Scratch](../07-natural-language-processing/README.md) và [Module 05 – PyTorch Engineering (AMP & VRAM)](../05-pytorch-engineering/README.md).
- **Thời lượng tự học ước tính:** ~50–60 giờ (~5–6 tuần với tốc độ 10 giờ/tuần).
- **Liên kết điều hướng:** ⬅️ [Module 07 – NLP & Transformer](../07-natural-language-processing/README.md) · [Trang chủ](../README.md) · [Roadmap](../ROADMAP.md) · ➡️ [Module 09 – Embeddings & RAG Engineering](../09-rag-engineering/README.md)

---

## Mục lục Học tập Module 08

### Phần 1 — Bài học Cốt lõi Tự cài đặt từ Đầu (From Scratch)

| Bài | Tiêu đề bài học | Trọng tâm Kỹ thuật & Kiểm chứng NumPy |
|---|---|---|
| **[Bài 01](lessons/01-tiny-causal-lm-and-decoding-from-scratch.md)** | Xây dựng **Tiny Causal LM**, Chiến lược **Decoding (`Temp`, `Top-k`, `Top-p`)** & **KV Cache** | **Huấn luyện mô hình dự đoán token tiếp theo từ đầu**; tự cài `temperature`, `top-k`, **`top-p` (Nucleus Sampling)**; công thức dung lượng **`KV Cache` VRAM** & lý do `GQA` |
| **[Bài 02](lessons/02-lora-dora-quantization-and-alignment.md)** | **Quantization (`INT8`/`INT4`)**, **`LoRA` / `DoRA` / `QLoRA`** & Căn chỉnh (**`SFT → DPO → GRPO`**) | Tự cài lượng tử hóa đối xứng **`INT8` absmax** (đo sai số tái tạo MSE); giải thích cơ chế **`LoRA` vs `DoRA` (magnitude–direction)** & hàm mục tiêu **`DPO`** |
| **[Bài 03](lessons/03-moe-distillation-local-llms-and-reasoning-prompts.md)** | **Mixture of Experts (`MoE`)**, **Distillation**, **Local LLMs** & **Verbalized Sampling** | Sơ đồ PNG **Dense vs MoE**; tự cài **Sparse Top-K MoE Router + Load-Balancing Loss**; 3 kỹ thuật chưng cất, 4 công cụ chạy local & 7 tham số / 4 chiến lược decoding |

### Phần 2 — Chuyên sâu Thực chiến Đã Kiểm định (`phases/02` & `phases/06`)

- 📘 **[Chuyên đề LLM Foundations, Context Engineering & Structured Outputs](../phases/02-llm-foundations-and-prompting/README.md)** · [Bài tập](../phases/02-llm-foundations-and-prompting/exercises/exercises.md) · [Lời giải](../phases/02-llm-foundations-and-prompting/solutions/solutions.md)
- 📘 **[Chuyên đề Fine-Tuning, PEFT (`LoRA`/`DoRA`/`QLoRA`) & Post-Training (`SFT`/`DPO`/`GRPO`)](../phases/06-finetuning-peft-and-post-training/README.md)** · [Bài tập](../phases/06-finetuning-peft-and-post-training/exercises/exercises.md) · [Lời giải](../phases/06-finetuning-peft-and-post-training/solutions/solutions.md)
- 📚 **[Tài liệu Tham khảo Chính thức](references.md)**
