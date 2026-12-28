# Tài liệu tham khảo — Bài 2: LLM Foundations & Prompt / Context Engineering

⬅️ [Quay lại Bài 2](README.md) · 📝 [Bài tập](exercises/exercises.md) · ✅ [Lời giải](solutions/solutions.md)

---

## Bài báo nghiên cứu gốc (Original Research Papers)

1. **Vaswani et al. (2017)** — *Attention Is All You Need* (NeurIPS 2017)
   - https://arxiv.org/abs/1706.03762
   - Kiến trúc Transformer gốc, cơ chế Scaled Dot-Product Attention và Multi-Head Attention quyết định chi phí Prefill $O(N^2)$ và KV Cache ở pha Decode.
2. **Sennrich, Haddow & Birch (2016)** — *Neural Machine Translation of Rare Words with Subword Units* (ACL 2016)
   - https://arxiv.org/abs/1508.07909
   - Đưa thuật toán nén Byte-Pair Encoding (BPE) vào phân tách từ phụ (subword tokenization), loại bỏ vấn đề từ ngoài từ vựng (`<UNK>`).
3. **Holtzman et al. (2020)** — *The Curious Case of Neural Text Degeneration* (ICLR 2020)
   - https://arxiv.org/abs/1904.09751
   - Phân tích hiện tượng lặp vô nghĩa của Greedy/Beam Search trên văn bản mở và đề xuất **Nucleus Sampling (Top-$p$)**.
4. **Su et al. (2021)** — *RoFormer: Enhanced Transformer with Rotary Position Embedding*
   - https://arxiv.org/abs/2104.09864
   - Cơ sở toán học của **RoPE** (nhân ma trận quay phức theo vị trí tương đối trên $Q, K$), dùng trong hầu hết LLM hiện đại (Llama, Qwen, Mistral, Gemma).
5. **Liu et al. (2023)** — *Lost in the Middle: How Language Models Use Long Contexts* (TACL 2024)
   - https://arxiv.org/abs/2307.03172
   - Thực nghiệm chứng minh đường cong chữ U của khả năng trích xuất thông tin trong context dài (tốt ở đầu/cuối, suy giảm ở giữa).

## Tài liệu kỹ thuật & Thư viện chính thống (Official Documentation)

6. **OpenAI Official Documentation — Structured Outputs**
   - https://platform.openai.com/docs/guides/structured-outputs
   - Cơ chế constrained decoding theo JSON Schema và sự khác biệt giữa `response_format` schema cứng với JSON mode thông thường.
7. **Anthropic Official Documentation — Prompt & Context Engineering Overview**
   - https://docs.anthropic.com/en/docs/build-with-claude/prompt-engineering/overview
   - Hướng dẫn cấu trúc XML tags, few-shot examples và kiểm soát hành vi từ chối khi thiếu dữ kiện.
8. **`tiktoken` — Fast BPE Tokenizer (OpenAI GitHub)**
   - https://github.com/openai/tiktoken
   - Triển khai Byte-level BPE hiệu năng cao dùng để đếm chính xác token và dự toán ngân sách context/cost.
9. **Hugging Face Transformers Documentation**
   - https://huggingface.co/docs/transformers/index
   - Tài liệu chuẩn về `AutoTokenizer`, chat templates, generation config (`temperature`, `top_p`, `max_new_tokens`).
