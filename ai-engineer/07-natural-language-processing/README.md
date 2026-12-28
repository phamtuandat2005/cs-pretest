# Module 07 – Xử lý Ngôn ngữ Tự nhiên & Transformer From Scratch

> **Định hướng sư phạm:** Module này là **cầu nối tối quan trọng** đưa bạn từ xử lý văn bản cổ điển (`TF-IDF`, `N-gram`, **`BPE Tokenizer`**, **`Word2Vec`**), mô hình chuỗi tuần tự (`RNN`, `LSTM`, `GRU`, `Seq2Seq + Attention`) tới **tự xây dựng trọn vẹn kiến trúc `Transformer` từ con số 0** — giải thích từng chiều tensor `(B, T, D) -> (B, H, T, d_k)`, chứng minh vì sao phải chia $\sqrt{d_k}$, cơ chế **`RoPE`**, **`SwiGLU`** và so sánh rạch ròi **`Encoder-only` vs `Decoder-only` vs `Encoder-Decoder`**!

- **Kiến thức tiên quyết:** [Module 02 – Toán học cho AI](../02-mathematics-for-ml/README.md), [Module 04 – Deep Learning Foundations](../04-deep-learning/README.md) và [Module 05 – PyTorch Engineering](../05-pytorch-engineering/README.md).
- **Thời lượng tự học ước tính:** ~50–60 giờ (~5–6 tuần với tốc độ 10 giờ/tuần).
- **Liên kết điều hướng:** ⬅️ [Module 06 – Computer Vision](../06-computer-vision/README.md) · [Trang chủ](../README.md) · [Roadmap](../ROADMAP.md) · ➡️ [Module 08 – Generative AI & Large Language Models](../08-generative-ai-llm/README.md)

---

## Mục lục 5 Bài học trong Module 07

| Bài | Tiêu đề bài học | Trọng tâm Lý thuyết, Toán học & Tự Cài đặt |
|---|---|---|
| **[Bài 01](lessons/01-text-representation-ngram-and-bpe-tokenization-from-scratch.md)** | Biểu diễn Văn bản, `TF-IDF`, `N-gram` & **BPE Tokenization** từ Đầu | So sánh tách từ *Word / Char / Subword*; tự cài đặt bộ mã hóa **Byte-Pair Encoding (`BPE`)** từ đầu & độ đo **Perplexity** của mô hình ngôn ngữ `N-gram` |
| **[Bài 02](lessons/02-word-embeddings-and-word2vec-skipgram-from-scratch.md)** | Word Embeddings & **Word2Vec (Skip-Gram + Negative Sampling)** từ Đầu | Giả thuyết phân bố (*Distributional Hypothesis*); vì sao Full Softmax `V=100K` quá chậm; **tự cài và huấn luyện `Skip-Gram + Negative Sampling`** bằng NumPy |
| **[Bài 03](lessons/03-sequence-modeling-rnn-lstm-gru-and-seq2seq-attention.md)** | Mô hình Chuỗi (`RNN`, `LSTM`, `GRU`), `Seq2Seq + Attention`, NER & Text Classification | Chứng minh vì sao RNN bị *Vanishing Gradient* qua `BPTT`; cơ chế **Cell State** của LSTM; nút cổ chai vector ngữ cảnh của Seq2Seq & vai trò của Attention |
| **[Bài 04](lessons/04-transformer-self-attention-and-multi-head-attention-from-scratch.md)** | **Transformer Từ Đầu (Phần 1):** `Q/K/V`, Scaled Dot-Product & Multi-Head Attention | Chứng minh toán học hệ số chia **$\frac{1}{\sqrt{d_k}}$**; **Causal Mask**; theo dõi từng `shape` **`(B, T, D) -> (B, H, T, d_k)`**; tự cài **MHA** bằng NumPy kiểm chứng bất biến hoán vị |
| **[Bài 05](lessons/05-transformer-positional-encoding-rope-ffn-and-full-architecture.md)** | **Transformer Từ Đầu (Phần 2):** Sinusoidal PE, **`RoPE`**, `FFN/SwiGLU`, Pre-LN & 3 Kiến trúc | Suy dẫn **Rotary Position Embedding (`RoPE`)** bảo toàn khoảng cách tương đối; **Encoder-only (BERT) vs Decoder-only (GPT/LLaMA) vs Encoder-Decoder (T5)**; **Tiny Transformer hoàn chỉnh** (NumPy + PyTorch 2.x) |

## Bài tập, Lời giải & Tài liệu tham khảo

- 📝 **[Bài tập Thực hành Module 07 (Tính tay Attention/Shape/Perplexity + Starter Code có Automated Tests)](exercises/module-07-exercises.md)**
- ✅ **[Lời giải Chi tiết & Phân tích Phương án Nhiễu](solutions/module-07-solutions.md)**
- 📚 **[Tài liệu Tham khảo Chính thức (Verified HTTP 200)](references.md)**
