# Hệ thống 8 Lộ trình Học tập theo Mục tiêu (Learning Paths)

> **Hướng dẫn chọn lộ trình:** Giáo trình được thiết kế để phục vụ từ người mới bắt đầu hoàn toàn đến kỹ sư phần mềm / dữ liệu muốn chuyên sâu từng mảng.
>
> **Giả định ước tính thời gian:** Mọi con số tuần học dưới đây được ước lượng dựa trên giả định người học dành đều đặn **~10 giờ tự học và tự gõ lại code mỗi tuần** (gồm đọc lý thuyết, tính tay ví dụ, tự cài đặt từ đầu và làm bài tập). Tốc độ thực tế sẽ khác nhau tùy nền tảng sẵn có.
>
> **Lưu ý trách nhiệm nghề nghiệp:** Hoàn thành một lộ trình học tập giúp bạn nắm vững nền tảng khoa học và xây dựng được sản phẩm thực hành kiểm chứng được, nhưng **không tự động đảm bảo hay cam kết đủ điều kiện trúng tuyển cho một vị trí tuyển dụng cụ thể** (vì yêu cầu thực tế còn phụ thuộc kinh nghiệm dự án, kỹ năng hệ thống và tiêu chí riêng của từng tổ chức).

⬅️ [Trang chủ Giáo trình](../README.md) · 🗺️ [Roadmap 14 Modules](../ROADMAP.md) · 🏆 [Danh mục Dự án](../projects/README.md)

---

## Tổng quan So sánh 8 Lộ trình

| # | Lộ trình | Đối tượng phù hợp | Giả định đầu vào | Thời lượng ước tính (@ 10h/tuần) |
|---|---|---|---|---|
| **1** | **Beginner AI Engineering Path** | Người mới hoàn toàn từ con số 0 | Không yêu cầu biết lập trình hay toán cao cấp | ~28–32 tuần (280–320 giờ) |
| **2** | **Machine Learning Engineer Path** | Sinh viên CS/IT, Data Analyst hướng tới ML & dữ liệu bảng | Đã biết Python cơ bản (`Module 00` + `01: 00a–00b`) | ~14–16 tuần (140–160 giờ) |
| **3** | **Deep Learning Engineer Path** | Người muốn nắm sâu mạng nơ-ron, PyTorch, CV & NLP/Transformer | Đã nắm Python & Toán nền (`Module 01–02`) | ~16–18 tuần (160–180 giờ) |
| **4** | **Generative AI Engineer Path** | Kỹ sư muốn làm chủ mô hình sinh (VAE/GAN/Diffusion & LLM/Fine-tuning) | Đã nắm Python, Toán nền & DL cơ bản | ~14–16 tuần (140–160 giờ) |
| **5** | **RAG Engineer Path** | Lập trình viên xây dựng hệ thống Tìm kiếm ngữ nghĩa & Hỏi đáp tài liệu | Đã nắm Python, Async, API & Vector cơ bản | ~10–12 tuần (100–120 giờ) |
| **6** | **AI Agent Engineer Path** | Kỹ sư phát triển hệ thống tự động hóa Tool Calling, Workflow & MCP | Đã nắm Python, Async, Pydantic & LLM cơ bản | ~10–12 tuần (100–120 giờ) |
| **7** | **MLOps Engineer Path** | Backend / DevOps / ML Engineer chuyên triển khai & vận hành AI | Đã biết Python, Linux/Git cơ bản & 1 mô hình ML/LLM | ~12–14 tuần (120–140 giờ) |
| **8** | **Full AI Engineer Path** | Lộ trình toàn diện từ gốc Khoa học máy tính tới System Design & Research | Không yêu cầu đầu vào (hoặc bỏ qua Module 00 nếu đã vững) | ~36–42 tuần (360–420 giờ) |

---

## Chi tiết từng Lộ trình Học tập

### 1. Beginner AI Engineering Path (Dành cho người bắt đầu từ con số 0)
- **Kiến thức tiên quyết:** Không yêu cầu (bắt đầu từ cách máy tính hoạt động và dòng lệnh đầu tiên).
- **Danh sách Module & Bài học theo thứ tự:**
  1. [Module 00 – CS, Tư duy Giải thuật & Môi trường Dev](../00-cs-and-dev-foundations/README.md) *(Toàn bộ 4 bài + bài tập)* — ~3 tuần.
  2. [Module 01 – Python for AI Engineering](../01-python-for-ai/README.md) *(Đi tuần tự từ `Chương 00a, 00b` cơ bản lên `Chương 01–05` chuyên sâu)* — ~5 tuần.
  3. [Module 02 – Mathematics for AI From Scratch](../02-mathematics-for-ml/README.md) *(Toàn bộ 6 bài: Vector, Ma trận, SVD, Giải tích, Xác suất Bayes, Gradient Descent)* — ~5 tuần.
  4. [Module 03 – Data Engineering, SQL & Classical ML](../03-advanced-machine-learning/README.md) — ~5 tuần.
  5. [Module 04 – Deep Learning Foundations](../04-deep-learning/README.md) & [Module 05 – PyTorch Engineering](../05-pytorch-engineering/README.md) — ~5 tuần.
  6. Ứng dụng LLM, RAG & Agent thực tế: [Bài 2 (LLM & Prompting)](../phases/02-llm-foundations-and-prompting/README.md) → [Bài 3 (Embeddings & Search)](../phases/03-embeddings-vectordb-and-search/README.md) → [Bài 4 (RAG)](../phases/04-rag-production-end-to-end/README.md) → [Bài 5 (Agents & MCP)](../phases/05-agents-tools-and-mcp/README.md) → [Bài 7 (Evals & Guardrails)](../phases/07-evals-observability-and-guardrails/README.md) — ~6 tuần.
- **Dự án cần hoàn thành:** Semantic Search Engine từ đầu + Document Question Answering Assistant (có bộ kiểm thử tự động và Docker).

---

### 2. Machine Learning Engineer Path (Trọng tâm Dữ liệu, Thuật toán ML & Tối ưu mô hình)
- **Kiến thức tiên quyết:** Lập trình cơ bản và môi trường Git/CLI ([Module 00](../00-cs-and-dev-foundations/README.md), [Module 01 Chương 00a–00b](../01-python-for-ai/README.md)).
- **Danh sách bài học:**
  1. [Module 01 Chương 01–04](../01-python-for-ai/README.md) *(Cấu trúc dữ liệu, Generators, NumPy `strides` & Pandas)* — ~3 tuần.
  2. [Module 02 – Mathematics for AI](../02-mathematics-for-ml/README.md) *(Toàn bộ 6 bài, đặc biệt SVD, Xác suất MLE/MAP & Tối ưu)* — ~4 tuần.
  3. [Module 03 – Data Processing, SQL, Classical ML & Model Evaluation](../03-advanced-machine-learning/README.md) *(10 thuật toán ML từ đầu, chống Data Leakage, Cross-Validation, Tuning)* — ~5 tuần.
  4. [Module 01 Chương 05 (FastAPI & Docker)](../01-python-for-ai/chapters/05-production-python-fastapi-and-docker.md) + [Module 11 / Bài 8 (Model Serving, Drift & MLOps)](../phases/08-serving-inference-and-llmops/README.md) — ~3 tuần.
- **Dự án cần hoàn thành:** Hệ thống Gợi ý / Dự đoán có Pipeline chống Data Leakage + REST API phục vụ mô hình kèm giám sát phân phối dữ liệu.

---

### 3. Deep Learning Engineer Path (Trọng tâm Neural Networks, PyTorch, CV & NLP)
- **Kiến thức tiên quyết:** [Module 01](../01-python-for-ai/README.md) và [Module 02](../02-mathematics-for-ml/README.md).
- **Danh sách bài học:**
  1. Ôn nhanh đánh giá mô hình & Regularization ở [Module 03](../03-advanced-machine-learning/README.md) — ~2 tuần.
  2. [Module 04 – Deep Learning Foundations](../04-deep-learning/README.md) *(Tự viết MLP & Backpropagation ma trận bằng NumPy)* — ~4 tuần.
  3. [Module 05 – PyTorch Engineering](../05-pytorch-engineering/README.md) *(Tensor Storage, Autograd, DataLoader, Checkpointing, AMP, GPU Memory)* — ~4 tuần.
  4. [Module 06 – Computer Vision & Visual Generative Models](../06-computer-vision/README.md) *(CNN, ResNet, YOLO, U-Net, ViT, VAE/Diffusion)* — ~4 tuần.
  5. [Module 07 – NLP & Transformer From Scratch](../07-natural-language-processing/README.md) *(Word2Vec, LSTM, Attention, tự xây Transformer bằng PyTorch)* — ~4 tuần.
- **Dự án cần hoàn thành:** Pipeline huấn luyện mạng sâu tái lập được kết quả (CV hoặc Transformer nhỏ từ đầu) kèm báo cáo Ablation Study.

---

### 4. Generative AI Engineer Path (Mô hình sinh Đa phương thức & Large Language Models)
- **Kiến thức tiên quyết:** [Module 01](../01-python-for-ai/README.md), [Module 02](../02-mathematics-for-ml/README.md), [Module 04–05](../04-deep-learning/README.md).
- **Danh sách bài học:**
  1. Phần Mô hình sinh thị giác trong [Module 06](../06-computer-vision/README.md) *(Autoencoder, VAE, GAN, Diffusion Model)* — ~3 tuần.
  2. Kiến trúc Transformer từ đầu trong [Module 07](../07-natural-language-processing/README.md) — ~3 tuần.
  3. [Module 08 / Bài 2 (LLM Internals, Decoding, Prompt/Context Engineering)](../phases/02-llm-foundations-and-prompting/README.md) — ~3 tuần.
  4. [Module 08 / Bài 6 (Fine-Tuning, LoRA, DoRA, QLoRA, Quantization, DPO & GRPO)](../phases/06-finetuning-peft-and-post-training/README.md) — ~4 tuần.
  5. [Bài 7 (Evaluation & Guardrails)](../phases/07-evals-observability-and-guardrails/README.md) + [Bài 8 (vLLM, Speculative Decoding & Serving)](../phases/08-serving-inference-and-llmops/README.md) — ~3 tuần.
- **Dự án cần hoàn thành:** Huấn luyện mô hình ngôn ngữ nhỏ từ đầu + Fine-tune/Chưng cất mô hình miền chuyên biệt bằng QLoRA ([Challenge 3](../projects/README.md)).

---

### 5. RAG Engineer Path (Chuyên sâu Truy xuất Thông tin, Vector DB & Hỏi đáp Có Căn cứ)
- **Kiến thức tiên quyết:** [Module 01](../01-python-for-ai/README.md) (đặc biệt Async, NumPy, FastAPI) và [Module 02 Bài 01–02](../02-mathematics-for-ml/README.md) (Vector, Norm, Cosine Similarity).
- **Danh sách bài học:**
  1. Nền tảng SQL & Xử lý dữ liệu trong [Module 03](../03-advanced-machine-learning/README.md) — ~2 tuần.
  2. [Bài 2 – LLM Foundations, Context Rot & Structured Outputs](../phases/02-llm-foundations-and-prompting/README.md) — ~2 tuần.
  3. [Bài 3 – Embeddings, HNSW/IVF, Okapi BM25 & Hybrid RRF](../phases/03-embeddings-vectordb-and-search/README.md) — ~3 tuần.
  4. [Bài 4 – RAG Không Framework, Parsing, Chunking, ACL & Citations](../phases/04-rag-production-end-to-end/README.md) — ~3 tuần.
  5. [Bài 7 – Retrieval Metrics (`Recall@k`, `MRR`, `NDCG@k`) & Faithfulness Evaluation](../phases/07-evals-observability-and-guardrails/README.md) — ~2 tuần.
- **Dự án cần hoàn thành:** Semantic Search Engine từ đầu + Enterprise Hybrid RAG Assistant với PostgreSQL/`pgvector`, phân quyền ACL và bộ kiểm thử hồi quy ([Challenge 1](../projects/README.md)).

---

### 6. AI Agent Engineer Path (Hệ thống Tự động hóa, Tool Calling, Workflow & MCP)
- **Kiến thức tiên quyết:** [Module 01](../01-python-for-ai/README.md) (OOP, `Protocol`, Pydantic v2, `asyncio`, Rate Limiting, FastAPI).
- **Danh sách bài học:**
  1. [Bài 2 – Context Engineering & Constrained Structured Outputs](../phases/02-llm-foundations-and-prompting/README.md) — ~2 tuần.
  2. [Bài 3 & Bài 4 – Công cụ Truy xuất Tri thức cho Agent](../phases/03-embeddings-vectordb-and-search/README.md) — ~3 tuần.
  3. [Bài 5 – Chatbot vs Workflow vs Agent, ReAct Loop từ đầu, Memory, HITL & MCP](../phases/05-agents-tools-and-mcp/README.md) — ~3 tuần.
  4. [Bài 7 – Đánh giá Quỹ đạo Agent, Tracing & Bảo mật OWASP (Prompt Injection / Rule of Two)](../phases/07-evals-observability-and-guardrails/README.md) — ~2 tuần.
  5. [Bài 9 – Thiết kế Kiến trúc Agent Chịu lỗi (Case Study 2 & 4)](../phases/09-ai-system-design/README.md) — ~1.5 tuần.
- **Dự án cần hoàn thành:** Safe Operations / Support Agent Workflow có State Persistence, Idempotency, HITL và bộ kiểm thử bảo mật ([Challenge 2](../projects/README.md)).

---

### 7. MLOps Engineer Path (Triển khai, Tối ưu Suy luận, Gateway & Giám sát Vận hành)
- **Kiến thức tiên quyết:** [Module 00 Bài 03–04](../00-cs-and-dev-foundations/README.md) (Linux, Git, Testing) và [Module 01](../01-python-for-ai/README.md).
- **Danh sách bài học:**
  1. [Module 01 Chương 03 & Chương 05](../01-python-for-ai/chapters/05-production-python-fastapi-and-docker.md) *(Memory, Rate Limiting, FastAPI Pure ASGI Telemetry, Dockerfile)* — ~3 tuần.
  2. [Module 05 – PyTorch GPU Memory, Checkpointing & Reproducibility](../05-pytorch-engineering/README.md) — ~3 tuần.
  3. [Bài 7 – CI Regression Gates, OpenTelemetry Tracing & Guardrails](../phases/07-evals-observability-and-guardrails/README.md) — ~2 tuần.
  4. [Bài 8 – Quantization, `vLLM` PagedAttention, Continuous Batching, Circuit Breaker Gateway & Drift](../phases/08-serving-inference-and-llmops/README.md) — ~3 tuần.
  5. [Bài 9 – Back-of-the-Envelope Capacity Planning (QPS, HNSW RAM, KV Cache VRAM, Cascade Cost)](../phases/09-ai-system-design/README.md) — ~2 tuần.
- **Dự án cần hoàn thành:** Multi-Provider LLM Gateway có Circuit Breaker, Redis Token-Bucket Rate Limiter, Caching và Load Testing ([Challenge 4](../projects/README.md)).

---

### 8. Full AI Engineer Path (Lộ trình Toàn diện `Module 00 → Module 13`)
- **Kiến thức tiên quyết:** Không yêu cầu (nếu đã vững lập trình Python cơ bản và Git/Linux, có thể làm nhanh bài kiểm tra cuối `Module 00` rồi bắt đầu từ `Module 01 Chương 01`).
- **Trình tự học tập:** Đi trọn vẹn theo thứ tự tiên quyết `Module 00 → 01 → 02 → 03 → 04 → 05 → 06 → 07 → 08 → 09 → 10 → 11 → 12 → 13` trên [ROADMAP.md](../ROADMAP.md).
- **Dự án cần hoàn thành:** Tối thiểu 3 dự án trải đều 3 tầng năng lực: (1) Một mô hình huấn luyện/tinh chỉnh có đánh giá Ablation, (2) Hệ thống Hybrid RAG có phân quyền & CI Eval Gate, và (3) Hệ thống AI Agent hoặc Multi-Provider Gateway đóng gói hoàn chỉnh.
