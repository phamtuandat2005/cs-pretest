# ROADMAP & Kiến trúc Chương trình — AI Engineering From Scratch (Tiếng Việt)

> **Định hướng:** Giáo trình mã nguồn mở tự học hoàn chỉnh, đưa người học đi từ **chưa có nền tảng lập trình hay toán cao cấp (Con số 0)** tới khả năng **tự xây dựng từ đầu (From Scratch), đánh giá, triển khai và vận hành các hệ thống AI thực tế**.

⬅️ [Trang chủ Giáo trình](README.md) · 🧭 [8 Lộ trình học theo mục tiêu](learning-paths/README.md) · 📊 [Tiến độ chi tiết (`PROGRESS.md`)](PROGRESS.md)

---

## 1. Sơ đồ Phụ thuộc Kiến thức Tiên quyết (Curriculum Dependency Graph)

```mermaid
flowchart TD
    M00["Module 00: CS, Tư duy Giải thuật & Môi trường Dev<br/>(Bắt đầu từ số 0: CPU/RAM/GPU, Nhị phân, Big-O, Linux, Git, Pytest)"]
    M01["Module 01: Python for AI Engineering<br/>(Cơ bản 00a–00b → Internals CPython, Memory/GC/GIL, Async, NumPy, FastAPI)"]
    M02["Module 02: Mathematics for AI From Scratch<br/>(Đại số tuyến tính, SVD, Giải tích/Gradient/Hessian, Xác suất Bayes, Tối ưu GD)"]
    M03["Module 03: Data Engineering, Classical ML & Model Evaluation<br/>(Làm sạch dữ liệu, SQL/PostgreSQL, ML từ đầu, Leakage, Bias-Variance, Metrics)"]
    M04["Module 04: Deep Learning Foundations<br/>(MLP, Activation, Loss, Backprop ma trận từ đầu bằng NumPy, Optimizers, Norm)"]
    M05["Module 05: PyTorch Engineering<br/>(Tensor Storage/Stride, Autograd, DataLoader, Training Pipeline tái lập, GPU/AMP)"]
    M06["Module 06: Computer Vision & Visual Generative AI<br/>(Conv2D từ đầu, CNN/ResNet, ViT, YOLO, U-Net + Autoencoder, VAE, GAN, Diffusion)"]
    M07["Module 07: NLP & Transformer From Scratch<br/>(Tokenization, Word2Vec, RNN/LSTM, Attention + Xây dựng Transformer đầy đủ)"]
    M08["Module 08: Large Language Models & Post-Training<br/>(Causal LM từ đầu, Decoding, KV Cache, LoRA/DoRA/QLoRA, Quantization, SFT/DPO/GRPO)"]
    M09["Module 09: Embeddings, Semantic Search & RAG Engineering<br/>(Bi/Cross-Encoder, HNSW, BM25+RRF, Parsing, Chunking, pgvector, RAG không framework)"]
    M10["Module 10: AI Agents, Tool Calling & MCP<br/>(Workflow vs Agent, ReAct/Planning từ đầu, Memory, Multi-Agent, MCP, OWASP Safety)"]
    M11["Module 11: AI Application Engineering, MLOps & LLMOps<br/>(FastAPI, Caching, Experiment Tracking, Docker, CI/CD, vLLM Serving, Drift & Evals)"]
    M12["Module 12: AI Research, Benchmarking & Responsible AI<br/>(Đọc Paper, Ablation Study, Thống kê thực nghiệm, AI Safety, Privacy & Governance)"]
    M13["Module 13: AI System Design & 7 Capstone Projects<br/>(Thiết kế mở rộng, Phân tích Trade-off & 7 Dự án tổng hợp từ dễ đến khó)"]

    M00 --> M01
    M01 --> M02
    M01 --> M03
    M02 --> M03
    M02 --> M04
    M03 --> M04
    M04 --> M05
    M05 --> M06
    M05 --> M07
    M07 --> M08
    M02 --> M09
    M08 --> M09
    M08 --> M10
    M09 --> M10
    M05 --> M11
    M08 --> M11
    M09 --> M11
    M08 --> M12
    M10 --> M13
    M11 --> M13
    M12 --> M13
```

---

## 2. Lý do Tái cấu trúc Sư phạm & Bảng Ánh xạ Cấu trúc Cũ → Cấu trúc Mới

### Lý do điều chỉnh kiến trúc
Qua kiểm định toàn bộ repository hiện có:
1. **Khắc phục "vách đá độ khó" cho người mới bắt đầu từ số 0:** Trước đây giáo trình mở đầu ngay tại Chương 1 của `01-python-for-ai` với con trỏ CPython `PyObject*` và `pymalloc`, bỏ trống kiến thức về phần cứng CPU/RAM/GPU, biểu diễn nhị phân/UTF-8/IEEE 754, dòng lệnh Linux/Git/Virtualenv và cú pháp lập trình cơ bản. Việc bổ sung **Module 00** và **2 chương cầu nối cơ bản (`00a`, `00b`) đầu Module 01** lấp đầy hoàn toàn khoảng trống này.
2. **Đảm bảo tính tự chứa 100% (*Self-Contained*):** Phần Xác suất – Thống kê, Làm sạch dữ liệu & SQL/PostgreSQL, Transformer From Scratch và Mô hình sinh ngoài LLM (VAE, GAN, Diffusion) được đưa trực tiếp thành các bài học chính thức trong `ai-engineer/` thay vì giả định người học đã biết từ bên ngoài.
3. **Bảo toàn 100% tri thức đã kiểm định:** Toàn bộ nội dung và bài tập/lời giải/nguồn tham khảo đã qua kiểm định của `01-python-for-ai/` và `phases/02..10` đều được **giữ nguyên đường dẫn hoạt động** cho tới khi từng module đích (`08..13`) tích hợp và mở rộng xong hoàn toàn.

### Bảng ánh xạ chi tiết Cấu trúc Cũ ↔ Cấu trúc Mới (14 Modules: `00` – `13`)

| Cấu trúc mới (`00` – `13`) | Phạm vi kiến thức chuẩn (21 nhóm chuyên đề) | Nguồn kế thừa / Ánh xạ từ cấu trúc cũ | Trạng thái hiện tại |
|---|---|---|---|
| **Module 00:** [00-cs-and-dev-foundations/](00-cs-and-dev-foundations/README.md) | CS & Programming Foundations + Dev Environment & Software Engineering | *Mới hoàn toàn (bổ sung cho người học từ số 0)* | ✅ **Hoàn thành** |
| **Module 01:** [01-python-for-ai/](01-python-for-ai/README.md) | Python cơ bản (`00a`, `00b`) → CPython Internals, Memory/GC/GIL, Async, NumPy/Pandas, FastAPI/Docker (`01..05`) | Giữ nguyên `01-python-for-ai/chapters/01..05` + bổ sung cầu nối cơ bản `00a, 00b` | ✅ **Hoàn thành** |
| **Module 02:** [02-mathematics-for-ml/](02-mathematics-for-ml/README.md) | Đại số tuyến tính, SVD, Giải tích (Gradient, Jacobian, Hessian), Xác suất & Bayes tự chứa, Tối ưu hóa GD | Thay thế khung chờ `02-mathematics-for-ml/` bằng 6 bài học + bài tập + lời giải | ✅ **Hoàn thành** |
| **Module 03:** [03-advanced-machine-learning/](03-advanced-machine-learning/README.md) | Data Processing & SQL/PostgreSQL + Classical Machine Learning (10 thuật toán từ đầu) + Model Evaluation & Optimization | Mở rộng khung `03-advanced-machine-learning/` | ⏳ Đang xếp hàng (tiếp theo) |
| **Module 04:** [04-deep-learning/](04-deep-learning/README.md) | Deep Learning Foundations (Perceptron, MLP, Backprop ma trận bằng NumPy từ đầu, Optimizers, Init, Norm, Dropout, Residual) | Mở rộng khung `04-deep-learning/` | ⏳ Chờ biên soạn |
| **Module 05:** [05-pytorch-engineering/](05-pytorch-engineering/README.md) | PyTorch Engineering (Tensor/Stride, Autograd, `nn.Module`, `DataLoader`, Training Loop tái lập, GPU VRAM, AMP) | Mở rộng khung `05-pytorch-engineering/` | ⏳ Chờ biên soạn |
| **Module 06:** [06-computer-vision/](06-computer-vision/README.md) | Computer Vision (Conv2D từ đầu, CNN/ResNet, ViT, YOLO, U-Net) + Generative AI thị giác (Autoencoder, VAE, GAN, Diffusion) | Mở rộng khung `06-computer-vision/` | ⏳ Chờ biên soạn |
| **Module 07:** [07-natural-language-processing/](07-natural-language-processing/README.md) | NLP Foundations (N-gram, Subword, Word2Vec, RNN/LSTM/GRU, Attention, NER) + **Transformer From Scratch** (Q/K/V, MHA, Shapes, PyTorch) | Mở rộng khung `07-natural-language-processing/` | ⏳ Chờ biên soạn |
| **Module 08:** [08-generative-ai-llm/](08-generative-ai-llm/README.md) | Large Language Models (Xây dựng Causal LM nhỏ từ đầu, Decoding, KV Cache, LoRA/DoRA/QLoRA, Quantization, Alignment SFT/DPO/GRPO) | Kế thừa & nâng cấp từ [phases/02](phases/02-llm-foundations-and-prompting/README.md) và [phases/06](phases/06-finetuning-peft-and-post-training/README.md) | 🔄 Đã có bản thực chiến đã kiểm định ở `phases/02, 06` |
| **Module 09:** [09-rag-engineering/](09-rag-engineering/README.md) | Embedding & Semantic Search từ đầu + Retrieval-Augmented Generation không dùng framework (`pgvector`, BM25+RRF, Rerank, RAG Eval) | Kế thừa & nâng cấp từ [phases/03](phases/03-embeddings-vectordb-and-search/README.md) và [phases/04](phases/04-rag-production-end-to-end/README.md) | 🔄 Đã có bản thực chiến đã kiểm định ở `phases/03, 04` |
| **Module 10:** [10-agentic-ai/](10-agentic-ai/README.md) | AI Agents (Chatbot vs Workflow vs Agent, Tool Calling, ReAct/Planning từ đầu, Memory, Multi-Agent, MCP, Guardrails) | Kế thừa & nâng cấp từ [phases/05](phases/05-agents-tools-and-mcp/README.md) và [phases/07](phases/07-evals-observability-and-guardrails/README.md) | 🔄 Đã có bản thực chiến đã kiểm định ở `phases/05, 07` |
| **Module 11:** [11-mlops-deployment/](11-mlops-deployment/README.md) | AI Application Engineering (FastAPI REST/Upload/SSE/Cache/DB) + MLOps & LLMOps (Tracking, Registry, Docker, CI/CD, `vLLM`, Drift, Monitoring) | Kế thừa & nâng cấp từ [phases/08](phases/08-serving-inference-and-llmops/README.md), [phases/07](phases/07-evals-observability-and-guardrails/README.md) & `Module 01 Ch 05` | 🔄 Đã có bản thực chiến đã kiểm định ở `phases/08` |
| **Module 12:** [12-ai-research/](12-ai-research/README.md) | Phương pháp đọc Paper, Thiết kế thực nghiệm, Ablation Study, Độ tin cậy thống kê, AI Safety, Privacy & Responsible AI | Mở rộng khung `12-ai-research/` | ⏳ Chờ biên soạn |
| **Module 13:** [13-practical-projects/](13-practical-projects/README.md) | AI System Design mở rộng & **7 Dự án Capstone tăng dần độ khó** (Search, Doc QA, RAG, RecSys, AI Matching, LLM App, Agent Workflow) | Kế thừa & mở rộng từ [phases/09](phases/09-ai-system-design/README.md), [phases/10](phases/10-capstone-and-interviews/README.md) và [projects/](projects/README.md) | 🔄 Đã có 4 Case Study & 4 Challenge ở `phases/09, 10, projects/` |

---

## 3. Triết lý Sư phạm Xuyên suốt

Mỗi bài học trong toàn bộ 14 Module đều tuân thủ khuôn mẫu 8 chặng nhận thức:

$$\text{Problem} \rightarrow \text{Intuition} \rightarrow \text{Theory} \rightarrow \text{Mathematics} \rightarrow \text{Implementation From Scratch} \rightarrow \text{Experiment} \rightarrow \text{Practical Application} \rightarrow \text{Evaluation}$$

Xem quy chuẩn biên soạn chi tiết từng mục tại [LESSON_TEMPLATE.md](LESSON_TEMPLATE.md) và quy trình đóng góp/kiểm định tại [CONTRIBUTING.md](CONTRIBUTING.md).
