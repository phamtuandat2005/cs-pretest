# AI Engineering From Scratch — Giáo trình Mã nguồn mở Tiếng Việt

> **Tự học từ con số 0 đến triển khai hệ thống AI thực tế:** Hiểu sâu bản chất Khoa học máy tính, Toán học ứng dụng, Machine Learning, Deep Learning, Transformer, LLM, RAG, AI Agents và MLOps thông qua phương pháp **Xây dựng từ đầu (Learning From Scratch)** kết hợp **Thực nghiệm kiểm chứng (Learning by Doing)**.

> 🌐 **ĐỌC TRỰC TUYẾN TRÊN GIAO DIỆN WEB (Hỗ trợ Dark Mode, Công thức KaTeX, Sơ đồ Mermaid, Tìm kiếm `Ctrl+K` & Theo dõi tiến độ):**
> 👉 **https://phamtuandat2005.github.io/cs-pretest/ai-engineer/**

---

## 1. Giáo trình này dành cho ai?

Dự án giáo dục mã nguồn mở này được thiết kế tự chứa (*self-contained*), không mặc định người học đã biết trước thuật ngữ chuyên ngành, phục vụ 6 nhóm đối tượng:
- **Người mới hoàn toàn (Zero Background):** Bắt đầu từ [Module 00](00-cs-and-dev-foundations/README.md) để hiểu máy tính, nhị phân, dòng lệnh, Git và lập trình Python từ dòng code đầu tiên.
- **Sinh viên CNTT & Khoa học máy tính:** Nắm chắc nền tảng toán học, cơ chế bộ nhớ CPython/NumPy/Tensor và tự tay cài đặt các thuật toán cốt lõi trước khi dùng thư viện.
- **Lập trình viên phần mềm chuyển sang AI Engineering:** Đi tắt qua [8 Lộ trình học theo mục tiêu](learning-paths/README.md) để làm chủ Embeddings, RAG, Agents, Evaluation và Serving.
- **Người học ML phát triển lên Deep Learning & GenAI:** Hiểu rõ lan truyền ngược ma trận, PyTorch internals, CNN/ViT, VAE/GAN/Diffusion và Transformer từ đầu.
- **Kỹ sư xây dựng ứng dụng LLM, RAG & AI Agent:** Thiết kế pipeline không phụ thuộc mù quáng vào framework, có phân quyền ACL, chống Prompt Injection và bộ kiểm thử hồi quy.
- **Kỹ sư MLOps / Hệ thống:** Tối ưu suy luận GPU (`vLLM`, PagedAttention, Quantization), thiết kế LLM Gateway, CI/CD và giám sát Drift.

**[🚀 Bắt đầu từ Số 0 (Module 00)](00-cs-and-dev-foundations/README.md)** · **[🧭 Chọn 1 trong 8 Lộ trình học](learning-paths/README.md)** · **[🗺️ Kiến trúc & Roadmap](ROADMAP.md)** · **[📊 Tiến độ (`PROGRESS.md`)](PROGRESS.md)** · **[📖 Từ điển Thuật ngữ](glossary/README.md)** · **[⚡ Cheatsheets](cheatsheets/README.md)**

---

## 2. Triết lý Sư phạm

Một lời gọi hàm thư viện che giấu chính phần dễ hỏng nhất trên thực tế. Khi hàm mất mát biến thành `NaN`, khi RAG trả về tài liệu sai dù không báo lỗi, hay khi Agent lặp vô tận một công cụ, chỉ người từng tự viết phiên bản nhỏ từ đầu mới biết chính xác phải nhìn vào đâu.

Mỗi bài học trong giáo trình đi theo chuỗi nhận thức thống nhất:
$$\text{Vấn đề} \rightarrow \text{Trực giác} \rightarrow \text{Lý thuyết & Toán} \rightarrow \text{Cơ chế Bộ nhớ} \rightarrow \text{Tự cài đặt (From Scratch)} \rightarrow \text{Đối chiếu Thư viện} \rightarrow \text{Thực nghiệm & Bài tập}$$

---

## 3. Danh mục 14 Modules Chương trình Đào tạo (`00` – `13`)

| Module | Chủ đề & Phạm vi Kiến thức | Tiên quyết | Trạng thái |
|---|---|---|---|
| **00** | **[CS, Tư duy Giải thuật & Môi trường Phát triển](00-cs-and-dev-foundations/README.md)** *(CPU/RAM/GPU, Nhị phân/UTF-8/IEEE 754, Giải thuật & Big-O trực quan, Terminal/Linux, Git/GitHub, `venv`/`uv`, Đọc Traceback, Debugging & `pytest`)* | Không yêu cầu | ✅ **Hoàn thành** (4 bài + bài tập + lời giải + refs) |
| **01** | **[Python for AI Engineering](01-python-for-ai/README.md)** *(Cơ bản từ số 0 `00a–00b`: biến, luồng điều khiển, hàm, LEGB, container, file, module → Chuyên sâu `01–05`: CPython `PyObject`/`pymalloc`, OOP/`Protocol`/Pydantic, Iterators/Generators, Memory/GC/GIL/Async/Rate Limit, NumPy `strides`/Pandas, FastAPI ASGI SSE & Docker)* | Module 00 | ✅ **Hoàn thành** (7 chương + bài tập + lời giải + refs) |
| **02** | **[Mathematics for AI From Scratch](02-mathematics-for-ml/README.md)** *(Vector, Norm & Hình học; Ma trận, Tensor & Hệ phương trình; Trị riêng & SVD; Giải tích, Chain Rule, Gradient, Jacobian & Hessian; Xác suất, Thống kê, Bayes & MLE/Cross-Entropy; Tối ưu hóa & Gradient Descent từ đầu)* | Module 01 (`00a–00b`, `Ch 04`) | ✅ **Hoàn thành** (6 bài + bài tập + lời giải + refs) |
| **03** | **[Data Engineering, Classical ML & Model Evaluation](03-advanced-machine-learning/README.md)** *(Làm sạch dữ liệu, SQL/PostgreSQL, 10 thuật toán ML từ đầu bằng NumPy + Scikit-learn, Data Leakage, Bias–Variance, Cross-Validation & Metrics)* | Module 01, 02 | ⏳ Đang biên soạn kế tiếp |
| **04** | **[Deep Learning Foundations](04-deep-learning/README.md)** *(Perceptron, MLP, Activations, Loss, Suy dẫn Backpropagation ma trận & Xây dựng mạng nơ-ron bằng NumPy, SGD/Momentum/Adam/AdamW, Init, Norm, Dropout, Residual)* | Module 02, 03 | ⏳ Theo kế hoạch |
| **05** | **[PyTorch Engineering](05-pytorch-engineering/README.md)** *(Tensor Storage/Stride, Autograd, `nn.Module`, `Dataset`/`DataLoader`, Training Pipeline tái lập, Checkpointing, GPU Memory & Mixed Precision AMP)* | Module 04 | ⏳ Theo kế hoạch |
| **06** | **[Computer Vision & Visual Generative AI](06-computer-vision/README.md)** *(Biểu diễn ảnh, Conv2D từ đầu, CNN/ResNet, Transfer Learning, ViT, YOLO, U-Net + Autoencoder, VAE, GAN & Diffusion Models)* | Module 05 | ⏳ Theo kế hoạch |
| **07** | **[Natural Language Processing & Transformer From Scratch](07-natural-language-processing/README.md)** *(Tokenization, N-gram, Word2Vec, RNN/LSTM/GRU, Attention, NER + Giải phẫu & Xây dựng Transformer đầy đủ bằng PyTorch)* | Module 05 | ⏳ Theo kế hoạch |
| **08** | **[Large Language Models & Post-Training](08-generative-ai-llm/README.md)** *(Causal LM nhỏ từ đầu, Decoding, KV Cache, Context Engineering, LoRA/DoRA/QLoRA, Quantization, SFT/DPO/GRPO)* | Module 07 | 🔄 Học ngay bản thực chiến đã kiểm định: [Bài 2](phases/02-llm-foundations-and-prompting/README.md) & [Bài 6](phases/06-finetuning-peft-and-post-training/README.md) |
| **09** | **[Embeddings, Semantic Search & RAG Engineering](09-rag-engineering/README.md)** *(Bi/Cross-Encoder, HNSW, BM25+RRF, Semantic Search từ đầu, Parsing, Chunking, PostgreSQL/`pgvector`, RAG không framework & RAG Evaluation)* | Module 02, 08 | 🔄 Học ngay bản thực chiến đã kiểm định: [Bài 3](phases/03-embeddings-vectordb-and-search/README.md) & [Bài 4](phases/04-rag-production-end-to-end/README.md) |
| **10** | **[AI Agents, Tool Calling & MCP](10-agentic-ai/README.md)** *(Chatbot vs Workflow vs Agent, ReAct & Planning từ đầu, Memory/State, Multi-Agent, Giao thức MCP, OWASP Guardrails & Agent Evals)* | Module 08, 09 | 🔄 Học ngay bản thực chiến đã kiểm định: [Bài 5](phases/05-agents-tools-and-mcp/README.md) & [Bài 7](phases/07-evals-observability-and-guardrails/README.md) |
| **11** | **[AI Application Engineering, MLOps & LLMOps](11-mlops-deployment/README.md)** *(FastAPI REST/Upload/SSE/Cache/DB, Experiment Tracking, Registry, Docker, CI/CD, `vLLM` PagedAttention, LLM Gateway, Monitoring & Drift)* | Module 01, 08, 09 | 🔄 Học ngay bản thực chiến đã kiểm định: [Bài 8](phases/08-serving-inference-and-llmops/README.md) & [Module 01 Ch 05](01-python-for-ai/chapters/05-production-python-fastapi-and-docker.md) |
| **12** | **[AI Research, Benchmarking & Responsible AI](12-ai-research/README.md)** *(Phương pháp đọc bài báo gốc, Thiết kế thực nghiệm, Ablation Study, Kiểm định thống kê, AI Safety, Privacy & Responsible AI)* | Module 03, 08 | ⏳ Theo kế hoạch |
| **13** | **[AI System Design & Capstone Projects](13-practical-projects/README.md)** *(Thiết kế hệ thống mở rộng, Phân tích Trade-off Chất lượng/Độ trễ/Chi phí & các dự án tổng hợp có tiêu chí nghiệm thu)* | Module 09–11 | 🔄 Học ngay bản thực chiến đã kiểm định: [Bài 9](phases/09-ai-system-design/README.md), [Bài 10](phases/10-capstone-and-interviews/README.md) & [Projects](projects/README.md) |

---

## 4. Trung tâm Tài nguyên & Đóng góp Cộng đồng

- 🧭 **[learning-paths/](learning-paths/README.md):** 8 lộ trình chuyên biệt có ước tính thời gian và dự án mục tiêu.
- ⚡ **[cheatsheets/](cheatsheets/README.md):** Công thức nhẩm nhanh QPS, HNSW RAM, KV Cache VRAM, Sampling và Checklist gỡ lỗi.
- 📖 **[glossary/](glossary/README.md):** Từ điển thuật ngữ Anh – Việt chuẩn hóa.
- 🏆 **[projects/](projects/README.md) & [interviews/](interviews/README.md):** Đề bài dự án có tiêu chí nghiệm thu & khung tự luyện phỏng vấn kỹ thuật.
- 🤝 **[CONTRIBUTING.md](CONTRIBUTING.md) & [LESSON_TEMPLATE.md](LESSON_TEMPLATE.md):** Quy chuẩn học thuật, kiểm thử mã nguồn và kiểm chứng tài liệu tham khảo.
