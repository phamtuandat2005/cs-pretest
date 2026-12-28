# Báo cáo Kiểm định Tổng kết — AI Engineering From Scratch (`FINAL_AUDIT_REPORT.md`)

> **Phạm vi kiểm định:** Toàn bộ thư mục `ai-engineer/` gồm **14 Modules (`00` → `13`)**, 9 thư mục thực chiến `phases/02..10`, 8 Learning Paths, Từ điển thuật ngữ `glossary/`, Khuôn mẫu `LESSON_TEMPLATE.md`, `ROADMAP.md`, `PROGRESS.md` và giao diện đọc web Blueprint Paper `index.html`.
>
> **Cam kết cô lập phạm vi:** Tuyệt đối **không chỉnh sửa, xóa hay di chuyển** bất kỳ tệp nào thuộc phần ôn thi Pretest (`docs/`, `quiz/`, root `README.md`, root `index.html`, `images/`, `.nojekyll`).

⬅️ [Trang chủ Giáo trình](README.md) · 📊 [Tiến độ Chi tiết (`PROGRESS.md`)](PROGRESS.md) · 🗺️ [Roadmap 14 Modules](ROADMAP.md)

---

## 1. Mức độ Bao phủ Kiến thức (21 Nhóm Chuyên đề Chuẩn → 14 Modules)

| Nhóm chuyên đề | Module đảm nhiệm | Điểm nhấn Tự cài đặt Từ đầu (From Scratch) | Trạng thái |
|---|---|---|---|
| CS & Programming Foundations | **Module 00** (`lessons/01..04`) | CPU/RAM/GPU, Nhị phân/UTF-8/IEEE 754, Linear vs Binary Search (1M phần tử) & Big-O | ✅ Đạt |
| Dev Environment & Software Eng. | **Module 00** (`lessons/03..04`) | Linux CLI, Git, `venv`, đọc Traceback, Debugging & `pytest` | ✅ Đạt |
| Python for AI (Zero → Internals) | **Module 01** (`chapters/00a, 00b, 01..05`) | Cú pháp nền → `pymalloc`, `__slots__`, Generators, GC/GIL/Async/Rate Limit, NumPy `strides`, FastAPI Pure ASGI SSE | ✅ Đạt |
| Mathematics for AI (Self-contained) | **Module 02** (`lessons/01..06`) | Vector/Cosine, MatMul/Condition Number, Power Iteration & SVD, Chain Rule/Jacobian/Hessian, Bayes/MLE/LSE, GD/Momentum | ✅ Đạt |
| Data Processing, SQL & Classical ML | **Module 03** (`lessons/01..05`) | SQL Window Function (`sqlite3`/PostgreSQL), Validation Pipeline, Ridge, Lasso (Coordinate Descent), Logistic, KNN, NB, SVM, CART, RF, GBDT, K-Means++, DBSCAN, PCA | ✅ Đạt |
| Model Evaluation & Optimization | **Module 03** (`lessons/06`) | Thí nghiệm bóc trần Data Leakage (`90.8%` ảo trên nhiễu ngẫu nhiên!), Bias–Variance, Stratified K-Fold, `ROC-AUC` vs `PR-AUC`, `NDCG@k`, `Silhouette` | ✅ Đạt |
| Deep Learning Foundations | **Module 04** (`lessons/01..05`) | Perceptron/XOR, Activations/Losses, **NumPy Mini-NN Framework** (`gradcheck 3.99e-10`, Xoắn ốc 3 lớp `100%`), AdamW, He Init 30 tầng, RMSNorm, Dropout, Residual | ✅ Đạt |
| PyTorch Engineering | **Module 05** (`lessons/01..05`) | `StridedTensorView`, **Micro-Autograd DAG Engine** (Residual + Broadcast + Weight Sharing), Dynamic Padding (`-99.12%` token!), Atomic Checkpoint, AMP VRAM & `DynamicGradScaler` | ✅ Đạt |
| Computer Vision & Visual GenAI | **Module 06** (`lessons/01..05`) | `Conv2D`/`MaxPool2D` Sobel, ViT Patchify, `IoU`/`NMS`, `Dice Loss`, **VAE (ELBO + Reparameterization)**, GAN & **DDPM** noise schedule | ✅ Đạt |
| NLP & Transformer From Scratch | **Module 07** (`lessons/01..05`) | **BPE Tokenizer**, **Word2Vec SGNS**, LSTM 100-step retention, **Multi-Head Self-Attention** (variance `123.7 → 0.967`), **RoPE** & **Tiny Decoder Transformer LM** | ✅ Đạt |
| Large Language Models | **Module 08** + `phases/02, 06` | Huấn luyện **Tiny Causal LM**, `Temp/Top-k/Top-p`, KV Cache (MHA vs GQA), `INT8` Global vs Groupwise (`-73.7%` RMSE), LoRA/DoRA/QLoRA, DPO & GRPO | ✅ Đạt |
| Embeddings, Search & RAG | **Module 09** + `phases/03, 04` | **Okapi BM25 + RRF**, `pgvector` HNSW SQL, Chunking w/ Overlap, ACL-before-retrieval, Grounding/Citation Prompt & `Recall@k / MRR` | ✅ Đạt |
| AI Agents, Tools & MCP | **Module 10** + `phases/05, 07` | Chatbot vs Workflow vs Agent, **Safe ReAct Loop** (`Idempotency`, `max_steps`, `token_budget`), **MCP JSON-RPC 2.0**, OWASP Rule of Two | ✅ Đạt |
| AI App Eng., MLOps & LLMOps | **Module 11** + `phases/08` | `ExactLRUTTLCache`, SQLite Audit Log, `p50/p95/p99`, Registry/Docker/CI-CD, `vLLM` PagedAttention & **Drift `PSI`** (`0.0106` vs `0.6564`) | ✅ Đạt |
| AI Research & Responsible AI | **Module 12** (`lessons/01..02`) | 3-Pass Paper Reading, Ablation Study, **Paired Bootstrap Test**, `PII Redaction`, `Demographic Parity` & `Equal Opportunity Gap` | ✅ Đạt |
| AI System Design & 7 Capstones | **Module 13** + `phases/09, 10`, `projects/` | Trade-off kiến trúc mở rộng + **7 Dự án Capstone tăng dần độ khó** có yêu cầu chức năng & tiêu chí kiểm thử tự động | ✅ Đạt |

---

## 2. Kết quả Kiểm thử Thực tế & Xác minh Nguồn

1. **Thực thi mã nguồn (`CPython 3.13.6`, `numpy 2.5.5`, `scipy 1.18.1`, `fastapi 0.115.0`, `pydantic 2.9.2`, `sqlite3`, `node`):**
   - Toàn bộ script tự cài đặt từ đầu bằng Python chuẩn / NumPy / SciPy / SQLite / FastAPI Pure ASGI trong **Modules `00` – `12`** và **Reference Solutions** đều đã **chạy thành công `RC=0`**.
   - **Module 08 Bài 01** (`train_tiny_causal_bigram_lm`): đã hiệu chỉnh ngưỡng mất mát trung thực (`< 0.65`, thực tế `0.563` do entropy rẽ nhánh ký tự).
   - Toàn bộ liên kết nội bộ `.md` và kiểm tra cú pháp MathJax (`#`/`%` chưa escape trong `$...$`) đã được rà soát tự động `0 lỗi`.
   - Giao diện web đọc giáo trình `ai-engineer/index.html` đã được đồng bộ đủ **14 Modules (`00` → `13`)** và kiểm tra cú pháp JS `node --check` cùng xác minh 100% đường dẫn `NAV_GROUPS` tồn tại thật trên ổ đĩa.
2. **Kiểm chứng URL tham khảo (`HTTP 200 OK`):**
   - Đã xác minh trực tiếp qua HTTP request toàn bộ nguồn tham khảo chính thức của `Module 00` (`10/10`), `Module 01` (`29/29`), `Module 02` (`9/9`), `Module 03` (`7/7`, thay URL timeout bằng `https://www.statlearning.com/`), `Module 04` (`8/8`), `Module 05` (`6/6`), `Module 06` (`7/7`), `Module 07` (`6/6`), cùng toàn bộ `phases/02..10` (`66/66`).

---

## 3. Giới hạn Chưa Kiểm thử Runtime & Hướng Phát triển Tiếp theo

- **Thư viện chưa cài trong môi trường cục bộ:** `pandas`, `scikit-learn`, `torch`, `httpx`, `transformers`, `peft`, `trl`, `bitsandbytes`, `PostgreSQL`/`pgvector` và Docker daemon. Tất cả đoạn mã đối chiếu thư viện này đã được **kiểm tra cú pháp (`ast.parse()`)** và gắn nhãn minh bạch *"chưa chạy runtime trên môi trường cục bộ thiếu gói tương ứng"*.
- **Khuyến nghị mở rộng tương lai (tùy chọn):** Bổ sung thêm các notebook dữ liệu mẫu tổng hợp (`.jsonl`/`.csv`) riêng cho 7 Capstone Projects ở Module 13, thêm bài kiểm tra tổng hợp theo từng Learning Path trong `assessments/`, và chạy CI GitHub Actions tự động thực thi toàn bộ code block có thể chạy khi có GPU runner.
