# Tiến độ Biên soạn & Kiểm định — AI Engineering From Scratch (`PROGRESS.md`)

> Tệp này lưu trữ trạng thái biên soạn, kết quả thực thi kiểm thử (`runtime verification`), kiểm chứng liên kết (`HTTP 200 OK`) và hàng đợi công việc tiếp theo cho toàn bộ 14 Module (`00` – `13`) trong `ai-engineer/`.

⬅️ [Trang chủ Giáo trình](README.md) · 🗺️ [Roadmap 14 Modules](ROADMAP.md) · 🧭 [8 Learning Paths](learning-paths/README.md)

---

## 1. Bảng Tổng hợp Trạng thái 14 Modules

| Module | Thư mục | Số bài học / Chương | Bài tập & Lời giải | Kiểm thử Code & URL | Trạng thái |
|---|---|---|---|---|---|
| **Kiến trúc Hub** | `README.md`, `ROADMAP.md`, `LESSON_TEMPLATE.md`, `CONTRIBUTING.md`, `learning-paths/`, `glossary/` | 6 tài liệu cốt lõi (8 Learning Paths, Từ điển 3 phần) | — | 100% liên kết nội bộ hợp lệ | ✅ **Hoàn thành** |
| **Module 00** | [00-cs-and-dev-foundations/](00-cs-and-dev-foundations/README.md) | 4 bài học (`01`..`04`) | Starter Code + Automated Tests + Solutions | `5/5` script `RC=0`, `10/10` URL `200 OK` | ✅ **Hoàn thành** |
| **Module 01** | [01-python-for-ai/](01-python-for-ai/README.md) | 7 chương (`00a, 00b` cơ bản + `01`..`05` chuyên sâu) | Phần 0–5 + Automated Tests + Solutions | `15/15` script `RC=0`, `29/29` URL `200 OK` | ✅ **Hoàn thành** |
| **Module 02** | [02-mathematics-for-ml/](02-mathematics-for-ml/README.md) | 6 bài học (`01`..`06`: Vector, Matrix, SVD, Calculus, Bayes/MLE, Optimization) | 8 bài tập + Automated Tests + Solutions | `8/8` script `RC=0`, `9/9` URL `200 OK` | ✅ **Hoàn thành** |
| **Module 03** | [03-advanced-machine-learning/](03-advanced-machine-learning/README.md) | 6 bài học (Data Cleaning & SQL, Linear/Logistic, KNN/NB/SVM, Trees/RF/GBDT, K-Means/PCA, Eval & Leakage) | Starter Code + Automated Tests + Solutions | `7/7` script `RC=0`, `7/7` URL `200 OK` | ✅ **Hoàn thành** |
| **Module 04** | [04-deep-learning/](04-deep-learning/README.md) | 5 bài học (Perceptron/MLP, Activations/Loss, Matrix Backprop NumPy, AdamW, Init/Norm/Dropout/Residual) | Starter Code + Automated Tests + Solutions | `6/6` script `RC=0`, `8/8` URL `200 OK` | ✅ **Hoàn thành** |
| **Module 05** | [05-pytorch-engineering/](05-pytorch-engineering/README.md) | 5 bài học (Tensor/Stride, Autograd DAG từ đầu, `nn.Module`/`DataLoader`, Atomic Checkpoint, GPU/AMP/VRAM) | Starter Code + Automated Tests + Solutions | `6/6` script `RC=0`, `6/6` URL `200 OK` | ✅ **Hoàn thành** |
| **Module 06** | [06-computer-vision/](06-computer-vision/README.md) | 5 bài học (Conv2D/Pool, ResNet/ViT, YOLO/U-Net, AE/VAE, GAN & Diffusion DDPM) | Starter Code + Automated Tests + Solutions | `6/6` script `RC=0`, `7/7` URL `200 OK` | ✅ **Hoàn thành** |
| **Module 07** | [07-natural-language-processing/](07-natural-language-processing/README.md) | 5 bài học (BPE, Word2Vec SGNS, RNN/LSTM/GRU, Multi-Head Attention, RoPE/SwiGLU & Tiny Transformer) | Starter Code + Automated Tests + Solutions | `6/6` script `RC=0`, `6/6` URL `200 OK` | ✅ **Hoàn thành** |
| **Module 08** | [08-generative-ai-llm/](08-generative-ai-llm/README.md) | 2 bài từ đầu (Tiny Causal LM + Decoding/KV Cache; Quantization/LoRA/DoRA/DPO) + `phases/02, 06` | Bài tập & lời giải đầy đủ tại `phases/02, 06` | `2/2` script mới `RC=0` + Audit đợt 1 | ✅ **Hoàn thành + Phases** |
| **Module 09** | [09-rag-engineering/](09-rag-engineering/README.md) | 2 bài từ đầu (BM25 + RRF + `pgvector`; RAG không framework + ACL + Eval) + `phases/03, 04` | Bài tập & lời giải đầy đủ tại `phases/03, 04` | `2/2` script mới `RC=0` + Audit đợt 1 | ✅ **Hoàn thành + Phases** |
| **Module 10** | [10-agentic-ai/](10-agentic-ai/README.md) | 2 bài từ đầu (Safe ReAct Loop w/ Idempotency; MCP JSON-RPC & Rule of Two) + `phases/05, 07` | Bài tập & lời giải đầy đủ tại `phases/05, 07` | `2/2` script mới `RC=0` + Audit đợt 1 | ✅ **Hoàn thành + Phases** |
| **Module 11** | [11-mlops-deployment/](11-mlops-deployment/README.md) | 2 bài từ đầu (TTLCache, SQLite Log, p95/p99; Registry/vLLM & Drift PSI) + `phases/08` | Bài tập & lời giải đầy đủ tại `phases/08` | `2/2` script mới `RC=0` + Audit đợt 1 | ✅ **Hoàn thành + Phases** |
| **Module 12** | [12-ai-research/](12-ai-research/README.md) | 2 bài học (3-Pass Paper Reading & Paired Bootstrap; PII Redaction & Fairness) | Starter Code + Automated Tests + Solutions | `3/3` script `RC=0` | ✅ **Hoàn thành** |
| **Module 13** | [13-practical-projects/](13-practical-projects/README.md) | AI System Design Trade-offs + **7 Dự án Capstone tăng dần độ khó** + `phases/09, 10` & `projects/` | Rubric nghiệm thu cho đủ 7 dự án | Đầy đủ liên kết nội bộ hợp lệ | ✅ **Hoàn thành + Phases** |

---

## 2. Môi trường Kiểm thử Thực tế Đã Ghi nhận

- **Runtime:** `CPython 3.13.6` (64-bit Windows), `numpy 2.5.5`, `scipy 1.18.1`, `pydantic 2.9.2`, `fastapi 0.115.0`, `starlette 0.38.6`, `pytest 8.3.3`, `sqlite3` (stdlib), `node` (`node --check`).
- **Giới hạn môi trường cục bộ (ghi chú minh bạch trong từng bài học có liên quan):** Chưa cài sẵn `pandas`, `scikit-learn`, `torch`, `httpx`, `transformers`, `peft`, `trl`, `bitsandbytes` và Docker daemon. Mọi thuật toán tự cài đặt từ đầu bằng Python chuẩn / `NumPy` / `SciPy` / `SQLite` / `FastAPI Pure ASGI` đều được **chạy kiểm chứng thực tế (`RC=0`)**; các đoạn mã đối chiếu thư viện ngoài danh sách cài sẵn được kiểm tra cú pháp `ast.parse()` và gắn nhãn rõ *"Mã đối chiếu thư viện — chưa chạy runtime trên môi trường cục bộ thiếu gói tương ứng"*.
