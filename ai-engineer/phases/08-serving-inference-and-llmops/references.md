# Tài liệu tham khảo — Bài 8: Serving, Inference Optimization & MLOps / LLMOps

⬅️ [Quay lại Bài 8](README.md) · 📝 [Bài tập](exercises/exercises.md) · ✅ [Lời giải](solutions/solutions.md)

---

## Bài báo nghiên cứu gốc (Original Research Papers)

1. **Kwon et al. (2023)** — *Efficient Memory Management for Large Language Model Serving with PagedAttention* (ACM SOSP 2023)
   - https://arxiv.org/abs/2309.06180
   - Bài báo nền tảng của **vLLM** và **PagedAttention**: phân trang KV Cache theo khối không liên tục trong HBM VRAM, triệt tiêu gần như toàn bộ lãng phí phân mảnh bộ nhớ và hỗ trợ chia sẻ tiền tố copy-on-write.
2. **Leviathan, Kalman & Matias (2023)** — *Fast Inference from Transformers via Speculative Decoding* (ICML 2023)
   - https://arxiv.org/abs/2211.17192
   - Chứng minh toán học thuật toán lấy mẫu từ chối (*rejection sampling*) trong **Speculative Decoding** bảo toàn chính xác phân phối đầu ra của target model trong khi sinh nhiều token sau một lượt forward song song.
3. **Lin et al. (2023)** — *AWQ: Activation-aware Weight Quantization for LLM Compression and Acceleration* (MLSys 2024)
   - https://arxiv.org/abs/2306.00978
   - Lượng tử hóa trọng số 4-bit dựa trên độ lớn kích hoạt đầu vào (*activation-aware scaling*) giúp bảo vệ ~1% kênh trọng số nhạy cảm nhất mà không cần mixed-precision phức tạp lúc chạy kernel.

## Tài liệu hệ thống & Công cụ chính thống (Official Documentation)

4. **vLLM Official Documentation**
   - https://docs.vllm.ai/en/latest/
   - Cấu hình `vllm serve`, `--gpu-memory-utilization`, `--enable-prefix-caching`, `--kv-cache-dtype`, Continuous Batching và Multi-LoRA serving.
5. **MLflow Official Documentation**
   - https://mlflow.org/docs/latest/index.html
   - Quản lý Experiment Tracking, Model Registry, Prompt/GenAI Tracing và vòng đời triển khai mô hình.
6. **OpenTelemetry Official Documentation**
   - https://opentelemetry.io/docs/
   - Thu thập metrics, logs và distributed traces cho hệ thống Gateway và Model Serving.
