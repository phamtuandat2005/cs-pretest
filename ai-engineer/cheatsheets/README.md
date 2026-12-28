# Cheatsheets — Bảng tra cứu nhanh cho AI Engineer

> Đọc lướt 5 phút trước khi vào họp kiến trúc, debug sự cố hoặc trước giờ phỏng vấn.
>
> ⬅️ [Về trang chủ AI Engineer](../README.md)

---

## 1. Công thức ước lượng nhanh (Cost, RAM, VRAM, Latency)

| Đại lượng | Công thức nhẩm nhanh | Ví dụ |
|---|---|---|
| Token tiếng Anh / tiếng Việt | EN: `~0.75 từ/tok` · VI: `~1.3–2×` số token so với EN | 1.000 từ EN ≈ 1.330 tok |
| E2E Latency LLM | `TTFT + output_tokens × TPOT` | `0.4s + 300 × 0.02s = 6.4s` |
| QPS cao điểm | `DAU × req_per_user / 86,400 × (3..5)` | 10k DAU × 10 req ≈ 1.2 avg / 5 peak |
| RAM Vector DB (HNSW `float32`) | Vectors: `N × d × 4 B` + graph `~8 × M B/node` (`×1.5` chỉ là xấp xỉ thô) | 10M × 1024: thô `40.96 GB` SI (`38.15 GiB`); nhân `1.5×` ≈ `61.44 GB` SI (`57.22 GiB`) |
| VRAM Weights FP16 / INT4 | FP16: `~2 × B` GB · INT4: `~0.5–0.7 × B` GB | Model 8B: ~16 GB (FP16) / ~5 GB (INT4) |
| VRAM KV Cache (bytes) | `2 × n_layers × n_kv_heads × d_head × seq_len × batch × bytes` | 32L, 8 KV heads, 128d, FP16, 8k ctx, B=16 → `16.00 GiB` |
| VRAM Train Full FT / QLoRA | Full FT: `~16–18 × B` GB · QLoRA: `~0.7–1 × B` GB (+ activations) | Model 8B: ~130–145 GB vs ~8–14 GB |

---

## 2. Sampling Parameters

| Tác vụ | `temperature` | `top_p` | Lưu ý |
|---|---|---|---|
| Extraction / JSON / SQL / Tool | `0` | `1.0` | Kết hợp **Structured Outputs** |
| RAG QA / Hỗ trợ khách hàng | `0 – 0.2` | `0.9` | Hạn chế suy đoán ngoài context |
| Viết lách / Brainstorming | `0.7 – 1.0` | `0.95` | Đừng chỉnh cả `T` lẫn `top_p` quá gắt cùng lúc |

---

## 3. Cây quyết định công nghệ (10 giây)

- **Kiến thức mới / thay đổi hàng ngày?** → **RAG** (không fine-tune!)
- **Tài liệu < 50 trang ít đổi?** → **Long-context + Prompt Caching**
- **Câu hỏi tổng hợp `SUM/COUNT/GROUP BY`?** → **Text-to-SQL / Tool**
- **Cần khớp mã lỗi, SKU, tên riêng?** → **Hybrid (BM25 + Dense + RRF) + Rerank**
- **Quy trình cố định rõ ràng?** → **Workflow code** (chưa cần Autonomous Agent!)
- **Cần đổi format/giọng văn hoặc giảm giá/latency xuống model 7B?** → **Fine-tune QLoRA (Distillation)**
- **Phân quyền tài liệu nhiều phòng ban?** → **Pre-filter ACL ở Vector DB** (tuyệt đối không lọc bằng LLM)

---

## 4. Checklist Debug nhanh theo triệu chứng

| Triệu chứng | Kiểm tra đầu tiên |
|---|---|
| RAG trả lời sai | Parse đúng chưa? → Top 30 có chưa (`Recall@30`)? → Top 5 có chưa? → Prompt/Faithfulness? |
| JSON vỡ / thiếu key | Bật Structured Outputs + kiểm tra `finish_reason == "length"` |
| `429` khi chạy batch | Thêm Token-Bucket Rate Limiter (`RPM`/`TPM` theo thời gian) + `asyncio.Semaphore(N)` (giới hạn in-flight) + exponential backoff + jitter |
| Chi phí API tăng vọt | Kiểm tra Prompt Cache miss (đưa timestamp xuống cuối!), cắt bớt chunk/output, thêm model router |
| Agent lặp vô hạn | Thêm `max_steps`, `seen_calls` loop detector, trả thông báo lỗi chỉ rõ cách sửa |
| Fine-tune bị lặp không dừng | Kiểm tra `<EOS>` có bị mask chung với `<PAD>` không + kiểm tra chat template |
| vLLM bị `OOM` | Giảm `--max-model-len`, dùng AWQ/FP8, bật `--kv-cache-dtype fp8` |

---

## 5. Siêu tham số LoRA/QLoRA mặc định

```text
r = 16  |  lora_alpha = 32  |  lora_dropout = 0.05
target_modules = all-linear (q,k,v,o,gate,up,down_proj)
lr = 2e-4 (cosine, warmup 5%)  |  epochs = 1–3
loss = completion-only (mask prompt = -100)
```
