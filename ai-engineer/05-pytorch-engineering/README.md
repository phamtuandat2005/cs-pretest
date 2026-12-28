# Module 05 – Kỹ thuật PyTorch & Huấn luyện GPU (PyTorch Engineering)

> **Định hướng sư phạm:** Sau khi đã tự tay viết mạng nơ-ron bằng NumPy ở Module 04, bạn bước sang **PyTorch** không như một người học vẹt API, mà như một kỹ sư nắm trọn **kiến trúc bên trong**: `Storage/Stride` chia sẻ bộ nhớ, **DAG Autograd Engine** sắp xếp tô-pô, thiết kế vòng lặp huấn luyện tái lập (*reproducible*), và tối ưu **Mixed Precision (`BF16`/`FP16`) + ngân sách GPU VRAM**.
>
> *Lưu ý minh bạch kiểm thử:* Trong môi trường kiểm thử cục bộ chưa cài `torch`/GPU CUDA, mọi cơ chế cốt lõi (`Stride/View`, `Autograd DAG`, `Atomic Checkpointing`, `GradScaler`, `VRAM Budget Calculator`) đều có **bản tự cài đặt chạy thực tế `RC=0` bằng Python/NumPy**; phần mã đối chiếu API `PyTorch 2.x` được kiểm tra cú pháp `ast.parse()` và gắn nhãn ghi chú rõ ràng.

- **Kiến thức tiên quyết:** [Module 04 – Deep Learning Foundations](../04-deep-learning/README.md) và [Module 01 – Chương 04 (NumPy `strides` / `view` / `copy`)](../01-python-for-ai/chapters/04-numpy-and-pandas-for-ai.md).
- **Thời lượng tự học ước tính:** ~40–48 giờ (~4–5 tuần với tốc độ 10 giờ/tuần).
- **Liên kết điều hướng:** ⬅️ [Module 04 – Deep Learning](../04-deep-learning/README.md) · [Trang chủ](../README.md) · [Roadmap](../ROADMAP.md) · ➡️ [Module 06 – Computer Vision & Visual GenAI](../06-computer-vision/README.md)

---

## Mục lục 5 Bài học trong Module 05

| Bài | Tiêu đề bài học | Trọng tâm Kỹ thuật & Cài đặt Kiểm chứng |
|---|---|---|
| **[Bài 01](lessons/01-tensor-storage-strides-views-and-broadcasting.md)** | `Tensor` Internals: `Storage`, `Stride`, `View` vs `Copy` & Broadcasting | Bộ ba `(offset, shape, stride)`; tự cài **`StridedTensorView`** minh họa `transpose` $O(1)$ không copy, `expand` với `stride = 0`, và khi nào `view()` nổ `RuntimeError` so với `reshape()` |
| **[Bài 02](lessons/02-autograd-engine-and-computational-graph-from-scratch.md)** | Giải phẫu **Autograd** & Tự Xây Động cơ Vi phân Tự động DAG từ Đầu | Vì sao mạng nhánh rẽ (*residual*, *shared weights*) bắt buộc cộng dồn `grad +=` và duyệt **Thứ tự Tô-pô ngược (*Reverse Topological Sort*)**; tự cài **Micro-Autograd Engine** + đối chiếu `torch.autograd`, `.detach()`, `no_grad()` |
| **[Bài 03](lessons/03-nn-module-dataset-dataloader-and-batching.md)** | Kiến trúc `nn.Module`, `Dataset`, `DataLoader` & Đóng gói Lô Biến thiên (`collate_fn`) | Tham số vs Buffer (`register_buffer`); `map-style` vs `IterableDataset`; tối ưu I/O (`num_workers`, `pin_memory`, `persistent_workers`); tự cài **`DataLoader` + Dynamic Padding `collate_fn`** |
| **[Bài 04](lessons/04-reproducible-training-loop-checkpointing-and-inference.md)** | Vòng lặp Huấn luyện Tái lập, Checkpointing Nguyên tử, Kiểm chứng & Suy luận | Cố định `seed` & tính tất định GPU; quy trình `train()` / `eval()` / `inference_mode()`; **Gradient Accumulation**; lưu/khôi phục **Atomic Checkpoint** (`temp -> os.replace`) chống hỏng file giữa chừng |
| **[Bài 05](lessons/05-gpu-computing-mixed-precision-amp-and-vram-optimization.md)** | Điện toán GPU, **Mixed Precision (`FP16`/`BF16`)**, **VRAM Budgeting**, Debugging & Profiling | Vì sao **`BF16` không cần `GradScaler`** còn **`FP16` bắt buộc cần**; giải phẫu **`OOM`** & **Activation Checkpointing**; tự cài **VRAM Calculator & Dynamic `GradScaler`**; quy trình săn bug PyTorch (`NaN` anomaly, slow DataLoader) |

## Bài tập, Lời giải & Tài liệu tham khảo

- 📝 **[Bài tập Thực hành Module 05 (Tính tay Stride/VRAM + Starter Code có Automated Tests + Trắc nghiệm)](exercises/module-05-exercises.md)**
- ✅ **[Lời giải Chi tiết & Phân tích Phương án Nhiễu](solutions/module-05-solutions.md)**
- 📚 **[Tài liệu Tham khảo Chính thức (Verified HTTP 200)](references.md)**
