# Module 04 – Nền tảng Học Sâu từ Đầu (Deep Learning Foundations From Scratch)

> **Định hướng sư phạm:** Deep Learning không phải là "hộp đen kỳ diệu" chỉ cần gọi `.backward()`. Trong Module này, bạn sẽ **tự tay suy dẫn phương trình Lan truyền ngược (*Backpropagation*) dạng ma trận**, chứng minh vì sao trọng số phải khởi tạo theo Xavier/He, hiểu chính xác **AdamW** khác **Adam + L2** ở điểm nào, và xây dựng trọn vẹn một **thư viện mạng nơ-ron nhiều tầng bằng thuần NumPy** đạt sai số kiểm chứng đạo hàm `< 1e-8` trước khi bước sang PyTorch ở Module 05.

- **Kiến thức tiên quyết:** [Module 02 – Toán học cho AI](../02-mathematics-for-ml/README.md) (đặc biệt Nhân ma trận, Chain Rule, Jacobian, Softmax/Cross-Entropy & Gradient Descent) và [Module 03 – Đánh giá Mô hình & Regularization](../03-advanced-machine-learning/README.md).
- **Thời lượng tự học ước tính:** ~45–55 giờ (~4.5–5.5 tuần với tốc độ 10 giờ/tuần).
- **Liên kết điều hướng:** ⬅️ [Module 03 – Classical ML](../03-advanced-machine-learning/README.md) · [Trang chủ](../README.md) · [Roadmap](../ROADMAP.md) · ➡️ [Module 05 – PyTorch Engineering](../05-pytorch-engineering/README.md)

---

## Mục lục 5 Bài học trong Module 04

| Bài | Tiêu đề bài học | Trọng tâm Toán học, Cơ chế & Tự Cài đặt bằng NumPy |
|---|---|---|
| **[Bài 01](lessons/01-perceptron-mlp-and-universal-approximation.md)** | Perceptron, Mạng Đa tầng (MLP) và Định lý Xấp xỉ Phổ quát | Định lý hội tụ Perceptron; chứng minh hình học bất khả thi của **XOR**; vì sao chồng 10 lớp tuyến tính vẫn chỉ là 1 lớp; lan truyền xuôi theo lô `(B, D_in) -> (B, H) -> (B, C)` |
| **[Bài 02](lessons/02-activation-functions-and-loss-functions.md)** | Hàm Kích hoạt (Activations) & Hàm Mất mát (Loss Functions) | Giải phẫu **Sigmoid, Tanh, ReLU, Leaky ReLU, GELU, SiLU (Swish)** cùng đạo hàm và hiện tượng *Vanishing Gradient / Dead ReLU*; **MSE, Huber, BCE, Softmax Cross-Entropy & Label Smoothing** |
| **[Bài 03](lessons/03-computational-graph-and-matrix-backpropagation-from-scratch.md)** | Đồ thị Tính toán & Lan truyền ngược Dạng Ma trận từ Đầu (NumPy Mini-Framework) | Suy dẫn tường minh `(dL/dW, dL/db, dL/dX)` qua chiều tensor; **tự xây Mini-NN Framework hoàn chỉnh** (`Linear`, `ReLU`, `GELU`, `CrossEntropy`) kiểm chứng `gradcheck < 1e-8` & giải bài toán **Xoắn ốc 3 lớp phi tuyến** |
| **[Bài 04](lessons/04-optimizers-sgd-momentum-rmsprop-adam-and-adamw.md)** | Bộ Tối ưu hóa: SGD, Momentum, RMSProp, Adam & AdamW + Lịch học (LR Schedule) | Chứng minh hiệu chỉnh chệch (*bias correction*) của **Adam**; phân tích tách rời Weight Decay của **AdamW**; ngân sách bộ nhớ trạng thái `VRAM`; **Linear Warmup + Cosine Annealing** |
| **[Bài 05](lessons/05-initialization-normalization-dropout-and-residual-connections.md)** | Khởi tạo Trọng số (Xavier/He), Chuẩn hóa (BatchNorm/LayerNorm/RMSNorm), Dropout & Residual | Suy dẫn bảo toàn phương sai cho **Xavier/Glorot** & **He/Kaiming**; cơ chế `train()` vs `eval()` của **BatchNorm** vs **LayerNorm** vs **RMSNorm**; **Inverted Dropout**; đường cao tốc đạo hàm **Residual Connection** |

## Bài tập, Lời giải & Tài liệu tham khảo

- 📝 **[Bài tập Thực hành Module 04 (Tính tay + Starter Code có Automated Tests + Trắc nghiệm)](exercises/module-04-exercises.md)**
- ✅ **[Lời giải Chi tiết & Phân tích Phương án Nhiễu](solutions/module-04-solutions.md)**
- 📚 **[Tài liệu Tham khảo Chính thức (Verified HTTP 200)](references.md)**

---

## Chuẩn đầu ra Năng lực Module 04

- [ ] Tự viết không cần thư viện Autograd toàn bộ lượt `forward`, `backward` dạng ma trận và cập nhật `AdamW` cho một mạng MLP nhiều tầng có kiểm chứng `numerical_gradient_check` đạt sai số tương đối `< 1e-8`.
- [ ] Chẩn đoán được 4 nguyên nhân gốc rễ khiến mạng sâu không hội tụ: `Vanishing / Exploding Gradient`, `Dead ReLU`, khởi tạo trọng số quá lớn/nhỏ và sai lệch chế độ `train/eval` của `BatchNorm`/`Dropout`.
- [ ] Tính chính xác bộ nhớ trạng thái Optimizer (`SGD` vs `Momentum` vs `AdamW`) theo số lượng tham số và giải thích được lý do chuyển từ `BatchNorm` sang `LayerNorm`/`RMSNorm` trong Transformer/LLM.
