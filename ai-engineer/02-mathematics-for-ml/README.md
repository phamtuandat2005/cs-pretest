# Module 02 – Toán học cho Trí tuệ Nhân tạo từ Đầu (Mathematics for AI From Scratch)

> **Định hướng sư phạm:** Toán học không phải là rào cản ký hiệu khô khan — Toán học là **ngôn ngữ hình học và xác suất** giải thích vì sao mạng nơ-ron học được, vì sao tìm kiếm vector hiểu được ngữ nghĩa, và vì sao quá trình huấn luyện hội tụ hay phát nổ thành `NaN`. Module này giảng dạy **tự chứa từ gốc (Self-Contained)**, giải thích mọi ký hiệu từ con số 0, đi kèm ví dụ tính tay từng bước và tự cài đặt từ đầu bằng Python / NumPy.

- **Kiến thức tiên quyết:** [Module 00](../00-cs-and-dev-foundations/README.md) và [Module 01](../01-python-for-ai/README.md) (đặc biệt `Chương 00a–00b` và `Chương 04` về mảng NumPy). Không yêu cầu người học còn nhớ toán đại học từ trước.
- **Thời lượng tự học ước tính:** ~40–50 giờ (~4–5 tuần với tốc độ 10 giờ/tuần).
- **Liên kết điều hướng:** ⬅️ [Module 01 – Python for AI](../01-python-for-ai/README.md) · [Trang chủ](../README.md) · [Roadmap](../ROADMAP.md) · ➡️ [Module 03 – Data Engineering & Classical ML](../03-advanced-machine-learning/README.md)

---

## Mục lục 6 Bài học trong Module 02

| Bài | Tiêu đề bài học | Trực giác, Công thức & Thuật toán Tự cài đặt |
|---|---|---|
| **[Bài 01](lessons/01-vectors-norms-inner-products-and-geometric-intuition.md)** | Vector, Chuẩn ($L_1, L_2, L_\infty$), Tích vô hướng và Hình học Không gian Đặc trưng | Biểu diễn đối tượng thực tế thành vector; tổ hợp tuyến tính & độc lập tuyến tính; khoảng cách Euclid vs Cosine Similarity; hình chiếu vuông góc |
| **[Bài 02](lessons/02-matrices-tensors-multiplication-and-memory-layout.md)** | Ma trận, Tensor Đa chiều, Nhân Ma trận và Độ ổn định Hệ Tuyến tính | 3 góc nhìn của phép nhân ma trận; theo dõi `shape` của Tensor 3D/4D `(B, T, D)`; hạng (*Rank*), số điều kiện (*Condition Number*) & lý do `solve(A, b)` thay vì `inv(A)` |
| **[Bài 03](lessons/03-eigenvalues-eigenvectors-and-svd-from-scratch.md)** | Trị riêng, Vector riêng và Phân rã Giá trị Kỳ dị (SVD) từ Đầu | Phương bất biến của phép biến đổi; Định lý phổ ma trận đối xứng; cài đặt **Power Iteration** từ đầu; **SVD** và xấp xỉ hạng thấp Eckart–Young (cơ sở của PCA & LoRA) |
| **[Bài 04](lessons/04-calculus-partial-derivatives-chain-rule-jacobian-and-hessian.md)** | Giải tích Đa biến: Đạo hàm riêng, Quy tắc Dây chuyền, Gradient, Jacobian & Hessian | Xấp xỉ tuyến tính bậc nhất; chứng minh vì sao $\nabla f$ chỉ hướng dốc nhất; Chain Rule trên đồ thị tính toán; ma trận **Jacobian** ($m\times n$) và độ cong **Hessian** / điểm yên ngựa |
| **[Bài 05](lessons/05-probability-statistics-and-bayes-for-ai.md)** | Xác suất, Thống kê, Định lý Bayes, Hợp lý Cực đại (MLE) & Cross-Entropy | Biến ngẫu nhiên, Kỳ vọng, Phương sai, Hiệp phương sai; phân phối Bernoulli/Categorical/Gaussian; suy luận **Bayes**; suy dẫn hàm mất mát **MSE** và **Cross-Entropy** từ MLE |
| **[Bài 06](lessons/06-optimization-and-gradient-descent-from-scratch.md)** | Tối ưu hóa Liên tục: Hàm Lồi, Mặt phẳng Mất mát và Gradient Descent từ Đầu | Hàm lồi vs phi lồi; điều kiện hội tụ $\eta < 2/\lambda_{\max}$; tự cài đặt **GD, Mini-batch SGD & Momentum**; kiểm chứng đạo hàm bằng sai phân hữu hạn (*Gradient Checking*) |

## Bài tập, Lời giải & Tài liệu tham khảo

- 📝 **[Bài tập Thực hành Module 02 (Tính tay + Starter Code có Automated Tests + Trắc nghiệm)](exercises/module-02-exercises.md)**
- ✅ **[Lời giải Chi tiết & Phân tích Phương án Nhiễu](solutions/module-02-solutions.md)**
- 📚 **[Tài liệu Tham khảo Chính thức (Verified HTTP 200)](references.md)**

---

## Chuẩn đầu ra Năng lực Toán học cho AI Engineer

- [ ] Dịch được một công thức bài báo AI (chứa tích vô hướng, chuẩn Frobenious/$L_2$, $\nabla_\theta \mathcal{L}$, $\mathbb{E}_{x \sim p}$) thành mã NumPy vector hóa có kiểm tra khớp chiều (`shape`).
- [ ] Tự tính tay được nhân ma trận, trị riêng $2\times 2$, đạo hàm hợp, xác suất hậu nghiệm Bayes và một bước cập nhật Gradient Descent.
- [ ] Hiểu sâu mối liên hệ thống nhất giữa Đại số tuyến tính (SVD hạng thấp $\rightarrow$ PCA, LoRA), Xác suất (MLE $\rightarrow$ hàm mất mát MSE & Cross-Entropy), và Giải tích/Tối ưu (Hessian số điều kiện lớn $\rightarrow$ dao động Gradient Descent $\rightarrow$ cần Momentum / Chuẩn hóa đặc trưng).
