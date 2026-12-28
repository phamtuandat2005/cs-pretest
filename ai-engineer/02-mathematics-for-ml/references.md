# Tài liệu Tham khảo Chính thức — Module 02: Toán học cho Trí tuệ Nhân tạo

> Mọi tài liệu dưới đây đều là sách chuyên khảo đại học mở, tài liệu chính thức của thư viện tính toán khoa học hoặc bài báo gốc đã được kiểm chứng truy cập thực tế (`HTTP 200 OK`).

⬅️ [Mục lục Module 02](README.md)

---

## 1. Giáo trình Đại học Mở & Sách Chuyên khảo Toán cho ML/DL

1. **Marc Peter Deisenroth, A. Aldo Faisal & Cheng Soon Ong (2020)** — *Mathematics for Machine Learning* (Cambridge University Press, bản PDF chính thức mở)
   - Đường dẫn: https://mml-book.github.io/
   - Nội dung đối chiếu: Chương 2–3 (Không gian Vector, Chuẩn, Hình chiếu trực giao), Chương 4 (Phân rã Trị riêng & SVD), Chương 5 (Giải tích Vector: Gradient, Jacobian, Chain Rule), Chương 6 (Xác suất, Định lý Bayes, Phân phối Gaussian & Họ Mũ), Chương 7 (Tối ưu hóa Liên tục & Gradient Descent).
2. **MIT OpenCourseWare 18.06 — Linear Algebra (Prof. Gilbert Strang)**
   - Đường dẫn: https://ocw.mit.edu/courses/18-06-linear-algebra-spring-2010/
   - Nội dung đối chiếu: Trực giác 3 góc nhìn của phép nhân ma trận, hạng (*Rank*), Định lý Phổ cho ma trận đối xứng thực và cấu trúc hình học của Phân rã Giá trị Kỳ dị (SVD).
3. **Stephen Boyd & Lieven Vandenberghe (2004)** — *Convex Optimization* (Cambridge University Press, bản mở chính thức tại Stanford)
   - Đường dẫn: https://stanford.edu/~boyd/cvxbook/
   - Nội dung đối chiếu: Tập lồi, hàm lồi, điều kiện bậc hai qua ma trận Hessian xác định dương, phân tích tốc độ hội tụ phụ thuộc số điều kiện $\kappa = \lambda_{\max} / \lambda_{\min}$ của Gradient Descent.
4. **Ian Goodfellow, Yoshua Bengio & Aaron Courville (2016)** — *Deep Learning* (MIT Press)
   - Đường dẫn: https://www.deeplearningbook.org/
   - Nội dung đối chiếu: Chương 2 (Đại số tuyến tính), Chương 3 (Xác suất, Entropy, KL Divergence), Chương 4 (Số điều kiện, tràn/hụt số học dấu phẩy động IEEE 754, thủ thuật ổn định số học Softmax/Log-Sum-Exp và phân loại điểm yên ngựa qua Hessian).

---

## 2. Bài báo Nghiên cứu Gốc & Khảo sát Học thuật Kinh điển

5. **Atilim Gunes Baydin, Barak A. Pearlmutter, Alexey Andreyevich Radul & Jeffrey Mark Siskind (2018)** — *Automatic Differentiation in Machine Learning: a Survey* (*Journal of Machine Learning Research — JMLR*, 18(153), 1–43)
   - Đường dẫn: https://arxiv.org/abs/1502.05767
   - Nội dung đối chiếu: Phân biệt rạch ròi giữa Sai phân số học (bị giới hạn bởi sai số cắt cụt và triệt tiêu dấu phẩy động), Đạo hàm hình thức và Vi phân tự động (JVP truyền xuôi vs VJP truyền ngược).
6. **Ilya Sutskever, James Martens, George Dahl & Geoffrey Hinton (2013)** — *On the importance of initialization and momentum in deep learning* (*Proceedings of ICML 2013*)
   - Đường dẫn: https://proceedings.mlr.press/v28/sutskever13.html
   - Nội dung đối chiếu: Vai trò cơ học của hệ số quán tính Momentum ($\beta$) trong việc triệt tiêu dao động dọc các phương độ cong lớn của Hessian và tăng tốc hội tụ trên bề mặt mất mát dị hướng.

---

## 3. Tài liệu Kỹ thuật Chính thức của Thư viện Tính toán Số (`NumPy` & `SciPy`)

7. **NumPy Official Reference — Linear Algebra (`numpy.linalg`)**
   - Đường dẫn: https://numpy.org/doc/stable/reference/routines.linalg.html
   - Nội dung đối chiếu: Đặc tả thuật toán LAPACK bên dưới `np.linalg.solve`, `np.linalg.cond`, `np.linalg.eigh` (khai thác cấu trúc đối xứng Hermitian) và `np.linalg.svd(..., full_matrices=False)`.
8. **SciPy Official Reference — `scipy.special.log_softmax` & `scipy.optimize.minimize`**
   - Đường dẫn: https://docs.scipy.org/doc/scipy/reference/generated/scipy.special.log_softmax.html
   - Đường dẫn tối ưu hóa: https://docs.scipy.org/doc/scipy/reference/generated/scipy.optimize.minimize.html
   - Nội dung đối chiếu: Cài đặt ổn định số học của Log-Softmax và đối chiếu bộ giải giả bậc hai BFGS/L-BFGS với Gradient Descent bậc nhất.
