# Tài liệu Tham khảo Chính thức — Module 03: Kỹ thuật Dữ liệu, SQL & Classical Machine Learning

> Toàn bộ sách giáo trình, tài liệu chính thức và bài báo nghiên cứu dưới đây đều được kiểm chứng truy cập thực tế (`HTTP 200 OK`).

⬅️ [Mục lục Module 03](README.md)

---

## 1. Tài liệu Kỹ thuật Chính thức (`PostgreSQL` & `Scikit-learn`)

1. **PostgreSQL Official Documentation — Window Functions Tutorial**
   - Đường dẫn: https://www.postgresql.org/docs/current/tutorial-window.html
   - Nội dung đối chiếu: Ngữ nghĩa mệnh đề `OVER (PARTITION BY ... ORDER BY ... ROWS BETWEEN ...)` dùng để trích xuất đặc trưng lịch sử đúng thời điểm (*Point-in-Time Feature Engineering*).
2. **Scikit-learn Official User Guide — Supervised & Unsupervised Learning**
   - Đường dẫn: https://scikit-learn.org/stable/user_guide.html
   - Nội dung đối chiếu: Công thức hàm mục tiêu, độ phức tạp tính toán và tham số chính quy hóa của `Ridge`, `Lasso`, `LogisticRegression`, `LinearSVC`/`SVC`, `RandomForest`, `HistGradientBoosting`, `KMeans`, `DBSCAN` và `PCA`.
3. **Scikit-learn Official Guide — Common Pitfalls and Recommended Practices (Data Leakage)**
   - Đường dẫn: https://scikit-learn.org/stable/common_pitfalls.html
   - Nội dung đối chiếu: Quy tắc chống rò rỉ dữ liệu khi tiền xử lý, chọn lọc đặc trưng và đóng gói `Pipeline` bên trong Cross-Validation.

---

## 2. Giáo trình Đại học Mở & Bài báo Nghiên cứu Gốc Kinh điển

4. **Gareth James, Daniela Witten, Trevor Hastie & Robert Tibshirani (2023)** — *An Introduction to Statistical Learning: with Applications in Python (ISLP)* (Springer — trang sách PDF mở chính thức)
   - Đường dẫn: https://www.statlearning.com/
   - Nội dung đối chiếu: Hồi quy Ridge & Lasso, Phân rã Bias–Variance, Cross-Validation, Cây quyết định CART, Random Forest, Boosting, SVM và Phân cụm / PCA (phiên bản đồng hành học thuật cùng *The Elements of Statistical Learning* của Hastie, Tibshirani & Friedman).
5. **Marc Peter Deisenroth, A. Aldo Faisal & Cheng Soon Ong (2020)** — *Mathematics for Machine Learning* (Part II: Central Machine Learning Problems)
   - Đường dẫn: https://mml-book.github.io/
   - Nội dung đối chiếu: Suy dẫn hình học của Hồi quy tuyến tính, PCA (Chương 10) và Máy Vector Hỗ trợ SVM Lề mềm / Kernel Trick (Chương 12).
6. **Tianqi Chen & Carlos Guestrin (2016)** — *XGBoost: A Scalable Tree Boosting System* (*Proceedings of ACM SIGKDD 2016*)
   - Đường dẫn: https://arxiv.org/abs/1603.02754
   - Nội dung đối chiếu: Khai triển Taylor bậc hai $(g_i, h_i)$ của hàm mục tiêu tăng cường cây, công thức nghiệm trọng số lá $w_j^* = -G_j / (H_j + \lambda)$ và độ lợi cắt nhánh có chính quy hóa.
7. **James Bergstra & Yoshua Bengio (2012)** — *Random Search for Hyper-Parameter Optimization* (*Journal of Machine Learning Research — JMLR*, Vol. 13, pp. 281–305)
   - Đường dẫn: https://www.jmlr.org/papers/v13/bergstra12a.html
   - Nội dung đối chiếu: Chứng minh hình học và thực nghiệm vì sao Random Search khám phá chiều siêu tham số hiệu dụng (*effective dimensionality*) hiệu quả vượt trội so với Grid Search ở cùng ngân sách tính toán.
