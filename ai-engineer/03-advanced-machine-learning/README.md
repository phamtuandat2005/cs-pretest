# Module 03 – Kỹ thuật Dữ liệu, SQL, Machine Learning Cổ điển & Đánh giá Mô hình

> **Định hướng sư phạm:** Trước khi chạm tới mạng nơ-ron hàng tỷ tham số, một AI Engineer thực thụ phải làm chủ dữ liệu có cấu trúc, truy vấn SQL, pipeline chống rò rỉ dữ liệu (*Data Leakage*) và 10 thuật toán Machine Learning nền tảng. Trong thực tế công nghiệp, trên dữ liệu dạng bảng (*tabular data*), các mô hình cây tăng cường (**Gradient Boosted Decision Trees**) và mô hình tuyến tính chuẩn hóa vẫn thường xuyên đánh bại mạng học sâu về cả độ chính xác, chi phí lẫn khả năng giải thích.

- **Kiến thức tiên quyết:** [Module 01 – Python & NumPy](../01-python-for-ai/README.md) và [Module 02 – Toán học cho AI](../02-mathematics-for-ml/README.md) (Vector, SVD, Giải tích Gradient, Xác suất MLE/MAP & Tối ưu Gradient Descent).
- **Thời lượng tự học ước tính:** ~50–60 giờ (~5–6 tuần với tốc độ 10 giờ/tuần).
- **Liên kết điều hướng:** ⬅️ [Module 02 – Toán học cho AI](../02-mathematics-for-ml/README.md) · [Trang chủ](../README.md) · [Roadmap](../ROADMAP.md) · ➡️ [Module 04 – Deep Learning Foundations](../04-deep-learning/README.md)

---

## Mục lục 6 Bài học trong Module 03

| Bài | Tiêu đề bài học | Trọng tâm Lý thuyết, Toán học & Thuật toán Tự cài đặt |
|---|---|---|
| **[Bài 01](lessons/01-data-engineering-cleaning-feature-pipelines-and-sql.md)** | Kỹ thuật Dữ liệu, Làm sạch, Biến đổi Đặc trưng, SQL/PostgreSQL & Batch Pipeline | Cơ chế khuyết dữ liệu (`MCAR/MAR/MNAR`); `Min-Max` vs `Z-Score` vs `Robust IQR`; mã hóa `One-Hot` & `Out-of-Fold Target Encoding`; truy vấn **SQL (`JOIN`, `GROUP BY`, Window Functions)** trên `sqlite3` chạy thực tế + ánh xạ **PostgreSQL** & kiểm định chất lượng dữ liệu |
| **[Bài 02](lessons/02-linear-and-logistic-regression-with-regularization-from-scratch.md)** | Hồi quy Tuyến tính, Hồi quy Logistic và Chính quy hóa ($L_2$ Ridge, $L_1$ Lasso) từ Đầu | Nghiệm đóng ổn định vs Mini-batch SGD; phép co ngưỡng mềm (*Soft-Thresholding*) tạo nghiệm thưa của **Lasso ($L_1$)**; **Logistic & Softmax Regression** với chứng minh tính lồi qua Hessian |
| **[Bài 03](lessons/03-knn-naive-bayes-and-support-vector-machines-from-scratch.md)** | K-Láng giềng Gần nhất (KNN), Naive Bayes và Máy Vector Hỗ trợ (SVM) từ Đầu | Ma trận khoảng cách vector hóa & chứng minh **Lời nguyền số chiều**; **Multinomial/Gaussian Naive Bayes** miền loga + làm trơn Laplace; **SVM Lề mềm** (*Hinge Loss* subgradient) & trực giác **Kernel Trick (RBF)** |
| **[Bài 04](lessons/04-decision-trees-random-forest-and-gradient-boosting-from-scratch.md)** | Cây Quyết định (CART), Random Forest và Gradient Boosting / Nguyên lý XGBoost từ Đầu | Độ vẩn **Gini** vs **Entropy**; tự cài **CART**, **Random Forest** (Bootstrap Out-of-Bag + giảm phương sai $\rho\sigma^2$) và **Gradient Boosting** khớp giả phần dư + suy dẫn công thức bậc hai $(G, H)$ của **XGBoost** |
| **[Bài 05](lessons/05-unsupervised-learning-kmeans-and-pca-from-scratch.md)** | Học Không Giám sát: Phân cụm K-Means / K-Means++, Trực giác DBSCAN & Giảm chiều PCA | Hàm méo dạng phi lồi của **K-Means** & khởi tạo thông minh **K-Means++**; giới hạn cụm cầu vs mật độ **DBSCAN**; tự cài **PCA qua Thin SVD**, tỉ lệ phương sai giải thích & nén/khôi phục dữ liệu |
| **[Bài 06](lessons/06-model-evaluation-data-leakage-bias-variance-and-hyperparameter-tuning.md)** | Đánh giá Mô hình, Giải phẫu Data Leakage, Đánh đổi Bias–Variance, Cross-Validation & Hệ thống Metrics | Thí nghiệm vạch trần **Data Leakage** (tạo ra `>85%` độ chính xác ảo trên nhiễu ngẫu nhiên!); chứng minh phân rã **Bias–Variance**; Stratified $K$-Fold, Random Search vs Grid Search; tự cài `ROC-AUC`, `PR-AUC`, `RMSE/Huber`, `NDCG@k` & `Silhouette` |

## Bài tập, Lời giải & Tài liệu tham khảo

- 📝 **[Bài tập Thực hành Module 03 (Tính tay + Starter Code có Automated Tests + Trắc nghiệm)](exercises/module-03-exercises.md)**
- ✅ **[Lời giải Chi tiết & Phân tích Phương án Nhiễu](solutions/module-03-solutions.md)**
- 📚 **[Tài liệu Tham khảo Chính thức (Verified HTTP 200)](references.md)**

---

## Chuẩn đầu ra Năng lực Module 03

- [ ] Viết được pipeline trích xuất đặc trưng bằng SQL (`JOIN`, `GROUP BY`, `OVER (PARTITION BY ...)`), kiểm định schema, xử lý khuyết và chuẩn hóa theo đúng nguyên tắc `fit` chỉ trên tập `train`, `transform` trên `val/test`.
- [ ] Hiểu bản chất toán học, tự cài đặt từ đầu bằng NumPy và biết rõ khi nào nên chọn (hoặc tránh!) từng thuật toán trong 10 thuật toán ML cổ điển.
- [ ] Chọn đúng thước đo đánh giá gắn với chi phí kinh doanh thực tế (`PR-AUC` cho gian lận hiếm, `NDCG@k` cho xếp hạng, `Huber/MAE` khi có nhiễu ngoại lai) và phát hiện được mọi lỗ hổng Data Leakage trong thiết kế thực nghiệm.
