# Bài tập tự luyện — Bài 3: Embeddings, Vector DB & Semantic Search

⬅️ [Quay lại Bài 3](../README.md) · ✅ [Lời giải & Phân tích đáp án sai](../solutions/solutions.md) · 📚 [Tài liệu tham khảo](../references.md)

---

### Bài 3.1 — Suy luận toán học & Tính tay (Cosine/L2, BM25 Saturation & RRF)

1. Cho hai vector chưa chuẩn hóa $\mathbf{u} = [3, 4]^\top$ và $\mathbf{v} = [6, 8]^\top$. Tính **Dot Product** $\mathbf{u}^\top \mathbf{v}$, **khoảng cách Euclid** $\lVert \mathbf{u} - \mathbf{v} \rVert_2$, và **Cosine Similarity** $\cos(\mathbf{u}, \mathbf{v})$. Giải thích tại sao dùng chỉ mục khoảng cách $L_2$ trên vector **chưa** chuẩn hóa $L_2$ có thể xếp một tài liệu lệch chủ đề đứng trên một tài liệu trùng khớp hoàn toàn hướng ngữ nghĩa.
2. Trong Okapi BM25 với $k_1 = 1.5, b = 0.75$, xét một tài liệu có độ dài đúng bằng trung bình ($\lvert D \rvert = \text{avgdl}$). Tính giá trị phần thừa số tần suất $\text{TF}_{\text{BM25}}(f) = \frac{f(k_1 + 1)}{f + k_1}$ tại $f = 1$, $f = 5$, $f = 100$, và giới hạn khi $f \to \infty$. So sánh với TF thô tuyến tính để giải thích khả năng chống "nhồi nhét từ khóa" (*keyword stuffing*).

---

### Bài 3.2 — Triển khai thuật toán: `weighted_rrf_with_cutoff`

Viết hàm `weighted_rrf_with_cutoff(ranked_lists: list[list[str]], weights: list[float], k: int = 60, top_n: int = 5) -> list[tuple[str, float]]`:
- Kiểm tra `len(ranked_lists) == len(weights)`, `k > 0`, `top_n >= 1`, mọi `w >= 0` (ném `ValueError` nếu sai).
- Nếu trong **cùng một** danh sách xếp hạng có `doc_id` xuất hiện trùng nhiều lần (do nhiều chunk cùng một tài liệu), chỉ lấy **thứ hạng tốt nhất (nhỏ nhất)** của `doc_id` đó trong danh sách ấy để tránh cộng dồn thiên lệch.
- Khi hai `doc_id` bằng điểm RRF, phá hòa tất định theo thứ tự từ điển tăng dần của `doc_id`.

---

### Bài 3.3 — Trắc nghiệm phân tích lỗi: Post-filtering vs Pre-filtering trong ANN

Một hệ thống SaaS đa khách hàng (*multi-tenant*) lưu `5.000.000` chunk trong cùng một bảng Vector DB. Khách hàng nhỏ `tenant_B` chỉ sở hữu `200` chunk (`0.004%` tổng dữ liệu). Lập trình viên viết truy vấn theo kiểu **Post-filtering**:
1. Gọi chỉ mục HNSW lấy `Top 20` vector gần nhất trên toàn bộ `5.000.000` chunk.
2. Trong code Python, lọc giữ lại các chunk có `chunk.tenant_id == "tenant_B"`.

Khi người dùng của `tenant_B` đặt câu hỏi có đáp án nằm rõ ràng trong tài liệu của họ, hiện tượng nào xảy ra thường xuyên nhất?

- **A.** Rò rỉ tài liệu của `tenant_A` sang `tenant_B` vì bước lọc trong Python không thể so sánh chuỗi.
- **B.** Hệ thống thường xuyên trả về **0 kết quả (rỗng)** — vì xác suất một chunk của `tenant_B` (chỉ chiếm `0.004%` kho) lọt vào `Top 20` toàn cục trước khi lọc là rất thấp, làm Recall sụp đổ về gần `0`.
- **C.** Chỉ mục HNSW tự động chuyển sang quét vét cạn $O(N)$ khi thấy code Python phía sau có lệnh `if`.
- **D.** Kết quả vẫn đủ `20` chunk của `tenant_B` nhưng điểm Cosine bị âm do lệch tâm cụm.

---

### Bài 3.4 — Câu hỏi phỏng vấn chuyên sâu ("Tại sao?")

1. **Tại sao** khi đổi từ model embedding `v1` sang model `v2` (ngay cả khi cả hai cùng có số chiều $d = 1024$ và cùng kiến trúc Transformer), bạn **không được phép** chỉ dùng model `v2` để embed câu truy vấn mới rồi tìm trên các vector tài liệu cũ do `v1` sinh ra? Giải thích bằng tính bất biến quay/đối xứng trực giao của không gian biểu diễn học sâu.
2. **Tại sao** kiến trúc **Bi-Encoder Retrieve (Top 40) → Cross-Encoder Rerank (Top 5)** vừa đạt độ trễ hàng chục ms vừa có chất lượng vượt Bi-Encoder đơn lẻ, nhưng ta lại không thể dùng Cross-Encoder quét trực tiếp trên 1 triệu tài liệu?
