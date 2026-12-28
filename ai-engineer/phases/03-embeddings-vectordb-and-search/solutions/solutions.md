# Lời giải chi tiết — Bài 3: Embeddings, Vector DB & Semantic Search

⬅️ [Đề bài tập](../exercises/exercises.md) · 📖 [Quay lại Bài 3](../README.md) · 📚 [Tài liệu tham khảo](../references.md)

---

### Lời giải Bài 3.1 — Cosine vs $L_2$ và độ bão hòa BM25

1. **So sánh trên $\mathbf{u} = [3, 4]^\top$ ($\lVert \mathbf{u} \rVert_2 = 5$) và $\mathbf{v} = [6, 8]^\top = 2\mathbf{u}$ ($\lVert \mathbf{v} \rVert_2 = 10$):**
   - $\mathbf{u}^\top \mathbf{v} = 3 \cdot 6 + 4 \cdot 8 = \mathbf{50}$.
   - $\cos(\mathbf{u}, \mathbf{v}) = \frac{50}{5 \times 10} = \mathbf{1.0}$ (hai vector **cùng hướng hoàn toàn**).
   - $\lVert \mathbf{u} - \mathbf{v} \rVert_2 = \sqrt{(3-6)^2 + (4-8)^2} = \mathbf{5.0} \ne 0$!
   - *Hệ quả nguy hiểm:* Xét thêm vector lệch góc $\mathbf{w} = [4, 3]^\top$ ($\cos(\mathbf{u}, \mathbf{w}) = \frac{24}{25} = 0.96 < 1.0$), nhưng khoảng cách Euclid $\lVert \mathbf{u} - \mathbf{w} \rVert_2 = \sqrt{1^2 + 1^2} = \sqrt{2} \approx \mathbf{1.414} < 5.0$! Nếu chưa chuẩn hóa $L_2$ mà tìm theo khoảng cách Euclid nhỏ nhất, chỉ mục sẽ chọn $\mathbf{w}$ (lệch hướng) thay vì $\mathbf{v}$ (trùng hướng 100%).

2. **Bão hòa tần suất trong BM25 ($\lvert D \rvert = \text{avgdl} \Rightarrow K = k_1 = 1.5$, $k_1 + 1 = 2.5$):**
   - $f = 1$: $\frac{1 \times 2.5}{1 + 1.5} = \mathbf{1.0000}$.
   - $f = 5$: $\frac{5 \times 2.5}{5 + 1.5} = \frac{12.5}{6.5} \approx \mathbf{1.9231}$ *(tần suất gấp 5× nhưng điểm chưa tới 2×!)*.
   - $f = 100$: $\frac{100 \times 2.5}{100 + 1.5} \approx \mathbf{2.4631}$.
   - Giới hạn: $\lim_{f \to \infty} \frac{f(k_1 + 1)}{f + k_1} = k_1 + 1 = \mathbf{2.5000}$.
   - *Ý nghĩa:* Một tài liệu cố tình lặp từ khóa 100 lần chỉ được tối đa `< 2.5` lần điểm của 1 lần xuất hiện — ngăn một từ phổ biến lấn át các từ khóa hiếm khác trong câu hỏi nhiều từ.

---

### Lời giải Bài 3.2 — `weighted_rrf_with_cutoff` khử trùng trong từng bảng hạng

```python
from __future__ import annotations


def weighted_rrf_with_cutoff(
    ranked_lists: list[list[str]],
    weights: list[float],
    k: int = 60,
    top_n: int = 5,
) -> list[tuple[str, float]]:
    if len(ranked_lists) != len(weights):
        raise ValueError("ranked_lists và weights phải có cùng độ dài")
    if k <= 0 or top_n < 1 or any(w < 0 for w in weights):
        raise ValueError("Tham số k > 0, top_n >= 1, và mọi trọng số w >= 0")

    scores: dict[str, float] = {}
    for w, rlist in zip(weights, ranked_lists):
        if w == 0.0:
            continue
        seen_in_list: set[str] = set()
        for rank, doc_id in enumerate(rlist, start=1):
            if doc_id in seen_in_list:
                continue  # chỉ tính thứ hạng cao nhất (nhỏ nhất) trong danh sách này
            seen_in_list.add(doc_id)
            scores[doc_id] = scores.get(doc_id, 0.0) + w / (k + rank)

    # Sắp xếp điểm giảm dần, nếu bằng điểm thì theo doc_id từ điển tăng dần
    ordered = sorted(scores.items(), key=lambda kv: (-kv[1], kv[0]))
    return ordered[:top_n]


if __name__ == "__main__":
    # doc_a lặp 3 lần ở list 1 chỉ được tính đúng 1 lần ở rank=1
    out = weighted_rrf_with_cutoff(
        [["doc_a", "doc_a", "doc_b"], ["doc_b", "doc_a"]],
        weights=[1.0, 1.0],
        k=60,
        top_n=2,
    )
    # Cả doc_a và doc_b đều có hạng 1 ở một list và hạng 2 ở list kia => bằng điểm, tie-break doc_a đứng trước!
    # Chú ý ở list 1: doc_b đứng ở index 2 (rank=3 theo vị trí gốc) nên doc_b = 1/61 + 1/63, doc_a = 1/61 + 1/62 > doc_b
    assert out[0][0] == "doc_a" and out[0][1] > out[1][1]
```

---

### Lời giải Bài 3.3 — Trắc nghiệm lỗi Post-filtering trong Multi-tenant ANN

- **Đáp án đúng: B.**
- **Giải thích bản chất:** Khi gọi HNSW toàn cục lấy `Top 20` trước rồi mới lọc `tenant_id == "tenant_B"`, `20` slot ứng viên gần nhất thường bị chiếm kín bởi các chunk có ngữ nghĩa tương tự thuộc về những khách hàng lớn khác (`99.996%` kho dữ liệu). Sau bước lọc Python, danh sách còn rỗng (`[]`) dù tài liệu đúng của `tenant_B` có độ tương đồng rất cao! Giải pháp bắt buộc là **Filtered ANN / Pre-filtering** ngay trong engine Vector DB (duyệt đồ thị HNSW kết hợp bitmap filter, iterative scan trong `pgvector >= 0.8`, hoặc phân vùng theo `tenant_id`).
- **Phân tích các đáp án nhiễu sai:**
  - *A sai:* Lệnh lọc Python `chunk.tenant_id == "tenant_B"` vẫn chặn đúng dữ liệu của tenant khác (không gây rò rỉ dữ liệu, mà gây **mất Recall / đói kết quả**).
  - *C sai:* Vector DB hoàn toàn không biết code ứng dụng Python phía sau sẽ làm gì với kết quả trả về.
  - *D sai:* Lọc bớt phần tử khỏi danh sách 20 phần tử chỉ có thể trả về $\le 20$ phần tử, không thể tự sinh đủ 20 chunk của `tenant_B`.

---

### Lời giải Bài 3.4 — Phân tích câu hỏi phỏng vấn chuyên sâu

1. **Tính không tương thích giữa hai không gian embedding độc lập:**
   - Hàm mục tiêu contrastive learning (như InfoNCE) chỉ phụ thuộc vào tích vô hướng $\mathbf{q}^\top \mathbf{d}$ giữa các vector từ **cùng một mạng**. Nếu nhân mọi vector của mạng đó với một ma trận trực giao bất kỳ $Q \in O(d)$ ($Q^\top Q = I_d$), mọi tích vô hướng đều bất biến: $(Q\mathbf{q})^\top (Q\mathbf{d}) = \mathbf{q}^\top Q^\top Q \mathbf{d} = \mathbf{q}^\top \mathbf{d}$!
   - Hai lần huấn luyện độc lập (`v1` và `v2`) hội tụ về hai hệ trục tọa độ quay/phản xạ ngẫu nhiên hoàn toàn khác nhau ($Q_1 \ne Q_2$). Do đó tích vô hướng chéo $\mathbf{q}_{v2}^\top \mathbf{d}_{v1}$ gần như là nhiễu vô nghĩa.
2. **Độ phức tạp tính toán của Bi-Encoder vs Cross-Encoder:**
   - **Bi-Encoder:** Mã hóa độc lập $E(D_i)$ một lần duy nhất lúc ingest. Khi có truy vấn $Q$, chỉ tốn **1 lượt forward** qua Transformer để lấy $E(Q)$, sau đó tìm ANN trên đồ thị HNSW tốn cỡ $O(d \log N)$ phép nhân cộng số thực (~vài mili-giây cho $N = 10^6$).
   - **Cross-Encoder:** Nối chuỗi `[CLS] Q [SEP] D_i [SEP]` để tính self-attention chéo giữa mọi cặp token của $Q$ và $D_i$. Không thể tính trước biểu diễn độc lập của $D_i$, nên nếu quét $N = 10^6$ tài liệu sẽ phải chạy **$1.000.000$ lượt forward qua mạng Transformer** cho mỗi câu hỏi (tốn hàng trăm giây GPU / truy vấn — bất khả thi cho online serving!). Chạy trên `Top 40` chỉ tốn 1 mini-batch `40` chuỗi trên GPU (~`20–80 ms`).
