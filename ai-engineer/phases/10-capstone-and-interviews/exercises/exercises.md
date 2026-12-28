# Bài tập tổng hợp — Bài 10: Thiết kế Thực nghiệm, Kiểm định Benchmark & Phỏng vấn

⬅️ [Quay lại Bài 10](../README.md) · ✅ [Lời giải & Phân tích đáp án sai](../solutions/solutions.md) · 📚 [Tài liệu tham khảo](../references.md)

---

### Bài 10.1 — Phân tích Thống kê & Thiết kế Ablation Study cho Dự án Portfolio

Một ứng viên muốn chứng minh trong `README.md` rằng pipeline **Hybrid (BM25 + Dense + RRF) + Cross-Encoder Rerank** tốt hơn baseline **Dense-only** trên tập Golden Eval gồm $N = 200$ câu hỏi.
1. Trình bày cấu trúc một bảng **Ablation Study 4 dòng** tối thiểu cần có để tách bạch rõ đóng góp của **BM25/RRF** và đóng góp của **Cross-Encoder Reranker** (kèm các cột metric cả về chất lượng lẫn độ trễ/chi phí).
2. Giả sử trên $N = 200$ câu hỏi, baseline đạt `130 / 200` câu trúng ở Top 5 (`Hit@5 = 0.650`), còn bản mới đạt `166 / 200` câu trúng (`Hit@5 = 0.830`). Tính sai số chuẩn xấp xỉ của tỉ lệ mẫu mới $\text{SE}(\hat{p}) = \sqrt{\frac{\hat{p}(1-\hat{p})}{N}}$ và khoảng tin cậy `95%` ($\hat{p} \pm 1.96 \cdot \text{SE}$) để báo cáo trung thực biên sai số thay vì chỉ nêu một con số đơn lẻ. *(Xem thêm nền tảng khoảng tin cậy tại [`../../../../docs/02_Thong_Ke.md`](../../../../docs/02_Thong_Ke.md)).*

---

### Bài 10.2 — Triển khai thuật toán: Kiểm tra Cổng Hồi quy Đa tiêu chí (`evaluate_release_gate`)

Trước khi deploy một phiên bản prompt/model mới (hoặc chuyển từ Shadow/Canary lên 100% traffic), hệ thống CI cần so sánh bản ứng viên `candidate` với bản đang chạy `baseline`. Viết hàm `evaluate_release_gate(baseline: dict[str, float], candidate: dict[str, float], max_latency_p95_ms: float, max_cost_per_1k_usd: float) -> tuple[bool, list[str]]`:
- Các khóa bắt buộc trong `baseline` và `candidate`: `"recall@5"`, `"faithfulness"`, `"refusal_rate"`, `"citation_validity"`, `"latency_p95_ms"`, `"cost_per_1k_usd"`.
- Cho phép phát hành (`True, []`) **chỉ khi thỏa đồng thời**:
  1. `citation_validity >= 0.99`
  2. Không có chỉ số chất lượng nào (`recall@5`, `faithfulness`, `refusal_rate`) bị tụt quá `0.01` (`1 điểm phần trăm`) so với `baseline`.
  3. Ít nhất một trong hai chỉ số chính (`recall@5` hoặc `faithfulness`) tăng tối thiểu `+0.02`, **HOẶC** chi phí giảm tối thiểu `20%` mà chất lượng không tụt.
  4. `latency_p95_ms <= max_latency_p95_ms` và `cost_per_1k_usd <= max_cost_per_1k_usd`.
- Nếu thất bại, trả về `(False, reasons)` liệt kê đầy đủ mã lý do vi phạm để gắn vào bình luận Pull Request.

---

### Bài 10.3 — Trắc nghiệm phân tích lỗi: Rò rỉ Tập Kiểm thử & Triển khai Shadow Mode có Side-Effect

Trong buổi bảo vệ dự án Capstone, ứng viên trình bày hai quyết định sau:
- **(Quyết định 1):** Để fine-tune QLoRA đạt điểm cao hơn, ứng viên gộp toàn bộ `train.jsonl` và `golden_eval.jsonl` lại để sinh thêm dữ liệu tương tự rồi mới chấm điểm lại trên `golden_eval.jsonl` (đạt `99.5% Exact Match`).
- **(Quyết định 2):** Khi đưa Agent hỗ trợ khách hàng lên production ở chế độ **Shadow Mode**, ứng viên nhân đôi mọi webhook thật của khách hàng gửi đồng thời vào cả Agent v1 (chính) và Agent v2 (shadow), trong đó cả hai cùng dùng chung API key thật của cổng thanh toán Stripe và dịch vụ gửi email SMTP (chỉ ẩn phản hồi chat của v2 trên giao diện web).

Phân tích nào sau đây của người phỏng vấn là chính xác?

- **A.** Cả hai quyết định đều đúng chuẩn công nghiệp giúp đạt độ chính xác cao và kiểm thử chân thực nhất.
- **B.** Cả hai đều là lỗi nghiêm trọng: *(Quyết định 1)* gây **Data Contamination / Test Leakage**, làm con số `99.5%` hoàn toàn vô giá trị vì mô hình đã học gián tiếp trên tập kiểm thử; *(Quyết định 2)* chỉ chặn hiển thị UI nhưng quên **mock/chặn các write-tools có tác động phụ** ở luồng Shadow, dẫn tới nguy cơ **hoàn tiền đúp 2 lần trên Stripe và gửi 2 email thật** cho cùng một khách hàng!
- **C.** Quyết định 1 sai, nhưng Quyết định 2 hoàn toàn an toàn vì chế độ Shadow tự động rollback giao dịch ngân hàng ở tầng TCP.
- **D.** Quyết định 2 sai, nhưng Quyết định 1 hợp lệ nếu đặt `lora_dropout = 0.1`.

---

### Bài 10.4 — Câu hỏi phỏng vấn chuyên sâu ("Tại sao?")

1. **Tại sao** một ứng viên nêu rõ trong README mục *"Những thí nghiệm đã thất bại & Giới hạn hiện tại của hệ thống"* lại thường được Senior/Staff Engineer đánh giá **cao hơn** ứng viên tuyên bố hệ thống của mình *"hoạt động hoàn hảo 100%, không còn điểm yếu"*?
2. Khi được hỏi: *"Nếu ngày mai lượng người dùng hệ thống của bạn tăng gấp $50\times$, thành phần nào trong kiến trúc hiện tại của bạn sẽ gãy đầu tiên và bạn sửa theo thứ tự nào?"*, bạn nên lập luận như thế nào để thể hiện tư duy kỹ thuật hệ thống?
