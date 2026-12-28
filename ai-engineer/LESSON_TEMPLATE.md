# Khuôn mẫu Chuẩn cho Bài học (Standard Lesson Template)

> Mọi bài học trong giáo trình **AI Engineering From Scratch** phải tuân thủ cấu trúc sư phạm dưới đây để đảm bảo người học tự học độc lập từ gốc rễ mà không bị đứt gãy kiến thức tiên quyết.

⬅️ [Trang chủ Giáo trình](README.md) · 🗺️ [Roadmap](ROADMAP.md) · 🤝 [Hướng dẫn đóng góp](CONTRIBUTING.md)

---

## Nguyên tắc biên soạn cốt lõi

1. **Mỗi bài học giải quyết một trọng tâm rõ ràng:** Không nhồi nhét quá nhiều khái niệm độc lập vào cùng một bài.
2. **Không mặc định người học đã biết thuật ngữ:** Khi một thuật ngữ chuyên ngành xuất hiện lần đầu, viết rõ tiếng Việt kèm thuật ngữ tiếng Anh chuẩn trong ngoặc, ví dụ: *lan truyền ngược (Backpropagation)*, *bộ cấp phát bộ nhớ (Memory Allocator)*, và giải thích ngay tại chỗ hoặc dẫn link trực tiếp đến bài tiên quyết.
3. **Chuỗi nhận thức bắt buộc:** Giải thích *vấn đề thực tế* trước khi đưa *thuật toán*; giải thích *trực giác* trước khi viết *công thức toán*; cài đặt *từ đầu (From Scratch)* bằng Python/NumPy trước khi gọi *thư viện chuyên dụng*.
4. **Phân biệt minh bạch:** Ghi rõ đoạn mã nào là *mô hình học thuật minh họa nguyên lý (educational from-scratch)*, đoạn mã nào sử dụng *thư viện thực tế*, và những yêu cầu nào còn thiếu để đưa lên *môi trường vận hành (production)*.

---

## Khung 15 thành phần của một Bài học Chuẩn

*(Lưu ý: Các mục Toán học hoặc Code có thể lược bỏ một cách hợp lý nếu chủ đề thuần túy về quy trình/công cụ không có công thức toán).*

```markdown
# Bài XX. [Tiêu đề bài học rõ ràng, chính xác]

> **Một câu tóm tắt cốt lõi:** [Ý tưởng trung tâm đọng lại sau bài học]

- **Mục tiêu học tập (Learning Objectives):**
  - Hiểu và giải thích được...
  - Tự tính tay / suy dẫn được...
  - Tự cài đặt từ đầu và kiểm chứng được...
- **Kiến thức tiên quyết (Prerequisites):** [Liên kết trực tiếp tới các bài học trước đó trong repository; ghi "Không yêu cầu kiến thức trước" nếu là bài đầu tiên của Module 00]
- **Thời lượng tự học ước tính:** ~[60–90] phút

---

## 1. Đặt vấn đề thực tế (Problem Statement)
[2–3 đoạn văn cụ thể: Hệ thống thực tế gặp nút thắt hay thất bại gì nếu thiếu kiến thức này?]

## 2. Trực giác & Mô hình tư duy (Intuition)
[Ví dụ đời thực, phép ẩn dụ chính xác, bảng đối chiếu và sơ đồ Mermaid trước khi đi vào ký hiệu hình thức.]

## 3. Lý thuyết hệ thống (Theory)
[Trình bày định nghĩa, phân loại, điều kiện áp dụng và giới hạn một cách khoa học, mạch lạc.]

## 4. Nền tảng Toán học (Mathematical Foundation)
[Công thức LaTeX, giải thích ý nghĩa và chiều/đơn vị của TỪNG ký hiệu, giả định áp dụng, và ít nhất 1 VÍ DỤ TÍNH TAY TỪNG BƯỚC với con số cụ thể.]

## 5. Cơ chế hoạt động bên trong (Internal Mechanism)
[Mô tả từng bước thuật toán / pseudocode; cách dữ liệu nằm trên CPU RAM / Heap / Buffer / GPU VRAM; biến đổi `shape` và `dtype` của mảng/tensor qua từng bước.]

## 6. Triển khai từ đầu (Implementation From Scratch)
[Mã Python chuẩn / NumPy tự cài đặt hoàn chỉnh, đầy đủ import, đặt tên biến rõ nghĩa, có khối `if __name__ == "__main__":` tự kiểm chứng.]

## 7. Triển khai thực tế với Thư viện (Practical Implementation)
[Cách giải quyết cùng bài toán bằng Scikit-learn / PyTorch / Hugging Face / FastAPI, kèm bảng so sánh sự khác biệt về tốc độ, bộ nhớ, độ ổn định số học với bản tự cài.]

## 8. Giải thích Mã nguồn chi tiết (Code Explanation)
[Phân tích luồng xử lý, input, output, kiểu dữ liệu, shape, độ phức tạp thời gian & không gian của các khối lệnh quan trọng.]

## 9. Thiết kế Thực nghiệm (Experiment)
[Thí nghiệm thay đổi tham số (ví dụ: thay đổi learning rate, kích thước dữ liệu, kiểu dữ liệu) và phân tích kết quả đo được.]

## 10. Các lỗi thường gặp (Common Mistakes)
[Bảng hoặc danh sách phân tích: Triệu chứng lỗi → Nguyên nhân gốc rễ → Cách khắc phục đúng.]

## 11. Bài tập thực hành (Exercises)
[Liên kết tới tệp bài tập riêng của module, phân tầng từ Nhận biết → Thông hiểu → Vận dụng code (kèm starter code & automated assert tests) → Phân tích/Tối ưu.]

## 12. Tự kiểm tra kiến thức (Knowledge Check)
[Câu hỏi đọc hiểu code, câu hỏi trắc nghiệm và câu hỏi tự luận "Tại sao?" để người học tự lượng giá ngay sau bài.]

## 13. Tài liệu tham khảo (References)
[Liên kết tới `references.md` chứa tài liệu chính thức và bài báo gốc đã kiểm chứng HTTP 200.]
```
