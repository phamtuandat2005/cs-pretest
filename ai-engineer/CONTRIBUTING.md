# Hướng dẫn Đóng góp & Quy chuẩn Kiểm định Chất lượng (`CONTRIBUTING.md`)

Cảm ơn bạn đã quan tâm đóng góp cho dự án giáo dục mã nguồn mở **AI Engineering From Scratch (Tiếng Việt)**. Để bộ giáo trình thực sự trở thành nguồn tự học lâu dài, tin cậy cho cộng đồng từ người mới bắt đầu tới kỹ sư hệ thống, mọi đóng góp cần tuân thủ nghiêm ngặt các quy chuẩn học thuật và kỹ thuật dưới đây.

⬅️ [Trang chủ Giáo trình](README.md) · 📋 [Khuôn mẫu Bài học](LESSON_TEMPLATE.md) · 🗺️ [Roadmap](ROADMAP.md)

---

## 1. Quy chuẩn Ngôn ngữ và Thuật ngữ

1. **Văn phong tiếng Việt học thuật, trong sáng:** Giải thích sâu bằng đoạn văn có lập luận nhân quả; tránh lối viết quảng cáo, phóng đại (*"tuyệt đối hoàn hảo"*, *"nhanh nhất thế giới"*, *"chính xác 100% mọi trường hợp"*).
2. **Chuẩn hóa thuật ngữ Anh – Việt:** Khi một thuật ngữ kỹ thuật xuất hiện lần đầu trong bài, ghi tiếng Việt kèm thuật ngữ gốc tiếng Anh trong ngoặc đơn — ví dụ: *đồ thị tính toán (Computational Graph)*, *hiện tượng rò rỉ dữ liệu (Data Leakage)*. Tra cứu và cập nhật bảng thuật ngữ chung tại [glossary/README.md](glossary/README.md) để giữ tính nhất quán toàn dự án.
3. **Không bỏ qua kiến thức tiên quyết:** Luôn đặt mình vào vị trí người tự học. Mọi ký hiệu toán học ($\sum, \prod, \nabla, \odot, \mathbb{E}$) và khái niệm hệ thống đều phải được giải thích rõ hoặc dẫn liên kết trực tiếp tới bài học trước đó trong repository.

---

## 2. Quy chuẩn Mã nguồn và Thực nghiệm

1. **Mã nguồn phải thực thi độc lập:**
   - Khai báo đầy đủ câu lệnh `import`, phiên bản Python (`>= 3.10`) và phiên bản thư viện phụ thuộc khi API nhạy với phiên bản.
   - Không gọi dịch vụ trả phí bắt buộc; luôn ưu tiên ví dụ chạy được trên CPU phổ thông bằng thư viện chuẩn hoặc NumPy trước khi mở rộng sang thư viện lớn.
2. **Trung thực tuyệt đối về trạng thái kiểm thử:**
   - Mọi đoạn code Python trong bài học và lời giải phải qua kiểm tra cú pháp `ast.parse()` và thực thi thực tế khi môi trường có sẵn thư viện.
   - Nếu môi trường kiểm định chưa có GPU, Docker daemon hoặc thư viện ngoài, **bắt buộc ghi chú rõ "Chưa được kiểm thử runtime trong môi trường hiện tại"** — nghiêm cấm tuyên bố đã kiểm thử thành công khi chỉ mới kiểm tra cú pháp tĩnh.
3. **Phân biệt Starter Code, Reference Solution và Production Code:**
   - Bài tập lập trình cung cấp `Starter Code` kèm hàm kiểm tra tự động (`assert` tests) để người học tự chạy nghiệm thu.
   - Lời giải tham khảo đặt tách biệt trong thư mục `solutions/`, giải thích từng bước tư duy và lý do sai của từng phương án nhiễu trong câu hỏi trắc nghiệm.

---

## 3. Quy chuẩn Nguồn Tài liệu Tham khảo

1. Chỉ trích dẫn **tài liệu chính thức** (Python, NumPy, Pandas, SciPy, Scikit-learn, PyTorch, Hugging Face, FastAPI, PostgreSQL, Docker), **giáo trình đại học uy tín** và **bài báo khoa học gốc**.
2. Mọi URL đưa vào `references.md` phải được truy cập kiểm tra thực tế (trả về HTTP `200 OK`, khớp chính xác tiêu đề và tác giả) kèm mô tả ngắn gọn nội dung được đối chiếu. Không bịa DOI, tên bài báo hay con số benchmark giả định không có ghi chú.

---

## 4. Danh sách Tự Kiểm định (Audit Checklist) trước khi Đánh dấu Hoàn thành Module

- [ ] Bài học có tuân thủ chuỗi `Problem → Intuition → Theory → Math → From Scratch → Library → Experiment → Mistakes` trong [LESSON_TEMPLATE.md](LESSON_TEMPLATE.md)?
- [ ] Người học đi từ các module tiên quyết có thể đọc hiểu trọn vẹn mà không gặp khái niệm "từ trên trời rơi xuống"?
- [ ] Mọi công thức LaTeX đã giải thích hết ký hiệu, có ví dụ thay số tính tay và không chứa ký tự `#` hoặc `%` trần bên trong `$...$`?
- [ ] Toàn bộ mã nguồn đã chạy pass automated tests (hoặc ghi rõ giới hạn môi trường nếu thiếu GPU/thư viện)?
- [ ] Toàn bộ liên kết nội bộ và đường dẫn trong `references.md` đều hợp lệ 100%?
- [ ] Đã cập nhật trạng thái chính xác vào [PROGRESS.md](PROGRESS.md)?
