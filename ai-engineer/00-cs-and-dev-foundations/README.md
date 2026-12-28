# Module 00 – Nền tảng Khoa học Máy tính, Tư duy Giải thuật & Môi trường Phát triển

> **Điểm khởi đầu từ con số 0:** Module này được biên soạn dành cho người chưa từng học lập trình hoặc muốn hệ thống hóa lại gốc rễ Khoa học máy tính (*Computer Science*) và Kỹ thuật phần mềm (*Software Engineering*) trước khi bước vào Python, Toán học và Trí tuệ nhân tạo.

- **Kiến thức tiên quyết:** Không yêu cầu bất kỳ kiến thức lập trình, toán cao cấp hay AI nào trước đó.
- **Thời lượng tự học ước tính:** ~25–30 giờ (~3 tuần với tốc độ 10 giờ/tuần).
- **Liên kết điều hướng:** ⬅️ [Trang chủ Giáo trình](../README.md) · 🗺️ [Roadmap](../ROADMAP.md) · ➡️ [Module 01 – Python for AI Engineering](../01-python-for-ai/README.md)

---

## Mục lục Bài học trong Module 00

| Bài | Tiêu đề bài học | Kiến thức cốt lõi đạt được |
|---|---|---|
| **[Bài 01](lessons/01-computer-architecture-cpu-ram-gpu-and-data-representation.md)** | Kiến trúc Máy tính (CPU, RAM, GPU) và Biểu diễn Dữ liệu từ Bit đến Số thực | Hiểu chương trình chạy như thế nào trên phần cứng; phân biệt CPU vs GPU, RAM vs VRAM; tự đổi hệ nhị phân, bù 2, mã hóa tiếng Việt UTF-8 và giải phẫu chuẩn số thực IEEE 754 |
| **[Bài 02](lessons/02-algorithmic-thinking-and-big-o-from-scratch.md)** | Tư duy Giải thuật, Đếm bước thực thi và Độ phức tạp Big-O Trực quan | Hiểu khái niệm thuật toán (*Algorithm*); tự phân tích độ phức tạp thời gian & không gian $O(1), O(\log n), O(n), O(n \log n), O(n^2)$ qua Tìm kiếm tuần tự vs Tìm kiếm nhị phân |
| **[Bài 03](lessons/03-terminal-linux-git-and-python-environment.md)** | Dòng lệnh Terminal, Linux thiết yếu cho AI, Môi trường ảo và Git/GitHub | Làm chủ CLI, biến môi trường, các lệnh Linux quản trị máy chủ GPU, cơ chế cách ly thư viện của `venv`/`uv`, và quy trình quản lý mã nguồn an toàn với Git |
| **[Bài 04](lessons/04-debugging-reading-tracebacks-testing-and-project-structure.md)** | Phương pháp Đọc lỗi (Traceback), Gỡ lỗi Khoa học, Kiểm thử `pytest` và Tổ chức Dự án | Đọc ngược Traceback không hoảng loạn, khoanh vùng lỗi có hệ thống, tự viết bộ kiểm thử tự động (*Automated Tests*), phân biệt `logging` với `print` và tổ chức thư mục chuẩn |

## Bài tập, Lời giải & Tài liệu tham khảo

- 📝 **[Bài tập Thực hành Module 00 (Cơ bản → Nâng cao, có Starter Code & Automated Tests)](exercises/module-00-exercises.md)**
- ✅ **[Lời giải Chi tiết & Phân tích Phương án Nhiễu](solutions/module-00-solutions.md)**
- 📚 **[Tài liệu Tham khảo Chính thức (Verified HTTP 200)](references.md)**

---

## Chuẩn đầu ra (Sau Module 00, bạn có thể tự mình làm được gì?)

- [ ] Giải thích chính xác tại sao mô hình AI cần GPU có băng thông VRAM cao thay vì chỉ nâng cấp CPU, và tính được dung lượng bộ nhớ thô từ số lượng tham số nhân với số byte của kiểu dữ liệu (`float32`, `float16`, `int8`).
- [ ] Lý giải được từ gốc bit nhị phân vì sao `0.1 + 0.2` trong máy tính không bằng đúng `0.3` và vì sao văn bản tiếng Việt có dấu chiếm nhiều byte UTF-8 hơn tiếng Anh không dấu.
- [ ] Đánh giá được một thuật toán sẽ chạy trong vài mili-giây hay treo máy nhiều giờ khi dữ liệu tăng từ $1.000$ lên $10.000.000$ dòng thông qua ký hiệu tiệm cận Big-O.
- [ ] Tự cài đặt Python, tạo môi trường ảo độc lập, làm việc trên dòng lệnh Terminal/Linux, quản lý phiên bản bằng Git mà không bao giờ làm lộ khóa bí mật (`.env`) lên GitHub.
- [ ] Đọc hiểu mọi thông báo lỗi Python Traceback, tự viết bài kiểm tra tự động (`assert` / `pytest`) để xác nhận chương trình của mình chạy đúng.
