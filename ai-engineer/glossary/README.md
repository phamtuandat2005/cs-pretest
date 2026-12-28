# Glossary — Từ điển Thuật ngữ AI Engineering Chuẩn hóa (Anh – Việt)

> Bảng thuật ngữ thống nhất toàn giáo trình, giúp người mới không bị bối rối trước các khái niệm chuyên ngành và phân biệt rõ **cách hiểu lầm bề nổi** với **bản chất kỹ thuật chính xác**.

⬅️ [Trang chủ Giáo trình](../README.md) · 🗺️ [Roadmap](../ROADMAP.md)

---

## 1. Khoa học Máy tính, Python & Hệ thống (CS & Systems)

| Thuật ngữ (English – Tiếng Việt) | Cách hiểu lầm phổ biến | Định nghĩa & Bản chất kỹ thuật chính xác |
|---|---|---|
| **Bit & Byte** | "1 ký tự văn bản luôn bằng 1 byte" | `1 byte = 8 bits` ($2^8 = 256$ trạng thái). Trong chuẩn UTF-8, chữ cái ASCII tốn 1 byte, nhưng chữ tiếng Việt có dấu (`ệ`, `ữ`) tốn **2–3 bytes**. |
| **CPU vs GPU** | "GPU chỉ là một CPU chạy xung nhịp nhanh hơn" | **CPU** có ít nhân mạnh tối ưu cho rẽ nhánh tuần tự và độ trễ thấp; **GPU** có hàng nghìn nhân tính toán đơn giản + băng thông bộ nhớ cực lớn (HBM), tối ưu cho phép nhân ma trận song song dữ liệu (*SIMD/SIMT*). |
| **Big-O Notation (Ký hiệu tiệm cận $O$)** | "Đo số giây chính xác chương trình chạy" | Mô tả **tốc độ tăng trưởng** số phép toán hoặc bộ nhớ khi kích thước đầu vào $n$ tăng lớn (ví dụ $O(1)$ không đổi, $O(n)$ tuyến tính, $O(n^2)$ bậc hai). |
| **Reference (Tham chiếu) vs Value** | "Gán `b = a` trong Python tạo bản sao của `a`" | Trong Python, biến là nhãn giữ địa chỉ trỏ tới `PyObject` trên Heap; `b = a` chỉ chép con trỏ và tăng bộ đếm tham chiếu `ob_refcnt`, không chép dữ liệu. |
| **Iterable vs Iterator vs Generator** | "Ba từ này đều là một" | `Iterable` có `__iter__` (duyệt lại nhiều lần được như `list`); `Iterator` có thêm `__next__` (chỉ duyệt **1 lần**); `Generator` là `Iterator` tạo từ `yield` giữ khung treo `gi_frame` trên Heap. |
| **Concurrency (Đồng thời) vs Parallelism (Song song)** | "Dùng `asyncio` là code chạy song song trên mọi nhân CPU" | **Concurrency** đan xen thời gian chờ của nhiều tác vụ (có thể chỉ trên **1 nhân CPU**); **Parallelism** thực thi lệnh trên nhiều nhân vật lý tại cùng một thời điểm. |
| **Semaphore vs Rate Limiter (RPM/TPM)** | "`asyncio.Semaphore(10)` giới hạn được số request mỗi phút" | `Semaphore(K)` chỉ giới hạn tối đa $K$ yêu cầu đang bay cùng lúc; để giới hạn tốc độ theo đồng hồ (**RPM**: request/phút, **TPM**: token/phút) phải dùng thuật toán theo thời gian như **Token Bucket**. |
| **Stride (Bước nhảy byte mảng)** | "Muốn chuyển vị ma trận phải chép lại toàn bộ số" | Số byte cần nhảy trong vùng đệm 1D khi tăng chỉ số lên 1 dọc theo một trục; chuyển vị `A.T` chỉ hoán đổi `strides` trong $O(1)$ mà không chép dữ liệu (**Zero-Copy View**). |

---

## 2. Toán học, Machine Learning & Deep Learning

| Thuật ngữ (English – Tiếng Việt) | Cách hiểu lầm phổ biến | Định nghĩa & Bản chất kỹ thuật chính xác |
|---|---|---|
| **Vector, Matrix, Tensor** | "Tensor là một thứ huyền bí chỉ có trong AI" | Vô hướng (*scalar*, bậc 0) → Vector (mảng 1 chiều, bậc 1) → Ma trận (*matrix*, mảng 2 chiều, bậc 2) → **Tensor** (mảng số $k$ chiều tổng quát kèm quy tắc biến đổi hình học). |
| **Gradient ($\nabla f$)** | "Hướng đi xuống chỗ thấp nhất của hàm số" | Vector các đạo hàm riêng chỉ hướng **tăng nhanh nhất** của hàm số; để cực tiểu hóa hàm mất mát (*Loss*), ta bước theo hướng **ngược lại** ($-\eta \nabla \mathcal{L}$ — *Gradient Descent*). |
| **SVD (Phân rã giá trị kỳ dị)** | "Chỉ áp dụng được cho ma trận vuông" | Phân tích **mọi** ma trận $A \in \mathbb{R}^{m \times n}$ thành $U \Sigma V^\top$, cung cấp xấp xỉ hạng thấp tốt nhất (nền tảng toán học của nén dữ liệu, PCA và ý tưởng hạng thấp trong LoRA). |
| **Data Leakage (Rò rỉ dữ liệu)** | "Chỉ xảy ra khi chép nguyên dòng tập test vào tập train" | Mọi hành vi để thông tin thống kê của tập validation/test lọt vào bước tiền xử lý hoặc chọn đặc trưng (ví dụ gọi `scaler.fit(all_data)` trước khi chia train/test!). |
| **Overfitting vs Underfitting** | "Train accuracy càng gần 100% càng tốt" | **Underfitting** (độ chệch cao): mô hình quá đơn giản không khớp nổi tập train; **Overfitting** (phương sai cao): học thuộc cả nhiễu tập train nhưng sai nặng trên dữ liệu mới. |
| **Backpropagation (Lan truyền ngược)** | "Một thuật toán tối ưu thay cho Gradient Descent" | Là thuật toán áp dụng **quy tắc đạo hàm hợp (Chain Rule)** ngược qua đồ thị tính toán để **tính** gradient hiệu quả; sau khi có gradient thì bộ tối ưu (SGD, AdamW) mới cập nhật trọng số. |

---

## 3. Generative AI, LLM, RAG, Agents & MLOps

| Thuật ngữ (English – Tiếng Việt) | Cách hiểu lầm phổ biến | Định nghĩa & Bản chất kỹ thuật chính xác |
|---|---|---|
| **Token** | "1 token luôn bằng 1 từ" | Mảnh ký tự/byte do bộ tách từ phụ (BPE/Unigram) tạo ra; tiếng Việt có dấu thường tốn nhiều token hơn tiếng Anh cùng số từ tùy bộ từ vựng của model. |
| **TTFT vs TPOT / TPS** | "Đều là tốc độ trả lời chung chung" | **TTFT** (*Time To First Token*): độ trễ tới token đầu tiên (do pha **Prefill** quyết định); **TPOT** (*Time Per Output Token* = $1/\text{TPS}$): khoảng cách giữa các token sinh ra (do băng thông đọc VRAM ở pha **Decode** quyết định). |
| **Temperature = 0** | "Đảm bảo 100% kết quả giống hệt nhau mọi lúc" | Chọn cực đại (greedy), nhưng trên hạ tầng GPU song song/batch động hoặc kiến trúc MoE vẫn có thể lệch nhẹ do phép cộng số thực dấu phẩy động không có tính kết hợp. |
| **Prompt Caching (Prefix Cache)** | "Lưu lại câu trả lời văn bản cũ" | Lưu trạng thái **KV Cache** của phần tiền tố prompt tĩnh giống hệt nhau để bỏ qua tính toán Prefill lặp lại (khác với Exact/Semantic Response Cache). |
| **Structured Outputs** | "Loại bỏ hoàn toàn hiện tượng bịa thông tin" | Chỉ ràng buộc đầu ra tuân thủ **cú pháp JSON Schema** (*constrained decoding*), **không** đảm bảo số liệu bên trong đúng sự thật. |
| **Hybrid Search & RRF** | "Cộng trực tiếp điểm BM25 với điểm Cosine" | Kết hợp tìm kiếm từ khóa (**BM25**) và ngữ nghĩa (**Dense Vector**) rồi gộp bằng nghịch đảo thứ hạng (**Reciprocal Rank Fusion**) để tránh lệch thang đo. |
| **Bi-Encoder vs Cross-Encoder** | "Reranker chỉ là một model embedding lớn hơn" | **Bi-Encoder** mã hóa rời query và tài liệu để tìm nhanh trên triệu bản ghi; **Cross-Encoder** đưa cặp `(query, doc)` vào cùng self-attention để chấm lại chính xác Top 20–50. |
| **Faithfulness vs Answer Relevance** | "Hai chỉ số này giống nhau" | **Faithfulness**: câu trả lời không bịa ngoài `<context>`; **Answer Relevance**: câu trả lời giải quyết đúng câu hỏi (có thể trung thực 100% với tài liệu lấy nhầm nhưng lạc đề!). |
| **Workflow vs AI Agent** | "Cứ gọi LLM API nhiều bước là Agent" | **Workflow**: luồng điều khiển do code định sẵn; **Agent**: LLM chủ động quyết định vòng lặp chọn công cụ và điều kiện dừng dựa trên phản hồi môi trường. |
| **MCP (Model Context Protocol)** | "Một framework viết agent thay thế Python" | Giao thức mở chuẩn hóa cách ứng dụng AI kết nối với `Tools`, `Resources` và `Prompts` bên ngoài theo mô hình Client–Server. |
| **LoRA / DoRA / QLoRA** | "Huấn luyện lại toàn bộ tham số gốc trên laptop" | Đóng băng $W_0$ (QLoRA nén $W_0$ xuống 4-bit NF4), chỉ học cập nhật hạng thấp $\frac{\alpha}{r}BA$; riêng **DoRA** tách thêm vector biên độ $\mathbf{m}$ và hướng $V$. |
| **PagedAttention (`vLLM`)** | "Kỹ thuật lượng tử hóa trọng số mô hình" | Chia bộ nhớ **KV Cache** thành các trang không liên tục giống bộ nhớ ảo hệ điều hành, giảm mạnh lãng phí phân mảnh VRAM khi phục vụ nhiều người dùng đồng thời. |
