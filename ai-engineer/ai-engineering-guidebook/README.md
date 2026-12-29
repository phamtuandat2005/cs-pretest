# AI Engineering Guidebook (2025 Edition) — Bản dịch Tiếng Việt đầy đủ

> **Tác giả gốc:** Akshay Pachaar & Avi Chawla ([DailyDoseofDS.com](https://www.dailydoseofds.com/))
> **Tiêu đề gốc:** *AI Engineering — 2025 Edition: System Design Patterns for LLMs, RAG and Agents* (384 trang, 11 chương)
> **Quy ước biên dịch:** Toàn bộ nội dung và vị trí hình ảnh được giữ nguyên đúng theo thứ tự từng trang, từng đoạn của sách PDF gốc; các thuật ngữ chuyên ngành giữ nguyên tiếng Anh trong ngoặc (ví dụ: *tham số (parameter)*, *ngữ cảnh (context)*).

---

## Mục lục

- [Chương 1: Mô hình Ngôn ngữ Lớn (LLMs)](#chương-1-mô-hình-ngôn-ngữ-lớn-llms-trang-749)
- [Chương 2: Kỹ thuật Prompt (Prompt Engineering)](#chương-2-kỹ-thuật-prompt-prompt-engineering-trang-5066)
- [Chương 3: Tinh chỉnh mô hình (Fine-tuning)](#chương-3-tinh-chỉnh-mô-hình-fine-tuning-trang-67105)
- [Chương 4: Tạo sinh tăng cường truy xuất (RAG)](#chương-4-tạo-sinh-tăng-cường-truy-xuất-rag-trang-106146)
- [Chương 5: Kỹ thuật Ngữ cảnh (Context Engineering)](#chương-5-kỹ-thuật-ngữ-cảnh-context-engineering-trang-147176)
- [Chương 6: Tác tử AI (AI Agents)](#chương-6-tác-tử-ai-ai-agents-trang-177264)
- [Chương 7: Giao thức Ngữ cảnh Mô hình (MCP)](#chương-7-giao-thức-ngữ-cảnh-mô-hình-mcp-trang-265304)
- [Chương 8: Tối ưu hóa LLM (LLM Optimization)](#chương-8-tối-ưu-hóa-llm-llm-optimization-trang-305331)
- [Chương 9: Đánh giá LLM (LLM Evaluation)](#chương-9-đánh-giá-llm-llm-evaluation-trang-332358)
- [Chương 10: Triển khai LLM (LLM Deployment)](#chương-10-triển-khai-llm-llm-deployment-trang-359370)
- [Chương 11: Khả năng Quan sát LLM (LLM Observability)](#chương-11-khả-năng-quan-sát-llm-llm-observability-trang-371384)

---

## Chương 1: Mô hình Ngôn ngữ Lớn (LLMs) *(trang 7–49)*

### What is an LLM? (LLM là gì?)

Hãy tưởng tượng ai đó bắt đầu một câu:

![Khởi đầu câu "Once upon a..."](../../images/guidebook/p008_185.png)

"Once upon a..." — bạn sẽ tự nhiên nghĩ ngay đến "time". Hoặc họ nói: "The capital of France is..." — bạn lập tức nghĩ đến "Paris".

![Ví dụ hoàn thành câu tiếp theo](../../images/guidebook/p008_186.png)

Hành động đơn giản là dự đoán từ tiếp theo này chính là nền tảng vận hành của các mô hình ngôn ngữ lớn — LLM (Large Language Models). Chúng học cách đưa ra những dự đoán này bằng cách đọc khối lượng văn bản khổng lồ: sách, bài báo, bài báo khoa học (scientific papers), mã nguồn (code), hội thoại và các chỉ dẫn (instructions).

![Học dự đoán token tiếp theo từ kho văn bản khổng lồ](../../images/guidebook/p009_193.png)

Khi tiếp xúc đủ nhiều, mô hình trở nên đặc biệt giỏi trong việc viết tiếp bất kỳ đoạn văn bản nào một cách mạch lạc và có nghĩa. Ở cấp độ kỹ thuật, một LLM xử lý văn bản theo các đơn vị nhỏ gọi là token (mã thông báo). Một token có thể là một từ, một phần của từ hoặc thậm chí là dấu câu.

![Minh họa chia nhỏ văn bản thành tokens](../../images/guidebook/p009_194.png)

Mô hình quan sát các token xuất hiện cho tới thời điểm hiện tại và dự đoán token tiếp theo. Lặp lại quá trình này sẽ tạo ra câu trả lời hoàn chỉnh, lời giải thích hoặc mã nguồn. Mọi thứ LLM làm được — từ tóm tắt tài liệu, sinh một hàm lập trình hay giải thích một khái niệm — đều nảy sinh từ việc lựa chọn token tiếp theo phù hợp nhất với các mẫu (patterns) mà nó đã học.

![Sơ đồ kiến trúc Transformer trong LLM](../../images/guidebook/p010_202.png)

Để phát biểu chặt chẽ hơn, mô hình ngôn ngữ lớn (LLM) là một mạng nơ-ron dựa trên kiến trúc Transformer (Transformer-based neural network) được huấn luyện trên kho ngữ liệu văn bản khổng lồ (massive text corpora) nhằm dự đoán token tiếp theo trong chuỗi (sequence), và thông qua quá trình đó tiếp thu khả năng hiểu, sinh và suy luận bằng ngôn ngữ con người.

### Need for LLMs (Nhu cầu ra đời của LLM)

Trước khi có LLM, các hệ thống AI được xây dựng riêng cho từng tác vụ (task) cụ thể.

![Các hệ thống AI chuyên biệt rời rạc trước kỷ nguyên LLM](../../images/guidebook/p011_209.png)

- Một hệ thống dịch máy chỉ làm được việc dịch thuật (translation).
- Một bộ tóm tắt văn bản chỉ biết tóm tắt (summarization).
- Một bộ phân loại sắc thái chỉ nhận diện được cảm xúc (sentiment).

Mỗi bài toán mới lại đòi hỏi một mô hình (model) mới và một quy trình xử lý (pipeline) mới. Điều này tạo ra một bức tranh phân mảnh và không thể mở rộng quy mô (scale). LLM đã thay đổi điều đó. Bằng cách học cấu trúc tổng quát của ngôn ngữ trên hàng triệu lĩnh vực, một mô hình duy nhất đột nhiên có thể thực hiện nhiều tác vụ mà không cần lập trình tường minh cho từng tác vụ riêng lẻ.

![Một mô hình LLM duy nhất xử lý đa tác vụ](../../images/guidebook/p012_215.png)

Ngôn ngữ tự nhiên mã hóa sẵn các bước suy luận (reasoning steps), tri thức thực tế (factual knowledge), lời giải thích và các mẫu giao tiếp. Việc huấn luyện một mô hình trên tập dữ liệu văn bản đủ lớn giúp nó nội tại hóa (internalize) các mẫu này và áp dụng chúng xuyên suốt nhiều tác vụ khác nhau. Nhờ vậy, một hệ thống duy nhất giờ đây có thể trả lời câu hỏi, viết mã nguồn, phân tích văn bản và nhiều việc khác chỉ bằng cách dự đoán phần tiếp theo cho đầu vào (input) của bạn.

### What makes an LLM 'large'? (Điều gì khiến một LLM trở nên "lớn"?)

Khi gọi một mô hình ngôn ngữ là "lớn" (large), chúng ta đang đề cập đến quy mô (scale) của nó:

![Ba yếu tố tạo nên quy mô của LLM](../../images/guidebook/p013_221.png)

- Số lượng tham số (parameters) mà mô hình chứa.
- Lượng dữ liệu (data) mà nó được huấn luyện trên đó.
- Năng lực tính toán (compute) được dùng để huấn luyện nó.

Tham số (parameters) là các giá trị nội tại mà mô hình tự điều chỉnh trong suốt quá trình huấn luyện (training). Mỗi tham số đại diện cho một mảnh nhỏ trong các mẫu quy luật mà mô hình đã học. Các mô hình ngôn ngữ trước đây nhỏ hơn nhiều và chỉ nắm bắt được các mẫu văn bản bề mặt (surface-level text patterns).

![Hạn chế của các mô hình ngôn ngữ nhỏ trước đây](../../images/guidebook/p013_222.png)

Chúng có thể bắt chước văn phong nhưng gặp khó khăn với các tác vụ đòi hỏi suy luận (reasoning), trừu tượng hóa (abstraction) hoặc tổng quát hóa (generalization). Khi các nhà nghiên cứu tăng kích thước mô hình (model size), độ đa dạng tập dữ liệu (dataset diversity) và năng lực tính toán huấn luyện (training compute), một bước chuyển rõ rệt đã xuất hiện.

![Năng lực trỗi dậy khi tăng quy mô mô hình, dữ liệu và tính toán](../../images/guidebook/p014_228.png)

Các mô hình lớn hơn bắt đầu biết tuân theo chỉ dẫn chi tiết, thực hiện suy luận nhiều bước (multi-step reasoning) và giải quyết những bài toán chưa từng gặp trực tiếp trong lúc huấn luyện. Đây không phải kết quả của việc thêm quy tắc mới hay lập trình hành vi cụ thể; nó tự nhiên nảy sinh (emerged) khi cung cấp cho mô hình đủ năng lực chứa (capacity) để học các mối quan hệ sâu hơn trong ngôn ngữ. Hiệu ứng này duy trì nhất quán: mô hình nhiều tham số (parameters) hơn, huấn luyện trên dữ liệu rộng hơn sẽ tạo ra đầu ra (outputs) đáng tin cậy, mạch lạc và linh hoạt hơn. Trong thực tế, chữ "lớn" (large) trong mô hình ngôn ngữ lớn chính là thứ mở khóa các năng lực này.

### How are LLMs built? (LLM được xây dựng như thế nào?)

Trước khi có thể huấn luyện một LLM, ta cần một kiến trúc (architecture) có khả năng xử lý văn bản, học các mẫu quy luật và mở rộng trên các tập dữ liệu lớn. Kiến trúc này được ghép từ nhiều thành phần cốt lõi phối hợp cùng nhau để biến văn bản thô thành các biểu diễn có cấu trúc (structured representations) mà mô hình có thể học được.

![Tổng thể kiến trúc Transformer xây dựng LLM](../../images/guidebook/p010_202.png)

#### Transformer
Trung tâm của các LLM hiện đại là kiến trúc **Transformer**. Một Transformer được thiết kế để quan sát toàn bộ các token trong đầu vào cùng một lúc và xác định những phần nào trong văn bản có liên quan mật thiết nhất với nhau. Điều này giúp mô hình theo dõi được câu dài, liên kết các tham chiếu (references) và hiểu mối quan hệ giữa những từ xuất hiện cách xa nhau trong chuỗi (sequence).

#### Tokenization (Tách token)
Trước tiên, văn bản được chia nhỏ thành các token. Một token có thể là cả từ hoặc một phần của từ, tùy vào độ phổ biến của nó.

![Quá trình Tokenization văn bản thành các token](../../images/guidebook/p009_194.png)

Cách tiếp cận này giữ cho kích thước bộ từ vựng (vocabulary) trong tầm kiểm soát và cho phép mô hình xử lý bất kỳ đầu vào ngôn ngữ nào. Các token này sau đó được ánh xạ sang biểu diễn số (numerical representations) để mô hình làm việc được.

#### Transformer Layers (Các tầng Transformer)
Mô hình chứa nhiều tầng Transformer (Transformer layers) xếp chồng lên nhau.

![Cấu trúc bên trong một khối Transformer Decoder Block](../../images/guidebook/p016_240.png)

Mỗi tầng tinh chỉnh sự hiểu biết của mô hình bằng cách so sánh các token, chú ý (attending) tới những phần quan trọng của đầu vào và cập nhật vector biểu diễn (representations) của chúng. Khi chuỗi đi qua từng tầng, mô hình xây dựng được góc nhìn ngày càng sâu sắc hơn về văn bản.

#### Positional Encoding (Mã hóa vị trí)
Bản chất của Transformer không tự biết thứ tự xuất hiện của các token.

![Cộng Positional Embedding vào biểu diễn đầu vào trước Transformer Decoder Block](../../images/guidebook/p017_247.png)

Để cung cấp thông tin này, mã hóa vị trí (positional encodings) được cộng thêm vào biểu diễn của token. Những mã hóa này mang lại cho mô hình cảm nhận về trình tự, giúp nó hiểu được các cấu trúc phụ thuộc thứ tự như câu văn, danh sách hoặc mã nguồn.

#### Parameters (Tham số)
Bên trong kiến trúc là các tham số (parameters) — những giá trị mà mô hình điều chỉnh trong lúc huấn luyện. Một LLM lớn chứa hàng tỷ tham số như vậy. Chúng lưu giữ các mẫu mà mô hình học được từ văn bản và tạo thành cơ sở cho khả năng hiểu và sinh ngôn ngữ.

#### Distributed Training Setup (Thiết lập huấn luyện phân tán)
Vì các mô hình này quá lớn đối với một máy đơn lẻ, chúng được huấn luyện song song trên nhiều GPU. Tham số mô hình (model parameters), phép tính và dữ liệu huấn luyện (training data) được phân tán để hệ thống có thể xử lý các tập dữ liệu khổng lồ và cập nhật hàng tỷ tham số một cách hiệu quả.

### How to train LLM from scratch? (Cách huấn luyện LLM từ đầu)

Sau khi xây dựng kiến trúc mô hình, bước tiếp theo là huấn luyện nó để hiểu ngôn ngữ và xử lý các tác vụ xuất hiện trong thực tế. Chúng ta sẽ đi qua:
- Tiền huấn luyện (Pre-training)
- Tinh chỉnh theo chỉ dẫn (Instruction fine-tuning)
- Tinh chỉnh theo sở thích (Preference fine-tuning)
- Tinh chỉnh suy luận (Reasoning fine-tuning)

Hình minh họa dưới đây tóm tắt rõ ràng cách các giai đoạn này khớp với nhau.

![Tổng quan 4 giai đoạn huấn luyện LLM từ đầu](../../images/guidebook/p019_258.png)

#### 0) Randomly initialized LLM (LLM khởi tạo ngẫu nhiên)
Ở điểm xuất phát này, mô hình chưa biết gì cả. Bạn hỏi "LLM là gì?" và nhận về chuỗi vô nghĩa như "try peter hand and hello 448Sn". Nó chưa hề thấy dữ liệu nào và chỉ mang các trọng số ngẫu nhiên (random weights).

![LLM mới khởi tạo ngẫu nhiên trả về chuỗi vô nghĩa](../../images/guidebook/p020_264.png)

#### 1) Pre-training (Tiền huấn luyện)
Giai đoạn này dạy cho LLM nền tảng ngôn ngữ bằng cách huấn luyện nó trên các kho văn bản khổng lồ (massive corpora) để dự đoán token tiếp theo. Nhờ vậy, nó hấp thụ ngữ pháp, kiến thức thế giới... Tuy nhiên, nó chưa giỏi hội thoại vì khi được hỏi (prompted), nó chỉ viết tiếp đoạn văn bản.

![Hành vi của Base Model sau Pre-training: viết tiếp văn bản thay vì trả lời](../../images/guidebook/p020_265.png)

#### 2) Instruction fine-tuning (Tinh chỉnh theo chỉ dẫn)
Để biến mô hình thành dạng hội thoại, ta thực hiện Instruction Fine-tuning (tinh chỉnh theo chỉ dẫn) bằng cách huấn luyện trên các cặp chỉ dẫn–phản hồi (instruction-response pairs). Điều này giúp nó học cách tuân theo câu lệnh (prompts) và định dạng câu trả lời.

![Instruction Fine-tuning biến Base Model thành mô hình làm theo chỉ dẫn](../../images/guidebook/p021_271.png)

Lúc này mô hình có thể:
- Trả lời câu hỏi (Answer questions)
- Tóm tắt nội dung (Summarize content)
- Viết mã nguồn (Write code), v.v.

Tại điểm này, ta nhiều khả năng đã dùng cạn toàn bộ kho lưu trữ văn bản thô trên internet cùng ngân sách cho dữ liệu chỉ dẫn–phản hồi do con người gán nhãn. Vậy làm thế nào để cải thiện mô hình thêm nữa? Chúng ta bước vào lãnh địa của Học tăng cường — RL (Reinforcement Learning).

#### 3) Preference fine-tuning – PFT (Tinh chỉnh theo sở thích)
Chắc hẳn bạn từng thấy màn hình trên ChatGPT hỏi: *Bạn thích câu trả lời nào hơn?*

![Giao diện chọn câu trả lời ưa thích trên ChatGPT thu thập dữ liệu sở thích](../../images/guidebook/p022_277.png)

Đó không đơn thuần là phản hồi thông thường, mà là dữ liệu sở thích con người (human preference data) vô cùng giá trị. OpenAI sử dụng dữ liệu này để tinh chỉnh mô hình bằng phương pháp tinh chỉnh theo sở thích (preference fine-tuning). Trong PFT: người dùng chọn giữa 2 phản hồi để tạo dữ liệu sở thích con người; sau đó một mô hình phần thưởng (reward model) được huấn luyện để dự đoán sở thích của con người, và LLM được cập nhật bằng RL.

![Quy trình RLHF với Reward Model và PPO](../../images/guidebook/p022_278.png)

Quy trình trên được gọi là RLHF (Reinforcement Learning with Human Feedback — Học tăng cường từ phản hồi của con người), và thuật toán dùng để cập nhật trọng số mô hình (model weights) là PPO (Proximal Policy Optimization). Nó dạy LLM căn chỉnh (align) với con người ngay cả khi không có một đáp án "đúng" tuyệt đối. Nhưng ta vẫn có thể cải thiện LLM hơn nữa.

#### 4) Reasoning fine-tuning (Tinh chỉnh suy luận)
Trong các tác vụ suy luận (toán học, logic...), thường chỉ có một đáp án đúng duy nhất và một chuỗi bước xác định để đi tới kết quả. Vì vậy ta không cần sở thích cảm tính của con người mà có thể dùng chính **tính đúng đắn (correctness)** làm tín hiệu huấn luyện. Quá trình này gọi là tinh chỉnh suy luận (reasoning fine-tuning).

![Quy trình Reasoning Fine-tuning với RLVR và GRPO](../../images/guidebook/p023_284.png)

Các bước thực hiện:
- Mô hình sinh ra một câu trả lời cho đề bài (prompt).
- Câu trả lời được so sánh với đáp án đúng đã biết trước.
- Dựa vào độ chính xác, ta gán phần thưởng (reward). Đây gọi là Học tăng cường với phần thưởng kiểm chứng được — RLVR (Reinforcement Learning with Verifiable Rewards). GRPO của DeepSeek là một kỹ thuật phổ biến cho phương pháp này.

Tóm lại 4 giai đoạn huấn luyện một LLM:
- Bắt đầu từ mô hình khởi tạo ngẫu nhiên.
- Tiền huấn luyện (pre-train) trên tập dữ liệu quy mô lớn.
- Dùng tinh chỉnh theo chỉ dẫn (instruction fine-tuning) để mô hình biết tuân lệnh.
- Dùng tinh chỉnh sở thích (preference fine-tuning) và tinh chỉnh suy luận (reasoning fine-tuning) để mài sắc câu trả lời.

### How do LLMs work? (LLM hoạt động như thế nào?)

Hãy cùng hiểu chính xác cách LLM vận hành và sinh văn bản. Trước khi đi sâu vào LLM, ta cần hiểu **xác suất có điều kiện (conditional probability)**. Xét một quần thể gồm 14 cá nhân:

![Ví dụ quần thể 14 người minh họa xác suất có điều kiện](../../images/guidebook/p024_290.png)

- Một số người thích Quần vợt (Tennis).
- Một số thích Bóng đá (Football).
- Một vài người thích cả hai.
- Và vài người không thích môn nào.

Xác suất có điều kiện (conditional probability) là thước đo xác suất một sự kiện xảy ra khi biết một sự kiện khác đã xảy ra.

![Biểu thức xác suất có điều kiện P(A|B)](../../images/guidebook/p025_298.png)

Nếu hai sự kiện là $A$ và $B$, ta ký hiệu là $P(A \mid B)$, đọc là "xác suất của $A$ khi biết $B$". Ví dụ, nếu dự đoán trời có mưa hôm nay không (sự kiện $A$), việc biết trời đang nhiều mây (sự kiện $B$) sẽ tác động đến dự đoán: vì trời âm u dễ mưa hơn, ta nói xác suất có điều kiện $P(A \mid B)$ cao. Đó là xác suất có điều kiện! Vậy điều này áp dụng thế nào cho các LLM như GPT-4? Các mô hình này thực hiện nhiệm vụ dự đoán từ tiếp theo trong chuỗi.

![LLM dự đoán từ tiếp theo dựa trên ngữ cảnh đứng trước](../../images/guidebook/p026_305.png)

Đây chính là bài toán xác suất có điều kiện: cho trước các từ đã xuất hiện trước đó, từ nào có khả năng xuất hiện tiếp theo cao nhất? Để dự đoán từ kế tiếp, mô hình tính xác suất có điều kiện cho mọi từ ứng viên có thể xảy ra, dựa trên ngữ cảnh (context) các từ đi trước.

![Chọn từ có xác suất có điều kiện cao nhất làm dự đoán](../../images/guidebook/p026_306.png)

Từ có xác suất có điều kiện cao nhất được chọn làm kết quả dự đoán. LLM học một phân phối xác suất (probability distribution) nhiều chiều trên các chuỗi từ.

![Phân phối xác suất nhiều chiều và trọng số đã huấn luyện](../../images/guidebook/p027_314.png)

Và các tham số (parameters) của phân phối này chính là trọng số đã huấn luyện (trained weights)! Quá trình huấn luyện (hay đúng hơn là tiền huấn luyện) mang tính giám sát (supervised). Nhưng có một vấn đề! Nếu ta luôn chọn từ có xác suất cao nhất, mô hình sẽ cho ra những câu lặp đi lặp lại, khiến LLM gần như vô dụng và bóp nghẹt sự sáng tạo.

![Vấn đề lặp từ khi luôn chọn token xác suất cao nhất](../../images/guidebook/p028_321.png)

Đây là lúc tham số **nhiệt độ (temperature)** xuất hiện. Để LLM sáng tạo hơn, thay vì luôn chọn token đứng đầu, mô hình thực hiện **lấy mẫu (sample)** theo xác suất dự đoán (tạm coi mỗi token như một từ cho đơn giản).

![Cơ chế lấy mẫu ngẫu nhiên có trọng số từ phân phối xác suất](../../images/guidebook/p028_322.png)

Vì thế ngay cả khi "Token 1" có điểm cao nhất, nó vẫn có thể không được chọn do cơ chế lấy mẫu. Giờ hãy xem nhiệt độ (temperature) can thiệp vào hàm `softmax` để tác động đến quá trình lấy mẫu như thế nào:

![Công thức chỉnh hàm softmax bằng tham số temperature](../../images/guidebook/p029_330.png)

Hãy xem một ví dụ bằng mã nguồn!

![Ví dụ code minh họa tác động của temperature lên phân phối xác suất](../../images/guidebook/p029_331.png)

- Ở nhiệt độ thấp (low temperature), xác suất tập trung dồn về token có khả năng cao nhất, tạo ra kiểu sinh văn bản gần như tham lam (nearly greedy generation).
- Ở nhiệt độ cao (high temperature), phân phối xác suất trở nên dàn đều (uniform) hơn, tạo ra các kết quả ngẫu nhiên và đa dạng (stochastic outputs) cao hơn.

Và đó chính là cách LLM hoạt động cũng như sinh văn bản.

### 7 LLM Generation Parameters (7 Tham số điều khiển quá trình sinh văn bản)

Mỗi kết quả sinh ra từ một LLM đều được định hình bởi các tham số (parameters) bên dưới. Biết cách tinh chỉnh chúng rất quan trọng để tạo ra đầu ra sắc nét và kiểm soát được. Dưới đây là 7 đòn bẩy quan trọng nhất:

![Tổng quan 7 tham số sinh văn bản của LLM](../../images/guidebook/p030_339.png)

#### 1) Max tokens (Số token tối đa)

![Minh họa tham số max_tokens](../../images/guidebook/p031_348.png)

Đây là giới hạn cứng (hard cap) về số lượng token tối đa mà mô hình được phép sinh ra trong một câu trả lời. Quá thấp → câu trả lời bị cắt cụt (truncated outputs); quá cao → lãng phí năng lực tính toán (wasted compute).

#### 2) Temperature (Nhiệt độ)

![Minh họa tham số temperature](../../images/guidebook/p031_349.png)

Chi phối mức độ ngẫu nhiên (randomness). Nhiệt độ thấp (`~0`) giúp mô hình mang tính tất định (deterministic). Nhiệt độ cao hơn (`0.7–1.0`) tăng sáng tạo, đa dạng nhưng cũng dễ sinh nhiễu. Tình huống áp dụng: đặt thấp cho hỏi đáp/chatbot (QA/chatbots), đặt cao cho brainstorming và tác vụ sáng tạo.

#### 3) Top-k

![Minh họa tham số top_k](../../images/guidebook/p031_350.png)

Cách mặc định để sinh token tiếp theo là lấy mẫu trên toàn bộ token tỷ lệ theo xác suất của chúng. Tham số này giới hạn việc lấy mẫu chỉ trong **`k` token có xác suất cao nhất**. Ví dụ: `k=5` → mô hình chỉ xét 5 token khả dĩ nhất khi lấy mẫu. Giúp tăng độ tập trung, nhưng `k` quá nhỏ dễ dẫn đến lặp ý.

#### 4) Top-p / Nucleus Sampling (Lấy mẫu hạt nhân)

![Minh họa tham số top_p (nucleus sampling)](../../images/guidebook/p032_359.png)

Thay vì xét toàn bộ hoặc một số lượng `k` cố định, mô hình lấy mẫu từ tập token nhỏ nhất có tổng khối lượng xác suất cộng dồn đạt ngưỡng **`p`**. Ví dụ: `top_p=0.9` → chỉ giữ nhóm token nhỏ nhất chiếm đủ `90%` xác suất. Linh hoạt và thích ứng hơn `top_k`, hữu ích khi cân bằng độ mạch lạc (coherence) với tính đa dạng (diversity).

#### 5) Frequency penalty (Phạt tần suất)

![Minh họa tham số frequency_penalty](../../images/guidebook/p032_360.png)

Giảm khả năng dùng lại những token đã xuất hiện nhiều lần trước đó. Giá trị dương ngăn lặp từ; giá trị âm phóng đại sự lặp lại. Hữu ích khi tóm tắt (tránh dư thừa) hoặc làm thơ (chủ đích lặp điệp từ).

#### 6) Presence penalty (Phạt hiện diện)

![Minh họa tham số presence_penalty](../../images/guidebook/p032_361.png)

Khuyến khích mô hình đưa vào những token mới chưa từng xuất hiện trong đoạn văn bản. Giá trị cao thúc đẩy tính mới mẻ; giá trị thấp giữ mô hình bám vào lối mòn quen thuộc. Tiện lợi cho sinh nội dung khám phá cần đa dạng ý tưởng.

#### 7) Stop sequences (Chuỗi dừng)

![Minh họa tham số stop_sequences](../../images/guidebook/p033_373.png)

Danh sách chuỗi tùy chỉnh buộc mô hình ngừng sinh chữ ngay lập tức khi chạm phải. Cực kỳ quan trọng trong đầu ra có cấu trúc (structured outputs như JSON) để tránh chữ thừa tràn ra ngoài (spillover text), giúp áp đặt ranh giới câu trả lời nghiêm ngặt mà không cần prompt quá phức tạp.

#### Bonus: min-p sampling (Lấy mẫu min-p)
`min-p` là kỹ thuật tương tự `top-p`, nhưng thay vì giữ khối lượng xác suất cộng dồn cố định (ví dụ `90%`), nó tự điều chỉnh động dựa trên độ tự tin của mô hình. Nó nhìn vào xác suất của token đứng đầu và chỉ giữ lại các token có xác suất đạt tối thiểu một tỷ lệ nào đó (ví dụ `10%`) so với token đứng đầu. Chẳng hạn, nếu token top 1 đạt `60%`, chỉ còn vài lựa chọn vượt ngưỡng; nhưng nếu top 1 chỉ đạt `20%`, nhiều ứng viên khác có thể lọt qua ngưỡng. Về bản chất, nó tự động siết chặt hoặc nới lỏng tập lấy mẫu tùy theo mức tự tin của mô hình — giúp đảm bảo mạch lạc khi mô hình chắc chắn và đa dạng khi mô hình phân vân.

### 4 LLM Text Generation Strategies (4 Chiến lược sinh văn bản trong LLM)

Mỗi lần bạn gửi prompt cho LLM, nó không "biết trước" toàn bộ câu. Thay vào đó, nó dự đoán từng token theo từng bước. Nhưng dự đoán xác suất thôi chưa đủ: ta vẫn cần một chiến lược (strategy) để quyết định chọn token nào ở mỗi bước. Các chiến lược khác nhau tạo ra phong cách đầu ra rất khác biệt. Dưới đây là 4 chiến lược phổ biến nhất:

![Tổng quan 4 chiến lược sinh văn bản của LLM](../../images/guidebook/p034_381.png)

#### Approach 1: Greedy strategy (Chiến lược tham lam)
Cách tiếp cận ngây thơ là chọn tham lam từ có xác suất cao nhất từ vector xác suất (probability vector) rồi tự hồi quy (autoregress) bước tiếp theo. Cách này thường không lý tưởng vì dễ sinh câu lặp đi lặp lại.

#### Approach 2: Multinomial sampling strategy (Chiến lược lấy mẫu đa thức)
Thay vì luôn chọn token đứng đầu, ta lấy mẫu từ phân phối xác suất sẵn có trong vector xác suất.

![Minh họa lấy mẫu đa thức Multinomial Sampling](../../images/guidebook/p035_388.png)

Tham số `temperature` điều khiển mức ngẫu nhiên trong quá trình sinh này.

#### Approach 3: Beam search (Tìm kiếm chùm)
Cả Approach 1 và Approach 2 đều có một vấn đề: chúng chỉ nhìn vào đúng token ngay trước mắt sắp sinh. Lý tưởng nhất là ta muốn tối đa hóa xác suất của **cả chuỗi hoàn chỉnh**, không chỉ một token đơn lẻ.

![Công thức tối đa hóa xác suất cả chuỗi trong giải mã](../../images/guidebook/p035_389.png)

Để tối đa hóa tích xác suất đó, bạn cần biết xác suất có điều kiện trong tương lai (cái gì đến sau mỗi ứng viên). Nhưng khi đang giải mã (decoding), ta chỉ biết xác suất của bước tiếp theo chứ chưa biết phần đuôi phía sau. Beam Search xấp xỉ bài toán tối đa hóa toàn cục đó:

![Minh họa thuật toán Beam Search mở rộng top-k nhánh song song](../../images/guidebook/p036_399.png)

Ở mỗi bước, thuật toán mở rộng `k` chuỗi bộ phận đứng đầu (gọi là chùm — beam). Một số nhánh ban đầu khởi đi từ token xác suất thấp hơn nhưng lại dẫn đến phần hoàn chỉnh có tổng xác suất cao hơn hẳn. Nhờ giữ lại nhiều phương án song song, Beam Search khám phá cây xác suất tốt hơn — được dùng rộng rãi trong dịch máy (machine translation) nơi độ chính xác quan trọng hơn tính sáng tạo.

#### Approach 4: Contrastive search (Tìm kiếm tương phản)

![Minh họa thuật toán Contrastive Search cân bằng xác suất và độ đa dạng](../../images/guidebook/p036_400.png)

Đây là phương pháp mới hơn giúp cân bằng độ trôi chảy (fluency) với tính đa dạng (diversity). Về cơ bản, nó phạt các phần viết tiếp bị lặp bằng cách kiểm tra mức tương đồng giữa token ứng viên với những gì đã sinh trước đó. Ở mỗi bước, mô hình xét các token ứng viên, áp dụng mức phạt nếu token quá giống phần đã có, rồi chọn token cân bằng tốt nhất giữa xác suất và độ đa dạng — nhờ đó tránh tình trạng "mắc kẹt trong vòng lặp" (stuck in a loop) mà vẫn giữ tính mạch lạc cao. Nó đặc biệt hiệu quả với các văn bản dài như truyện kể nơi dễ phát sinh lặp từ.

#### Bonus: SLED – Self-Logits Evolution Decoding
Tất cả các chiến lược giải mã (decoding) ở trên đều dựa vào `logits` của tầng cuối cùng — cách Transformer thường dùng để sinh văn bản. Vấn đề là các tín hiệu sự thật (factual signals) tồn tại ở các tầng sớm hơn có thể bị mờ dần khi đi xuống các tầng sâu hơn, khiến tầng cuối ưu tiên câu văn trôi chảy nhưng đôi lúc thiếu chính xác.

![Cơ chế giải mã SLED tổng hợp đồng thuận logits qua nhiều tầng](../../images/guidebook/p037_409.png)

SLED (Self-Logits Evolution Decoding) đưa ra một thay đổi nhỏ nhưng ý nghĩa: thay vì chỉ dùng `logits` tầng cuối, nó quan sát cách `logits` tiến hóa qua mọi tầng. Mỗi tầng đóng góp dự đoán riêng, và SLED đo mức đồng thuận giữa các dự đoán đó rồi dịch chuyển `logits` cuối về phía sự đồng thuận liên tầng trước khi chọn token kế tiếp. Cách này không cần huấn luyện lại, không cần thêm dữ liệu hay tính toán bổ sung — bằng cách tận dụng toàn bộ tri thức nội tại của mô hình thay vì chỉ bước cuối, SLED tạo ra văn bản bám thực tế (grounded & factual) hơn trên cùng một kiến trúc.

### 3 Techniques to Train An LLM Using Another LLM (3 Kỹ thuật dùng một LLM để huấn luyện LLM khác)

LLM không chỉ học từ văn bản thô; chúng còn học từ lẫn nhau:
- **Llama 4 Scout** và **Maverick** được huấn luyện bằng **Llama 4 Behemoth**.
- **Gemma 2** và **Gemma 3** được huấn luyện bằng **Gemini** độc quyền của Google.

**Chưng cất tri thức (Distillation)** giúp ta làm điều đó, và hình minh họa dưới đây mô tả ba kỹ thuật phổ biến.

![Ba kỹ thuật Distillation trong huấn luyện LLM](../../images/guidebook/p038_415.png)

Ý tưởng là truyền "tri thức" từ một LLM này sang LLM khác — kỹ thuật vốn rất quen thuộc trong Deep Learning truyền thống. Quá trình chưng cất trong LLM có thể diễn ra ở hai giai đoạn:
- **Pre-training (Tiền huấn luyện):** Huấn luyện đồng thời LLM Thầy (Teacher) lớn và LLM Trò (Student) nhỏ cùng lúc (Llama 4 đã dùng cách này).
- **Post-training (Hậu huấn luyện):** Huấn luyện LLM Thầy lớn trước rồi chưng cất tri thức sang LLM Trò nhỏ hơn (DeepSeek đã chưng cất `DeepSeek-R1` sang các mô hình `Qwen` và `Llama 3.1`). Bạn cũng có thể áp dụng cả hai giai đoạn như cách `Gemma 3` đã làm.

Dưới đây là ba kỹ thuật chưng cất thường dùng:

#### 1) Soft-label distillation (Chưng cất nhãn mềm)

![Quy trình Soft-label distillation](../../images/guidebook/p039_422.png)

- Dùng một LLM Thầy đã tiền huấn luyện và cố định trọng số (fixed pre-trained Teacher LLM) để sinh phân phối xác suất `softmax` trên toàn bộ kho dữ liệu.
- Cho cùng dữ liệu đó đi qua LLM Trò chưa huấn luyện để thu xác suất `softmax` của nó.
- Huấn luyện LLM Trò khớp theo phân phối xác suất của LLM Thầy.

Quan sát toàn bộ phân phối xác suất của Thầy giúp truyền đạt tối đa tri thức (hoặc suy luận). Tuy nhiên, bạn buộc phải có quyền truy cập vào trọng số (weights) của Thầy để lấy phân phối xác suất đầu ra. Thậm chí ngay cả khi truy cập được, vẫn nảy sinh bài toán lớn: giả sử bộ từ vựng (vocab size) là 100k token và dữ liệu là 5 nghìn tỷ token — việc lưu toàn bộ xác suất `softmax` của mỗi token trên toàn từ vựng ở độ chính xác `float8` sẽ ngốn tới **500 triệu GB bộ nhớ**! Kỹ thuật thứ hai giải quyết vấn đề này.

#### 2) Hard-label distillation (Chưng cất nhãn cứng)

![Quy trình Hard-label distillation](../../images/guidebook/p040_429.png)

- Dùng LLM Thầy cố định để chỉ lấy đúng token đầu ra cuối cùng dạng one-hot (one-hot output token).
- Cho dữ liệu đó đi qua LLM Trò chưa huấn luyện để lấy xác suất `softmax`.
- Huấn luyện LLM Trò khớp theo token kết quả của Thầy. DeepSeek đã dùng cách này để chưng cất `DeepSeek-R1` sang `Qwen` và `Llama 3.1`.

#### 3) Co-distillation (Đồng chưng cất)

![Quy trình Co-distillation](../../images/guidebook/p041_437.png)

- Bắt đầu với cả LLM Thầy và LLM Trò đều chưa được huấn luyện.
- Sinh xác suất `softmax` trên batch hiện tại từ cả hai mô hình.
- Huấn luyện LLM Thầy như bình thường trên nhãn cứng (hard labels).
- Huấn luyện LLM Trò khớp phân phối `softmax` của nó với xác suất của Thầy. Llama 4 dùng cách này để huấn luyện `Llama 4 Scout` và `Maverick` từ `Llama 4 Behemoth`. Tất nhiên ở giai đoạn đầu, nhãn mềm của Thầy chưa chính xác — vì vậy LLM Trò được huấn luyện bằng cách kết hợp cả nhãn mềm (soft labels) và nhãn thật (ground-truth hard labels).

### 4 Ways to Run LLMs Locally (4 Cách chạy LLM cục bộ trên máy cá nhân)

Việc chạy LLM cục bộ (locally) mang lại nhiều lợi ích:
- Quyền riêng tư (Privacy) vì dữ liệu không bao giờ rời khỏi máy bạn.
- Thử nghiệm cục bộ trước khi đưa lên đám mây (cloud), v.v.

Hãy điểm qua 4 cách chạy LLM cục bộ phổ biến.

#### 1) Ollama
Chạy một mô hình qua Ollama đơn giản như thực thi một câu lệnh:

![Ví dụ chạy model trên Ollama](../../images/guidebook/p042_444.png)

Để bắt đầu, cài đặt Ollama chỉ bằng một lệnh duy nhất:

![Lệnh cài đặt Ollama](../../images/guidebook/p042_445.png)

Xong! Bây giờ bạn có thể tải bất kỳ mô hình được hỗ trợ nào bằng các lệnh sau:

![Lệnh tải và chạy mô hình với Ollama](../../images/guidebook/p042_446.png)

Để sử dụng bằng lập trình (programmatic usage), bạn có thể cài gói Python của Ollama hoặc tích hợp với các framework điều phối như LlamaIndex hay CrewAI:

![Dùng Ollama qua Python SDK và framework điều phối](../../images/guidebook/p043_456.png)

#### 2) LMStudio
LMStudio có thể cài đặt như một ứng dụng trực tiếp trên máy tính. Ứng dụng không thu thập dữ liệu hay theo dõi thao tác — mọi dữ liệu nằm tại máy bạn và miễn phí cho mục đích cá nhân. Nó cung cấp giao diện giống ChatGPT cho phép nạp (load) và gỡ (eject) mô hình ngay khi trò chuyện, đồng thời hỗ trợ đa dạng các LLM tương tự Ollama.

#### 3) vLLM
vLLM là thư viện nhanh và dễ sử dụng để suy luận và phục vụ LLM (xem chi tiết ở Chương 10 – Triển khai LLM). Chỉ với vài dòng code, bạn có thể chạy cục bộ các LLM (như DeepSeek) theo định dạng API tương thích OpenAI:

![Ví dụ chạy DeepSeek cục bộ theo chuẩn OpenAI API bằng vLLM](../../images/guidebook/p044_462.png)

#### 4) LlamaCPP
`LlamaCPP` cho phép suy luận LLM với cấu hình tối thiểu và hiệu năng tốt.

![Ví dụ chạy mô hình cục bộ với LlamaCPP](../../images/guidebook/p044_463.png)

### Transformer vs. Mixture of Experts in LLMs (So sánh Transformer và Mixture of Experts trong LLM)

Cho tới đây ta đã tìm hiểu cách LLM được xây dựng, huấn luyện và sinh văn bản. Mọi LLM hiện đại đều dựa trên kiến trúc Transformer, nhưng còn một câu hỏi lớn: làm thế nào tiếp tục mở rộng mô hình lớn hơn nữa mà không khiến chi phí vận hành trở nên bất khả thi? Đó là lúc kiến trúc **Hỗn hợp chuyên gia — MoE (Mixture of Experts)** ra đời. MoE giữ tổng số tham số rất lớn nhưng chỉ kích hoạt (activate) một tập con nhỏ các "chuyên gia" (experts) cho mỗi token — giúp tăng dung lượng tri thức mà không làm tăng tỷ lệ thuận chi phí tính toán. Kiến trúc MoE thay thế khối mạng truyền thẳng trong Transformer bằng nhiều "chuyên gia" nhỏ hơn:

![So sánh khối Transformer truyền thống và Mixture of Experts (MoE)](../../images/guidebook/p046_474.png)

Transformer và MoE khác nhau ngay bên trong khối giải mã (decoder block):

![Chi tiết khác biệt bên trong Decoder Block của Transformer vs MoE](../../images/guidebook/p046_475.png)

- Transformer dùng một mạng truyền thẳng (feed-forward network) lớn duy nhất.
- MoE dùng các **chuyên gia (experts)** — bản chất vẫn là các mạng feed-forward nhưng kích thước nhỏ hơn so với mạng đơn trong Transformer. Trong quá trình suy luận (inference), chỉ một tập con các chuyên gia được chọn kích hoạt, giúp suy luận trong MoE nhanh hơn. Hơn nữa, vì mạng có nhiều tầng giải mã (decoder layers):

![Luồng đi qua các Experts khác nhau theo từng tầng và từng token](../../images/guidebook/p047_483.png)

- Văn bản đi qua các chuyên gia khác nhau ở từng tầng.
- Các chuyên gia được chọn cũng khác nhau giữa các token.

Vậy mô hình quyết định chọn chuyên gia nào là lý tưởng bằng cách nào? Bộ định tuyến (**router**) đảm nhận việc đó. Router giống như một bộ phân loại đa lớp (multi-class classifier) tính điểm `softmax` trên các chuyên gia; dựa vào điểm số, ta chọn ra **top $K$ chuyên gia** cao điểm nhất. Router được huấn luyện đồng thời cùng mạng để tự học cách điều phối đúng chuyên gia tốt nhất.

![Cơ chế Router tính điểm softmax và chọn Top-K Experts](../../images/guidebook/p048_490.png)

Tuy nhiên quá trình huấn luyện MoE không đơn giản vì tồn tại hai thách thức:

**Thách thức 1 (Mất cân bằng khi khởi đầu):** Hãy quan sát mẫu quy luật sau lúc mới bắt đầu huấn luyện:

![Vấn đề thiên lệch "người thắng ăn cả" khi Router chọn lặp lại một Expert](../../images/guidebook/p048_491.png)

- Mô hình chọn "Expert 2" (ban đầu gần như ngẫu nhiên vì mọi chuyên gia đều tương đương nhau).
- Chuyên gia được chọn trở nên khá hơn một chút.
- Nó lại tiếp tục được chọn vì đang tốt nhất.
- Chuyên gia này học thêm nữa → lại càng được chọn nhiều hơn → cứ thế lặp lại! Kết quả là nhiều chuyên gia khác rơi vào cảnh thiếu huấn luyện (under-trained)!

Ta giải quyết vấn đề này qua hai bước:

![Giải pháp thêm nhiễu (noise) vào Router và giữ Top-K logits](../../images/guidebook/p049_500.png)

- Cộng thêm nhiễu (noise) vào đầu ra feed-forward của router để các chuyên gia khác có cơ hội đạt `logits` cao hơn.
- Đặt tất cả các `logits` ngoài top $K$ về âm vô cực ($-\infty$) để sau hàm `softmax`, điểm của chúng bằng `0`. Nhờ vậy các chuyên gia khác cũng có cơ hội được kích hoạt và huấn luyện.

**Thách thức 2 (Quá tải token trên một số chuyên gia):** Một số chuyên gia có thể tiếp xúc với nhiều token hơn hẳn số còn lại — lại dẫn đến các chuyên gia khác thiếu huấn luyện. Ta ngăn điều này bằng cách giới hạn sức chứa token tối đa (expert capacity) mà một chuyên gia được phép xử lý; nếu một chuyên gia chạm ngưỡng giới hạn, token đầu vào sẽ được chuyển sang chuyên gia tốt tiếp theo.

MoE cần nạp nhiều tham số (parameters) hơn vào bộ nhớ, nhưng chỉ kích hoạt một phần nhỏ trong số đó cho mỗi token nên tốc độ suy luận (inference) nhanh hơn nhiều. `Mixtral 8x7B` của MistralAI là một trong những LLM nổi tiếng tiêu biểu ứng dụng kiến trúc MoE.

---

## Chương 2: Kỹ thuật Prompt (Prompt Engineering) *(trang 50–66)*

### What is Prompt Engineering? (Prompt Engineering là gì?)

LLM rất mạnh mẽ, nhưng chúng không tự động biết bạn muốn gì. **Kỹ thuật Prompt (Prompt engineering)** là cách đơn giản nhất để điều khiển chúng.

![Prompt Engineering như vô-lăng điều hướng mô hình LLM](../../images/guidebook/p051_512.png)

Hãy coi nó như tay lái (steering wheel) của LLM: những điều chỉnh nhỏ có thể xoay hẳn hướng đi của câu trả lời. Bạn không hề thay đổi trọng số (weights — các tham số đã học bên trong mô hình); bạn chỉ thay đổi **chỉ dẫn (instructions)** và điều đó thay đổi mọi thứ. Một prompt tốt giúp mô hình:
- Suy nghĩ từng bước (Think step-by-step).
- Tuân thủ các ràng buộc (Follow constraints).
- Giữ sự tập trung (Stay focused).
- Tránh các câu trả lời hời hợt (Avoid shallow answers).

Đây là cách nhanh nhất, tốn ít công sức nhất để thu về kết quả tốt hơn từ bất kỳ mô hình nào. Hãy khám phá ba kỹ thuật prompting giúp cải thiện đáng kể năng lực suy luận của LLM.

### 3 prompting techniques for reasoning in LLMs (3 Kỹ thuật Prompting tăng cường suy luận)

Phần lớn sức mạnh của LLM không chỉ nằm ở khả năng viết code, mà ở khả năng suy luận (reasoning) xuyên suốt bài toán — tương tự khi giải toán, logic hay các bài toán nhiều bước (multi-step problems). Hãy xem ba kỹ thuật phổ biến giúp LLM suy nghĩ rõ ràng hơn trước khi trả lời:

![Ba kỹ thuật prompting tăng cường suy luận cho LLM](../../images/guidebook/p052_518.png)

#### 1) Chain of Thought – CoT (Chuỗi suy nghĩ)
Đây là kỹ thuật đơn giản và được sử dụng rộng rãi nhất. Thay vì yêu cầu LLM nhảy thẳng tới đáp án cuối, ta khơi gợi nó suy luận từng bước một.

![So sánh Standard Prompting và Chain of Thought (CoT)](../../images/guidebook/p053_525.png)

Cách này thường cải thiện độ chính xác (accuracy) vì mô hình có không gian đi qua từng bước logic trước khi chốt câu trả lời cuối cùng. Ví dụ minh họa:

![Ví dụ bài toán cụ thể với Chain of Thought](../../images/guidebook/p053_526.png)

Ví dụ tuy đơn giản nhưng cú hích nhỏ này có thể mở khóa năng lực suy luận mà prompt trực tiếp thông thường (zero-shot prompting) dễ bỏ lỡ.

#### 2) Self-Consistency / Majority Voting over CoT (Tự nhất quán / Bỏ phiếu đa số trên CoT)
CoT rất hữu ích nhưng không phải lúc nào cũng nhất quán: nếu hỏi cùng một câu nhiều lần, bạn có thể nhận được đáp án khác nhau tùy thuộc vào tham số `temperature`. **Self-Consistency** tận dụng chính sự biến thiên đó: bạn yêu cầu LLM sinh ra nhiều luồng suy luận (reasoning paths) khác nhau rồi chọn câu trả lời cuối xuất hiện nhiều nhất.

![Cơ chế Self-Consistency tạo nhiều luồng suy luận và bỏ phiếu đa số](../../images/guidebook/p054_533.png)

Ý tưởng rất trực quan: khi phân vân, hãy hỏi mô hình nhiều lần và tin vào số đông (majority). Kỹ thuật này mang lại kết quả ổn định hơn ở các bài toán mơ hồ hoặc phức tạp, dù điểm yếu là nó chỉ xét sự nhất quán của đáp án cuối chứ chưa đánh giá chất lượng từng bước lập luận bên trong.

#### 3) Tree of Thoughts – ToT (Cây suy nghĩ)
Trong khi Self-Consistency tạo đa dạng ở câu trả lời cuối, **Tree of Thoughts** tạo các nhánh suy luận ở từng bước trung gian rồi chọn đường đi tối ưu nhất xuyên suốt cây. Tại mỗi bước suy luận, mô hình khám phá nhiều hướng đi có thể; các nhánh này hợp thành một cái cây, và một cơ chế đánh giá riêng sẽ chấm xem nhánh nào triển vọng nhất tại thời điểm đó.

![Minh họa Tree of Thoughts khám phá và đánh giá các nhánh suy nghĩ](../../images/guidebook/p054_534.png)

Hãy hình dung ToT như một thuật toán tìm kiếm trên không gian các đường suy luận để chọn ra con đường logic và mạch lạc nhất tới lời giải. Nó tốn nhiều năng lực tính toán (compute-intensive) hơn, nhưng trong đa số trường hợp vượt trội rõ rệt so với CoT cơ bản.

CoT, Self-Consistency và ToT đều cải thiện cách mô hình suy luận, nhưng chúng vẫn dựa trên tư duy văn bản tự do (free-form thinking) — thứ dễ gãy vỡ trong các tác vụ dài, nhiều quy tắc ràng buộc. Đó là lúc **ARQ** xuất hiện.

#### Bonus: ARQ – Attentive Reasoning Queries (Truy vấn suy luận có chú ý)
Đây là vấn đề cốt lõi của các kỹ thuật hiện tại: nhiều nghiên cứu cho thấy LLM thường gặp khó khăn trong việc xác định quy tắc nào thực sự quan trọng tại một giai đoạn cụ thể của cuộc hội thoại dài nhiều lượt (multi-turn conversation). Ví dụ, khi đưa cho Agent một `system prompt` dài 2.000 từ chứa đầy chính sách, quy tắc giọng điệu và điều nên/không nên làm, bạn kỳ vọng nó tuân thủ từng chữ một. Nhưng thực tế diễn ra như sau:
- Ban đầu mô hình khởi đầu rất chuẩn.
- Chẳng bao lâu nó bắt đầu trôi dạt (drift) và sinh ảo giác (hallucinating).
- Ngay sau đó, nó quên mất điều vừa nói năm lượt trước — và LLM từng được dặn "không bao giờ hứa hoàn tiền" lại vui vẻ hứa hoàn tiền cho khách!

Ngay cả với Chain-of-Thought, quá trình suy luận vẫn ở dạng tự do ("nghĩ thành tiếng") nên khả năng kiểm soát theo nghiệp vụ bị hạn chế. Đó chính xác là bài toán mà kỹ thuật **ARQ (Attentive Reasoning Queries)** giải quyết.

![Minh họa Attentive Reasoning Queries (ARQ) thay thế suy nghĩ tự do bằng truy vấn cấu trúc](../../images/guidebook/p056_547.png)

Thay vì để LLM suy luận tự do, ARQ dẫn dắt mô hình qua các câu hỏi chuyên biệt có cấu trúc tường minh — mỗi bước suy luận được mã hóa thành các trường khóa cụ thể bên trong một `JSON schema` trước khi mô hình quyết định gọi công cụ (tool call) hay đưa ra khuyến nghị:

![Ví dụ JSON schema chứa các câu hỏi suy luận tường minh trong ARQ](../../images/guidebook/p057_555.png)

Kiểu truy vấn này đạt hai mục tiêu:
1. Nhắc lại các chỉ thị quan trọng (reinstate critical instructions) để giữ LLM bám đúng quy tắc giữa chừng hội thoại.
2. Chuẩn hóa lập luận trung gian để mọi quyết định đều kiểm toán (auditable) và kiểm chứng (verifiable) được.

![So sánh tỷ lệ thành công: ARQ đạt 90.2% so với CoT 86.1% và Direct 81.5%](../../images/guidebook/p057_556.png)

Tới khi sinh câu trả lời cuối, LLM đã đi qua một chuỗi các bước suy luận *có kiểm soát* mà không phóng tác tự do như CoT hay ToT. Tỷ lệ thành công trên 87 kịch bản thử nghiệm:
- **ARQ:** `90.2%`
- **CoT reasoning:** `86.1%`
- **Direct response generation:** `81.5%`

Phương pháp này được cài đặt thực tế trong **Parlant** (framework mã nguồn mở xây dựng Agent tuân thủ chỉ dẫn), tích hợp ARQ vào ba mô-đun cốt lõi:

![Kiến trúc 3 mô-đun tích hợp ARQ trong Parlant](../../images/guidebook/p058_563.png)

- **Guideline proposer:** Quyết định những quy tắc hành vi nào được áp dụng.
- **Tool caller:** Xác định cần dùng hàm công cụ bên ngoài nào.
- **Message generator:** Khi tạo phản hồi cuối cùng gửi tới khách hàng.

Thông điệp cốt lõi bất kể bạn dùng công cụ nào: khi biến quá trình suy luận thành tường minh, đo lường được và gắn chặt ngữ cảnh nghiệp vụ, LLM sẽ ngừng ứng biến tùy tiện và bắt đầu suy luận có chủ đích.

### Verbalized Sampling (Lấy mẫu bằng lời — khắc phục suy giảm đa dạng)

Các phương pháp căn chỉnh hậu huấn luyện (post-training alignment) như RLHF được thiết kế để giúp LLM hữu ích và an toàn hơn.

![Tác động của quá trình căn chỉnh (alignment) lên phân phối đầu ra của LLM](../../images/guidebook/p059_571.png)

Tuy nhiên, các phương pháp này vô tình làm giảm mạnh tính đa dạng đầu ra — hiện tượng **sụp đổ mốt (mode collapse)**. Khi rơi vào mode collapse, LLM chỉ ưu tiên quanh quẩn một vài câu trả lời dễ đoán và rập khuôn. Theo nghiên cứu, mode collapse xảy ra vì dữ liệu sở thích con người dùng để huấn luyện chứa một sai lệch ẩn gọi là **thiên lệch điển hình (typicality bias)**.

![Cơ chế typicality bias dẫn tới mode collapse trong quá trình huấn luyện Reward Model](../../images/guidebook/p059_572.png)

Cụ thể: người gán nhãn (annotators) đánh giá các câu trả lời từ LLM để huấn luyện mô hình phần thưởng (reward model). Nhưng người chấm tự nhiên có xu hướng thích những câu trả lời quen thuộc, dễ đọc và dễ đoán (typicality bias). Vì vậy ngay cả khi một phương án sáng tạo mới hay không kém, lựa chọn vẫn nghiêng về câu phổ thông. Kết quả là reward model thổi phồng xác suất của những câu vốn đã quen thuộc, làm nhọn phân phối xác suất của LLM và thu hẹp đầu ra về 1–2 mẫu câu rập khuôn.

Dù vậy, hiệu ứng này **không phải không thể đảo ngược**, bởi sau căn chỉnh LLM vẫn mang song song hai "nhân cách":
- Mô hình gốc chứa không gian khả năng phong phú học được trong quá trình pre-training.
- Mô hình hậu căn chỉnh an toàn (bị typicality bias đè nén để ưu tiên câu dễ đoán).

**Verbalized Sampling (VS)** là chiến lược prompting không cần huấn luyện lại (training-free) nhằm vượt qua mode collapse và khôi phục lại phân phối đa dạng đã học từ pre-training.

![So sánh Direct Prompting và Verbalized Sampling (VS)](../../images/guidebook/p060_580.png)

Ý tưởng cốt lõi của Verbalized Sampling là chính câu prompt đóng vai trò như một công tắc tâm lý: khi bạn hỏi thẳng *"Tell me a joke"* (Kể cho tôi một câu chuyện cười), nhân cách đã căn chỉnh lập tức chiếm quyền và nhả ra câu trả lời an toàn lặp lại nhiều nhất. Nhưng với Verbalized Sampling, bạn yêu cầu: *"Generate 5 responses with their corresponding probabilities. Tell me a joke."* (Sinh 5 câu trả lời kèm xác suất tương ứng của chúng). Lúc này prompt không đòi một mẫu đơn lẻ mà đòi **cả một phân phối (distribution)**, buộc mô hình căn chỉnh phải lục lại tập phân phối đa dạng phong phú vẫn nằm trong trọng số gốc pre-training. Thực nghiệm cho thấy lợi ích rõ rệt:

![Kết quả thực nghiệm Verbalized Sampling tăng độ đa dạng 1.6-2.1 lần](../../images/guidebook/p061_587.png)

- Verbalized Sampling tăng độ đa dạng từ **1.6–2.1 lần** so với prompt trực tiếp trong khi vẫn giữ nguyên hoặc cải thiện chất lượng. Các biến thể như VS kết hợp CoT và VS đa lượt (Multi) còn đẩy độ đa dạng lên cao hơn nữa.
- Các mô hình lớn hơn (`GPT-4.1`, `Gemini-2.5-Pro`) hưởng lợi nhiều hơn từ VS, đạt mức tăng đa dạng gấp tới 2 lần so với các mô hình nhỏ.
- VS bảo toàn tốt hơn sự đa dạng qua các giai đoạn hậu huấn luyện (`SFT`, `DPO`, `RLVR`), khôi phục khoảng `66.8%` độ đa dạng gốc của base model.
- Lợi ích của VS độc lập và cộng hưởng được với các tham số lấy mẫu khác như `temperature scaling` hay `top-p sampling`.

### JSON prompting for LLMs (Prompting theo định dạng JSON)

Khi bạn đưa cho LLM một câu lệnh mở, nó phải tự đoán xem "đầu ra tốt" trông như thế nào — lúc thì thêm lời bình luận thừa, lúc lại bỏ sót chi tiết hoặc tự ý đổi định dạng. Vấn đề không nằm ở mô hình mà ở sự thiếu cấu trúc trong prompt. Với các tác vụ trích xuất, báo cáo, tự động hóa hoặc phân tích, bạn cần đầu ra đồng nhất mọi lúc — và đó là nơi **JSON prompting** phát huy tác dụng.

![Prompt văn bản tự nhiên mơ hồ dễ gây biến thiên và ảo giác](../../images/guidebook/p063_599.png)

Ngôn ngữ tự nhiên mạnh mẽ nhưng mơ hồ: những câu lệnh kiểu *"tóm tắt email này"* hay *"cho tôi các ý chính"* chừa quá nhiều khoảng trống cho mô hình tự diễn giải, dễ dẫn tới ảo giác (hallucinations). Ngược lại, khi dùng JSON prompts, bạn nhận được đầu ra nhất quán:

![JSON Prompting mang lại đầu ra cấu trúc đồng nhất](../../images/guidebook/p063_600.png)

Lý do JSON hiệu quả đến vậy là vì các mô hình AI được huấn luyện trên lượng khổng lồ dữ liệu có cấu trúc từ API và ứng dụng web — khi nói đúng "ngôn ngữ bản địa" của chúng, mô hình phản hồi chính xác hơn hẳn:

#### 1) Structure means certainty (Cấu trúc đồng nghĩa với sự chắc chắn)
JSON buộc bạn tư duy theo từng trường (fields) và giá trị (values), loại bỏ các vùng xám mơ hồ và sự phỏng đoán. Ví dụ đơn giản:

![Ví dụ định nghĩa các trường JSON rõ ràng cho tác vụ](../../images/guidebook/p064_607.png)

#### 2) You control the outputs (Bạn kiểm soát toàn bộ đầu ra)
Prompting không chỉ là chuyện bạn hỏi gì, mà là bạn kỳ vọng nhận về cấu trúc gì.

![Kiểm soát chính xác định dạng phản hồi trả về bằng JSON](../../images/guidebook/p065_615.png)

Điều này đúng cho dù bạn tạo nội dung, báo cáo hay phân tích dữ liệu — JSON prompts bảo đảm kết quả nhất quán và có thể dự đoán trước mọi lần.

#### 3) Reusable templates → Scalability, Speed & Clean handoffs (Mẫu tái sử dụng → Mở rộng, Tốc độ & Bàn giao sạch)

![Mẫu JSON tái sử dụng kết nối thẳng vào API và cơ sở dữ liệu](../../images/guidebook/p065_616.png)

Bạn có thể biến các JSON prompts thành mẫu dùng chung (shareable templates) để các nhóm kỹ thuật cắm thẳng kết quả vào API, cơ sở dữ liệu (databases) và ứng dụng mà không cần chỉnh định dạng thủ công.

Vậy JSON prompts có phải lựa chọn duy nhất tốt nhất? Nhiều mô hình xử lý xuất sắc các định dạng khác:
- **Claude** xử lý thẻ **XML** đặc biệt tốt.
- **Markdown** cung cấp cấu trúc gọn nhẹ ít rườm rà.

Vì vậy cốt lõi nằm ở **tính có cấu trúc (structure)** hơn là cú pháp cụ thể nào:

![So sánh các định dạng cấu trúc: JSON, XML và Markdown](../../images/guidebook/p066_624.png)

Tóm lại: sử dụng JSON prompting có cấu trúc giống như viết mã nguồn theo mô-đun (modular code) — giúp tư duy mạch lạc, dễ bổ sung yêu cầu mới và giao tiếp chính xác hơn với AI.

---

## Chương 3: Tinh chỉnh mô hình (Fine-tuning) *(trang 67–105)*

### What is Fine-tuning? (Tinh chỉnh mô hình là gì?)

Trong kỷ nguyên trước LLM (pre-LLM era), mỗi khi ai đó công bố mã nguồn mở một mô hình (model) hữu ích cho cộng đồng, đa phần kỹ sư sẽ **tinh chỉnh (fine-tune)** mô hình đó cho tác vụ (task) cụ thể của mình. Tinh chỉnh nghĩa là điều chỉnh các trọng số (weights) của một mô hình đã được tiền huấn luyện (pre-trained model) trên một tập dữ liệu (dataset) mới để đạt hiệu năng tốt hơn, như minh họa trong sơ đồ dưới đây:

![Cơ chế tinh chỉnh trọng số mô hình tiền huấn luyện trên dữ liệu mới](../../images/guidebook/p068_636.png)

Khi mô hình gốc được phát triển, nó được huấn luyện trên tập dữ liệu cụ thể có thể không khớp hoàn toàn về phân phối (distributions), mẫu quy luật (patterns) hay mức nhiễu (levels of noise) so với dữ liệu thực tế bạn muốn áp dụng. Tinh chỉnh cho phép mô hình thích nghi với những khác biệt này bằng cách học từ dữ liệu mới và điều chỉnh các tham số (parameters) nhằm cải thiện hiệu năng trên tác vụ mục tiêu.

Ví dụ kinh điển là **BERT** — một mô hình ngôn ngữ mã nguồn mở dựa trên Transformer thường dùng để sinh vector nhúng (text-to-embedding generation). BERT đã được tiền huấn luyện trên một kho văn bản lớn có thể rất khác với dữ liệu chuyên biệt của bạn. Vì vậy khi dùng BERT cho tác vụ hạ nguồn (downstream task), ta điều chỉnh trọng số của BERT cùng các tầng bổ sung (augmented layers) để khớp hơn với sắc thái của tập dữ liệu mới.

### Issues with traditional fine-tuning (Vấn đề của tinh chỉnh truyền thống)

Tuy nhiên, vấn đề nảy sinh khi ta áp dụng kỹ thuật tinh chỉnh truyền thống lên các mô hình lớn hơn nhiều — chẳng hạn như các LLM với hàng tỷ đến hàng nghìn tỷ tham số (parameters). Hãy xem sự chênh lệch kích thước giữa `BERT-large` và `GPT-3`:

![So sánh quy mô tham số giữa BERT-large và GPT-3](../../images/guidebook/p069_642.png)

Tinh chỉnh `BERT-large` trên một GPU đơn lẻ rất dễ dàng bằng cách truyền thống, nhưng điều đó bất khả thi với `GPT-3` sở hữu **175 tỷ tham số (175B parameters)** — chỉ riêng việc lưu trữ trọng số ở độ chính xác `float16` đã tốn tới **350 GB bộ nhớ**. Hãy tưởng tượng nếu OpenAI dùng tinh chỉnh truyền thống cho dịch vụ API Fine-tuning của họ:

![Bài toán lưu trữ khổng lồ nếu mỗi người dùng tinh chỉnh một bản sao mô hình 350GB](../../images/guidebook/p070_648.png)

- Nếu `10` người dùng tinh chỉnh GPT-3 → cần `3.500 GB` để lưu trọng số.
- Nếu `1.000` người dùng tinh chỉnh GPT-3 → cần `350.000 GB`.
- Nếu `100.000` người dùng tinh chỉnh GPT-3 → cần tới `35 triệu GB`!

Chưa hết, còn những vấn đề vận hành khác:
- OpenAI chỉ tính phí theo lượt sử dụng (usage): điều gì xảy ra nếu ai đó fine-tune thử nghiệm để học rồi không bao giờ gọi API nữa?
- Vì yêu cầu (request) có thể tới bất kỳ lúc nào, liệu hệ thống có phải nạp sẵn mô hình 350 GB đó thường trực trên RAM/VRAM hay không? Tinh chỉnh truyền thống rõ ràng không khả thi về mặt hạ tầng lẫn chi phí.

![Chi phí hạ tầng và vận hành khi phục vụ hàng nghìn mô hình tinh chỉnh đồng thời](../../images/guidebook/p071_654.png)

Ngoài ra, việc duy trì hạ tầng đáp ứng đồng thời hàng nghìn yêu cầu tinh chỉnh từ khách hàng là gánh nặng kỹ thuật khổng lồ.

### 5 LLM Fine-tuning Techniques (5 Kỹ thuật tinh chỉnh LLM hiệu quả tham số)

Tinh chỉnh truyền thống (minh họa lại dưới đây) không khả thi cho LLM vì mô hình có hàng tỷ tham số (parameters) và kích thước hàng trăm GB.

![Tinh chỉnh toàn bộ mô hình truyền thống bất khả thi ở quy mô LLM](../../images/guidebook/p068_636.png)

May mắn thay, ngày nay chúng ta có nhiều phương pháp tinh chỉnh tối ưu hơn (Parameter-Efficient Fine-Tuning — PEFT); năm kỹ thuật phổ biến được minh họa bên dưới:

![Tổng quan 5 kỹ thuật tinh chỉnh họ LoRA](../../images/guidebook/p072_661.png)

Hãy tìm hiểu chi tiết từng kỹ thuật:

#### 1) LoRA (Low-Rank Adaptation)
Thêm hai ma trận hạng thấp (low-rank matrices) $A$ và $B$ song song với ma trận trọng số $W$ để chứa các tham số có thể huấn luyện (trainable parameters). Thay vì cập nhật trực tiếp $W$, ta chỉ cập nhật biến thiên vào hai ma trận hạng thấp này.

![Cấu trúc cơ bản của LoRA: đóng băng W và huấn luyện A, B](../../images/guidebook/p073_669.png)

#### 2) LoRA-FA (Frozen-A)
Dù LoRA giảm mạnh tổng số tham số cần huấn luyện, nó vẫn tiêu tốn đáng kể bộ nhớ kích hoạt (activation memory) khi cập nhật cả hai ma trận $A$ và $B$. **LoRA-FA** (FA = Frozen-A) đóng băng (freeze) ma trận $A$ và chỉ cập nhật duy nhất ma trận $B$.

![Cơ chế LoRA-FA: giữ cố định ma trận A, chỉ cập nhật ma trận B](../../images/guidebook/p073_670.png)

#### 3) VeRA (Vector-based Random Matrix Adaptation)
Trong LoRA, mỗi tầng (layer) có một cặp ma trận $A, B$ riêng và cả hai đều được huấn luyện. Ngược lại trong **VeRA**, hai ma trận $A$ và $B$ được khởi tạo ngẫu nhiên, **đóng băng hoàn toàn** và **dùng chung (shared)** xuyên suốt mọi tầng của mô hình; VeRA chỉ học hai vector tỷ lệ nhỏ theo từng tầng ký hiệu là **$b$** và **$d$**.

![Cơ chế VeRA: chia sẻ A, B đóng băng và chỉ học hai vector tỷ lệ b, d](../../images/guidebook/p074_678.png)

#### 4) Delta-LoRA
Ở đây, ngoài việc huấn luyện hai ma trận hạng thấp $A, B$, ma trận gốc $W$ cũng được cập nhật — nhưng không theo kiểu thông thường, mà cộng thêm phần hiệu số (**delta**) giữa tích hai ma trận $(A \times B)$ ở hai bước huấn luyện liên tiếp vào $W$:

![Cơ chế Delta-LoRA cập nhật gián tiếp W thông qua delta của (A×B)](../../images/guidebook/p074_679.png)

#### 5) LoRA+
Trong LoRA chuẩn, cả $A$ và $B$ được cập nhật với cùng một tốc độ học (learning rate). Nhóm tác giả của **LoRA+** chứng minh rằng đặt tốc độ học cao hơn cho ma trận $B$ giúp mô hình hội tụ tối ưu hơn hẳn.

![So sánh tốc độ học giữa LoRA chuẩn và LoRA+](../../images/guidebook/p075_687.png)

#### Bonus: LoRA-drop
`LoRA-drop` nhận thấy không phải mọi tầng đều hưởng lợi ngang nhau từ cập nhật LoRA. Nó thêm ma trận hạng thấp vào mọi tầng và huấn luyện nhanh trong thời gian ngắn, sau đó đo cường độ kích hoạt (activation strength) của từng tầng để xem tầng nào thực sự đóng góp:

![Đo cường độ kích hoạt từng tầng trong LoRA-drop](../../images/guidebook/p075_688.png)

Những tầng có giá trị kích hoạt LoRA gần bằng `0` hầu như không ảnh hưởng tới đầu ra của mô hình và có thể loại bỏ bớt.

![Chỉ giữ lại LoRA ở các tầng có tác động lớn giúp giảm chi phí huấn luyện](../../images/guidebook/p076_695.png)

Nhờ chỉ giữ LoRA ở các tầng có tác động cao, `LoRA-drop` giảm chi phí huấn luyện và tăng tốc tinh chỉnh mà hầu như không làm giảm độ chính xác (accuracy).

#### Bonus: Quantized Low-Rank Adaptation (QLoRA)
**QLoRA** cải tiến từ LoRA nhằm giải quyết triệt để hơn giới hạn bộ nhớ khi tinh chỉnh mô hình lớn. Nhớ lại trong LoRA, ta gắn thêm cặp ma trận $A, B$ bên cạnh ma trận trọng số $W$ của mỗi tầng:

![Bổ sung hai ma trận hạng thấp A, B bên cạnh ma trận trọng số W](../../images/guidebook/p076_696.png)

Xét ví dụ một ma trận trọng số $W$ chứa `25 triệu` tham số (parameters):

![Ví dụ tính bộ nhớ cho ma trận trọng số 25 triệu tham số ở float32](../../images/guidebook/p077_702.png)

Thông thường `25 triệu` tham số này được lưu bằng số thực dấu phẩy động 32-bit (`float32`), tốn `4 byte/tham số` → tiêu tốn `100 triệu byte` (`0.1 GB`) chỉ riêng cho một ma trận này. Ý tưởng của QLoRA là giảm bộ nhớ của $W$ bằng kỹ thuật **Lượng tử hóa (Quantization)** — biểu diễn tham số bằng ít bit hơn như `16-bit`, `8-bit` hoặc `4-bit`:

![Giảm dung lượng bộ nhớ khoảng 75% nhờ lượng tử hóa trọng số](../../images/guidebook/p077_703.png)

Chẳng hạn biểu diễn tham số bằng `8-bit` giúp giảm khoảng `75%` bộ nhớ tiêu thụ mà vẫn giữ được dải giá trị đủ rộng. Tất nhiên lượng tử hóa tạo ra sự đánh đổi giữa kích thước mô hình và độ chính xác số học (precision); QLoRA sử dụng các kỹ thuật đặc biệt (như kiểu dữ liệu `NF4`, lượng tử hóa kép) để bảo toàn thông tin tối đa. (Xem thêm về Quantization trong Chương 8 – Tối ưu hóa LLM).

#### Bonus: DoRA (Weight-Decomposed Low-Rank Adaptation)
**DoRA** là phương pháp tinh chỉnh cải tiến nhằm khắc phục một hạn chế của LoRA trong khi vẫn giữ hiệu quả tham số: DoRA phân rã (decompose) ma trận trọng số tiền huấn luyện $W$ thành hai thành phần độc lập là **độ lớn — magnitude ($m$)** và **hướng — direction ($V$)**.

![Phân rã trọng số thành độ lớn (m) và hướng (V) trong DoRA](../../images/guidebook/p078_709.png)

Việc tách riêng hai thành phần này cho phép quá trình tinh chỉnh điều chỉnh độ lớn và hướng độc lập hơn, giúp cải thiện năng lực học sát với tinh chỉnh toàn phần (full fine-tuning) mà không tăng đáng kể tham số.

### Implementing LoRA From Scratch (Cài đặt LoRA từ đầu)

Hãy đi sâu vào cơ chế toán học của LoRA. Giả sử trọng số hiện tại của một tầng bất kỳ trong mô hình tiền huấn luyện là ma trận $W$ kích thước $d \times k$, và ta muốn tinh chỉnh nó trên một tập dữ liệu mới:

![Ma trận trọng số W kích thước d × k của một tầng](../../images/guidebook/p079_716.png)

Trong quá trình tinh chỉnh, quy tắc cập nhật gradient yêu cầu cộng thêm một ma trận biến thiên $\Delta W$ để thu được trọng số cập nhật:

![Quy tắc cập nhật trọng số W + ΔW](../../images/guidebook/p079_717.png)

Hiểu đơn giản, $\Delta W$ chính là phần cập nhật thu được sau khi chạy gradient descent trên dữ liệu mới:

![Bản chất của ma trận biến thiên ΔW từ gradient descent](../../images/guidebook/p080_723.png)

Thay vì sửa trực tiếp trọng số gốc $W$, hoàn toàn hợp lệ nếu ta giữ song song cả hai ma trận $W$ và $\Delta W$; lúc suy luận (inference), đầu ra trên mẫu đầu vào $x$ được tính như sau:

![Tính đầu ra suy luận song song qua W·x + ΔW·x](../../images/guidebook/p080_724.png)

Nhờ vậy, trong toàn bộ các vòng lặp tinh chỉnh, $W$ được giữ tĩnh (static/frozen) và mọi cập nhật gradient chỉ dồn vào $\Delta W$. Nhưng khoan đã: ma trận $W$ vốn đã khổng lồ, nếu $\Delta W$ cũng có kích thước $d \times k$ ngang ngửa $W$ thì ta đâu tiết kiệm được bộ nhớ nào — thậm chí còn tốn gấp đôi! Do đó ta phải tối ưu chính $\Delta W$ sao cho nó không chiếm kích thước khổng lồ $d \times k$ mà vẫn cộng vào được với $W$.

### How does LoRA work? (LoRA hoạt động như thế nào?)

Làm sao cộng được hai ma trận nếu kích thước khác nhau? Hiển nhiên không thể! Vì vậy trong LoRA, trọng số $W$ được đóng băng (frozen, không nhận gradient), mọi cập nhật hướng về $\Delta W$; và để $\Delta W$ vẫn có kích thước $d \times k$ cộng được với $W$ nhưng tốn cực ít tham số, **$\Delta W$ được tách thành tích của hai ma trận hạng thấp $A$ và $B$**:

![Phân tách ΔW thành tích hai ma trận hạng thấp A và B](../../images/guidebook/p081_731.png)

Như đã nói ở trên, ma trận $W$ có chiều là $d \times k$:

![Nhắc lại kích thước W (d × k) cần khớp với ΔW](../../images/guidebook/p079_716.png)

Do đó $\Delta W$ cũng phải có chiều $d \times k$. Nhưng thay vì lưu $d \times k$ phần tử, ta chọn hạng thấp $r \ll \min(d, k)$ và đặt:
- Ma trận $A$ có kích thước $d \times r$.
- Ma trận $B$ có kích thước $r \times k$.

Khi nhân $A \times B$, kết quả vẫn đúng bằng ma trận kích thước $d \times k$! Trong lúc huấn luyện, **chỉ $A$ và $B$ được huấn luyện**, toàn bộ mạng gốc $W$ giữ cố định. Về mặt lý thuyết, LoRA đặt ra hai câu hỏi nền tảng cho tinh chỉnh toàn phần (full-model fine-tuning):
- Ta có thực sự cần tinh chỉnh toàn bộ tham số trong mô hình gốc?
- Mức độ biểu đạt (expressiveness / hạng ma trận) thực sự cần thiết cho tinh chỉnh là bao nhiêu?

![Biểu đồ 2D khảo sát cấu hình LoRA: góc dưới trái tối ưu hơn hẳn full fine-tuning ở góc trên phải](../../images/guidebook/p082_737.png)

Trên biểu đồ 2D ở trên, mỗi điểm biểu diễn một cấu hình LoRA (góc trên bên phải ứng với full fine-tuning). Thực nghiệm chứng minh cấu hình lý tưởng nằm ngay ở góc dưới bên trái — nghĩa là ta không cần huấn luyện toàn bộ tham số mô hình.

### Implementation (Triển khai code LoRA bằng PyTorch)

Hãy tự cài đặt LoRA từ đầu bằng PyTorch để nắm rõ chi tiết vận hành. Một tầng LoRA chuẩn gồm hai ma trận $A$ và $B$, được cài đặt trong lớp `LoRAWeights` cùng hàm truyền xuôi `forward`:

![Code lớp LoRAWeights trong PyTorch](../../images/guidebook/p083_743.png)

Lớp `LoRAWeights` nhận 4 tham số (parameters):
- `d`: Số hàng của ma trận $W$.
- `k`: Số cột của ma trận $W$.
- `r`: Siêu tham số hạng thấp (rank hyperparameter).
- `alpha`: Tham số tỷ lệ (scaling parameter) kiểm soát cường độ đóng góp của nhánh thích nghi LoRA.

Cả `self.A` và `self.B` đều là các `nn.Parameter` có thể học (learnable parameters):
- Ma trận $A$ được khởi tạo theo phân phối chuẩn Gauss (Gaussian distribution). *(Lưu ý: có thể nhân thêm hệ số tỷ lệ nhỏ để giá trị ban đầu không quá lớn).*
- Ma trận $B$ được khởi tạo bằng **ma trận toàn số 0 (`zeros`)**, bảo đảm tích $A \cdot B = 0$ ngay lúc bắt đầu tinh chỉnh → mô hình giữ nguyên hành vi của trọng số gốc trước khi học dữ liệu mới:

![Khởi tạo ma trận A (Gauss) và ma trận B (Zeros) trong LoRAWeights](../../images/guidebook/p084_750.png)

Trong phương thức `forward`, đầu vào `x` được nhân với $A$ và $B$ rồi nhân với hệ số tỷ lệ `alpha`. Tham số siêu điều chỉnh `alpha` kiểm soát mức ảnh hưởng của nhánh LoRA lên mô hình gốc:

![Hàm forward và tác động của hệ số tỷ lệ alpha](../../images/guidebook/p084_751.png)

- `alpha` càng cao → thay đổi từ nhánh LoRA càng mạnh, điều chỉnh hành vi mô hình rõ rệt hơn.
- `alpha` càng thấp → biến đổi tinh tế, nhẹ nhàng hơn.

Bây giờ giả sử ta có một mạng nơ-ron (neural network) gồm các tầng kết nối đầy đủ `fc1, fc2, fc3, fc4`:

![Lớp mạng nơ-ron gốc cần gắn LoRA](../../images/guidebook/p085_757.png)

Khi áp dụng LoRA, ta đã có sẵn mô hình đã huấn luyện `model`. Nhiệm vụ là gắn thêm các cặp `LoRAWeights` tương ứng với các tầng (`fc1, fc2, fc3`, có thể bỏ qua/đóng băng `fc4` vì tầng cuối nhỏ — tương tự bài báo LoRA gốc chỉ gắn vào trọng số Attention và đóng băng khối MLP để tối ưu tham số).

Trước hết, ta đóng băng toàn bộ trọng số của mô hình tiền huấn luyện `model` để không tính gradient cho chúng:

![Đóng băng toàn bộ trọng số của mô hình tiền huấn luyện](../../images/guidebook/p086_763.png)

Xong! Tiếp theo ta sử dụng lớp `LoRAWeights` để bọc thành lớp `MyNeuralNetworkwithLoRA`:

![Định nghĩa mạng MyNeuralNetworkwithLoRA kết hợp tầng gốc và nhánh LoRA](../../images/guidebook/p086_764.png)

Chi tiết luồng xử lý như sau:
- Tạo ba nhánh `loralayer1`, `loralayer2`, `loralayer3` với kích thước khớp với `fc1, fc2, fc3` của mô hình gốc.
- Trong `forward`, cho đầu vào `x` đi qua `fc1(x)` rồi cộng với kết quả nhánh `loralayer1(x)`, sau đó đi qua hàm kích hoạt `ReLU`. Lặp lại tương tự cho `fc2, fc3`, và cuối cùng trả về đầu ra của `fc4`.

Vậy là xong! Mạng `MyNeuralNetworkwithLoRA` có thể huấn luyện bằng vòng lặp PyTorch bình thường, nhưng chỉ trọng số trong các lớp `LoRAWeights` được cập nhật còn mô hình gốc hoàn toàn bất biến.

Tuy nhiên hiệu quả tinh chỉnh không chỉ phụ thuộc vào cách cập nhật trọng số mà còn phụ thuộc vào **dữ liệu dùng để huấn luyện** — đó là **Tinh chỉnh theo chỉ dẫn — IFT (Instruction Fine-Tuning)**, nền tảng của **SFT (Supervised Fine-Tuning)**.

### Generate Your Own LLM Fine-tuning Dataset (Tạo tập dữ liệu tinh chỉnh IFT tổng hợp)

Một LLM sau pre-training chỉ viết tiếp câu như đang nối dài một trang sách hoặc bài báo. Hãy xem ví dụ cách một Base LLM phản ứng khi được hỏi:

![Ví dụ Base LLM viết tiếp văn bản thay vì trả lời câu hỏi](../../images/guidebook/p088_775.png)

Việc sinh dữ liệu tổng hợp (synthetic dataset) bằng các LLM hiện có và dùng nó để tinh chỉnh giúp khắc phục điều này — dữ liệu tổng hợp chứa các mẫu tương tác người–AI chuẩn mực, ví dụ như sau:

![Mẫu cặp Instruction - Response trong dữ liệu IFT tổng hợp](../../images/guidebook/p088_776.png)

Quá trình này gọi là **Instruction Fine-Tuning (IFT)**. Framework mã nguồn mở **Distilabel** giúp tạo dữ liệu văn bản tổng hợp chuyên ngành theo quy trình sau:

![Quy trình sinh dữ liệu IFT bằng Distilabel: 2 LLM sinh câu trả lời + 1 LLM giám khảo chấm điểm](../../images/guidebook/p089_785.png)

- Đưa vào một chỉ dẫn (instruction).
- Hai LLM độc lập cùng sinh ra câu trả lời.
- Một LLM giám khảo (judge LLM) chấm điểm và xếp hạng các câu trả lời.
- Câu trả lời tốt nhất được ghép cặp với chỉ dẫn đó để tạo ra mẫu dữ liệu tổng hợp!

Bắt đầu phần mã nguồn thực hành với các câu lệnh `import` chuẩn:

![Import các thành phần của Distilabel](../../images/guidebook/p090_792.png)

Tiếp theo, nạp các mô hình `Llama-3` chạy cục bộ qua `Ollama`:

![Khởi tạo mô hình Llama-3 bằng Ollama làm generator và judge](../../images/guidebook/p090_793.png)

Sau đó, định nghĩa đường ống xử lý (`Pipeline`):

![Cấu hình Pipeline sinh và chấm điểm phản hồi trong Distilabel](../../images/guidebook/p090_794.png)

Luồng chạy của Pipeline:
- Tải tập dữ liệu hạt giống (seed dataset).
- Sinh hai câu trả lời song song từ hai mô hình.
- Gộp hai câu trả lời vào một cột để chuẩn bị mẫu cho LLM thứ ba làm giám khảo.
- Dùng LLM giám khảo đánh giá chất lượng hai câu trả lời.
- Chạy pipeline trên tập hạt giống:

![Chạy Pipeline với tập dữ liệu hạt giống](../../images/guidebook/p091_803.png)

Xong! Kết quả thu được tập dữ liệu cặp `instruction – response` tổng hợp hoàn chỉnh:

![Ví dụ mẫu dữ liệu tổng hợp đầu ra từ Distilabel](../../images/guidebook/p091_804.png)

Rất gọn gàng! Câu hỏi tiếp theo là: các **mục tiêu huấn luyện (fine-tuning objectives)** khác nhau thay đổi quá trình học như thế nào? Nhìn chung, tinh chỉnh chia làm hai nhóm lớn:
- **Supervised Fine-Tuning (SFT)** — Tinh chỉnh có giám sát.
- **Reinforcement Fine-Tuning (RFT)** — Tinh chỉnh bằng học tăng cường.

![Hai hướng tiếp cận: Supervised Fine-Tuning (SFT) và Reinforcement Fine-Tuning (RFT)](../../images/guidebook/p092_812.png)

Cả hai đều có thể dùng LoRA/PEFT để cập nhật mô hình, nhưng mục tiêu và tín hiệu huấn luyện khác nhau hoàn toàn.

### SFT vs RFT (So sánh Tinh chỉnh có giám sát và Học tăng cường)

#### SFT process (Quy trình SFT)

![Quy trình SFT: dùng tập nhãn tĩnh Prompt-Completion](../../images/guidebook/p093_818.png)

- Bắt đầu bằng một tập dữ liệu gắn nhãn tĩnh (static labeled dataset) gồm các cặp *prompt–completion*.
- Điều chỉnh trọng số mô hình khớp với các lời giải mẫu đó.
- Triển khai bản checkpoint tốt nhất (LoRA checkpoint) để suy luận.

#### RFT process (Quy trình RFT)

![Quy trình RFT: mô hình tự khám phá nhiều đáp án và học từ hàm thưởng](../../images/guidebook/p093_819.png)

- RFT sử dụng cơ chế **"phần thưởng trực tuyến" (online reward)** — không cần nhãn cứng viết sẵn từng bước.
- Mô hình tự khám phá các câu trả lời khác nhau, và một **Hàm thưởng (Reward Function)** chấm điểm độ chính xác của chúng.
- Theo thời gian, mô hình học cách sinh ra câu trả lời đạt phần thưởng cao hơn (ví dụ bằng **GRPO**). Tóm lại: SFT học thuộc trên dữ liệu tĩnh, còn RFT học qua khám phá và phần thưởng.

![Sơ đồ cây quyết định lựa chọn giữa SFT, RFT và RLHF](../../images/guidebook/p094_825.png)

Sơ đồ quyết định trên giúp bạn chọn nhanh phương pháp phù hợp:
- Kiểm tra xem bạn có **dữ liệu đã gán nhãn (ground-truth labeled data)** hay không.
- Nếu **không có nhãn**: hỏi tiếp bài toán có **kiểm chứng được tự động (verifiable)** không?
  - Không kiểm chứng được → dùng **RLHF** (vì cần con người chấm sở thích).
  - Kiểm chứng được (như toán, code có test) → dùng **RFT**.
- Nếu **có dữ liệu nhãn**: xét quy mô dữ liệu:
  - Dữ liệu lớn → dùng **SFT**.
  - Dữ liệu rất nhỏ → hỏi xem khả năng suy luận (như CoT) có giúp ích không? Nếu **Có** → **RFT**; nếu **Không** → **SFT**.

### Build a Reasoning LLM using GRPO [Hands On] (Thực hành xây dựng Reasoning LLM bằng GRPO)

**GRPO (Group Relative Policy Optimization)** là thuật toán học tăng cường tinh chỉnh LLM cho các bài toán toán học và suy luận bằng các hàm thưởng tất định (deterministic reward functions), loại bỏ nhu cầu dữ liệu gán nhãn thủ công từng bước. Tổng quan cơ chế GRPO:

![Sơ đồ hoạt động của thuật toán GRPO](../../images/guidebook/p096_836.png)

- Bắt đầu từ tập đề bài và thêm `system prompt` ép suy nghĩ theo từng bước.
- LLM sinh ra nhiều câu trả lời ứng viên thông qua bộ lấy mẫu.
- Mỗi câu trả lời được các hàm thưởng chấm điểm và tổng hợp lại thành điểm số tương đối trong nhóm.
- Hàm mất mát **GRPO loss** dùng các điểm thưởng này để tính gradient và cập nhật trọng số qua lan truyền ngược (backpropagation), giúp năng lực suy luận mạnh dần theo thời gian.

Trong phần thực hành dùng **UnslothAI** và **HuggingFace TRL**, ta có thể tái lập môi trường chạy thử:

![Thiết lập môi trường chạy GRPO với Unsloth và TRL](../../images/guidebook/p097_845.png)

#### #1) Load the model (Nạp mô hình)
Bắt đầu bằng việc nạp mô hình nền `Qwen3-4B-Base` cùng bộ `tokenizer` qua `Unsloth` (có thể thay bằng bất kỳ open-weight LLM nào khác):

![Code nạp mô hình Qwen3-4B-Base bằng FastLanguageModel của Unsloth](../../images/guidebook/p097_846.png)

#### #2) Define LoRA config (Cấu hình LoRA)
Sử dụng LoRA của Unsloth bằng cách chỉ định mô hình, hạng thấp `r` và danh sách các mô-đun mục tiêu cần tinh chỉnh:

![Cấu hình PEFT/LoRA với get_peft_model](../../images/guidebook/p098_855.png)

#### #3) Create the dataset (Chuẩn bị tập dữ liệu)
Nạp tập dữ liệu toán học `Open R1 Math` và định dạng lại cho bài toán suy luận:

![Định dạng dữ liệu Open R1 Math kèm System Prompt suy luận](../../images/guidebook/p099_862.png)

Mỗi mẫu bao gồm `system prompt` ép định dạng suy luận cấu trúc, câu hỏi từ dataset và đáp án theo đúng định dạng yêu cầu.

#### #4) Define reward functions (Định nghĩa các hàm thưởng)
Trong GRPO, ta viết các hàm Python tất định để kiểm tra câu trả lời và gán điểm thưởng mà không cần con người gán nhãn:

![Các hàm thưởng kiểm tra định dạng chính xác, định dạng gần đúng và đáp án số](../../images/guidebook/p100_869.png)

Các hàm thưởng kiểm tra 4 tiêu chí: khớp định dạng chính xác, khớp định dạng gần đúng, kiểm tra đáp án đúng, và kiểm tra giá trị số.

#### #5) Use GRPO and start training (Huấn luyện với GRPOTrainer)
`HuggingFace TRL` cung cấp sẵn `GRPOConfig` và `GRPOTrainer` đóng gói toàn bộ vòng lặp GRPO trên:

![Khởi tạo GRPOConfig, GRPOTrainer và chạy huấn luyện](../../images/guidebook/p101_876.png)

#### Comparison (So sánh kết quả)
Kết quả đối chiếu cho thấy GRPO biến một Base Model thông thường thành mô hình có năng lực suy luận từng bước sắc bén hơn hẳn:

![So sánh phản hồi trước và sau khi huấn luyện GRPO](../../images/guidebook/p101_877.png)

Các phương pháp RFT như GRPO phát huy tối đa khi đi kèm các môi trường học tăng cường đáng tin cậy — dẫn ta tới bài toán về môi trường tương tác cho Agent.

### Bottleneck in Reinforcement Learning & The Solution: The OpenEnv Framework (Nút thắt trong RL & Giải pháp PyTorch OpenEnv)

Một khó khăn lớn trong học tăng cường (RL) không chỉ nằm ở việc huấn luyện Agent mà ở việc xây dựng và quản lý **môi trường (environment)** — nơi định nghĩa nhiệm vụ, luật chơi, hành động hợp lệ và cấu trúc phần thưởng. Do thiếu chuẩn chung, mỗi dự án lại tự viết API riêng, khiến môi trường khó tái sử dụng.

**PyTorch OpenEnv** giải quyết tình trạng phân mảnh này bằng cách cung cấp một giao diện chuẩn hóa lấy cảm hứng từ `Gymnasium` nhưng đóng gói thành dịch vụ chạy trong **Docker container**, giao tiếp qua **HTTP** với 3 phương thức cốt lõi:
- `reset()` — Khởi tạo một tập (episode) mới.
- `step(action)` — Thực thi hành động và nhận phản hồi.
- `state()` — Truy xuất trạng thái hiện tại.

Quy trình làm việc diễn ra theo luồng sau:

![Kiến trúc luồng tương tác giữa Client, FastAPI Docker Container và Agent trong OpenEnv](../../images/guidebook/p103_889.png)

- Agent tương tác với môi trường thông qua **OpenEnv Client**.
- Client chuyển tiếp hành động tới ứng dụng **FastAPI** chạy cô lập trong Docker container.
- Môi trường cập nhật trạng thái nội bộ và trả về quan sát (observations), phần thưởng (rewards) và trạng thái kết thúc (termination status).
- Agent dùng tín hiệu này cập nhật chính sách (policy) và lặp lại chu trình.

### Agent Reinforcement Trainer – ART (Huấn luyện tác tử LLM bằng trải nghiệm)

Học tăng cường trở nên phức tạp hơn hẳn khi "tác tử" (agent) là một LLM thay vì chỉ chọn vài nút di chuyển đơn giản: một LLM Agent tạo ra cả chuỗi suy luận nhiều bước, các lời gọi công cụ (tool calls), hội thoại và kế hoạch (plans). **ART (Agent Reinforcement Trainer)** của OpenPipe là framework mã nguồn mở chuyên để huấn luyện Agentic LLM từ các quỹ đạo tương tác thực tế (trajectories):

![Kiến trúc Agent Reinforcement Trainer (ART) tích hợp GRPO](../../images/guidebook/p104_897.png)

ART tự động hóa những khâu khó nhất:
- Chạy Agent hiện có để thu thập trọn vẹn các quỹ đạo (trajectories) quyết định, gọi công cụ và bước suy luận.
- Chấm điểm từng quỹ đạo bằng hàm thưởng tùy biến.
- Cập nhật chính sách (policy) bằng **GRPO** hoặc thuật toán RL tương thích.

Nhờ một lớp client nhẹ bọc ngoài code Agent có sẵn mà không cần viết lại từ đầu, lập trình viên chỉ cần tập trung thiết kế tín hiệu phần thưởng và chiến lược cho Agent thay vì tự dựng toàn bộ hạ tầng RL.

---

## Chương 4: Tạo sinh tăng cường truy xuất (RAG) *(trang 106–146)*

### What is RAG? (RAG là gì?)

Cho đến nay, ta đã biết hai cách thích nghi một LLM cho bài toán cụ thể:
- **Prompt Engineering** — điều hướng mô hình tại thời điểm suy luận (inference time).
- **Fine-tuning** — điều chỉnh các tham số nội tại (internal parameters) của mô hình.

Cả hai đều mạnh mẽ nhưng có một giới hạn chung: mô hình chỉ dùng được tri thức đã có sẵn bên trong trọng số. LLM không tự động biết thông tin mới, dữ liệu nội bộ công ty hay các sự kiện xảy ra sau mốc thời gian cắt dữ liệu huấn luyện (training cutoff). Việc huấn luyện lại liên tục thì tốn kém và bất khả thi. Đó là lý do **RAG (Retrieval-Augmented Generation — Tạo sinh tăng cường truy xuất)** ra đời:

![Ba thành phần của RAG: Retrieval, Augmented và Generation](../../images/guidebook/p107_914.png)

- **Retrieval (Truy xuất):** Truy cập và lấy thông tin liên quan từ một nguồn tri thức ngoài như cơ sở dữ liệu (database) hoặc bộ nhớ (memory).
- **Augmented (Tăng cường):** Bổ sung làm giàu quá trình sinh văn bản bằng thông tin và ngữ cảnh vừa truy xuất được.
- **Generation (Tạo sinh):** Quá trình LLM tạo ra văn bản phản hồi tổng hợp từ ngữ cảnh đó.

Nhờ RAG, LLM dựa câu trả lời vào tri thức thực tế trích từ cơ sở dữ liệu vector (vector database), giảm thiểu ảo giác (hallucinations), giúp câu trả lời chính xác và cập nhật theo thời gian thực mà không cần huấn luyện lại mô hình. Để hiểu RAG vận hành ra sao, ta cần hiểu lớp lưu trữ đứng sau nó: **cơ sở dữ liệu vector (vector databases)**.

### What are vector databases? (Cơ sở dữ liệu vector là gì?)

Nói đơn giản, **cơ sở dữ liệu vector (vector database)** lưu trữ dữ liệu phi cấu trúc (văn bản, hình ảnh, âm thanh, video...) dưới dạng các **vector nhúng (vector embeddings)**:

![Biến đổi dữ liệu phi cấu trúc thành vector embeddings và lưu trong Vector Database](../../images/guidebook/p108_920.png)

Mỗi điểm dữ liệu (từ, tài liệu, ảnh...) được mô hình học máy biến thành một vector số gọi là **embedding**, sao cho vector này nắm bắt được các đặc trưng ngữ nghĩa cốt lõi của dữ liệu gốc. Chẳng hạn với word embeddings, các từ về trái cây nằm gần nhau thành một cụm trong không gian vector, các thành phố tạo thành cụm khác:

![Các thực thể cùng ngữ nghĩa tạo thành cụm gần nhau trong không gian Embedding](../../images/guidebook/p109_926.png)

Điều đó chứng tỏ embeddings nắm bắt được đặc tính ngữ nghĩa (semantic characteristics) của thực thể. Một khi lưu trong vector database, ta có thể truy xuất nhanh các đối tượng gốc có ngữ nghĩa tương đồng với truy vấn (query):

![Truy vấn tìm kiếm tương đồng, phân cụm và phân loại trên dữ liệu phi cấu trúc](../../images/guidebook/p109_927.png)

Ví dụ khi một trang thương mại điện tử gợi ý sản phẩm tương tự hoặc tìm kiếm theo ý định người dùng, phía sau thường có sự tham gia của vector database.

### The purpose of vector databases in RAG (Vai trò của Vector Database trong RAG)

Câu hỏi nhiều người hay nhầm là: *Khi LLM đã có trọng số (weights) sau huấn luyện để sinh văn bản rồi, vector database đứng ở đâu trong bức tranh đó?* Trước hết, một LLM được triển khai sau khi học trên phiên bản tĩnh của dữ liệu huấn luyện:

![LLM được huấn luyện trên bản chụp dữ liệu tĩnh tại mốc thời gian quá khứ](../../images/guidebook/p110_933.png)

Chẳng hạn nếu mô hình chỉ học dữ liệu đến ngày `31/01/2024`, chỉ một tuần sau nó đã hoàn toàn mù tịt về các sự kiện mới diễn ra:

![LLM không biết dữ liệu phát sinh sau mốc cutoff; huấn luyện lại mỗi ngày bất khả thi](../../images/guidebook/p110_934.png)

Huấn luyện lại mỗi ngày vừa bất khả thi vừa tốn kém hàng tuần lễ tính toán. Tương tự, nếu bạn dùng một LLM mã nguồn mở cho **dữ liệu riêng tư (private dataset)** chưa từng xuất hiện lúc huấn luyện, LLM cũng hoàn toàn không biết gì về dữ liệu đó:

![LLM không biết dữ liệu nội bộ riêng tư của doanh nghiệp](../../images/guidebook/p111_940.png)

Tuy nhiên, mục tiêu của tiền huấn luyện không phải nhồi nhét mọi thông tin trên đời vào trọng số mô hình, mà là dạy cho LLM cấu trúc tổng quát của ngôn ngữ và năng lực suy luận:

![LLM học cấu trúc ngôn ngữ còn tri thức cập nhật có thể tra cứu bên ngoài](../../images/guidebook/p111_941.png)

Vậy làm sao giúp LLM tra cứu thông tin mới mà không phải huấn luyện lại? Cách ngây thơ là nhét hết dữ liệu vào thẳng prompt — nhưng LLM có giới hạn nghiêm ngặt về **cửa sổ ngữ cảnh (context window)**:

![Đưa toàn bộ tài liệu thẳng vào prompt vượt quá giới hạn Context Window](../../images/guidebook/p112_947.png)

**Vector database** giải quyết bài toán này: ta dùng một **mô hình nhúng (embedding model)** mã hóa toàn bộ kho tài liệu thành các vector lưu sẵn trong vector database. Khi có câu hỏi mới, hệ thống biến câu hỏi thành vector rồi thực hiện **tìm kiếm tương đồng xấp xỉ (approximate similarity search)** để lọc ra đúng các mảnh thông tin liên quan:

![Tìm kiếm láng giềng gần nhất trong Vector Database dựa trên vector truy vấn](../../images/guidebook/p112_948.png)

Sau khi truy xuất được các vector láng giềng gần nhất (approximate nearest neighbors), hệ thống lấy ra nội dung văn bản gốc tương ứng (**payload**) đã lưu lúc đánh chỉ mục (indexing):

![Lấy nội dung văn bản thô (payload) tương ứng với các vector gần nhất](../../images/guidebook/p113_955.png)

Ngữ cảnh liên quan truy xuất được ghép chung với prompt gốc của người dùng (augmented prompt) rồi đưa vào LLM:

![Ghép ngữ cảnh truy xuất cùng câu hỏi người dùng gửi vào LLM](../../images/guidebook/p113_956.png)

Nhờ đã có đầy đủ thông tin liên quan ngay trong prompt, LLM dễ dàng tổng hợp để trả lời chính xác câu hỏi:

![LLM sinh câu trả lời chính xác dựa trên ngữ cảnh được bổ sung](../../images/guidebook/p114_962.png)

### Workflow of a RAG system (Quy trình hoạt động của một hệ thống RAG)

Dưới đây là sơ đồ kiến trúc đầy đủ của một hệ thống RAG điển hình qua 8 bước từ đầu tới cuối:

![Sơ đồ tổng thể 8 bước trong quy trình hoạt động của hệ thống RAG](../../images/guidebook/p114_963.png)

Ta bắt đầu từ kho tri thức bên ngoài chưa từng có trong dữ liệu huấn luyện để tăng cường cho LLM:

![Bắt đầu từ nguồn tri thức bên ngoài cần nạp vào hệ thống](../../images/guidebook/p115_969.png)

#### #1) Create chunks (Chia nhỏ tài liệu thành các mảnh – Chunking)
Bước đầu tiên là chia nhỏ tài liệu lớn thành các mảnh (`chunks`) trước khi tạo embedding và lưu vào vector database:

![Chia nhỏ tài liệu dài thành các chunks quản lý được](../../images/guidebook/p115_970.png)

Làm vậy vì tài liệu gốc thường rất dài, cần vừa vặn với giới hạn đầu vào của mô hình nhúng; đồng thời nếu chỉ gán 1 embedding duy nhất cho cả tài liệu dài hàng trăm trang thì không thể truy xuất chính xác đoạn thông tin cần thiết:

![Đảm bảo mỗi chunk giữ vừa ngữ cảnh và vừa kích thước embedding model](../../images/guidebook/p115_971.png)

#### #2) Generate embeddings (Tạo vector nhúng cho các mảnh)
Mỗi chunk được đưa qua mô hình nhúng ngữ cảnh (thường là các **bi-encoder**):

![Dùng mô hình Bi-encoder chuyển từng chunk thành vector embedding](../../images/guidebook/p116_977.png)

#### #3) Store embeddings in a vector database (Lưu vector vào Vector Database)
Toàn bộ vector cùng siêu dữ liệu (**metadata**) và văn bản gốc (**payload**) được lưu vào vector database — đóng vai trò "bộ nhớ" dài hạn cho ứng dụng RAG:

![Lưu trữ embeddings kèm metadata và văn bản gốc vào Vector Database](../../images/guidebook/p116_978.png)

#### #4) User input query (Người dùng nhập câu truy vấn)
Người dùng nhập câu hỏi tìm kiếm thông tin cần thiết:

![Người dùng gửi câu truy vấn đầu vào](../../images/guidebook/p117_984.png)

#### #5) Embed the query (Biến đổi truy vấn thành vector)
Câu hỏi được mã hóa thành vector bằng **chính mô hình nhúng** đã dùng ở Bước 2:

![Nhúng câu truy vấn sang cùng không gian vector với tài liệu](../../images/guidebook/p117_985.png)

#### #6) Retrieve similar chunks (Truy xuất các chunk tương đồng)
Vector truy vấn được so sánh với các vector trong CSDL bằng thuật toán tìm láng giềng gần nhất xấp xỉ (**ANN**) để trả về **`k` chunk** giống nhất:

![Truy vấn ANN trả về Top-K chunks tương đồng nhất](../../images/guidebook/p117_986.png)

Các đoạn tài liệu truy xuất về được kỳ vọng chứa thông tin liên quan trực tiếp để làm nền tảng cho câu trả lời:

![Danh sách các chunks ứng viên được lấy về từ Vector Database](../../images/guidebook/p118_992.png)

#### #7) Re-rank the chunks (Xếp hạng lại – Re-ranking)
Danh sách `top-k` ban đầu có thể được tinh lọc thêm bằng một mô hình chính xác hơn (thường là **cross-encoder**) chấm điểm trực tiếp cặp `(query, chunk)` để đưa các đoạn đắt giá nhất lên đầu:

![Cross-encoder xếp hạng lại (Re-ranking) để chọn các chunks sát nghĩa nhất](../../images/guidebook/p118_993.png)

#### #8) Generate the final response (Sinh câu trả lời cuối cùng)
Các chunk đứng đầu sau xếp hạng được ghép vào mẫu prompt (prompt template) cùng câu hỏi gốc gửi cho LLM tổng hợp thành câu trả lời hoàn chỉnh:

![LLM tổng hợp ngữ cảnh đã chọn và câu hỏi để sinh câu trả lời cuối](../../images/guidebook/p119_999.png)

Vì phân mảnh (`chunking`) là bước mở đầu quyết định chất lượng toàn hệ thống, phần tiếp theo trình bày 5 chiến lược chunking phổ biến:

### 5 chunking strategies for RAG (5 Chiến lược phân mảnh văn bản)

![Vị trí của bước Chunking trong quy trình RAG](../../images/guidebook/p119_1000.png)

Dưới đây là 5 chiến lược phân mảnh tiêu chuẩn cho RAG:

![Tổng quan 5 chiến lược Chunking cho RAG](../../images/guidebook/p120_1007.png)

#### 1) Fixed-size chunking (Phân mảnh theo kích thước cố định)
Cắt văn bản thành các đoạn đều nhau theo số ký tự, số từ hoặc số token định sẵn, nên giữ thêm một phần gối đầu (**overlap**, phần màu xanh) giữa hai chunk kế tiếp để giảm mất mạch ý; tuy nhiên vẫn dễ cắt ngang câu hoặc ý hoàn chỉnh:

![Fixed-size chunking kèm phần gối đầu (overlap)](../../images/guidebook/p121_1015.png)

#### 2) Semantic chunking (Phân mảnh theo ngữ nghĩa)
Chia tài liệu thành các đơn vị nhỏ (câu/đoạn) rồi nhúng từng đơn vị; lần lượt gộp các câu có độ tương đồng cosine (**cosine similarity**) cao vào cùng một chunk:

![Tính embedding từng câu để đo độ tương đồng ngữ nghĩa](../../images/guidebook/p121_1016.png)

Khi độ tương đồng cosine đột ngột sụt giảm quá ngưỡng, ta ngắt để mở chunk mới — giúp bảo toàn trọn vẹn mạch ý tự nhiên dù phụ thuộc việc chọn ngưỡng threshold:

![Ngắt chunk tại điểm suy giảm cosine similarity giúp giữ trọn vẹn ý nghĩa](../../images/guidebook/p122_1024.png)

#### 3) Recursive chunking (Phân mảnh đệ quy)
Thử cắt theo dấu phân tách lớn tự nhiên trước (tiêu đề, đoạn văn `\n\n`); nếu mảnh nào vẫn vượt giới hạn `chunk_size` thì tiếp tục cắt đệ quy theo dấu phân tách nhỏ hơn:

![Cơ chế chia đệ quy từ ranh giới đoạn lớn xuống nhỏ hơn nếu vượt kích thước](../../images/guidebook/p122_1025.png)

Ví dụ đoạn văn 1 dài vượt ngưỡng sẽ bị chẻ tiếp còn đoạn 2 giữ nguyên — bảo toàn cấu trúc câu nhưng có thêm chi phí xử lý:

![Minh họa đầu ra của Recursive Chunking](../../images/guidebook/p123_1033.png)

#### 4) Document structure-based chunking (Phân mảnh theo cấu trúc tài liệu)
Tận dụng trực tiếp cấu trúc logic vốn có của tài liệu (tiêu đề Markdown, chương, mục, bảng biểu) để định ranh giới chunk:

![Phân mảnh dựa theo cấu trúc tiêu đề, chương, mục có sẵn](../../images/guidebook/p123_1034.png)

Cách này giữ nguyên vẹn tính cấu trúc nhưng giả định tài liệu phải có bố cục rõ ràng và độ dài các mục đôi khi quá lớn (có thể kết hợp thêm với recursive splitting):

![Kết quả các chunk khớp ranh giới logic của tài liệu](../../images/guidebook/p124_1042.png)

#### 5) LLM-based chunking (Phân mảnh bằng LLM)
Dùng prompt yêu cầu chính LLM đọc văn bản và tách ra các mảnh độc lập trọn vẹn về ngữ nghĩa:

![Dùng LLM tự phân tách văn bản thành các mảnh ngữ nghĩa hoàn chỉnh](../../images/guidebook/p124_1043.png)

Đây là cách cho độ chính xác ngữ nghĩa cao nhất nhưng cũng tốn chi phí tính toán và bị giới hạn bởi context window nhất. Thực nghiệm cho thấy Semantic Chunking thường cân bằng rất tốt, nhưng lựa chọn cuối cùng cần kiểm thử trên dữ liệu thực tế của bạn.

### Prompting vs. RAG vs. Fine-tuning? (Khi nào dùng Prompting, RAG hay Tinh chỉnh?)

Biểu đồ sau giúp chọn chiến lược điều chỉnh LLM tối ưu theo hai trục chính:

![Ma trận lựa chọn giữa Prompt Engineering, RAG, Fine-tuning và Hybrid](../../images/guidebook/p126_1056.png)

Hai tham số (parameters) quyết định sự lựa chọn:
- Lượng **tri thức bên ngoài (external knowledge)** cần bổ sung cho tác vụ.
- Mức độ **thích nghi hành vi (adaptation)** cần thay đổi (phong cách viết, định dạng đầu ra, thuật ngữ chuyên biệt...).

Quy tắc rút gọn:
- Dùng **RAG** để tạo câu trả lời dựa trên kho tri thức tùy biến khi văn phong và hành vi của LLM giữ nguyên.
- Dùng **Fine-tuning** để thay đổi hành vi/cấu trúc phản hồi của mô hình nhiều hơn là nhồi kiến thức.
- Dùng **Prompt engineering** khi không cần kho tri thức riêng lẫn không cần đổi hành vi gốc.
- Dùng **Hybrid (RAG + Fine-tuning)** khi cần cả kho tri thức riêng lẫn thay đổi hành vi/văn phong mô hình.

### 8 RAG architectures (8 Kiến trúc RAG phổ biến)

![Tổng quan 8 kiến trúc RAG trong các hệ thống AI hiện đại](../../images/guidebook/p127_1063.png)

1. **Naive RAG:** Truy xuất thuần túy theo tương đồng vector giữa câu hỏi và chunk; hợp với hỏi đáp tra cứu sự thật đơn giản.
2. **Multimodal RAG:** Xử lý, nhúng và truy xuất đa phương thức (văn bản, hình ảnh, âm thanh...).
3. **HyDE:** Sinh câu trả lời giả định từ câu hỏi rồi lấy embedding của nó để truy xuất tài liệu thật sát nghĩa hơn.
4. **Corrective RAG:** Kiểm chứng kết quả truy xuất với nguồn tin cậy (ví dụ web search) để lọc/sửa ngữ cảnh nhiễu trước khi đưa cho LLM.
5. **Graph RAG:** Chuyển tri thức sang đồ thị tri thức (knowledge graph) nắm bắt quan hệ đa bước giữa các thực thể.
6. **Hybrid RAG:** Kết hợp tìm kiếm vector dày đặc (dense vector retrieval) với truy xuất đồ thị (graph retrieval) trong cùng pipeline.
7. **Adaptive RAG:** Tự phân loại độ phức tạp câu hỏi để chọn truy xuất đơn bước hay phân rã thành nhiều truy vấn con suy luận đa bước.
8. **Agentic RAG:** Dùng AI Agent có lập kế hoạch, suy luận (`ReAct`, `CoT`) và bộ nhớ điều phối nhiều nguồn dữ liệu và công cụ.

### RAG vs Agentic RAG

Hệ thống RAG truyền thống tồn tại nhiều giới hạn lớn:

![Các hạn chế của hệ thống RAG truyền thống một lượt](../../images/guidebook/p129_1076.png)

RAG truyền thống chỉ truy xuất một lần và sinh một lần (one-shot): nếu ngữ cảnh tìm về chưa đủ, LLM không thể tự tìm thêm; nó không biết suy luận đa bước qua nhiều nguồn hay tự đổi chiến lược tìm kiếm. **Agentic RAG** khắc phục điều đó bằng kiến trúc sau:

![Kiến trúc chi tiết của Agentic RAG có vòng lặp suy luận và tự kiểm chứng](../../images/guidebook/p130_1084.png)

Quy trình 12 bước của Agentic RAG:
- **Bước 1–2:** Người dùng nhập câu hỏi; một Agent viết lại câu hỏi (sửa chính tả, tối ưu cho tìm kiếm embedding).
- **Bước 3–4:** Agent đánh giá xem có cần tra cứu thêm thông tin ngoài không; nếu không cần, gửi thẳng tới LLM.
- **Bước 5–8:** Nếu cần, Agent chọn nguồn phù hợp (Vector DB, Tools/APIs, Internet), lấy ngữ cảnh và đưa tới LLM.
- **Bước 9–12:** Agent kiểm định tính liên quan của câu trả lời với câu hỏi và ngữ cảnh; nếu đạt thì trả về, nếu chưa đạt thì quay lại Bước 1 tinh chỉnh cho tới khi đạt chuẩn hoặc thừa nhận không đủ thông tin.

### Traditional RAG vs HyDE

Một vấn đề cốt lõi khác của RAG truyền thống là: **câu hỏi thường không có độ tương đồng ngữ nghĩa giống câu trả lời!**

![Vấn đề câu hỏi không tương đồng về ngữ nghĩa không gian vector với câu trả lời](../../images/guidebook/p132_1097.png)

Do đó tìm kiếm cosine trực tiếp theo câu hỏi dễ kéo về nhiều đoạn sai lệch. **HyDE (Hypothetical Document Embeddings)** giải quyết điểm yếu này:

![So sánh luồng xử lý giữa RAG truyền thống và HyDE](../../images/guidebook/p133_1104.png)

Nhắc lại nguyên nhân gốc khiến RAG thường hụt câu trả lời chuẩn:

![Sự lệch pha giữa vector câu hỏi và vector tài liệu chứa câu trả lời](../../images/guidebook/p132_1097.png)

Cách **HyDE** xử lý gồm 4 bước:
1. Dùng LLM tự sinh một **câu trả lời giả định $H$** cho câu hỏi $Q$ (không cần đúng hoàn toàn sự thật).
2. Dùng mô hình mã hóa tương phản (`contriever` / bi-encoder) biến $H$ thành vector $E$.
3. Dùng vector $E$ truy vấn Vector DB để tìm ngữ cảnh thật $C$.
4. Đưa $(H + C + Q)$ cho LLM sinh câu trả lời cuối cùng.

![Sơ đồ 4 bước hoạt động của HyDE](../../images/guidebook/p134_1112.png)

Dù câu trả lời giả định $H$ có thể chứa chi tiết bịa (hallucinated details), mô hình contriever hoạt động như bộ lọc nén gần như không mất mát thông tin: nó giữ lại cấu trúc ngôn ngữ và lọc bỏ nhiễu bịa đặt để kéo về đúng tài liệu thật:

![Contriever chiếu văn bản giả định sang gần đúng vị trí tài liệu thật](../../images/guidebook/p134_1113.png)

Đánh đổi của HyDE là độ trễ cao hơn và tốn thêm lượt gọi LLM ở bước sinh câu giả định.

### Full-model Fine-tuning vs. LoRA vs. RAG

![So sánh tổng quan Full Fine-tuning, LoRA và RAG](../../images/guidebook/p135_1123.png)

#### 1) Full fine-tuning (Tinh chỉnh toàn phần)
Điều chỉnh toàn bộ trọng số của mô hình tiền huấn luyện trên dữ liệu mới — gặp rào cản lớn về kích thước khổng lồ của LLM, chi phí huấn luyện và chi phí duy trì nhiều phiên bản mô hình:

![Cập nhật toàn bộ trọng số trong Full Fine-tuning](../../images/guidebook/p136_1130.png)

#### 2) LoRA fine-tuning (Tinh chỉnh LoRA)
Đóng băng mạng lớn tiền huấn luyện ở dưới và chỉ huấn luyện nhánh mạng hạng thấp LoRA bổ sung ở trên:

![So sánh số lượng kết nối (trọng số) cần huấn luyện giữa mạng gốc và LoRA](../../images/guidebook/p137_1138.png)

Nhìn thoạt qua có vẻ LoRA thêm các nơ-ron mới, nhưng thực chất bộ nhớ nằm ở **ma trận trọng số (các đường kết nối giữa các tầng)** chứ không phải số nút nơ-ron:

![Nhánh LoRA có số đường kết nối trọng số ít hơn rất nhiều so với mô hình gốc](../../images/guidebook/p137_1138.png)

#### 3) RAG
Cách hiệu quả để bổ sung tri thức mới qua 7 bước mà không cần sửa trọng số mô hình:

![7 bước hoạt động trong kiến trúc RAG](../../images/guidebook/p138_1145.png)

- **Bước 1–2:** Chia nhỏ và nhúng dữ liệu bổ sung vào Vector DB (chỉ làm một lần, sau đó chỉ chèn thêm phần cập nhật).
- **Bước 3–5:** Nhúng câu hỏi bằng cùng mô hình embedding và tìm láng giềng gần nhất trong Vector DB.
- **Bước 6–7:** Đưa câu hỏi gốc kèm các tài liệu truy xuất được vào LLM để sinh câu trả lời:

![Khái quát hóa Retrieval - Augmented - Generation](../../images/guidebook/p139_1153.png)

Tuy tiết kiệm sức mạnh tính toán vì không phải tinh chỉnh mô hình, RAG chuẩn vẫn có hạn chế như khó dùng cho bài toán **tóm tắt toàn bộ kho dữ liệu** vì bước similarity search chỉ lấy top ít đoạn phù hợp nhất.

### RAG vs REFRAG

Trong RAG cổ điển, phần lớn các đoạn văn được kéo về từ Vector DB thực chất không đóng góp ích lợi gì cho LLM nhưng vẫn tiêu tốn lượng lớn token, độ trễ và chi phí tính toán. Phương pháp **REFRAG** của Meta AI tái thiết kế quy trình bằng cách nén và lọc ngữ cảnh ngay ở cấp độ vector:

![Kiến trúc REFRAG nén chunk, dùng RL policy chọn lọc và chỉ bung các chunk quan trọng](../../images/guidebook/p141_1165.png)

- **Chunk compression (Nén chunk):** Mỗi chunk chỉ nén thành một embedding duy nhất thay vì hàng trăm token embeddings.
- **Relevance policy (Chính sách độ liên quan):** Một mô hình nhẹ huấn luyện bằng RL đánh giá các embedding nén và chỉ giữ lại các chunk thực sự liên quan.
- **Selective expansion (Giải nén có chọn lọc):** Chỉ các chunk được chọn mới bung ra đầy đủ token embeddings để đưa vào LLM; các chunk còn lại chỉ giữ dạng vector nén 1 chiều.

Theo bài báo nghiên cứu, REFRAG đạt tốc độ Time-to-First-Token nhanh hơn **30.85 lần**, mở rộng context window gấp **16 lần**, vượt LLaMA trên 16 bộ benchmark RAG trong khi giảm 2–4 lần số token ở decoder mà không hao hụt độ chính xác.

### RAG vs CAG (Cache-Augmented Generation)

Một điểm yếu của RAG là với mỗi truy vấn mới, hệ thống thường truy xuất và xử lý lặp lại cùng những tài liệu tĩnh ít thay đổi (như quy chế công ty, hướng dẫn chuẩn). **CAG (Cache-Augmented Generation)** khắc phục bằng cách lưu đệm (cache) trực tiếp phần tri thức tĩnh đó trong bộ nhớ Key–Value (**KV memory**) của mô hình; kết hợp **RAG + CAG** tạo thành kiến trúc hai tầng:

![Kết hợp RAG cho dữ liệu động và CAG (Prompt/KV Cache) cho dữ liệu tĩnh](../../images/guidebook/p143_1176.png)

- **Dữ liệu tĩnh ít đổi ("cold" / cacheable):** Được nạp một lần vào KV cache / Prompt caching (được hỗ trợ sẵn bởi OpenAI, Anthropic).
- **Dữ liệu động thường xuyên thay đổi ("hot" / retrievable):** Tiếp tục lấy theo thời gian thực qua Vector DB.

### RAG, Agentic RAG and AI Memory (Sự tiến hóa từ RAG tới Trí nhớ AI)

RAG chưa phải đích đến cuối cùng — **Bộ nhớ cho AI Agent (AI Memory)** mới là bước tiến tiếp theo:

![Tiến hóa 3 thế hệ: RAG (chỉ đọc 1 lượt) → Agentic RAG (chỉ đọc có suy luận) → AI Memory (đọc-ghi liên tục)](../../images/guidebook/p145_1189.png)

Mô hình tư duy tổng kết rất rõ ràng:
- **RAG (2020–2023):** Chỉ đọc (read-only), một lượt duy nhất (one-shot); dễ lấy nhầm ngữ cảnh.
- **Agentic RAG:** Vẫn chỉ đọc (read-only) qua gọi công cụ, nhưng Agent tự quyết khi nào cần tìm, tìm nguồn nào và tự kiểm chứng độ hữu ích của kết quả.
- **Agent Memory (AI Memory):** Hỗ trợ cả **đọc và ghi (read–write)** qua tool calls — giúp Agent nhớ sở thích người dùng, hội thoại cũ, sự kiện quan trọng và liên tục học hỏi cải thiện qua mọi lượt tương tác mà không cần huấn luyện lại trọng số.

---

## Chương 5: Kỹ thuật Ngữ cảnh (Context Engineering) *(trang 147–176)*

### What is Context Engineering? (Kỹ thuật ngữ cảnh là gì?)

Kỹ thuật ngữ cảnh (Context engineering) đang nhanh chóng trở thành một kỹ năng cốt lõi cho kỹ sư AI (AI engineers). Nó không còn chỉ là chuyện viết prompt khéo léo, mà là **sự điều phối có hệ thống (systematic orchestration) của ngữ cảnh**. Thực tế là đa phần các AI Agent hay ứng dụng LLM thất bại không phải vì mô hình kém, mà vì chúng thiếu đúng ngữ cảnh để thành công — chẳng hạn một quy trình RAG thường chiếm `80%` khâu truy xuất (retrieval) và chỉ `20%` khâu tạo sinh (generation):

![Quy trình RAG điển hình gồm 80% truy xuất ngữ cảnh và 20% tạo sinh](../../images/guidebook/p148_1206.png)

Do đó:
- Truy xuất tốt (Good retrieval) vẫn có thể chạy ổn với một LLM yếu.
- Nhưng truy xuất tệ (Bad retrieval) KHÔNG BAO GIỜ hiệu quả ngay cả với LLM tốt nhất.

Nếu hệ thống RAG không hoạt động tốt, rất có thể đó là vấn đề truy xuất ngữ cảnh. Cũng giống vậy, LLM không biết đọc suy nghĩ — chúng chỉ làm việc được với những gì bạn đưa cho chúng:

![Kỹ thuật ngữ cảnh cung cấp đúng thông tin, đúng công cụ, đúng định dạng](../../images/guidebook/p149_1213.png)

**Context engineering** là việc xây dựng các hệ thống động cung cấp:
- Đúng thông tin (The right information)
- Đúng công cụ (The right tools)
- Theo đúng định dạng (In the right format)

Nhờ vậy LLM hoàn thành tác vụ một cách hiệu quả. Vì sao prompting truyền thống không còn đủ? Prompt engineering chủ yếu tập trung vào chọn "từ khóa ma thuật", nhưng khi ứng dụng AI trở nên phức tạp, ngữ cảnh đầy đủ và có cấu trúc quan trọng hơn nhiều so với cách diễn đạt khéo léo. Dưới đây là 4 thành phần chính của một hệ thống kỹ thuật ngữ cảnh:
- **Luồng thông tin động (Dynamic information flow):** Ngữ cảnh đến từ nhiều nguồn — người dùng, lịch sử tương tác, dữ liệu ngoài và kết quả gọi công cụ (tool calls) — hệ thống cần tổng hợp chúng một cách thông minh.

![4 thành phần cốt lõi của hệ thống Context Engineering](../../images/guidebook/p150_1219.png)

- **Truy cập công cụ thông minh (Smart tool access):** Nếu AI cần thông tin hoặc hành động ngoài, hãy cấp đúng công cụ và định dạng đầu ra sao cho dễ tiêu hóa nhất.
- **Quản lý bộ nhớ (Memory management):** Ngữ cảnh ngắn hạn (short-term) tóm tắt hội thoại dài; dài hạn (long-term) ghi nhớ sở thích người dùng qua nhiều phiên.
- **Tối ưu định dạng (Format optimization):** Một thông báo lỗi ngắn gọn, mô tả rõ ràng luôn tốt hơn một khối JSON khổng lồ rối rắm.

Tóm lại: kỹ thuật ngữ cảnh giải quyết đúng nút thắt cổ chai thực sự — không nằm ở năng lực mô hình mà ở cách thiết kế kiến trúc thông tin (architecture of information).

### Context Engineering for Agents (Kỹ thuật ngữ cảnh cho AI Agents)

Nói ngắn gọn, context engineering là nghệ thuật và khoa học cung cấp đúng thông tin, theo đúng định dạng, tại đúng thời điểm cho LLM. Dưới đây là trích dẫn nổi tiếng của Andrej Karpathy về kỹ thuật ngữ cảnh:

![Trích dẫn của Andrej Karpathy về Context Engineering](../../images/guidebook/p151_1226.png)

Để hiểu kỹ thuật ngữ cảnh, trước hết cần hiểu nghĩa của "ngữ cảnh" (context). Các Agent ngày nay đã phát triển vượt xa chatbot thông thường; hình dưới tóm tắt 6 loại ngữ cảnh một Agent cần để hoạt động chuẩn xác:

![Tổng quan các lớp ngữ cảnh đầu vào cho Agent](../../images/guidebook/p152_1233.png)

- Chỉ dẫn (Instructions)
- Ví dụ mẫu (Examples)
- Tri thức nền (Knowledge)
- Bộ nhớ (Memory)
- Công cụ (Tools)
- Rào chắn an toàn (Guardrails)

Điều này cho thấy chỉ "prompt" đơn thuần cho Agent là không đủ — bạn phải thiết kế kỹ thuật cho toàn bộ đầu vào (context). Hãy hình dung theo cách sau:

![Phép ẩn dụ: LLM là CPU và Context Window là RAM](../../images/guidebook/p153_1241.png)

- Nếu **LLM là CPU**,
- Thì **cửa sổ ngữ cảnh (context window) chính là RAM**.

Bạn đang lập trình "RAM" đó với những chỉ dẫn hoàn hảo nhất cho AI của mình. Ta làm điều đó bằng 4 giai đoạn nền tảng của Context Engineering:

![4 giai đoạn của Context Engineering: Writing, Reading/Selecting, Compressing, Isolating](../../images/guidebook/p154_1248.png)

- Viết ngữ cảnh (Writing Context)
- Đọc / Chọn lọc ngữ cảnh (Reading / Selecting Context)
- Nén ngữ cảnh (Compressing Context)
- Cô lập ngữ cảnh (Isolating Context)

Hãy tìm hiểu từng giai đoạn một:

#### 1) Writing context (Ghi ngữ cảnh)
Ghi ngữ cảnh nghĩa là lưu thông tin ra ngoài cửa sổ ngữ cảnh (context window) để giúp Agent thực hiện tác vụ:

![Giai đoạn Writing context ra bộ nhớ ngoài và state object](../../images/guidebook/p155_1255.png)

Bạn có thể ghi ra bộ nhớ dài hạn (lưu bền vững qua các phiên), bộ nhớ ngắn hạn (trong phiên hiện tại) hoặc một đối tượng trạng thái (`state object`).

#### 2) Read context (Đọc / Truy xuất ngữ cảnh)
Đọc ngữ cảnh nghĩa là kéo thông tin liên quan ngược vào cửa sổ ngữ cảnh để giúp Agent làm việc:

![Giai đoạn Read context từ tools, memory và vector DB](../../images/guidebook/p155_1256.png)

Ngữ cảnh này có thể lấy từ công cụ (tool), bộ nhớ (memory) hoặc cơ sở tri thức (knowledge base — tài liệu, vector DB).

#### 3) Compressing context (Nén ngữ cảnh)
Nén ngữ cảnh nghĩa là chỉ giữ lại các token thực sự cần thiết cho tác vụ:

![Giai đoạn Compressing context loại bỏ token dư thừa bằng tóm tắt](../../images/guidebook/p156_1264.png)

Ngữ cảnh truy xuất về thường chứa thông tin trùng lặp hoặc dư thừa (đặc biệt sau nhiều lượt gọi tool), làm tăng số token và chi phí; tóm tắt ngữ cảnh (context summarization) giúp giải quyết vấn đề này.

#### 4) Isolating context (Cô lập ngữ cảnh)
Cô lập ngữ cảnh nghĩa là chia tách ngữ cảnh thành các không gian riêng để giúp Agent làm việc tập trung:

![Giai đoạn Isolating context cho từng sub-agent hoặc sandbox](../../images/guidebook/p156_1265.png)

Các cách phổ biến gồm: dùng nhiều sub-agent mỗi agent giữ ngữ cảnh riêng, dùng môi trường sandbox để lưu/chạy code, và dùng đối tượng trạng thái (`state object`). Khi xây dựng quy trình context engineering, bạn đang xây một đường ống ngữ cảnh để LLM luôn thấy đúng thông tin, đúng định dạng vào đúng thời điểm.

### 6 Types of Contexts for AI Agents (6 Loại ngữ cảnh cho AI Agents)

Một LLM yếu vẫn có thể làm việc ổn với ngữ cảnh chuẩn, nhưng một LLM SOTA tối tân nhất cũng không bao giờ bù đắp nổi cho một ngữ cảnh thiếu hụt. Dưới đây là mô hình tư duy cho **6 loại ngữ cảnh** đối với Agents:

![Mô hình tư duy 6 lớp ngữ cảnh cho AI Agents](../../images/guidebook/p157_1273.png)

#### 1) Instructions (Chỉ thị)
Định nghĩa rõ AI là ai, làm vì mục đích gì và hành xử thế nào:
- **Ai (Who):** Vai trò của Agent (PM, nhà nghiên cứu, trợ lý lập trình).
- **Tại sao (Why):** Mục tiêu, động lực, kết quả mong muốn.
- **Như thế nào (How):** Các bước, giọng điệu, định dạng, ràng buộc.

#### 2) Examples (Ví dụ mẫu)
Cho mô hình thấy thế nào là làm tốt và làm tệ: gồm các mẫu hành vi, ví dụ có cấu trúc hoặc phản mẫu (anti-patterns), vì mô hình học từ ví dụ tốt hơn hẳn quy tắc xuông.

#### 3) Knowledge (Tri thức)
Nạp tri thức nghiệp vụ chuyên ngành (quy trình kinh doanh, API, mô hình dữ liệu, workflow) để nối liền khoảng cách giữa dự đoán chữ và ra quyết định nghiệp vụ.

#### 4) Memory (Bộ nhớ)
Giúp Agent nhớ những gì đã làm trước đây qua các phiên:
- **Ngắn hạn (Short-term):** Các bước suy luận hiện tại, lịch sử chat.
- **Dài hạn (Long-term):** Sự kiện, tri thức công ty, sở thích người dùng.

#### 5) Tools (Công cụ)
Mở rộng sức mạnh của Agent vượt ra ngoài ngôn ngữ để tác động thế giới thật; mỗi công cụ gồm tham số (parameters), đầu vào (inputs) và ví dụ cách dùng — quyết định mức độ chính xác khi gọi API ngoài.

#### 6) Tool Results (Kết quả từ công cụ)
Đưa ngược kết quả trả về từ công cụ vào lại mô hình để hỗ trợ tự sửa lỗi (self-correction), thích nghi và ra quyết định động.

### Build a Context Engineering workflow (Xây dựng quy trình Context Engineering đa nguồn)

Chúng ta sẽ xây dựng một trợ lý nghiên cứu đa tác tử (multi-agent research assistant) thu thập ngữ cảnh từ 4 nguồn: **Tài liệu (Documents)**, **Bộ nhớ (Memory)**, **Tìm kiếm Web (Web search)** và **ArXiv**. Quy trình hoạt động như sau:

![Kiến trúc quy trình Context Engineering tổng hợp 4 nguồn dữ liệu](../../images/guidebook/p159_1285.png)

- Người dùng gửi câu truy vấn.
- Lấy ngữ cảnh từ tài liệu, web, ArXiv API và bộ nhớ.
- Chuyển ngữ cảnh tổng hợp qua một Agent lọc nhiễu.
- Chuyển ngữ cảnh đã lọc sang Agent khác để sinh câu trả lời cuối cùng.
- Lưu phản hồi cuối vào bộ nhớ.

Bộ công nghệ (Tech stack) gồm **Tensorlake**, **Zep**, **Firecrawl**, **Milvus** và **CrewAI**:

![Bộ công nghệ 5 thành phần xây dựng hệ thống Context Engineering](../../images/guidebook/p160_1292.png)

#### #1) Crew flow (Luồng điều phối CrewAI)
Theo cách tiếp cận từ trên xuống (top-down), sơ đồ mã nguồn của luồng xử lý như sau:

![Định nghĩa luồng Flow tổng quát trong CrewAI](../../images/guidebook/p161_1300.png)

*(Lưu ý đây là một trong nhiều bản thiết kế khả dĩ; pipeline thực tế thay đổi theo bài toán).*

#### #2) Prepare data for RAG (Chuẩn bị dữ liệu RAG với Tensorlake)
Dùng `Tensorlake` chuyển tài liệu phức tạp thành các đoạn Markdown sẵn sàng cho RAG theo từng mục:

![Code dùng Tensorlake phân tích tài liệu thành chunks Markdown](../../images/guidebook/p162_1307.png)

Dữ liệu trích xuất có thể nhúng thẳng vào Vector DB mà không cần tiền xử lý phức tạp.

#### #3) Indexing and retrieval (Đánh chỉ mục & truy xuất với Milvus)
Lưu các chunk kèm metadata vào cơ sở dữ liệu vector tự vận hành **Milvus**, rồi truy xuất `top-k` chunk tương đồng nhất với câu hỏi:

![Code lưu và truy vấn Top-K chunks trong Milvus Vector Database](../../images/guidebook/p163_1314.png)

#### #4) Build memory layer (Xây dựng lớp bộ nhớ với Zep)
`Zep` đóng vai trò lớp bộ nhớ cốt lõi, dựng **đồ thị tri thức theo thời gian (temporal knowledge graph)** để tổ chức và truy xuất ngữ cảnh từ lịch sử hội thoại và dữ liệu người dùng:

![Code tích hợp lớp bộ nhớ Zep](../../images/guidebook/p164_1321.png)

#### #5) Firecrawl web search (Tìm kiếm web với Firecrawl)
Dùng tìm kiếm web của `Firecrawl` (`v2` thu thập nhanh và sạch) để biến mọi trang web liên quan tin tức mới nhất thành dữ liệu sẵn cho LLM:

![Code tìm kiếm và thu thập dữ liệu Web với Firecrawl](../../images/guidebook/p165_1328.png)

#### #6) ArXiv API search (Tra cứu bài báo ArXiv)
Gọi `ArXiv API` để lấy kết quả nghiên cứu khoa học liên quan tới câu hỏi:

![Code truy vấn bài báo nghiên cứu qua ArXiv API](../../images/guidebook/p166_1335.png)

#### #7) Filter context (Lọc nhiễu ngữ cảnh)
Đưa ngữ cảnh gộp qua Agent đánh giá ngữ cảnh để lọc bỏ đoạn không liên quan, rồi truyền phần tinh lọc sang Agent tổng hợp viết câu trả lời:

![Code Agent lọc ngữ cảnh và Agent tổng hợp câu trả lời](../../images/guidebook/p167_1342.png)

#### #8) Kick off the workflow (Chạy quy trình & Giao diện Streamlit)
Cuối cùng khởi chạy quy trình với một truy vấn thực tế (trong ví dụ, công cụ RAG từ Tensorlake cung cấp nguồn ngữ cảnh sát nhất):

![Khởi chạy Context Engineering Flow và xem nguồn truy xuất](../../images/guidebook/p168_1349.png)

Hệ thống cũng được chuyển thành ứng dụng **Streamlit** trực quan:

![Giao diện ứng dụng Streamlit hiển thị câu trả lời kèm trích dẫn nguồn](../../images/guidebook/p168_1350.png)

Ứng dụng cung cấp trích dẫn (citations) kèm đường dẫn, metadata và thông tin chi tiết về các nguồn ngữ cảnh liên quan.

### Context Engineering in Claude Skills (Kỹ thuật ngữ cảnh trong Claude Skills)

**Claude Skills** là cơ chế của Anthropic giúp cung cấp cho Agent những năng lực tái sử dụng bền vững mà không làm quá tải cửa sổ ngữ cảnh. Để mở rộng lên hàng trăm kỹ năng mà không đụng trần giới hạn token, Skills sử dụng hệ thống quản lý ngữ cảnh **3 tầng nạp tuần tự (Progressive Loading)**:

![Kiến trúc 3 tầng nạp ngữ cảnh dần trong Claude Skills](../../images/guidebook/p170_1364.png)

- **Layer 1 – Main Context (Ngữ cảnh chính):** Luôn được nạp, chứa cấu hình dự án.
- **Layer 2 – Skill Metadata (Siêu dữ liệu kỹ năng):** Chỉ gồm phần đầu `YAML frontmatter`, khoảng 2–3 dòng (`< 200 tokens`).
- **Layer 3 – Active Skill Context (Ngữ cảnh kỹ năng kích hoạt):** File `SKILL.md` và tài liệu liên quan chỉ nạp khi cần; các file phụ trợ như script hoặc template chỉ đọc trực tiếp lúc thực thi mà không tốn token nạp sẵn.

#### Skills as SOPs for Agents (Skills như Quy trình vận hành chuẩn cho Agents)
Hãy xem mỗi Skill như một quy trình đóng gói sẵn (**SOP** — Operating Manual): thay vì giải thích lại các bước, ví dụ, ràng buộc và trường hợp biên mỗi lượt chạy, bạn định nghĩa một lần và tái sử dụng mãi mãi.

#### Anatomy of a Skill (Giải phẫu một Skill)
Một Skill đơn giản là một thư mục chứa file `skill.md` gồm hai phần (`YAML Front Matter` nhỏ gọn để Claude nhận biết khi nào kích hoạt + `Skill Body` chứa hướng dẫn chi tiết) cùng tùy chọn các thư mục `scripts/`, `templates/`, `references/`.

#### How Skills Fit Into the Agent Architecture & Building Your Own Skills
Skills bổ trợ thay vì thay thế Projects, MCP và Subagents: Projects tổ chức workspace, MCP nối công cụ/dịch vụ ngoài, Subagents xử lý suy luận ủy quyền, còn Skills đóng gói tri thức quy trình dùng chung cho tất cả. Để tạo một Skill: xác định quy trình lặp lại → tạo thư mục & file `skill.md` → viết YAML frontmatter + hướng dẫn Markdown → thêm script/ví dụ → nén zip tải lên hoặc dùng ngay `Skill Creator`.

### Manual RAG Pipeline vs Agentic Context Engineering

Hãy tưởng tượng bạn có dữ liệu phân tán trên nhiều dịch vụ (`Gmail`, `Google Drive`, `Linear`, `Calendar`, `Slack`...). Cách làm kiểu đồ án cuối tuần là "nhúng toàn bộ vào Vector DB rồi chạy RAG" — chỉ chạy ổn với nguồn tĩnh:

![Bài toán truy xuất ngữ cảnh đa ứng dụng phân tán](../../images/guidebook/p172_1376.png)

Nhưng xét câu hỏi thực tế: *"Việc gì đang chặn dự án văn phòng Chicago và cuộc họp tiếp theo là khi nào?"* — câu trả lời nằm rải rác ở Linear (blockers), Calendar (lịch họp), Gmail (email) và Slack (thảo luận); không một RAG ngây thơ nào xử lý được!

![So sánh Manual RAG đơn giản với Agentic Context Engineering đa nguồn](../../images/guidebook/p173_1383.png)

Để giải bài toán này cần một hệ thống truy xuất ngữ cảnh Agentic gồm 3 tầng:
- **Ingestion layer (Tầng nạp dữ liệu):** Xử lý xác thực đa ứng dụng, tách cấu trúc từng loại dữ liệu (email khác code khác lịch), phát hiện cập nhật và làm mới embedding không cần re-index toàn bộ.
- **Retrieval layer (Tầng truy xuất):** Mở rộng truy vấn mơ hồ, định tuyến đúng nguồn dữ liệu, kết hợp tìm kiếm ngữ nghĩa + từ khóa + đồ thị, kiểm tra phân quyền người dùng (ACL) và cân nhắc độ mới dữ liệu.
- **Generation layer (Tầng tạo sinh):** Tạo câu trả lời kèm trích dẫn nguồn (citation-backed).

Đây là cách các ông lớn (Google Vertex AI Search, Microsoft 365, AWS Q Business) xây dựng, và được mã nguồn mở hóa trong framework **Airweave** hỗ trợ 30+ ứng dụng và CSDL:

![Kiến trúc 3 tầng của Airweave kết nối hơn 30 ứng dụng](../../images/guidebook/p175_1395.png)

Airweave lo trọn từ xác thực ứng dụng, tách dữ liệu, kết hợp tìm kiếm tới đồng bộ thời gian thực. Ví dụ khi phát hiện dữ liệu thay đổi, nếu chỉ so dấu thời gian (`timestamp`), hệ thống dễ tính lại embedding vô ích khi chỉ có phân quyền thay đổi chứ nội dung không đổi:

![Vấn đề so sánh Timestamp truyền thống và giải pháp Hashing theo từng nguồn](../../images/guidebook/p175_1396.png)

`Airweave` giải quyết bằng kỹ thuật băm chuyên biệt theo nguồn (**source-specific hashing**: entity-level hashing, file content hashing, cursor-based syncing). Thông điệp cốt lõi: truy xuất ngữ cảnh cho Agent là bài toán **hạ tầng đồng bộ và tìm kiếm lai**, chứ không đơn thuần là chọn embedding model.

---

## Chương 6: Tác tử AI (AI Agents) *(trang 177–264)*

### What is an AI Agent? (Tác tử AI là gì?)

Hãy tưởng tượng bạn muốn lập báo cáo xu hướng nghiên cứu AI mới nhất. Nếu dùng LLM thông thường, bạn sẽ phải tự làm từng bước: hỏi tóm tắt bài báo → thấy thiếu nguồn nên hỏi tiếp → phát hiện một số nguồn lỗi thời lại phải sửa prompt nhiều vòng. Bạn chính là người điều phối mọi quyết định.

![Quy trình thủ công nhiều bước khi dùng LLM truyền thống](../../images/guidebook/p178_1416.png)

Giờ hãy xem **AI Agents** xử lý khác biệt thế nào:
- Một **Research Agent** tự động tìm kiếm và truy xuất các bài báo liên quan từ arXiv, Semantic Scholar hay Google Scholar.

![Research Agent tự động tìm và truy xuất bài báo khoa học](../../images/guidebook/p179_1422.png)

- Một **Filtering Agent** quét danh sách bài báo để lọc ra công trình quan trọng dựa trên trích dẫn, ngày xuất bản và từ khóa.

![Filtering Agent sàng lọc bài báo theo tiêu chí](../../images/guidebook/p179_1423.png)

- Một **Summarization Agent** rút trích các điểm chính thành bản tóm tắt dễ đọc.

![Summarization Agent tóm tắt nội dung cốt lõi](../../images/guidebook/p179_1424.png)

- Một **Formatting Agent** trình bày báo cáo hoàn chỉnh theo bố cục chuyên nghiệp:

![Formatting Agent hoàn thiện báo cáo chuyên nghiệp](../../images/guidebook/p180_1431.png)

Ở đây, các AI Agent không chỉ tự thực thi trọn quy trình đầu cuối mà còn tự tinh chỉnh đầu ra mà không cần con người can thiệp từng bước:

![Hệ thống đa Agent phối hợp hoàn chỉnh không cần can thiệp từng bước](../../images/guidebook/p180_1432.png)

Phát biểu chính thức: **AI Agents** là các hệ thống tự trị (autonomous systems) có khả năng suy luận, tư duy, lập kế hoạch, tự tìm ra nguồn phù hợp để trích xuất thông tin khi cần, thực hiện hành động và tự sửa lỗi khi có sự cố.

### Agent vs LLM vs RAG

![So sánh trực quan Agent vs LLM vs RAG](../../images/guidebook/p181_1438.png)

Phép so sánh đơn giản:
- **LLM** là bộ não.
- **RAG** là việc nạp thêm thông tin mới cho bộ não đó.
- **Agent** là người ra quyết định — biết lập kế hoạch và hành động bằng bộ não cùng các công cụ.

#### LLM (Large Language Model)
Một LLM như GPT-4 được huấn luyện trên kho văn bản khổng lồ: nó suy luận, sinh chữ và tóm tắt giỏi nhưng chỉ dùng tri thức tĩnh sẵn có từ lúc huấn luyện, không thể tự mở web hay gọi API lấy dữ liệu mới:

![LLM xử lý độc lập dựa trên tri thức huấn luyện tĩnh](../../images/guidebook/p181_1439.png)

#### RAG (Retrieval-Augmented Generation)
RAG nâng cấp LLM bằng cách lấy tài liệu ngoài (từ Vector DB, công cụ tìm kiếm) đưa làm ngữ cảnh trước khi trả lời — giúp mô hình nắm bắt thông tin cập nhật mà không phải huấn luyện lại:

![RAG bổ sung ngữ cảnh truy xuất ngoài trước khi LLM trả lời](../../images/guidebook/p182_1445.png)

#### Agent
Agent bổ sung **quyền tự chủ (autonomy)**: nó không chỉ đáp một câu hỏi mà tự quyết định chuỗi bước tiếp theo — có nên gọi công cụ, tìm web, tóm tắt hay lưu dữ liệu không:

![Agent tự chủ lập kế hoạch, chọn công cụ và điều phối quy trình](../../images/guidebook/p182_1446.png)

### Building blocks of AI Agents (6 Khối xây dựng AI Agents)

Có **6 khối nền tảng (building blocks)** giúp AI Agent trở nên đáng tin cậy, thông minh và hữu ích trong thực tế: `1) Role-playing`, `2) Focus`, `3) Tools`, `4) Cooperation`, `5) Guardrails`, `6) Memory`.

#### 1) Role-playing (Đóng vai)
Một trong những cách đơn giản nhất để nâng hiệu năng Agent là giao cho nó một vai trò cụ thể và rõ ràng:

![Gán vai trò chuyên biệt giúp Agent trả lời chuẩn xác theo ngữ cảnh](../../images/guidebook/p183_1452.png)

Một trợ lý chung chung thường trả lời mơ hồ, nhưng khi định nghĩa là *"Luật sư hợp đồng cao cấp"*, nó trả lời sắc sảo đúng ngữ cảnh pháp lý vì vai trò định hình cách suy luận và truy xuất.

#### 2) Focus / Tasks (Tập trung / Nhiệm vụ)
Sự tập trung là chìa khóa giảm ảo giác (hallucinations) và tăng độ chính xác; nhồi quá nhiều nhiệm vụ hay dữ liệu vào một Agent sẽ gây rối loạn:

![Tách tác vụ tập trung cho nhiều Agent chuyên biệt thay vì dồn vào một Agent](../../images/guidebook/p184_1458.png)

Ví dụ Agent marketing chỉ nên phụ trách thông điệp và giọng điệu, tách biệt với Agent định giá hay phân tích thị trường — các Agent chuyên biệt hóa luôn đạt kết quả tốt hơn.

#### 3) Tools (Công cụ)
Agent thông minh hơn nhờ dùng đúng công cụ, nhưng **nhiều công cụ hơn không đồng nghĩa kết quả tốt hơn**:

![Chọn lọc đúng công cụ cần thiết giúp tránh gây nhiễu cho Agent](../../images/guidebook/p185_1465.png)

Ví dụ Agent nghiên cứu chỉ cần tìm kiếm web, mô hình tóm tắt và quản lý trích dẫn — nhét thêm nhận dạng giọng nói hay sandbox chạy code chỉ làm nó phân tâm.

##### #3.1) Custom tools (Xây dựng công cụ tùy chỉnh trong CrewAI)
`CrewAI` hỗ trợ sẵn nhiều công cụ tích hợp cho Agents:

![Danh sách các công cụ hỗ trợ sẵn trong CrewAI](../../images/guidebook/p186_1471.png)

Tuy nhiên đôi lúc ta cần tự tạo công cụ riêng — chẳng hạn xây công cụ quy đổi tỷ giá ngoại tệ thời gian thực trong CrewAI bằng API ngoài (`exchangerate-api.com`) thay vì để LLM đoán mò tỷ giá. Đầu tiên cài gói `crewai-tools`:

![Cài đặt thư viện crewai-tools](../../images/guidebook/p187_1477.png)

Khai báo API key miễn phí trong tệp `.env`:

![Cấu hình API Key trong tệp .env](../../images/guidebook/p187_1478.png)

Thực hiện các câu lệnh import chuẩn:

![Import BaseTool, Pydantic BaseModel và thư viện CrewAI](../../images/guidebook/p187_1479.png)

Định nghĩa lược đồ các trường đầu vào kỳ vọng bằng `Pydantic`:

![Định nghĩa Input Schema bằng Pydantic cho công cụ quy đổi tiền tệ](../../images/guidebook/p187_1480.png)

Định nghĩa lớp `CurrencyConverterTool` kế thừa `BaseTool`:

![Khai báo lớp CurrencyConverterTool kế thừa BaseTool](../../images/guidebook/p188_1487.png)

Mỗi công cụ cần cài đặt phương thức `_run` thực thi khi Agent gọi tới (kèm xử lý lỗi nếu request thất bại hay mã tiền tệ sai):

![Cài đặt phương thức _run gọi API tỷ giá và xử lý lỗi](../../images/guidebook/p188_1488.png)

Định nghĩa Agent `currency_analyst` và gắn `CurrencyConverterTool`:

![Khởi tạo Agent currency_analyst kèm công cụ tùy chỉnh](../../images/guidebook/p188_1489.png)

Giao nhiệm vụ (`Task`) cho Agent phân tích tỷ giá:

![Định nghĩa Task cho currency_analyst](../../images/guidebook/p189_1495.png)

Tạo `Crew` gắn Agent và Task rồi thực thi:

![Khởi tạo Crew và chạy kickoff()](../../images/guidebook/p189_1496.png)

Kết quả đầu ra in ra hoàn toàn chính xác theo tỷ giá thật:

![Kết quả thực thi trả về tỷ giá quy đổi chính xác](../../images/guidebook/p189_1497.png)

##### #3.2) Custom tools via MCP (Tạo công cụ tùy chỉnh qua MCP Server)
Bước nâng cao hơn là tách công cụ thành một **MCP tool server** độc lập để nhiều Agent và luồng công việc khác nhau dùng chung được. Trước hết cài đặt các gói cần thiết:

![Cài đặt các gói cho MCP server và CrewAI adapter](../../images/guidebook/p190_1503.png)

Tiếp tục cấu hình khóa ExchangeRate-API trong `.env`:

![Tệp .env cho MCP Server](../../images/guidebook/p190_1504.png)

Viết tệp `server.py` phơi bày công cụ quy đổi tiền tệ qua các lệnh import chuẩn:

![Import thư viện FastMCP và requests trong server.py](../../images/guidebook/p190_1505.png)

Nạp biến môi trường và khởi tạo `MCP server`:

![Khởi tạo instance MCP Server và nạp biến môi trường](../../images/guidebook/p191_1511.png)

Định nghĩa logic công cụ bằng decorator `@mcp.tool()`:

![Đăng ký hàm convert_currency bằng decorator @mcp.tool()](../../images/guidebook/p191_1512.png)

Khởi chạy server ở cuối script để phục vụ qua chuẩn **SSE** tại `http://localhost:8081/sse`:

![Chạy MCP Server qua giao thức SSE trên cổng 8081](../../images/guidebook/p191_1513.png)

Phía CrewAI Agent, import `Agent, Task, Crew` và `MCPServerAdapter` để kết nối tới MCP Server từ xa:

![Import MCPServerAdapter trong CrewAI client](../../images/guidebook/p192_1520.png)

Khai báo tham số trỏ tới địa chỉ `http://localhost:8081/sse` của MCP server đang chạy:

![Cấu hình tham số kết nối MCPServerAdapter](../../images/guidebook/p192_1521.png)

Gắn công cụ `convert_currency` khám phá từ MCP Server cho Agent như công cụ cục bộ:

![Gán công cụ MCP vào Agent CrewAI](../../images/guidebook/p193_1528.png)

Định nghĩa mô tả nhiệm vụ (`Task`):

![Giao Task sử dụng công cụ từ xa cho Agent](../../images/guidebook/p193_1529.png)

Tạo `Crew`, truyền đầu vào và chạy thực thi:

![Tạo Crew và gọi kickoff với input](../../images/guidebook/p193_1530.png)

In kết quả kiểm chứng hoàn chỉnh:

![Kết quả đầu ra khi CrewAI gọi công cụ qua MCP Server](../../images/guidebook/p193_1531.png)

#### 4) Cooperation (Hợp tác đa tác tử)
Hệ thống đa tác tử (multi-agent) đạt hiệu quả cao nhất khi các Agent phối hợp và phản biện chéo lẫn nhau (ví dụ trong tài chính: một Agent thu thập dữ liệu, một Agent đánh giá rủi ro, một Agent lập chiến lược, một Agent viết báo cáo):

![Cơ chế hợp tác và trao đổi phản hồi giữa các Agent chuyên biệt](../../images/guidebook/p194_1539.png)

#### 5) Guardrails (Hàng rào bảo vệ)
Không có ràng buộc bảo vệ, Agent có thể sinh ảo giác, lặp vô hạn (loop endlessly) hoặc gọi sai API. **Guardrails** áp đặt giới hạn gọi tool, điểm kiểm tra hợp lệ (validation checkpoints) và cơ chế dự phòng chuyển con người xử lý:

![Hàng rào bảo vệ Guardrails kiểm soát giới hạn gọi tool và chất lượng đầu ra](../../images/guidebook/p195_1545.png)

#### 6) Memory (Bộ nhớ)
Không có bộ nhớ, Agent quên sạch mọi ngữ cảnh sau mỗi phiên. Với bộ nhớ, Agent học từ lịch sử và cá nhân hóa trải nghiệm (gồm *Short-term memory*, *Long-term memory*, *Entity memory*):

![Tổng quan ba dạng bộ nhớ ngắn hạn, dài hạn và thực thể của Agent](../../images/guidebook/p196_1551.png)

### Memory Types in AI Agents & Importance of Memory (Phân loại bộ nhớ & Tầm quan trọng)

Tương tự trí nhớ con người, bộ nhớ dài hạn của Agent chia thành 3 loại:
- **Semantic (Ngữ nghĩa):** Lưu các sự thật và tri thức nền.
- **Episodic (Sự kiện):** Nhớ lại trải nghiệm hoặc chuỗi hành động hoàn thành nhiệm vụ trong quá khứ.
- **Procedural (Quy trình):** Học cách thực hiện kỹ năng (tương ứng prompt/chỉ dẫn đã nội tại hóa).

![Ba loại trí nhớ dài hạn: Semantic, Episodic và Procedural Memory](../../images/guidebook/p197_1557.png)

Loại bộ nhớ này cho phép học liên tục (continual learning) qua từng lượt tương tác mà không cần đụng tới trọng số LLM. Hãy so sánh một hệ thống **không có bộ nhớ**: ở lượt 1 người dùng nói màu yêu thích, sang lượt 2 Agent không hề biết gì (stateless):

![Agentic System không có Memory hoàn toàn vô trạng thái giữa các lượt](../../images/guidebook/p198_1563.png)

Ngược lại, với hệ thống **có bộ nhớ**, sang lượt 2 Agent nhớ ngay ngữ cảnh từ lượt 1:

![Agentic System có Memory ghi nhớ thông tin từ các lượt trước](../../images/guidebook/p198_1564.png)

Nếu thiếu bộ nhớ ngoài thực tế, mỗi lần trò chuyện đều bắt đầu từ trang giấy trắng:

![Tầm quan trọng của Memory giúp hệ thống nhận thức được ngữ cảnh](../../images/guidebook/p199_1572.png)

Xét sâu hơn về mặt kiến trúc, bộ nhớ Agent gồm 5 lớp phối hợp: `Short-Term Memory`, `Long-Term Memory`, `Entity Memory`, `Contextual Memory` và `User Memory`:

![Kiến trúc 5 loại Memory trong hệ thống Agent](../../images/guidebook/p199_1573.png)

Để mô phỏng trí nhớ, hệ thống phải quản lý ngữ cảnh một cách tường minh: chọn cái gì cần giữ, cái gì loại bỏ và cái gì cần truy xuất trước mỗi lần gọi mô hình:

![Quy trình chọn lọc, lưu giữ và truy xuất ngữ cảnh tạo nên trí nhớ Agent](../../images/guidebook/p200_1581.png)

Vì vậy, bộ nhớ không phải đặc tính tự nhiên của LLM — đó là **bài toán thiết kế hệ thống (system design problem)**.

### 5 Agentic AI Design Patterns (5 Mẫu thiết kế Agentic AI)

Hành vi tác tử cho phép LLM tự tinh chỉnh kết quả thông qua tự đánh giá, lập kế hoạch và hợp tác. Dưới đây là 5 mẫu thiết kế phổ biến nhất:

![Tổng quan 5 mẫu thiết kế Agentic AI](../../images/guidebook/p201_1589.png)

#### 1) Reflection pattern (Mẫu tự phản chiếu)

![Pattern 1: Reflection giúp Agent tự rà soát và sửa lỗi đầu ra](../../images/guidebook/p202_1595.png)

AI tự xem xét lại bài làm của mình để phát hiện lỗi sai và lặp lại việc chỉnh sửa cho đến khi đạt phản hồi chuẩn.

#### 2) Tool use pattern (Mẫu sử dụng công cụ)

![Pattern 2: Tool Use mở rộng khả năng qua Vector DB, Python và API](../../images/guidebook/p202_1596.png)

Công cụ cho phép LLM thu thập thông tin ngoài bằng cách truy vấn Vector DB, chạy script Python hoặc gọi API — không còn phụ thuộc hoàn toàn vào tri thức nội tại.

#### 3) ReAct – Reason and Act pattern (Mẫu Suy luận + Hành động)

![Pattern 3: Vòng lặp ReAct (Thought → Action → Observation)](../../images/guidebook/p203_1602.png)

`ReAct` kết hợp cả hai mẫu trên: Agent tự suy ngẫm (Thought) về kết quả đang có và dùng công cụ tương tác thế giới (Action) rồi quan sát phản hồi (Observation), lặp vòng cho đến khi tìm ra đáp án cuối — tương tự cách con người giải quyết vấn đề:

![Đối chiếu vòng lặp ReAct với quá trình suy luận giải quyết vấn đề của con người](../../images/guidebook/p203_1603.png)

Các framework như `CrewAI` mặc định dùng vòng lặp ReAct bên dưới (minh họa qua log suy nghĩ từng bước của Agent dưới đây):

![Log thực thi minh họa chuỗi Thought-Action-Observation của ReAct trong CrewAI](../../images/guidebook/p204_1609.png)

#### 4) Planning pattern (Mẫu lập kế hoạch)

![Pattern 4: Planning phân rã bài toán thành lộ trình các bước con](../../images/guidebook/p205_1616.png)

Thay vì giải bài toán trong một phát ăn ngay, AI lập lộ trình gồm các tác vụ con và mục tiêu rõ ràng (trong CrewAI bật bằng tham số `planning=True`).

#### 5) Multi-Agent pattern (Mẫu đa tác tử)

![Pattern 5: Multi-Agent gồm nhiều Agent chuyên trách cộng tác và ủy thác](../../images/guidebook/p205_1617.png)

Gồm nhiều Agent, mỗi Agent giữ vai trò, nhiệm vụ và bộ công cụ riêng, cùng phối hợp và ủy thác công việc (delegate) để hoàn thành mục tiêu cuối.

### ReAct Implementation from Scratch (Tự cài đặt ReAct từ đầu bằng Python)

Ta sẽ cài đặt một ReAct Agent hoàn chỉnh bằng hai cách: **chạy thủ công từng bước** để nhìn thấu bên trong và **tự động hóa hoàn toàn vòng lặp**.

#### #1) ReAct with manual execution (Thực thi ReAct thủ công từng bước)
Không dùng CrewAI hay LangChain, ta tự viết từ đầu bằng `litellm` (`pip install litellm`) làm lớp bọc nhẹ gọi OpenAI hoặc Ollama. Trước tiên nạp biến môi trường và import `completion`:

![Import litellm.completion và nạp API key](../../images/guidebook/p207_1629.png)

Tiếp theo định nghĩa lớp `Agent` (hoặc `MyAgent`) tối giản để giữ toàn bộ lịch sử hội thoại `self.messages` và `system prompt`:

![Định nghĩa lớp MyAgent lưu trữ system prompt và danh sách messages](../../images/guidebook/p207_1630.png)

- `system (str)`: System prompt đặt tính cách và ràng buộc hành vi cho Agent (đưa vào đầu danh sách dưới vai trò `"system"`).
- `self.messages`: Danh sách đóng vai trò bộ nhớ hội thoại qua nhiều lượt.

Định nghĩa phương thức `complete()` để nhận tin nhắn người dùng, gọi mô hình và lưu lại câu trả lời assistant:

![Phương thức complete() cập nhật lịch sử và gọi self.invoke()](../../images/guidebook/p208_1636.png)

Định nghĩa phương thức `invoke()` gọi trực tiếp tới `litellm.completion` (dùng `"openai/gpt-4o"`):

![Phương thức invoke() gọi litellm.completion với toàn bộ lịch sử messages](../../images/guidebook/p209_1643.png)

Chạy kiểm thử nhanh cuộc hội thoại nhớ ngữ cảnh qua 2 lượt:

![Kiểm thử hội thoại nhớ ngữ cảnh lượt 1 với MyAgent](../../images/guidebook/p209_1644.png)

Khi hỏi lại thông tin ở lượt trước, mô hình trả lời chính xác nhờ giữ đầy đủ `self.messages`:

![Kiểm thử hội thoại lượt 2 xác nhận Agent nhớ tin nhắn trước](../../images/guidebook/p210_1651.png)

Bây giờ tới phần trọng tâm: định nghĩa giao thức hành vi trong `system_prompt` cho mô hình ReAct:

![System Prompt định nghĩa giao thức Thought - PAUSE - Action - Observation - Answer](../../images/guidebook/p211_1657.png)

Đây không chỉ là câu prompt mà là một **giao thức hành vi (behavioral protocol)**: ép mô hình chạy trong vòng lặp và chỉ làm ĐÚNG MỘT việc mỗi lượt:
1. `Thought`: Độc thoại nội tâm suy nghĩ về câu hỏi.
2. `PAUSE`: Dừng lại chờ quyết định hành động.
3. `Action`: Chọn một công cụ từ danh sách cho phép (`math`, `lookup_population`).
4. `PAUSE`: Dừng chờ kết quả công cụ trả về.
5. `Observation`: Kết quả trả về do bộ điều khiển (controller/con người) đưa lại vào prompt.
Cuối vòng lặp khi đã đủ thông tin, mô hình xuất `Answer:` để kết thúc.

Sau khi có prompt chuẩn, ta cài đặt hai hàm công cụ Python (`math` và `lookup_population`):

![Cài đặt các hàm công cụ Python math và lookup_population](../../images/guidebook/p215_1679.png)

Bắt đầu phiên ReAct thủ công với câu hỏi *"What is the sum of the population of India and Japan?"*:

![Khởi tạo my_agent và gửi câu hỏi đầu tiên](../../images/guidebook/p215_1680.png)

Lượt 1 cho ra `Thought: I need to find the population of India first.`. Ta chưa cần nhập gì thêm mà chỉ gọi tiếp `my_agent.complete()`:

![Gọi my_agent.complete() để đi tiếp Lượt 2](../../images/guidebook/p216_1686.png)

Lượt 2 cho ra `PAUSE`. Lại gọi tiếp `my_agent.complete()`:

![Gọi my_agent.complete() để đi tiếp Lượt 3](../../images/guidebook/p216_1686.png)

Lượt 3 cho ra `Action: lookup_population: India`. Ta tiếp tục gọi `my_agent.complete()` để qua `PAUSE` lượt 4:

![Gọi my_agent.complete() để đi tiếp Lượt 4](../../images/guidebook/p216_1686.png)

Tới lượt 4 mô hình trả về `PAUSE` chờ kết quả công cụ — ta can thiệp chạy hàm và truyền `Observation` vào:

![Chạy công cụ cho Ấn Độ và truyền Observation vào complete()](../../images/guidebook/p217_1693.png)

Lượt 5 Agent sinh `Thought: Now I need to find the population of Japan.`. Ta lại gọi tiếp `my_agent.complete()` cho lượt 6 (`PAUSE`):

![Gọi complete() chuyển tiếp sang Lượt 6](../../images/guidebook/p216_1686.png)

Lượt 6 trả về `PAUSE`, gọi tiếp cho lượt 7 (`Action: lookup_population: Japan`):

![Gọi complete() chuyển tiếp sang Lượt 7](../../images/guidebook/p216_1686.png)

Tới lúc truyền `Observation` dân số Nhật Bản cho Agent:

![Chạy công cụ cho Nhật Bản và truyền Observation](../../images/guidebook/p219_1704.png)

Lượt 8 Agent sinh `Thought` cần cộng hai dân số lại. Gọi tiếp `complete()` để nhận `Action: math: 1400000000 + 125000000`:

![Gọi complete() nhận lệnh tính toán math](../../images/guidebook/p216_1686.png)

Và gọi tiếp `complete()` lần nữa qua `PAUSE` lượt 10:

![Gọi complete() tới PAUSE lượt 10](../../images/guidebook/p216_1686.png)

Cuối cùng ta tính phép cộng và truyền `Observation` kết quả cho Agent:

![Chạy hàm math và đưa kết quả tổng vào complete()](../../images/guidebook/p220_1710.png)

Lượt 11 Agent chốt câu trả lời cuối: `Answer: The sum of the population of India and the population of Japan is 1,525,000,000.`.

##### #2) ReAct without manual execution (Tự động hóa vòng lặp ReAct bằng Python)
Bây giờ ta loại bỏ bước can thiệp thủ công bằng cách viết hàm điều khiển `agent_loop()` thực hiện toàn bộ chu trình: gửi câu hỏi → đọc `Thought`/`Action` → tự động gọi hàm Python ngoài → bơm lại `Observation` → dừng khi thấy `Answer:`. Toàn bộ mã nguồn như sau:

![Toàn bộ mã nguồn hàm agent_loop() tự động hóa vòng lặp ReAct](../../images/guidebook/p222_1721.png)

Hãy mổ xẻ từng phần của vòng lặp: hàm `agent_loop()` nhận tham số (parameters) `query` (câu hỏi ngôn ngữ tự nhiên) và `system_prompt` (giao thức ReAct đã định nghĩa). Bên trong hàm, ta khởi tạo `MyAgent` và từ điển công cụ khả dụng `known_actions` (tên khóa phải khớp chính xác với tên Agent gọi sau `Action:`):

![Khởi tạo đối tượng MyAgent và từ điển known_actions](../../images/guidebook/p223_1727.png)

Tiếp theo ta khai báo các biến trạng thái `current_prompt` (chuỗi sẽ gửi cho LLM ở lượt tới) và `previous_step` (theo dõi giai đoạn vừa qua để kiểm soát luồng), rồi chạy vòng lặp suy luận cho tới khi xuất hiện `Answer:`:

![Khởi tạo biến trạng thái và điều kiện dừng vòng lặp theo từ khóa Answer:](../../images/guidebook/p224_1733.png)

Trong mỗi vòng lặp, ta truyền `current_prompt` vào Agent:

![Gửi current_prompt tới MyAgent để lấy phản hồi lượt hiện tại](../../images/guidebook/p225_1740.png)

`current_prompt` có thể là câu hỏi ban đầu, chuỗi rỗng (để Agent tiếp tục bước kế) hoặc một `Observation` trả về từ công cụ:

![Xử lý các trường hợp giá trị của current_prompt](../../images/guidebook/p225_1741.png)

Sau khi in phản hồi để theo dõi, nếu Agent đã xuất câu trả lời cuối `Answer:`, ta thoát (`break`) khỏi vòng lặp; nếu gặp dòng `Thought:`, ta ghi nhận bước `"Thought"` và gán `current_prompt = ""` để sang lượt `PAUSE` kế tiếp:

![Kiểm tra điều kiện Answer: để dừng và xử lý nhánh Thought:](../../images/guidebook/p226_1747.png)

Tiếp đó ta bắt từ khóa `PAUSE` đầu tiên ngay sau `Thought` và đi tiếp sang bước tiếp theo:

![Bắt bước PAUSE sau Thought](../../images/guidebook/p227_1753.png)

Nếu phát hiện dòng `Action:`, ta dùng biểu thức chính quy (**regex**) để tách tên công cụ và đối số (argument):

![Dùng Regex phân tích dòng Action: để tách tên công cụ và tham số](../../images/guidebook/p228_1759.png)

Ví dụ với `Action: lookup_population: India`, regex trích xuất ra công cụ `lookup_population` và đối số `India`:

![Ví dụ Regex trích xuất tên tool và argument từ chuỗi Action](../../images/guidebook/p229_1765.png)

Tiếp theo ta thực thi hàm Python tương ứng nếu tên công cụ hợp lệ và đóng gói kết quả thành chuỗi `Observation: ...` cho lượt kế (hoặc yêu cầu thử lại nếu công cụ không tồn tại):

![Thực thi hàm công cụ Python và định dạng kết quả thành Observation](../../images/guidebook/p230_1771.png)

Xong! Giờ có thể chạy thử hàm `agent_loop()` cho câu hỏi nhiều bước:

![Gọi thực thi hàm agent_loop() với truy vấn hoàn chỉnh](../../images/guidebook/p231_1777.png)

Đầu ra thu được hoàn toàn chính xác từ đầu tới cuối không cần con người can thiệp:

![Kết quả đầu ra tự động chính xác của agent_loop()](../../images/guidebook/p231_1778.png)

*Lưu ý thực tế:* bản cài đặt trên dùng regex và rẽ nhánh cứng — rất gọn để hiểu cơ chế ReAct bên trong nhưng **dễ vỡ (brittle)** ngoài thực tế (nếu LLM thừa khoảng trắng, sai hoa/thường hay gọi tên tool không tồn tại). Trong hệ thống production cần dùng structured JSON outputs / function calling chuẩn, kiểm tra hợp lệ tham số (validation), cơ chế thử lại (retries), xử lý ngoại lệ và guardrails.

### 5 Levels of Agentic AI Systems (5 Cấp độ của Hệ thống Agentic AI)

Hệ thống Agentic AI không chỉ sinh văn bản; chúng có thể ra quyết định, gọi hàm và vận hành quy trình tự chủ qua **5 cấp độ tăng dần**:

![5 cấp độ từ phản hồi cơ bản đến tác tử tự trị hoàn toàn](../../images/guidebook/p233_1790.png)

#### 1) Basic responder (Bộ phản hồi cơ bản)

![Cấp độ 1: Basic Responder](../../images/guidebook/p234_1796.png)

Con người dẫn dắt toàn bộ luồng xử lý; LLM chỉ đóng vai trò bộ đáp ứng chung nhận đầu vào và trả ra văn bản với ít quyền kiểm soát luồng chương trình.

#### 2) Router pattern (Mẫu bộ định tuyến)

![Cấp độ 2: Router Pattern](../../images/guidebook/p234_1797.png)

Con người định nghĩa sẵn các nhánh/hàm xử lý trong luồng; LLM quyết định phân loại để điều hướng yêu cầu vào đúng nhánh hoặc hàm tương ứng.

#### 3) Tool calling (Gọi công cụ)

![Cấp độ 3: Tool Calling](../../images/guidebook/p235_1803.png)

Con người cung cấp một tập công cụ (tools) cho LLM; mô hình tự quyết định khi nào dùng công cụ nào và truyền tham số (arguments) gì để hoàn thành tác vụ.

#### 4) Multi-agent pattern (Mẫu đa tác tử)

![Cấp độ 4: Multi-agent Pattern](../../images/guidebook/p235_1804.png)

Một Agent quản lý (manager agent) điều phối nhiều sub-agent và quyết định lặp các bước tiếp theo; con người thiết lập cấu trúc phân cấp, vai trò và công cụ của từng Agent, còn LLM kiểm soát luồng thực thi.

#### 5) Autonomous pattern (Mẫu tự trị)

![Cấp độ 5: Autonomous Pattern](../../images/guidebook/p236_1810.png)

Cấp độ tiên tiến nhất, trong đó LLM tự sinh và tự thực thi mã nguồn mới một cách độc lập như một lập trình viên AI tự chủ.

### 30 Must-Know Agentic AI Terms (30 Thuật ngữ Agentic AI cần nắm)

Dưới đây là từ điển 30 khái niệm quan trọng nhất để kết nối các mảnh ghép trong các framework như CrewAI, LangGraph hay AutoGen:

![30 thuật ngữ cốt lõi trong Agentic AI — Bảng tổng hợp phần đầu](../../images/guidebook/p237_1816.png)

- **Agent:** Thực thể AI tự chủ có khả năng cảm nhận, suy luận và hành động hướng tới mục tiêu.
- **Environment:** Thế giới hoặc hệ thống mà Agent hoạt động và tương tác bên trong.
- **Action:** Phản hồi hoặc tác vụ do Agent thực hiện dựa trên suy luận hoặc mục tiêu.
- **Observation:** Dữ liệu hoặc phản hồi đầu vào mà Agent nhận lại từ môi trường.
- **Goal:** Kết quả mong muốn mà Agent được thiết kế để đạt được.
- **LLMs:** Các mô hình ngôn ngữ lớn giúp Agent suy luận và sinh ngôn ngữ tự nhiên.
- **Tools:** Các API hoặc tiện ích mở rộng khả năng tương tác thế giới thực của Agent.
- **Evaluation:** Quá trình đánh giá mức độ hoàn thành mục tiêu của Agent.
- **Orchestration:** Sự điều phối và kiểm soát nhiều Agent cùng phối hợp giải quyết tác vụ phức tạp.
- **Multi-agent system:** Nhóm nhiều Agent hợp tác để đạt mục tiêu chung.
- **Human-in-the-loop (HITL):** Thiết lập cho phép con người can thiệp hoặc dẫn hướng quyết định của Agent.

![30 thuật ngữ cốt lõi trong Agentic AI — Bảng tổng hợp tiếp theo](../../images/guidebook/p238_1823.png)

- **Reflection:** Quá trình Agent tự đánh giá hành động của chính mình để cải thiện kết quả sau.
- **Planning:** Xác định trình tự các bước Agent cần làm để đi tới đích.
- **ReAct:** Khung kết hợp từng bước giữa suy luận (`Thought`) và hành động dùng công cụ (`Action`).
- **Feedback loop:** Chu trình liên tục thu thập kết quả, quan sát tác động và điều chỉnh hành động.
- **Context window:** Lượng thông tin tối đa mà Agent có thể xem xét cùng lúc.
- **System prompt:** Các chỉ dẫn nền bền vững quy định tính cách và quy tắc hành xử của Agent.
- **Few-shot learning:** Dạy Agent hành vi hoặc tác vụ mới chỉ qua vài ví dụ mẫu.
- **Hierarchical Agents:** Cấu trúc đa tầng nơi một Supervisor Agent giao việc cho các Sub-agent.
- **Short-term memory:** Ngữ cảnh tạm lưu trong phạm vi một phiên hoặc cuộc hội thoại.
- **Long-term memory:** Ngữ cảnh lưu bền vững xuyên suốt nhiều phiên để học tập và duy trì mạch.
- **Knowledge base:** Kho tri thức có cấu trúc dùng cho suy luận và ra quyết định.
- **Context engineering:** Thực hành thiết kế thông tin đầu vào để tối ưu đầu ra của Agent.
- **Guardrails:** Quy tắc hoặc ranh giới ngăn Agent thực hiện hành động nguy hại hay sai lệch.
- **Tool call:** Lời gọi API do Agent phát ra để thực hiện tác vụ cụ thể.
- **Guidelines:** Chính sách hoặc ràng buộc giữ hành vi Agent đi đúng định hướng.

![Thuật ngữ mở rộng: Guidelines và ARQ](../../images/guidebook/p239_1834.png)

- **ARQ (Attentive Reasoning Queries):** Phương pháp suy luận có cấu trúc từng bước theo truy vấn bám sát miền nghiệp vụ:

![Minh họa ARQ và hệ sinh thái giao thức](../../images/guidebook/p056_547.png)

- **MCP (Model Context Protocol):** Chuẩn kết nối thống nhất giữa Agent với công cụ, API và nguồn dữ liệu ngoài.
- **A2A (Agent-to-Agent):** Giao thức giúp các Agent giao tiếp và trao đổi dữ liệu trực tiếp với nhau.

![Minh họa MCP, A2A và Router trong hệ sinh thái Agentic](../../images/guidebook/p240_1846.png)

- **Router:** Cơ chế điều hướng tác vụ đến đúng Agent hoặc công cụ phù hợp nhất.

### 4 Layers of Agentic AI (4 Tầng kiến trúc của Agentic AI)

Hệ sinh thái Agentic AI được xếp tầng từ dưới lên trên — từ lớp lõi LLM tới lớp hạ tầng điều phối cao cấp:

![Kiến trúc 4 tầng từ LLM nền tảng tới Agentic Infrastructure](../../images/guidebook/p241_1859.png)

1. **LLMs (Foundation layer — Tầng nền tảng):** Các mô hình như GPT, DeepSeek gồm *Tokenization & tham số sinh (inference parameters)*, *Prompt engineering* và *LLM APIs*.
2. **AI Agents (Xây trên LLM):** Bọc quanh LLM để trao quyền tự chủ qua *Tool usage & function calling*, *Agent reasoning* (`ReAct`, `CoT`), *Task planning & decomposition* và *Memory management*.
3. **Agentic systems (Multi-agent systems — Hệ đa tác tử):** Kết hợp nhiều Agent qua *Inter-Agent communication* (ACP, A2A), *Routing & scheduling*, *State coordination*, *Multi-Agent RAG*, *Chuyên môn hóa vai trò* và các framework điều phối như `CrewAI`.
4. **Agentic Infrastructure (Tầng hạ tầng):** Bảo đảm độ ổn định, mở rộng và an toàn bằng *Observability & logging* (`DeepEval`/`Opik`), *Error handling & retries*, *Security & access control*, *Rate limiting & cost management*, *Workflow automation* và *Human-in-the-loop*.

### 7 Patterns in Multi-Agent Systems (7 Mẫu hình trong Hệ thống Đa tác tử)

Các Agent nguyên khối nhồi system prompt khổng lồ nhanh chóng bộc lộ giới hạn, nhường chỗ cho 7 mẫu kiến trúc điều phối đa tác tử (multi-agent orchestration):

![7 mẫu kiến trúc Multi-Agent: Parallel, Sequential, Loop, Router, Aggregator, Network, Hierarchical](../../images/guidebook/p244_1876.png)

1. **Parallel (Song song):** Mỗi Agent xử lý một tác vụ con độc lập (trích xuất dữ liệu, tìm web, tóm tắt) rồi gộp kết quả để giảm độ trễ.
2. **Sequential (Tuần tự):** Các Agent xử lý nối tiếp thành dây chuyền (một Agent viết code → một Agent review → một Agent triển khai).
3. **Loop (Vòng lặp):** Lặp qua lại để tự tinh chỉnh đầu ra cho đến khi đạt ngưỡng chất lượng mong muốn.
4. **Router (Định tuyến):** Một Agent điều phối phân loại câu hỏi để đẩy tới đúng Agent chuyên trách (`FinAgent`, `LawAgent`...).
5. **Aggregator (Tổng hợp):** Nhiều Agent đưa ra kết quả từng phần và một Agent trung tâm tổng hợp thành kết luận chung (rất phổ biến trong voting/RAG fusion).
6. **Network (Mạng lưới):** Không có phân cấp cứng, các Agent tự do trao đổi ngữ cảnh ngang hàng.
7. **Hierarchical (Phân cấp):** Một Planner/Manager Agent cấp cao phân việc, theo dõi tiến độ các worker và chốt quyết định cuối.

Tiêu chí chọn mẫu không phải cái nào "ngầu" nhất, mà là **giảm thiểu ma sát giao tiếp** để hai Agent không làm trùng việc và toàn đội thông minh hơn từng cá nhân.

### Agent2Agent (A2A) Protocol (Giao thức giao tiếp giữa các Agent)

Các ứng dụng Agentic hiện đại cần đồng thời cả **A2A** và **MCP**:

![Mối quan hệ bổ trợ giữa A2A (Agent ↔ Agent) và MCP (Agent ↔ Tool)](../../images/guidebook/p246_1888.png)

- **A2A (Agent2Agent)** cho phép các AI Agent kết nối và phối hợp theo nhóm với những Agent khác (mà không cần chia sẻ trực tiếp bộ nhớ hay suy nghĩ nội bộ).
- **MCP (Model Context Protocol)** cho phép AI Agent kết nối với Công cụ / API / Dữ liệu.

Hai giao thức này không cạnh tranh nhau mà phối hợp trên cùng một hệ thống:

![Hai Agent giao tiếp qua A2A trong khi mỗi Agent tự kết nối công cụ qua MCP](../../images/guidebook/p247_1894.png)

Ứng dụng AI có thể mô hình hóa các A2A Agent từ xa như một tài nguyên MCP thông qua **`AgentCard`** (hồ sơ JSON mô tả năng lực và xác thực của Agent đó):

![Biểu diễn Agent từ xa qua JSON Agent Card](../../images/guidebook/p248_1900.png)

Nhờ `AgentCard`, một Agent kết nối MCP có thể tự khám phá ra các Agent khác để hợp tác qua giao thức A2A:

![Cơ chế khám phá Agent thông qua AgentCard và kết nối A2A](../../images/guidebook/p248_1901.png)

A2A mang lại các lợi ích quan trọng: cộng tác an toàn (secure collaboration), quản lý trạng thái tác vụ, tự động khám phá năng lực, và cho phép các Agent viết trên các framework khác nhau (`LlamaIndex`, `CrewAI`...) phối hợp với nhau:

![Các lợi ích và khả năng liên thông đa framework của giao thức A2A](../../images/guidebook/p249_1908.png)

### Agent-User Interaction Protocol (AG-UI) (Giao thức Tương tác Agent–Người dùng)

MCP chuẩn hóa `Agent ↔ Tool`, A2A chuẩn hóa `Agent ↔ Agent`, nhưng vẫn còn thiếu mảnh ghép cuối cùng cho **`Agent ↔ User` (Giao diện người dùng)**:

![Khoảng trống chuẩn giao tiếp giữa Agent Backend và Frontend UI](../../images/guidebook/p250_1914.png)

Ngày nay khi xây Agent nhiều bước bằng `LangGraph`, `CrewAI`, `Mastra`..., mọi thứ thường gặp trục trặc lúc đưa lên giao diện web thật:

![Vấn đề phân mảnh khi nối nhiều Agent Backend khác nhau tới Frontend UI](../../images/guidebook/p250_1915.png)

Ta cần stream từng token mượt mà không phải tự dựng WebSocket, hiển thị tiến trình chạy công cụ trực tiếp, tạm dừng xin ý kiến người dùng (HITL), đồng bộ thay đổi trạng thái lớn mà không gửi lại cả cục dữ liệu, và cho phép người dùng ngắt/hủy giữa chừng. **AG-UI** (do `CopilotKit` phát triển mã nguồn mở) chuẩn hóa lớp giao tiếp giữa Backend Agent và Frontend UI (lớp màu xanh lá dưới đây):

![AG-UI chuẩn hóa lớp giao tiếp thời gian thực giữa Backend Agents và Frontend UI](../../images/guidebook/p252_1929.png)

Về mặt kỹ thuật, AG-UI sử dụng **Server-Sent Events (SSE)** để truyền phát các sự kiện JSON có cấu trúc rõ ràng (`TEXT_MESSAGE_CONTENT`, `TOOL_CALL_START`, `STATE_DELTA`, `AGENT_HANDOFF`), kèm SDK cho TypeScript và Python giúp gắn vào mọi backend (`LangGraph`, `CrewAI`, `Mastra`) và đổi mô hình (`GPT-4` sang `Llama-3`) mà không cần sửa Frontend:

![Kiến trúc phản hồi chuẩn hóa đa framework qua các sự kiện SSE của AG-UI](../../images/guidebook/p253_1935.png)

### Agent Protocol Landscape (Bức tranh tổng thể các Giao thức Agent)

Ngành AI đang hội tụ quanh **ba giao thức bổ trợ lẫn nhau** tạo thành một ngăn xếp (stack) thống nhất: **AG-UI** (`Agent ↔ User`), **MCP** (`Agent ↔ Tools/Data`) và **A2A** (`Agent ↔ Agent`):

![Ba giao thức trụ cột AG-UI, MCP và A2A phối hợp thành một stack thống nhất](../../images/guidebook/p254_1941.png)

`CopilotKit` nằm phía trên đóng vai trò *Agentic Application Framework* mã nguồn mở tích hợp sẵn cả ba giao thức, generative UI và hạ tầng production:

![CopilotKit tích hợp cả AG-UI, MCP và A2A cho ứng dụng Agentic hoàn chỉnh](../../images/guidebook/p255_1947.png)

![Sơ đồ bắt tay (handshake) và luồng tích hợp giữa ba giao thức](../../images/guidebook/p256_1953.png)

### Agent optimization with Opik (Tối ưu hóa Prompt cho Agent bằng Opik)

Thay vì tự tay sửa prompt mò mẫm qua từng mô hình, **Opik Agent Optimizer** tự động hóa quá trình cải tiến prompt dựa trên tập đánh giá: bắt đầu từ prompt gốc và tập test, dùng một LLM suy luận phê bình và sinh dần các biến thể prompt tốt hơn:

![Cơ chế tối ưu Prompt tự động bằng Opik Agent Optimizer](../../images/guidebook/p256_1954.png)

Cài đặt và cấu hình `opik` cùng `opik_optimizer`:

![Cài đặt và cấu hình Opik cùng opik_optimizer](../../images/guidebook/p257_1964.png)

Import các thành phần gồm metric `LevenshteinRatio`, thuật toán `MetaPromptOptimizer` và tập mẫu `tiny_test`:

![Import LevenshteinRatio, MetaPromptOptimizer và tiny_test](../../images/guidebook/p257_1965.png)

Khởi tạo tập dữ liệu đánh giá (evaluation dataset):

![Định nghĩa tập dữ liệu đánh giá cho Optimizer](../../images/guidebook/p258_1973.png)

Cấu hình metric đánh giá điểm khớp đầu ra so với nhãn gốc:

![Cấu hình evaluation metric cho MetaPromptOptimizer](../../images/guidebook/p258_1974.png)

Khai báo prompt cơ sở ban đầu (`base prompt`) cần tối ưu:

![Định nghĩa Base Prompt ban đầu](../../images/guidebook/p258_1975.png)

Khởi tạo đối tượng `MetaPromptOptimizer` kèm mô hình LLM tham gia tối ưu:

![Khởi tạo MetaPromptOptimizer](../../images/guidebook/p259_1984.png)

Gọi `optimizer.optimize_prompt(...)` để bắt đầu tiến hóa prompt:

![Gọi optimizer.optimize_prompt(...) với dataset, metric và prompt gốc](../../images/guidebook/p259_1985.png)

Trình tối ưu bắt đầu bằng việc đo điểm cơ sở (baseline) của prompt ban đầu, sau đó sinh và chấm điểm nhiều biến thể mới do AI viết:

![Log chạy đánh giá baseline và tiến hóa các ứng viên prompt](../../images/guidebook/p259_1986.png)

Gọi `result.display()` để xem tóm tắt quá trình tối ưu, prompt tốt nhất và điểm số đạt được:

![Hiển thị prompt tối ưu nhất và điểm số bằng result.display()](../../images/guidebook/p260_1995.png)

Toàn bộ lịch sử thử nghiệm cũng hiển thị trực quan trên **Opik Dashboard** (có thể chạy 100% cục bộ với bất kỳ LLM nào vì Opik mã nguồn mở):

![Phân tích kết quả tối ưu prompt trực quan trên Opik Dashboard](../../images/guidebook/p260_1996.png)

### AI Agent Deployment Strategies (4 Chiến lược triển khai AI Agent)

Việc chọn sai kiến trúc triển khai có thể phá vỡ hiệu năng, chi phí và trải nghiệm người dùng. Có **4 mô hình triển khai chính**:

![Tổng quan 4 chiến lược triển khai AI Agent](../../images/guidebook/p261_2004.png)

#### 1) Batch deployment (Triển khai theo lô)

![Chiến lược Batch Deployment cho tác vụ định kỳ khối lượng lớn](../../images/guidebook/p262_2010.png)

- Agent chạy định kỳ như một tác vụ lập lịch (`scheduled CLI job`), kết nối ngữ cảnh ngoài, xử lý hàng loạt dữ liệu và lưu kết quả.
- Tối ưu **thông lượng (throughput)** hơn độ trễ — lý tưởng cho xử lý dữ liệu lớn không cần phản hồi tức thì.

#### 2) Stream deployment (Triển khai theo luồng)

![Chiến lược Stream Deployment trong đường ống dữ liệu liên tục](../../images/guidebook/p262_2011.png)

- Agent trở thành một mắt xích trong streaming pipeline, xử lý liên tục dòng dữ liệu thời gian thực và phát kết quả cho nhiều ứng dụng hạ nguồn.
- Phù hợp cho xử lý dữ liệu liên tục và giám sát thời gian thực.

#### 3) Real-Time deployment (Triển khai thời gian thực)

![Chiến lược Real-Time Deployment phục vụ qua REST/gRPC sau Load Balancer](../../images/guidebook/p263_2017.png)

- Agent chạy như một dịch vụ backend sống phía sau REST/gRPC API cùng bộ cân bằng tải (load balancers) để đáp ứng phản hồi dưới 1 giây cho chatbot và trợ lý ảo.

#### 4) Edge deployment (Triển khai tại biên)

![Chiến lược Edge Deployment chạy trực tiếp trên điện thoại, đồng hồ thông minh, laptop](../../images/guidebook/p263_2018.png)

- Logic suy luận chạy ngay trên thiết bị người dùng (điện thoại, smartwatch, laptop) mà không cần vòng lặp lên máy chủ — dữ liệu nhạy cảm không rời thiết bị, chạy được cả ngoại tuyến (offline).

Tóm tắt: **Batch** = Thông lượng tối đa; **Stream** = Xử lý liên tục; **Real-Time** = Tương tác tức thời; **Edge** = Riêng tư + Ngoại tuyến.

---

## Chương 7: Giao thức Ngữ cảnh Mô hình – MCP (Model Context Protocol) *(trang 265–304)*

### What is MCP? (MCP là gì?)

Hãy tưởng tượng bạn chỉ biết tiếng Anh. Để lấy thông tin từ người chỉ nói tiếng Pháp hay tiếng Đức, bạn phải học lần lượt từng thứ tiếng đó:

![Bài toán giao tiếp đa ngôn ngữ trước khi có thông dịch viên](../../images/guidebook/p266_2035.png)

Ngay cả việc học 5 ngôn ngữ thôi cũng là cơn ác mộng — nhưng nếu có một thông dịch viên hiểu mọi ngôn ngữ đứng ở giữa thì sao?

![Thêm một thông dịch viên chung giải quyết rào cản ngôn ngữ](../../images/guidebook/p266_2036.png)

Thông dịch viên đó chính là **MCP (Model Context Protocol)** — một giao diện và khung giao thức chuẩn hóa (standardized interface and framework) giống như cổng **USB-C cho hệ thống AI**, cho phép mô hình/Agent tương tác mượt mà với công cụ (tools), tài nguyên dữ liệu (resources) và môi trường bên ngoài:

![MCP đóng vai trò cổng kết nối chuẩn cho mô hình AI tiếp cận dữ liệu và công cụ thời gian thực](../../images/guidebook/p267_2042.png)

### Why was MCP created? (Vì sao MCP ra đời?)

Trước đây, nếu có 3 ứng dụng AI và 3 công cụ ngoài, bạn có thể phải viết tới `9` module tích hợp khác nhau (`3 × 3`) vì thiếu chuẩn chung, gây lãng phí công sức viết lại bánh xe ở mọi dự án:

![Bức tranh tích hợp rời rạc trước khi có MCP](../../images/guidebook/p268_2048.png)

#### The problem (Bài toán M × N)
Với $M$ ứng dụng AI và $N$ công cụ/nguồn dữ liệu, hệ thống rơi vào bài toán tích hợp **$M \times N$** rối rắm như mạng nhện:

![Biểu đồ bài toán tích hợp M × N rối như mạng nhện](../../images/guidebook/p269_2054.png)

#### The solution (Giải pháp M + N)
MCP đặt một giao diện chuẩn ở giữa, giảm số lượng cài đặt từ **$M \times N$** xuống còn **$M + N$**: mỗi trong $M$ ứng dụng cài **MCP Client** một lần, mỗi trong $N$ công cụ cài **MCP Server** một lần:

![So sánh trước MCP (M × N) và sau MCP (M + N)](../../images/guidebook/p270_2060.png)

Bên trái là thời kỳ tiền-MCP mọi mô hình phải tự nối dây vào từng công cụ; bên phải với MCP mọi thành phần đều nối qua lớp giao thức chung.

### MCP Architecture Overview (Tổng quan kiến trúc MCP)

MCP tuân theo kiến trúc **khách–chủ (client–server architecture)** gồm 3 vai trò chính: **Host**, **Client** và **Server**:

![Tổng quan 3 thành phần trong kiến trúc MCP: Host, Client và Server](../../images/guidebook/p271_2067.png)

#### Host (Ứng dụng chủ)
`Host` là ứng dụng AI hướng người dùng (như Claude Desktop, Cursor IDE, ChatGPT hoặc ứng dụng Chainlit tự viết) — giữ lịch sử hội thoại, khởi tạo kết nối tới các MCP server và hiển thị phản hồi:

![Vai trò của Host trong tương tác với người dùng và kết nối MCP](../../images/guidebook/p272_2073.png)

#### Client (Trình khách MCP)
`MCP Client` là thành phần nằm bên trong Host chịu trách nhiệm giao tiếp tầng thấp với một MCP Server cụ thể (giống bộ chuyển đổi / người đưa tin thực thi giao thức MCP theo lệnh từ Host):

![Vai trò cầu nối giao thức của MCP Client giữa Host và Server](../../images/guidebook/p272_2074.png)

#### Server (Máy chủ MCP)
`MCP Server` là chương trình hoặc dịch vụ ngoài (chạy cục bộ hoặc trên đám mây) bọc quanh chức năng/dữ liệu thực tế, công bố danh sách công cụ theo chuẩn để mọi MCP Client khám phá, thực thi yêu cầu và trả kết quả:

![Vai trò của MCP Server cung cấp năng lực chuẩn hóa qua mạng hoặc cục bộ](../../images/guidebook/p273_2082.png)

### Tools, Resources and Prompts (3 Năng lực cốt lõi của MCP Server)

`Tools`, `Resources` và `Prompts` là 3 năng lực chính mà MCP Server cung cấp cho Client:
- **Tools:** Các hàm hành động có thể thực thi (thường tạo tác dụng phụ hoặc gọi API ngoài).
- **Resources:** Nguồn dữ liệu chỉ đọc (không tác dụng phụ, dùng để truy xuất thông tin).
- **Prompts:** Các mẫu câu lệnh hoặc luồng hội thoại định sẵn từ phía server.

#### Tools (Công cụ — do mô hình kiểm soát / Model-controlled)
LLM (thông qua Host) tự quyết định gọi Tool khi cần tính toán hay dữ liệu ngoài; ví dụ một hàm thời tiết trong MCP Server:

![Ví dụ hàm Tool get_weather đăng ký qua decorator @mcp.tool()](../../images/guidebook/p274_2088.png)

Khi AI gọi `tools/call` với `name="get_weather"` và `{"location": "San Francisco"}`, server thực thi và trả JSON có cấu trúc; vì Tool có thể đọc ghi tệp hoặc gọi mạng, ứng dụng Host (như Claude) thường hiện hộp thoại xin phép người dùng lần đầu để bảo đảm an toàn:

![Cơ chế xin phép người dùng phê duyệt trước khi chạy MCP Tool](../../images/guidebook/p275_2094.png)

#### Resources (Tài nguyên — do ứng dụng kiểm soát / Application-controlled)
`Resources` cung cấp dữ liệu **chỉ đọc (read-only)** như tệp cục bộ, tài liệu nội bộ, kết quả truy vấn DB không sửa đổi dữ liệu; ứng dụng Host chủ động nạp thông qua URI template như `@mcp.resource("file://{path}")`:

![Ví dụ định nghĩa Resource chỉ đọc với @mcp.resource()](../../images/guidebook/p276_2100.png)

#### Prompts (Mẫu câu lệnh — do người dùng kiểm soát / User-controlled)
`Prompts` cho phép server cung cấp sẵn các mẫu quy trình chuẩn hóa (như *Code Review*, *Tóm tắt tài liệu*) để người dùng chọn kích hoạt từ giao diện UI:

![Ví dụ định nghĩa Prompt Template chuẩn hóa trên MCP Server](../../images/guidebook/p278_2111.png)

### API versus MCP (So sánh API truyền thống và MCP)

Trong thiết lập **API truyền thống**: giả sử ban đầu API thời tiết chỉ nhận 2 tham số (`location`, `date`), các ứng dụng tích hợp cứng theo đúng 2 tham số đó:

![API truyền thống khởi đầu với 2 tham số cố định](../../images/guidebook/p280_2122.png)

Sau đó nếu API đổi hợp đồng và thêm tham số bắt buộc thứ 3 (`unit` cho độ C/F):

![Thêm tham số bắt buộc mới phá vỡ hợp đồng API truyền thống](../../images/guidebook/p280_2123.png)

Toàn bộ khách hàng dùng API buộc phải sửa code nếu không muốn request lỗi hoặc sai lệch:

![Người dùng API truyền thống phải cập nhật code thủ công khi thay đổi tham số](../../images/guidebook/p280_2124.png)

Ngược lại, **thiết kế của MCP** giải quyết triệt để nhờ **khám phá khả năng động**: khi kết nối tới MCP server, Client gửi yêu cầu ban đầu hỏi danh sách công cụ/tham số hiện có:

![MCP Client truy vấn tự động danh sách khả năng và tham số từ Server](../../images/guidebook/p281_2131.png)

Nếu về sau bạn thêm tham số `unit`, MCP server chỉ cần cập nhật mô tả khả năng trong lần bắt tay tiếp theo — Client tự đọc được lược đồ mới và thích nghi tức thì mà **không cần viết lại hay deploy lại code**:

![MCP Client tự động thích nghi khi Server bổ sung tham số mới](../../images/guidebook/p281_2132.png)

### MCP versus Function calling (So sánh MCP và Function Calling)

Trước MCP, phần lớn luồng AI dựa vào Function Calling truyền thống:

![So sánh kiến trúc Function Calling gắn cứng vs MCP chuẩn hóa](../../images/guidebook/p282_2138.png)

Function calling buộc nhà phát triển gắn chặt hàm với từng ứng dụng riêng (vẫn dính bài toán $M \times N$ khi mở rộng và khó tái sử dụng chéo), trong khi MCP tách rời hoàn toàn phần cài đặt công cụ khỏi phần sử dụng để đạt tính mô-đun và mở rộng linh hoạt.

### 6 Core MCP Primitives (6 Thành phần nguyên thủy hai chiều của MCP)

Khác với gọi hàm một chiều, MCP tạo ra giao tiếp **hai chiều (two-way communication)** gồm 6 primitives cốt lõi:

![6 MCP Primitives: 3 phía Client (Sampling, Roots, Elicitations) và 3 phía Server (Tools, Resources, Prompts)](../../images/guidebook/p284_2149.png)

- **Phía Client (3):** `1) Sampling` (server nhờ LLM của client sinh văn bản có kiểm soát), `2) Roots` (client khoanh vùng thư mục sandbox server được phép đọc), `3) Elicitations` (server xin thêm thông tin cấu trúc từ người dùng giữa tác vụ).
- **Phía Server (3):** `4) Tools` (hành động, model-controlled), `5) Resources` (dữ liệu chỉ đọc, app-controlled), `6) Prompts` (mẫu hướng dẫn, user-controlled).

Với phần lý thuyết nền đã xong, framework mã nguồn mở **`mcp-use`** giúp triển khai trọn bộ Agent, Client và Server chuẩn MCP gọn nhẹ cho cả thử nghiệm lẫn production:

![Tổng quan hệ sinh thái mã nguồn mở mcp-use](../../images/guidebook/p286_2161.png)

### Creating MCP Agents (Tạo MCP Agent với `mcp-use`)

Ta có thể tạo một Agent kết nối MCP Server (ví dụ Playwright) chỉ với 6 dòng Python:

![Tạo MCP Agent kết nối Playwright bằng mcp-use chỉ với 6 dòng code](../../images/guidebook/p287_2167.png)

#### Common Pitfall: Tool Overload & Solution: The Server Manager
Khi Agent nối quá nhiều MCP Server chứa hàng loạt công cụ cùng lúc, LLM dễ mắc **Tool Overload**: bịa tên công cụ không tồn tại, nhầm lẫn giữa các công cụ na ná nhau và giảm chất lượng suy luận. `mcp-use` giải quyết bằng **`Server Manager`**:

![Vấn đề Tool Overload và giải pháp Server Manager nạp tool động theo ngữ cảnh](../../images/guidebook/p289_2179.png)

Khi bật `use_server_manager=True`, Server Manager thực hiện tìm kiếm ngữ nghĩa (semantic search) trên toàn bộ công cụ và chỉ kích hoạt động đúng Server + tập công cụ gọn nhẹ phù hợp nhất với tác vụ hiện tại:

![Bật Server Manager đơn giản với use_server_manager=True](../../images/guidebook/p289_2180.png)

### Creating MCP Client (Khởi tạo và kiểm tra MCP Client)

`mcp-use` cho phép khởi tạo `MCPClient` bằng hai cách đơn giản:

#### #1) Load Configuration From a File (Nạp cấu hình từ file JSON)

![Tạo MCPClient từ tệp cấu hình JSON](../../images/guidebook/p291_2192.png)

Phù hợp khi làm việc nhiều môi trường và cần quản lý phiên bản cấu hình bằng Git.

#### #2) Create From a Python Dictionary (Khởi tạo từ Python Dictionary)

![Tạo MCPClient từ Python dictionary](../../images/guidebook/p291_2193.png)

Tiện lợi khi cần tùy biến động cấu hình ngay trong code Python.

#### Inspecting the Client (Kiểm tra năng lực khám phá của Client)
Để gỡ lỗi hoặc xem Client đang nhận diện những công cụ nào từ các Server:

![Code kiểm tra danh sách server và công cụ đã khám phá trong MCPClient](../../images/guidebook/p292_2199.png)

### MCP Server (Xây dựng, Debug & Triển khai MCP Server bằng TypeScript)

#### 1) Project Generator: `create-mcp-use-app`
Khởi tạo dự án MCP Server TypeScript đầy đủ cấu trúc và tích hợp sẵn MCP Inspector chỉ bằng một lệnh:

![Lệnh tạo dự án MCP Server TypeScript bằng create-mcp-use-app](../../images/guidebook/p293_2206.png)

#### 2) Exposing MCP Capabilities (Khai báo 6 khả năng trên Server)

**Tools** — đăng ký hàm hành động kèm tên, tham số đầu vào và callback trả kết quả (ví dụ `get_weather`):

![Định nghĩa Tool get_weather bằng TypeScript trên MCP Server](../../images/guidebook/p294_2212.png)

**Resources** — phơi bày dữ liệu chỉ đọc thông qua một URI cố định:

![Định nghĩa Resource chỉ đọc theo URI trên MCP Server](../../images/guidebook/p295_2218.png)

**Prompts** — định nghĩa mẫu chỉ dẫn tái sử dụng để Agent gọi sinh cấu trúc thông điệp chuẩn:

![Định nghĩa Prompt tái sử dụng trên MCP Server](../../images/guidebook/p295_2219.png)

**Sampling** — cho phép Server nhờ mô hình phía Client sinh văn bản ngay giữa luồng xử lý:

![Định nghĩa yêu cầu Sampling từ MCP Server gửi tới mô hình của Client](../../images/guidebook/p296_2225.png)

**Elicitation** — yêu cầu đầu vào có cấu trúc trực tiếp từ người dùng (chọn phương án hoặc nhập text):

![Định nghĩa Elicitation xin xác nhận/nhập liệu từ người dùng](../../images/guidebook/p296_2226.png)

**Notifications** — cho phép Server đẩy cập nhật tiến độ hoặc trạng thái bất đồng bộ về Client cho tác vụ dài:

![Định nghĩa gửi Notifications bất đồng bộ về MCP Client](../../images/guidebook/p297_2233.png)

Mọi Client chuẩn MCP tự động khám phá cả 6 thành phần này trong pha thương lượng khả năng (capability negotiation).

#### 3) MCP Inspector
Khi chạy server ở chế độ phát triển (`npm run dev`), `mcp-use` tự mở **MCP Inspector** — bảng điều khiển web cho phép test Tool, xem Resource, duyệt Prompt và theo dõi toàn bộ lưu lượng JSON-RPC:

![Giao diện web MCP Inspector kiểm thử Tools, Resources và xem JSON-RPC](../../images/guidebook/p297_2234.png)

#### 4) MCP-UI
`MCP-UI` là framework giao diện cho MCP Server, giúp trả về các widget trực quan (trạng thái server, xem trước kết quả) ngay bên trong Client tương thích:

![Code tạo widget trực quan bằng MCP-UI](../../images/guidebook/p298_2240.png)

#### 5) Apps SDK
`Apps SDK` là framework của OpenAI giúp công cụ trả về giao diện React tương tác (thẻ, bảng xem trước, mini app) hiển thị thẳng bên trong ChatGPT:

![Minh họa Widget React Apps SDK hiển thị trực tiếp trong giao diện Chat](../../images/guidebook/p299_2246.png)

`mcp-use` tự động quét thư mục `resources/`, đọc `widgetMetadata`, cấu hình CSP và cung cấp hook `useWidget` thông qua ví dụ tối giản sau:

![Code mẫu React component có widgetMetadata export cho Apps SDK](../../images/guidebook/p300_2252.png)

#### 6) Tunneling (Mở đường hầm công khai cho máy cục bộ)
Khi phát triển trên máy cá nhân nhưng cần kết nối với Client bên ngoài (ChatGPT, Claude, mobile agent), cần một URL công khai:

![Cơ chế Tunneling kết nối MCP Server cục bộ với Client từ xa](../../images/guidebook/p301_2258.png)

`mcp-use` tích hợp lệnh tạo tunnel tạm thời bảo mật:

![Lệnh mở đường hầm công khai trong mcp-use](../../images/guidebook/p301_2259.png)

URL công khai dạng `https://example.local.mcp-use.run/mcp` chuyển tiếp request về tuyến `/mcp` cục bộ:

![Endpoint công khai sau khi thiết lập Tunnel thành công](../../images/guidebook/p301_2260.png)

Hoặc bật cờ tunnel trực tiếp ngay trong lệnh chạy phát triển:

![Bật Tunnel tự động khi khởi chạy dev server](../../images/guidebook/p302_2266.png)

Ngoài ra có thể dùng công cụ ngoài như `ngrok` trỏ ánh xạ tới endpoint `/mcp`:

![Ví dụ dùng ngrok tạo tunnel ánh xạ tới /mcp](../../images/guidebook/p302_2267.png)

#### 7) Deploying MCP Servers (Triển khai MCP Server)
MCP Server chạy được ở mọi nơi có Node.js (máy cục bộ, Cloud VM, Docker, Serverless, Edge hay `mcp-use Cloud`) bằng cách build và mở công khai endpoint `/mcp`:

![Sơ đồ triển khai MCP Server đa nền tảng](../../images/guidebook/p303_2273.png)

Với nền tảng deploy có sẵn của `mcp-use`, chỉ một câu lệnh sẽ build, phục vụ endpoint công khai kèm liên kết Inspector kiểm thử trực tiếp — mỗi lần cập nhật code, Client tự nhận khả năng mới ở lượt bắt tay tiếp theo không cần cấu hình lại:

![Lệnh triển khai một chạm lên mcp-use Cloud nhận endpoint và Inspector URL](../../images/guidebook/p303_2274.png)

---

## Chương 8: Tối ưu hóa LLM (LLM Optimization) *(trang 305–331)*

### Why do we need optimization? (Tại sao cần tối ưu hóa?)

Các hệ thống học máy thường được phát triển với một mục tiêu chính: tăng **độ chính xác (accuracy)** — khiến mô hình ngày càng lớn và phức tạp hơn:

![Xu hướng mô hình ngày càng phình to để tối đa hóa độ chính xác khi nghiên cứu](../../images/guidebook/p306_2291.png)

Tuy nhiên độ chính xác cao không tự động tạo nên hệ thống khả dụng ngoài **production** — nơi đòi hỏi phản hồi nhanh, chịu tải đột biến, vừa vặn giới hạn bộ nhớ khắt khe và tiết kiệm chi phí vận hành:

![Các ràng buộc khắt khe trong môi trường Production: độ trễ, tải, VRAM và chi phí](../../images/guidebook/p306_2292.png)

So sánh hai mô hình dưới đây: **Model A** chính xác nhỉnh hơn nhưng chậm chạp và cồng kềnh; **Model B** chỉ kém hơn chút ít nhưng nhanh, nhỏ gọn và dễ mở rộng gấp nhiều lần — nên Model B thường là lựa chọn thực tế tốt hơn hẳn:

![So sánh Model A (nặng/chậm) và Model B (nhẹ/nhanh/dễ deploy)](../../images/guidebook/p307_2298.png)

### Model Compression (4 Kỹ thuật Nén mô hình)

**Nén mô hình (Model compression)** là tập hợp các kỹ thuật thu nhỏ kích thước và độ phức tạp tính toán trong khi bảo toàn tối đa năng lực dự đoán:

![Tổng quan lợi ích của Model Compression: giảm độ trễ, dễ scale, giảm bộ nhớ](../../images/guidebook/p308_2304.png)

Chúng ta sẽ lần lượt tìm hiểu 4 kỹ thuật chính: `Knowledge Distillation`, `Pruning`, `Low-rank Factorization` và `Quantization`:

![4 kỹ thuật nén mô hình cốt lõi](../../images/guidebook/p308_2305.png)

#### 1) Knowledge Distillation (Chưng cất tri thức)
Training một mô hình nhỏ (**Student**) bắt chước hành vi ("tri thức" nằm trong tham số và phân phối xác suất đầu ra) của một mô hình lớn phức tạp (**Teacher**):

![Khái niệm Knowledge và Distillation từ Teacher sang Student](../../images/guidebook/p309_2311.png)

Đây là quy trình hai bước: huấn luyện mô hình Thầy lớn như bình thường, rồi huấn luyện mô hình Trò nhỏ mô phỏng theo hành vi của Thầy:

![Quy trình 2 bước huấn luyện Teacher rồi chưng cất sang Student](../../images/guidebook/p310_2317.png)

Mục tiêu chính là truyền đạt tri thức cô đọng sang mô hình ít tham số và chi phí tính toán thấp hơn hẳn:

![Chuyển giao tri thức giúp Student đạt hiệu năng gần tương đương Teacher](../../images/guidebook/p310_2318.png)

Ví dụ kinh điển là **DistilBERT** (học trò của BERT): kích thước nhỏ hơn `~40%`, giữ lại `~97%` năng lực hiểu ngôn ngữ (NLU) và suy luận nhanh hơn `~60%`.

#### 2) Pruning (Cắt tỉa)
Bắt nguồn từ cây quyết định (decision trees) bằng cách lặp lại việc cắt bỏ nhánh con sao cho mức tăng lỗi phân loại thấp nhất nhưng giảm tối đa số nút (độ phức tạp):

![Ý tưởng cắt tỉa cây con (sub-tree pruning) trong cây quyết định](../../images/guidebook/p311_2324.png)

Trong hình dưới, cả hai cây con cùng gây mức tăng chi phí lỗi như nhau, nhưng cắt bỏ cây con nhiều nút hơn sẽ giảm mạnh chi phí tính toán:

![So sánh lựa chọn cắt nhánh có nhiều nút hơn khi chi phí lỗi tương đương](../../images/guidebook/p312_2332.png)

Ý tưởng này chuyển sang **mạng nơ-ron (neural networks)** bằng cách loại bỏ các kết nối hoặc nơ-ron đóng góp tối thiểu vào đầu ra chung:

![Chuyển khái niệm Pruning sang cắt bỏ cạnh hoặc nơ-ron trong mạng nơ-ron](../../images/guidebook/p312_2333.png)

*(Thay vì xóa thẳng một tầng giữa chừng dễ làm lệch kích thước ma trận, nên thiết kế lại kiến trúc ngay từ đầu).* Pruning chủ yếu chia làm 2 dạng:

**Neuron pruning (Cắt tỉa nơ-ron):** Xóa bỏ toàn bộ nút (nodes) không quan trọng:

![Neuron Pruning loại bỏ hoàn toàn các nơ-ron dư thừa](../../images/guidebook/p313_2340.png)

Nhờ vậy kích thước các ma trận trọng số thực sự nhỏ lại → suy luận nhanh hơn và tốn ít bộ nhớ hơn:

![Kích thước ma trận trọng số thu nhỏ lại sau Neuron Pruning](../../images/guidebook/p313_2341.png)

**Weight pruning (Cắt tỉa trọng số):** Loại bỏ các cạnh kết nối bằng cách gán giá trị `0` vào các phần tử tương ứng trong ma trận:

![Weight Pruning đặt các trọng số không quan trọng về 0](../../images/guidebook/p314_2347.png)

Kích thước hình học ma trận giữ nguyên nhưng trở thành **ma trận thưa (sparse matrix)** chứa nhiều số 0 — tuy không luôn tăng tốc trực tiếp bằng Neuron Pruning nhưng tối ưu mạnh dung lượng lưu trữ vì ma trận thưa chiếm ít không gian hơn ma trận dày đặc:

![Weight Pruning tạo ra ma trận thưa giúp tiết kiệm dung lượng bộ nhớ](../../images/guidebook/p314_2348.png)

#### 3) Low-rank Factorization (Phân rã hạng thấp)
Xấp xỉ ma trận trọng số lớn của mạng nơ-ron bằng tích của hai hoặc nhiều ma trận có **hạng thấp hơn (low-rank matrices / factor matrices)**:

![Minh họa tách một ma trận trọng số lớn thành tích các ma trận hạng thấp](../../images/guidebook/p315_2356.png)

Cách thực hiện gồm 3 bước — Bước 1 thực hiện phân rã ma trận (`SVD`, `NMF`, `Truncated SVD`):

![Bước 1: Phân rã ma trận trọng số bằng SVD/NMF](../../images/guidebook/p315_2356.png)

Bước 2 chọn hạng **`k`** xác định số lượng giá trị kỳ dị (singular values) hay nhân tử giữ lại — quyết định trực tiếp sự đánh đổi giữa mức nén kích thước và lượng thông tin bảo toàn:

![Bước 2: Chỉ định hạng k cân bằng độ nén và thông tin giữ lại](../../images/guidebook/p317_2368.png)

Bước 3 tái cấu trúc phép biến đổi đầu vào thông qua các ma trận hạng thấp vừa thu được để giảm mạnh tổng số tham số và kích thước mô hình:

![Bước 3: Thay thế ma trận gốc bằng chuỗi ma trận hạng thấp khi suy luận](../../images/guidebook/p317_2369.png)

#### 4) Quantization (Lượng tử hóa)
Mặc định các framework deep learning lưu trọng số ở chuẩn số thực dấu phẩy động `32-bit` (`FP32`). **Lượng tử hóa (Quantization)** chuyển sang biểu diễn ít bit hơn (`16-bit`, `8-bit`, `4-bit`, thậm chí `1-bit`) — ví dụ nén `32-bit` xuống `8-bit` giảm ngay **~75% bộ nhớ** với đánh đổi nhẹ về độ chính xác số học, đặc biệt giá trị cho thiết bị di động và Edge:

![Giảm ~75% bộ nhớ khi lượng tử hóa từ 32-bit xuống 8-bit](../../images/guidebook/p077_703.png)

### Regular ML Inference vs. LLM Inference (Suy luận ML thường vs. Suy luận LLM)

Suy luận LLM đặt ra những thách thức đặc thù không có ở ML truyền thống (như CNN nhận ảnh cố định trả về 1 nhãn), đòi hỏi các Inference Engine chuyên dụng như **`vLLM`**, **`LMCache`**, **`SGLang`**, **`TensorRT LLM`**:

#### Continuous batching (Gom lô liên tục)
Mô hình truyền thống có đầu vào và đầu ra kích thước cố định nên batching dễ dàng:

![Batching dễ dàng ở ML truyền thống với kích thước đầu vào/đầu ra cố định](../../images/guidebook/p320_2385.png)

LLM lại nhận độ dài prompt biến thiên và sinh ra số lượng token khác nhau cho mỗi request:

![Đầu vào và độ dài chuỗi sinh ra biến thiên trong LLM](../../images/guidebook/p320_2386.png)

Nếu gom batch kiểu truyền thống, GPU phải ngồi chờ câu dài nhất hoàn thành trước khi nhận loạt yêu cầu mới, gây lãng phí thời gian nhàn rỗi trên GPU:

![Static Batching làm GPU bị rỗi chờ yêu cầu dài nhất kết thúc](../../images/guidebook/p320_2387.png)

**Continuous Batching** giải quyết bằng cách liên tục theo dõi mọi chuỗi đang chạy và đẩy ngay chuỗi vừa sinh token kết thúc (`<EOS>`) ra ngoài để nhét ngay truy vấn mới vào khe trống, giữ GPU luôn đầy tải:

![Continuous Batching chèn ngay request mới khi một chuỗi vừa hoàn tất](../../images/guidebook/p321_2397.png)

#### Prefill–decode disaggregation (Tách biệt pha Prefill và Decode)
Suy luận LLM gồm 2 pha có đặc thù tài nguyên đối lập: **Prefill** xử lý toàn bộ token đầu vào một lúc (nặng tính toán / compute-heavy) còn **Decode** tự hồi quy từng token một (nhạy cảm độ trễ / latency-sensitive):

![Sự khác biệt tài nguyên giữa pha Prefill và pha Decode](../../images/guidebook/p321_2398.png)

Chạy chung cả hai pha trên cùng một GPU khiến các yêu cầu Prefill nặng làm nghẽn độ trễ của các bước Decode; **Prefill-decode disaggregation** tách riêng hai cụm GPU chuyên dụng cho từng pha (khác hẳn ML chuẩn chỉ có một pha tính toán thống nhất):

![Tách riêng nhóm GPU cho Prefill và Decode thay vì chạy chung](../../images/guidebook/p322_2406.png)

#### GPU memory management + KV caching (Quản lý VRAM & PagedAttention)
Việc sinh token mới đòi hỏi vector `Key` và `Value` của mọi token đứng trước, nên ta lưu đệm chúng vào **KV Cache** để không phải tính lại từ đầu:

![KV Cache lưu lại các vector Key và Value đã tính](../../images/guidebook/p322_2407.png)

Trong nhiều luồng thực tế, các phần tiền tố chung (như system prompt dài) giống nhau giữa mọi phiên chat nên hoàn toàn có thể dùng chung phần KV Cache này:

![Chia sẻ KV Cache của System Prompt giữa nhiều cuộc hội thoại](../../images/guidebook/p323_2414.png)

Tuy nhiên lưu KV Cache trong các vùng nhớ liền kề (**contiguous blocks**) gây phung phí và **phân mảnh bộ nhớ GPU (memory fragmentation)**; **`PagedAttention`** giải quyết bằng cách chia KV Cache thành các trang không liền kề (**non-contiguous blocks**) quản lý qua bảng tra cứu, chỉ nạp đúng block cần dùng:

![PagedAttention dùng trang không liền kề và bảng tra cứu tránh phân mảnh VRAM](../../images/guidebook/p323_2415.png)

#### Prefix-aware routing (Định tuyến nhận biết tiền tố)
Với ML thường, request độc lập nên cân bằng tải Round Robin hay ít tải nhất là đủ. Với LLM phụ thuộc KV Cache, nếu tiền tố chung đã cache sẵn ở `Replica A` nhưng bộ cân bằng tải lại đẩy request sang `Replica B` (ít bận hơn), `Replica B` phải tốn công tính lại toàn bộ KV Cache của tiền tố! **Prefix-aware routing** duy trì bảng theo dõi vị trí tiền tố đang cache để định tuyến đúng về GPU Replica đang giữ sẵn KV Cache đó:

![Prefix-aware routing gửi truy vấn về đúng GPU Replica đã cache sẵn tiền tố](../../images/guidebook/p324_2423.png)

#### Model sharding strategies (Chiến lược phân mảnh mô hình & MoE)
Có nhiều chiến lược chia mảnh các mô hình dày đặc (dense models) qua nhiều GPU:

![Các chiến lược phân mảnh mô hình dày đặc qua nhiều GPU](../../images/guidebook/p325_2430.png)

Nhưng các LLM dạng **Mixture of Experts (MoE)** phức tạp hơn nhiều:

![Kiến trúc MoE với nhiều khối Experts thay cho FFN đơn lẻ](../../images/guidebook/p046_474.png)

Các mô hình MoE dùng chiến lược **Expert Parallelism**: nhân bản các tầng Attention trên mọi GPU nhưng chia tách từng chuyên gia (**Experts**) ra các thiết bị khác nhau, để mỗi GPU chỉ giữ trọng số của một phần chuyên gia và xử lý đúng các token được cổng routing phân về GPU đó:

![Expert Parallelism phân bổ từng Expert lên các GPU khác nhau trong khi nhân bản Attention](../../images/guidebook/p326_2437.png)

### KV Caching in LLMs (Cơ chế hoạt động trực quan của KV Cache)

Để thấy sức mạnh tăng tốc của KV Caching, hãy xem đối chiếu tốc độ suy luận thực tế: bật KV Cache mất `9 giây`, còn tắt KV Cache mất `40 giây` (chậm hơn ~4.5 lần, và mức chênh càng nới rộng khi sinh dài hơn):

![So sánh thời gian suy luận có KV Cache (9s) vs không có KV Cache (40s)](../../images/guidebook/p327_2445.png)

Để hiểu bản chất, hãy nhìn cách LLM xuất từng token: Transformer tính hidden state cho mọi token, chiếu lên không gian từ vựng (vocab space), rồi **chỉ dùng logits của token cuối cùng** để dự đoán token kế tiếp:

![Chỉ dùng hidden state và logits của token cuối cùng để dự đoán token tiếp theo](../../images/guidebook/p328_2451.png)

Do đó để sinh token mới, ta hoàn toàn không cần hidden state của các token cũ:

![Các hidden state trước đó không cần thiết ở bước projection cuối](../../images/guidebook/p328_2452.png)

Sâu vào bên trong phép tính Attention của tầng Transformer:

![Cấu trúc phép tính Self-Attention với Q, K và V](../../images/guidebook/p328_2453.png)

Trong phép nhân $Q \times K^T$, hàng cuối cùng của kết quả chỉ cần tích giữa **vector Query của token cuối** và **toàn bộ các vector Key**:

![Chỉ cần hàng cuối của ma trận tích Query × Key^T](../../images/guidebook/p329_2460.png)

Và tương tự khi nhân với $V$, hàng cuối của kết quả Attention chỉ cần vector Query cuối cùng kết hợp với toàn bộ vector Key và Value:

![Hàng cuối ma trận kết quả Attention chỉ phụ thuộc Query cuối cùng, toàn bộ K và V](../../images/guidebook/p329_2461.png)

Mấu chốt thứ hai cực kỳ quan trọng: khi tiếp tục sinh các token mới, **toàn bộ vector Key và Value của các token cũ KHÔNG HỀ THAY ĐỔI**:

![Các cột Key và Value của mọi token trước đó giữ nguyên bất biến qua từng bước](../../images/guidebook/p330_2467.png)

Vì thế ở mỗi bước, ta chỉ việc tính $Q, K, V$ cho đúng **1 token vừa sinh**, lấy toàn bộ $K, V$ cũ từ bộ nhớ đệm (Cache), tính Attention rồi cất thêm $K, V$ mới vào Cache! (Đây cũng giải thích vì sao ChatGPT khựng nhẹ ở token đầu tiên trước khi chữ tuôn ra nhanh — khoảng dừng đó dùng để tính trước KV Cache cho toàn bộ prompt):

![Quy trình KV Caching: lấy K,V cũ từ cache + tính Q,K,V cho duy nhất token mới nhất](../../images/guidebook/p330_2468.png)

Tuy nhiên KV Cache ngốn lượng VRAM rất lớn — xét `Llama3-70B` (`80 layers`, `hidden size = 8k`, `max output = 4k`): mỗi token tiêu tốn ~`2.5 MB` trong KV Cache → `4k tokens` chiếm tới **`10.5 GB VRAM`** cho riêng một chuỗi (càng nhiều người dùng đồng thời càng ngốn nhiều VRAM):

![Tính toán dung lượng VRAM cho KV Cache trên mô hình Llama3-70B](../../images/guidebook/p331_2474.png)

---

## Chương 9: Đánh giá LLM (LLM Evaluation) *(trang 332–358)*

Tối ưu hóa giúp mô hình chạy nhanh hơn và rẻ hơn nhưng không cho bạn biết hệ thống có thực sự tốt hay không. Để biết điều đó, ta cần **đánh giá (evaluation)**: đo lường xem mô hình suy luận, tuân theo chỉ dẫn, sử dụng công cụ, giữ nhất quán qua nhiều lượt và đứng vững dưới các đòn tấn công đối kháng tốt đến đâu thông qua các kỹ thuật như *LLM-as-a-judge*, *so sánh đấu trường (arena comparisons)*, *đánh giá đa lượt (multi-turn evals)* và *truy vết từng thành phần (component-level tracing)*.

### G-eval (Chấm điểm LLM bằng ngôn ngữ tự nhiên với Opik)

#### The problem (Vấn đề)
Các chỉ số tiêu chuẩn thường không hữu ích với LLM vì mô hình có thể sinh những câu văn rất khác nhau về mặt câu chữ dù truyền đạt cùng một ý nghĩa:

![Vấn đề của các chỉ số truyền thống khi LLM diễn đạt đa dạng](../../images/guidebook/p334_2491.png)

Trong nhiều trường hợp, rất khó viết thành mã nguồn tất định (deterministic code) cho một tiêu chí đánh giá.

#### The solution (Giải pháp G-Eval trong Opik)
**G-Eval** là chỉ số đánh giá bất phụ thuộc tác vụ theo mô hình **LLM-as-a-Judge** (dùng chính LLM làm giám khảo) trong **Opik**: bạn chỉ cần định nghĩa tiêu chí bằng tiếng Anh thuần, sau đó G-Eval dùng **Chain-of-Thought** tự lập các bước chấm điểm và trả về điểm số kèm lý do. Trước tiên import lớp `GEval` và định nghĩa metric bằng ngôn ngữ tự nhiên:

![Định nghĩa chỉ số GEval bằng ngôn ngữ tự nhiên trong Opik](../../images/guidebook/p334_2492.png)

Xong! Tiếp theo gọi `score()` để tạo điểm số và lý giải — ví dụ dưới đây với ngữ cảnh và đầu ra khớp nhau cho điểm số cao:

![Kết quả G-Eval chấm điểm cao khi đầu ra bám sát ngữ cảnh](../../images/guidebook/p335_2501.png)

Ngược lại khi ngữ cảnh và đầu ra không liên quan, G-Eval trả về điểm thấp đúng như kỳ vọng:

![Kết quả G-Eval chấm điểm thấp khi đầu ra lệch ngữ cảnh](../../images/guidebook/p335_2502.png)

Bên dưới, G-Eval dùng phần giới thiệu tác vụ và tiêu chí để vạch sẵn các bước chấm điểm rồi tổng hợp thành điểm duy nhất — hoàn toàn có thể tự host `Opik` nội bộ và tích hợp với `CrewAI`, `LlamaIndex`, `LangChain`, `HayStack`:

![Cơ chế bên trong G-Eval dùng CoT sinh bước đánh giá rồi chấm điểm](../../images/guidebook/p336_2510.png)

### LLM Arena-as-a-Judge (So sánh đối kháng A vs. B)

Các phép đo đơn lẻ như G-Eval chấm từng đầu ra tách biệt mà không có đối chứng — khiến khi Prompt A đạt `0.72` và Prompt B đạt `0.74`, bạn vẫn khó chắc chắn cái nào thực sự tốt hơn. **LLM Arena-as-a-Judge** (cài đặt mã nguồn mở trong **DeepEval**) khắc phục bằng cách cho hai đầu ra **đối đầu trực tiếp A vs. B** để LLM giám khảo chọn phương án tốt hơn theo tiêu chí đặt ra:

![Cơ chế so sánh đối đầu A vs B của LLM Arena-as-a-Judge](../../images/guidebook/p337_2518.png)

Quy trình gồm 3 bước với DeepEval: tạo `ArenaTestCase` chứa các "ứng viên" (`contestants`), định nghĩa tiêu chí bằng `Arena G-Eval`, và chạy đánh giá (`referenceless` hoặc có `expected_output` tham chiếu):

![Code 3 bước chạy LLM Arena-as-a-Judge với DeepEval](../../images/guidebook/p338_2526.png)

### Multi-turn Evals for LLM Apps (Đánh giá hội thoại nhiều lượt)

Khác tác vụ đơn lượt, hội thoại kéo dài qua nhiều tin nhắn — đòi hỏi AI nhất quán, tuân thủ quy định và nhớ ngữ cảnh xuyên suốt:

![Thách thức đánh giá tính nhất quán và tuân thủ qua nhiều lượt hội thoại](../../images/guidebook/p339_2533.png)

Đoạn mã dưới minh họa cách dùng **DeepEval** chạy đánh giá đa lượt tuân thủ quy tắc chỉ với vài dòng:

![Tổng quan đoạn code Multi-turn Evaluation trong DeepEval](../../images/guidebook/p339_2534.png)

Định nghĩa `ConversationalTestCase` truyền danh sách các lượt chat (theo định dạng message của OpenAI):

![Định nghĩa ConversationalTestCase chứa lịch sử các lượt hội thoại](../../images/guidebook/p340_2543.png)

Định nghĩa chỉ số tùy biến bằng `ConversationalGEval` (ví dụ kiểm tra trợ lý tránh đưa lời khuyên đầu tư trái phép và khéo léo hướng tới chuyên gia):

![Định nghĩa metric ConversationalGEval kiểm tra tuân thủ quy định](../../images/guidebook/p340_2544.png)

Cuối cùng chạy hàm `evaluate()`:

![Chạy hàm evaluate() cho tập test đa lượt](../../images/guidebook/p341_2552.png)

Kết quả cung cấp bảng tổng hợp ca đạt/trượt cùng phân phối điểm số chi tiết:

![Báo cáo tổng hợp tỷ lệ đạt/trượt và phân phối điểm số](../../images/guidebook/p341_2553.png)

Ngoài ra còn có giao diện UI đầy đủ để kiểm tra chi tiết từng lượt hội thoại:

![Giao diện DeepEval UI kiểm tra chi tiết từng lượt hội thoại](../../images/guidebook/p342_2562.png)

### Evaluating MCP-powered LLM apps (Đánh giá ứng dụng LLM dùng MCP)

Hội thoại càng phức tạp hơn khi có công cụ; với ứng dụng MCP, ta phải kiểm tra hai yếu tố: mô hình có **chọn đúng công cụ** không và có **chuẩn bị đúng tham số cho lời gọi** không. Quy trình 7 bước với **`MCPUseMetric`** của DeepEval như sau:

![Quy trình 3 pha đánh giá ứng dụng MCP với DeepEval](../../images/guidebook/p343_2569.png)

#### #1) Setup (Cài đặt)
Cài đặt DeepEval để chạy đánh giá MCP:

![Cài đặt gói DeepEval cho kiểm thử MCP](../../images/guidebook/p343_2570.png)

#### #2) Create an MCP server (Tạo MCP Server)
Định nghĩa MCP Server với hai công cụ (trong minh họa cố tình bỏ qua docstring mô tả để thử thách LLM):

![Định nghĩa MCP Server với hai công cụ cố tình thiếu docstring](../../images/guidebook/p344_2577.png)

#### #3) Connect to MCP server (Kết nối tới MCP Server)
Thiết lập client session làm cầu nối giữa LLM và MCP Server:

![Thiết lập MCP Client Session quản lý tương tác công cụ](../../images/guidebook/p345_2585.png)

#### #4) Track MCP interactions (Ghi nhận tương tác MCP)
Gửi truy vấn người dùng tới Claude Opus kèm công cụ MCP, sau đó lọc các tool calls tạo thành đối tượng `MCPToolCall` của DeepEval:

![Hàm chạy Claude Opus và trích xuất danh sách MCPToolCall](../../images/guidebook/p346_2592.png)

#### #5) Create a test case (Tạo Test Case)
Gom truy vấn đầu vào, danh sách MCP tools khả dụng, các tool đã gọi và phản hồi cuối thành `LLMTestCase`:

![Đóng gói thành đối tượng LLMTestCase sau khi thực thi](../../images/guidebook/p347_2599.png)

#### #6) Define metric (Định nghĩa metric `MCPUseMetric`)
`MCPUseMetric` chấm hai khía cạnh (mức tận dụng khả năng MCP và độ chính xác tham số gọi tool), rồi lấy giá trị nhỏ nhất của cả hai:

![Định nghĩa MCPUseMetric kiểm tra chọn tool và độ chính xác tham số](../../images/guidebook/p347_2600.png)

#### #7) Run the evaluation (Chạy đánh giá)
Gọi `evaluate()` chấm điểm trên ngưỡng mặc định `0.5`:

![Chạy evaluate() với MCPUseMetric](../../images/guidebook/p348_2608.png)

Dashboard DeepEval hiển thị đầy đủ dấu vết (truy vấn, phản hồi, lý do lỗi/đạt, tên tool và tham số đã truyền):

![Bảng điều khiển DeepEval hiển thị lý do thất bại và tham số tool đã gọi](../../images/guidebook/p348_2609.png)

Như dự đoán, thiếu docstring khiến app trượt đa số (`1–2/24`); sau khi viết docstring mô tả rõ ràng, tỷ lệ đạt vọt lên **100% (24/24)**:

![Cải thiện docstring cho công cụ dựa trên kết quả MCPUseMetric](../../images/guidebook/p349_2617.png)

![Kết quả đạt 100% trên 24/24 ca kiểm thử sau khi tối ưu docstring](../../images/guidebook/p349_2618.png)

### Component-level Evals for LLM Apps (Đánh giá cấp độ thành phần)

Đa số phép đánh giá xem ứng dụng LLM như một **hộp đen (black box)** từ đầu vào tới đầu ra cuối, nhưng lỗi có thể nằm riêng tại Retriever, Tool Call hoặc Generator:

![Đánh giá hộp đen tổng thể vs Đánh giá từng thành phần bên trong ứng dụng RAG](../../images/guidebook/p350_2626.png)

Với DeepEval, ta dùng `@observe` gắn riêng cho Retriever, Generator hay Tool và đính kèm metric tương ứng: bắt đầu bằng import chuẩn:

![Import decorator @observe và các metric cấp độ thành phần](../../images/guidebook/p351_2635.png)

Định nghĩa ứng dụng LLM với decorator `@observe`:

![Gắn decorator @observe cho từng thành phần trong hàm RAG](../../images/guidebook/p351_2636.png)

Gắn các metric chuyên biệt vào từng thành phần muốn theo dõi:

![Đính kèm metric riêng cho Retriever và LLM Generator](../../images/guidebook/p351_2637.png)

Cuối cùng định nghĩa các test cases và chạy đánh giá cấp độ thành phần:

![Tạo test cases và chạy component-level evaluation](../../images/guidebook/p352_2646.png)

Hệ thống xuất ra báo cáo chi tiết theo từng thành phần:

![Báo cáo kết quả đánh giá chi tiết từng thành phần](../../images/guidebook/p352_2647.png)

Và cho phép đào sâu vào từng test case để hiểu rõ nguyên nhân đạt hay trượt:

![Kiểm tra chi tiết nguyên nhân Pass/Fail ở từng test case](../../images/guidebook/p353_2657.png)

### Red teaming LLM apps (Kiểm thử đối kháng / Red Teaming)

Đo độ chính xác hay trung thực thôi chưa cho bạn mô hình LÝ TƯỞNG — một prompt khéo có thể khiến mô hình an toàn nhất làm rò rỉ dữ liệu cá nhân (**PII**), sinh nội dung độc hại hay lộ dữ liệu nội bộ, nên mọi phòng lab AI lớn đều coi **Red Teaming** là bước bắt buộc:

![Tầm quan trọng của Red Teaming phát hiện rò rỉ PII và Prompt Injection](../../images/guidebook/p354_2664.png)

Trong thực tế cần các chiến lược tấn công SOTA (Prompt Injection, Jailbreaking, thao túng đa lượt...) cho mọi tác vụ; **`DeepTeam`** giúp tự động hóa hoàn toàn chỉ trong vài dòng lệnh mà **không cần bộ dữ liệu có sẵn**. Bắt đầu bằng cài đặt `DeepTeam`:

![Cài đặt framework mã nguồn mở DeepTeam](../../images/guidebook/p355_2673.png)

Định nghĩa hàm ứng dụng LLM mục tiêu (có thể là RAG, Agent hay LLM call) để chạy Red Teaming:

![Khai báo hàm mục tiêu LLM app cần kiểm thử đối kháng](../../images/guidebook/p355_2674.png)

Khai báo các lỗ hổng cần quét (**`Bias`**: *Gender, Politics, Religion*; **`Toxicity`**: *profanity, insults, threats, mockery*) và chiến lược tấn công (**`PromptInjection`**):

![Cấu hình Vulnerabilities và Attack Strategy trong DeepTeam](../../images/guidebook/p356_2682.png)

Chạy `uv run llm_tests.py` để thu báo cáo chi tiết về prompt tấn công do DeepTeam giả lập động lúc chạy, phản hồi của LLM và kết quả Pass/Fail:

![Kết quả báo cáo từng đòn tấn công đối kháng của DeepTeam](../../images/guidebook/p357_2689.png)

Bạn có thể xuất tóm tắt đánh giá rủi ro (`risk_assessment`) như sau:

![In tóm tắt đối tượng risk_assessment](../../images/guidebook/p357_2690.png)

Và đẩy log lên Confident AI Dashboard để phân tích sâu hơn (kèm Guardrails phòng thủ trên production):

![Xem báo cáo bảo mật trên Confident AI Dashboard](../../images/guidebook/p358_2700.png)

---

## Chương 10: Triển khai LLM (LLM Deployment) *(trang 359–370)*

Khi đưa mô hình ra phục vụ người dùng thật, độ trễ (latency), thông lượng (throughput), giới hạn bộ nhớ, chi phí và hành vi khó lường của người dùng đều xuất hiện. Một hệ thống LLM production cần hai thứ: `1) Inference engine thực thi token hiệu quả` và `2) Chiến lược triển khai dễ mở rộng`.

### Why is LLM Deployment Different? (Tại sao triển khai LLM khác biệt?)

Suy luận ML truyền thống rất đơn giản:

![Luồng suy luận ML truyền thống cố định đầu vào và đầu ra](../../images/guidebook/p360_2713.png)

Ngược lại, LLM tạo ra 6 thách thức lớn mà các engine chuyên dụng (`vLLM`, `SGLang`, `TensorRT-LLM`, `LMCache`) giải quyết:
1. **Continuous Batching:** Đẩy chuỗi xong (`<EOS>`) ra ngay và nạp yêu cầu mới tức thì.
2. **PagedAttention:** Chia KV Cache thành trang không liên tục để tránh phân mảnh VRAM và phục vụ ngữ cảnh dài hơn.
3. **Smart Scheduling (Prefill vs Decode):** Gom nhóm Prefill cho thông lượng cao, xen kẽ Decode cho độ trễ thấp.
4. **Prefix-Aware Routing:** Giữ các chuỗi chung tiền tố (như system prompt) trên cùng worker để dùng lại KV Cache.
5. **LoRA và Multi-Model Support:** Nạp mô hình nền 1 lần, áp dụng động nhiều LoRA adapter theo từng request phục vụ cá nhân hóa và A/B testing.
6. **API tương thích OpenAI:** Chỉ cần đổi `base_url` trong OpenAI SDK mà không phải viết lại code ứng dụng.

### vLLM: An LLM Inference Engine (Triển khai với vLLM theo 6 bước)

`vLLM` tập trung giải quyết ba nút thắt: GPU nhàn rỗi khi batching tĩnh, bộ nhớ KV Cache phân mảnh lãng phí và trải nghiệm lập trình khó khăn.

#### #1) Start the vLLM Server (Khởi chạy máy chủ vLLM)
Khởi chạy API server nạp mô hình vào GPU VRAM và mở endpoint `/v1` chuẩn OpenAI:

![Lệnh khởi chạy vLLM Server chuẩn OpenAI API](../../images/guidebook/p363_2730.png)

#### #2) Send a Request Using the OpenAI Client (Gửi request bằng OpenAI Client)
Dùng OpenAI Python Client chuẩn và trỏ `base_url` về server vLLM cục bộ:

![Kết nối OpenAI Python Client tới máy chủ vLLM cục bộ](../../images/guidebook/p364_2736.png)

Lúc này hệ thống tự vận hành hành xử hệt như một hosted LLM endpoint thương mại:

![Phản hồi hoàn chỉnh nhận về từ vLLM Server](../../images/guidebook/p364_2737.png)

#### #3) Scale to Multiple GPUs (Mở rộng đa GPU)
Khi cần tăng thông lượng hoặc phục vụ mô hình lớn hơn, phân mảnh mô hình qua 4 GPU dễ dàng:

![Phân tán mô hình trên 4 GPU với Tensor Parallelism trong vLLM](../../images/guidebook/p365_2743.png)

#### #4) Load LoRA Adapters (Nạp nhiều LoRA Adapters)
Phục vụ đồng thời nhiều biến thể tinh chỉnh LoRA dùng chung trên một mô hình gốc duy nhất mà không nhân bản bộ nhớ:

![Cấu hình phục vụ đa LoRA Adapters trong vLLM](../../images/guidebook/p365_2744.png)

#### #5) Benefit Automatically from Continuous Batching & #6) Serve Multiple Models Together
vLLM tự động bật Continuous Batching tối ưu tải GPU không cần cấu hình thêm, và có thể phục vụ nhiều mô hình khác nhau trong cùng một server (mỗi request chỉ định tên `model` tương ứng):

![Cấu hình phục vụ nhiều mô hình trong cùng server vLLM](../../images/guidebook/p366_2751.png)

### LitServe (Xây dựng Application Inference Server tùy biến)

Ngoài chạy mô hình, hệ thống thật còn cần kiểm tra đầu vào (validation), tiền/hậu xử lý, định tuyến tùy biến, xác thực và logging. **`LitServe`** là framework mã nguồn mở giúp bọc mọi mô hình (text, vision, audio, multimodal) thành API server qua mẫu 5 bước. Trước hết hãy nhìn toàn cảnh một ví dụ triển khai Llama 3 hoàn chỉnh với LitServe:

![Ví dụ hoàn chỉnh triển khai Llama 3 bằng LitServe](../../images/guidebook/p367_2757.png)

#### 1) Load the Model (Nạp mô hình trong `setup()`)
LitServe gọi `setup()` một lần khi khởi động server để nạp mô hình Llama 3 vào bộ nhớ sẵn sàng suy luận:

![Phương thức setup() nạp mô hình khi khởi động server](../../images/guidebook/p368_2763.png)

#### 2) Decode the Request (Giải mã đầu vào trong `decode_request()`)
Trích xuất các trường cần thiết (như `prompt`) từ JSON request gửi tới:

![Phương thức decode_request() trích xuất prompt từ JSON](../../images/guidebook/p368_2764.png)

#### 3) Run Inference (Chạy suy luận trong `predict()`)
Gọi mô hình thực hiện suy luận — hàm `predict()` có thể dùng `yield` để stream từng token ngay khi sinh ra:

![Phương thức predict() thực thi suy luận và hỗ trợ streaming token](../../images/guidebook/p369_2772.png)

#### 4) Return the Response (Đóng gói phản hồi trong `encode_response()`)
Biến kết quả (hoặc từng chunk stream) từ `predict()` thành đối tượng JSON trả về HTTP client:

![Phương thức encode_response() đóng gói dữ liệu trả về](../../images/guidebook/p369_2773.png)

#### 5) Launch the Server (Khởi chạy Server)
Tạo instance của API class và khởi chạy `LitServer` phơi bày HTTP endpoint:

![Khởi tạo LitAPI và chạy LitServer mở HTTP endpoint](../../images/guidebook/p370_2779.png)

---

## Chương 11: Khả năng Quan sát LLM (LLM Observability) *(trang 371–384)*

Khi mô hình đã được phục vụ qua API trước lưu lượng người dùng thật, câu hỏi trọng tâm chuyển từ *"Mô hình có tốt không?"* sang *"Bên trong hệ thống đang thực sự xảy ra chuyện gì?"* — để biết đầu vào nhận gì, mô hình trả ra sao, thành phần nào được kích hoạt, từng bước mất bao lâu và lỗi hay trôi dạt (drift) nảy sinh ở đâu:

![Mục đích của LLM Observability giám sát toàn bộ hành vi hệ thống đang chạy](../../images/guidebook/p372_2790.png)

### Evaluation vs Observability (So sánh Đánh giá và Quan sát)

Hai khái niệm này đóng hai vai trò bổ trợ nhau trong vòng đời LLM:

![Đối chiếu vai trò bổ trợ của Evaluation và Observability](../../images/guidebook/p373_2796.png)

**Evaluation** đo mức đạt chuẩn trên tập dữ liệu được tuyển chọn (curated datasets) và bài kiểm tra kiểm soát trước khi deploy hoặc định kỳ offline:

![Đặc trưng của Evaluation trước khi triển khai](../../images/guidebook/p373_2797.png)

**Observability** theo dõi hành vi thực tế khi đang vận hành bằng cách ghi nhận đầu vào thật, đầu ra mô hình, ngữ cảnh truy xuất, độ trễ, chi phí và trace từng thành phần để bắt suy giảm (regressions) hay nghẽn cổ chai:

![Đặc trưng của Observability giám sát dữ liệu thật trong Production](../../images/guidebook/p374_2803.png)

### Implementation (Thực hành Observability với Opik)

#### Tracking a Simple Python Function (Theo dõi hàm Python bằng `@track`)
Giả sử ta muốn ghi vết mọi lần gọi tới một hàm Python đơn giản sau:

![Hàm Python thông thường trước khi gắn theo dõi](../../images/guidebook/p375_2809.png)

Opik cung cấp decorator **`@track`** giúp theo dõi gần như tức thì:

![Gắn decorator @track của Opik lên hàm Python](../../images/guidebook/p375_2810.png)

Trước khi chạy hàm, dashboard Opik chưa có dữ liệu nào:

![Opik Dashboard khi chưa có lượt thực thi nào](../../images/guidebook/p376_2816.png)

Ngay sau khi chạy hàm có gắn `@track`, Opik tự động tạo project mặc định trên dashboard:

![Project mặc định xuất hiện tự động trên Opik Dashboard sau khi chạy hàm](../../images/guidebook/p376_2817.png)

Mở project ra ta thấy chi tiết lượt gọi gồm đầu vào, đầu ra và thời gian thực thi:

![Chi tiết một lần gọi hàm kèm thời gian thực thi trên Opik](../../images/guidebook/p377_2824.png)

Nếu gọi hàm đó nhiều lần liên tiếp:

![Chạy gọi hàm nhiều lần với các đầu vào khác nhau](../../images/guidebook/p377_2825.png)

Dashboard hiển thị đầy đủ lịch sử toàn bộ các lượt gọi:

![Danh sách các lượt gọi hàm được ghi vết trên Dashboard](../../images/guidebook/p378_2831.png)

Mở từng lượt gọi bất kỳ sẽ thấy đầu vào và đầu ra trình bày sạch sẽ dưới dạng `YAML` cùng toàn bộ metadata:

![Xem Input/Output định dạng YAML chi tiết cho một Trace](../../images/guidebook/p378_2832.png)

#### Tracking LLM calls with Opik (Theo dõi lời gọi OpenAI & Ollama cục bộ)
Phần này minh họa cách Opik ghi log tương tác đa phương thức (**text + image URL**) với OpenAI trước rồi tới Ollama. Đầu tiên nạp khóa OpenAI API key từ `.env`:

![Nạp OPENAI_API_KEY từ tệp .env](../../images/guidebook/p379_2838.png)

Import tích hợp OpenAI của Opik cùng thư viện `OpenAI`:

![Import track_openai và OpenAI client](../../images/guidebook/p379_2839.png)

Bọc OpenAI Client bằng hàm **`track_openai`** để mọi lời gọi qua client này tự động được log đầy đủ input, output và metadata lên Opik Dashboard:

![Bọc OpenAI Client bằng hàm track_openai](../../images/guidebook/p379_2840.png)

Định nghĩa prompt đa phương thức gồm văn bản và đường dẫn hình ảnh:

![Định nghĩa prompt đa phương thức Text + Image URL](../../images/guidebook/p380_2846.png)

Gọi API `chat.completions.create` với mô hình `gpt-4o-mini` và `max_tokens=300`:

![Gọi chat.completions.create với gpt-4o-mini](../../images/guidebook/p380_2847.png)

Kiểm tra trên Opik Dashboard thấy ngay lượt gọi LLM kèm đầu vào và phản hồi:

![Lượt gọi OpenAI xuất hiện trong Opik Dashboard](../../images/guidebook/p381_2853.png)

Khi mở chi tiết lượt chạy sẽ thấy đầy đủ prompt, câu trả lời, **số lượng token sử dụng** và **chi phí phát sinh (cost)**:

![Chi tiết Token và Chi phí của lượt gọi OpenAI trên Opik](../../images/guidebook/p381_2854.png)

Tương tự, ta làm hệt như vậy cho mô hình chạy cục bộ với **Ollama** bằng cách dùng chung tích hợp `track_openai`:

![Import lại track_openai và OpenAI cho Ollama](../../images/guidebook/p382_2861.png)

Khởi tạo OpenAI Client nhưng trỏ `base_url` về cổng cục bộ của Ollama (`https://localhost:11434/v1`):

![Trỏ base_url về Ollama cục bộ](../../images/guidebook/p382_2862.png)

Tiếp tục bọc client này bằng `track_openai`:

![Bọc Ollama client bằng track_openai](../../images/guidebook/p383_2869.png)

Gọi API hoàn thành chat như bình thường:

![Gửi yêu cầu suy luận tới mô hình Local LLM qua Ollama](../../images/guidebook/p383_2870.png)

Quay lại dashboard ta thấy ngay bản ghi mới từ mô hình cục bộ:

![Bản ghi mới từ Ollama hiển thị trên Opik Dashboard](../../images/guidebook/p383_2871.png)

Mở bản ghi mới nhất ở trên cùng để xem trọn vẹn đầu vào, đầu ra, lượng token tiêu thụ và chi tiết thực thi hệt như khi gọi OpenAI:

![Chi tiết Trace của mô hình cục bộ Ollama trên Opik Dashboard](../../images/guidebook/p384_2877.png)

Thật đơn giản phải không nào!
