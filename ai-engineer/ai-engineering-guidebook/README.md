# AI Engineering Guidebook (2025 Edition) — Bản dịch Tiếng Việt Đầy đủ

> **Tác giả gốc:** Akshay Pachaar & Avi Chawla ([DailyDoseofDS.com](https://www.dailydoseofds.com/)) — *AI Engineering (2025 Edition): System Design Patterns for LLMs, RAG and Agents*.
>
> **Ghi chú:** Tài liệu dưới đây được dịch trọn vẹn sang tiếng Việt, giữ nguyên nội dung, cấu trúc 11 chương và toàn bộ hình ảnh minh họa trích xuất trực tiếp từ cuốn sách gốc để phục vụ học tập trên giao diện web.

⬅️ [Về trang chủ Giáo trình AI Engineer](../README.md) · [Roadmap](../ROADMAP.md)

---

## Mục lục 11 Chương trong Sách

1. [Chương 1: Mô hình Ngôn ngữ Lớn (LLMs)](#chương-1-mô-hình-ngôn-ngữ-lớn-llms)
2. [Chương 2: Kỹ thuật Thiết kế Lời nhắc (Prompt Engineering)](#chương-2-kỹ-thuật-thiết-kế-lời-nhắc-prompt-engineering)
3. [Chương 3: Tinh chỉnh Mô hình (Fine-tuning)](#chương-3-tinh-chỉnh-mô-hình-fine-tuning)
4. [Chương 4: Tạo sinh Tăng cường Truy xuất (RAG)](#chương-4-tạo-sinh-tăng-cường-truy-xuất-rag)
5. [Chương 5: Kỹ thuật Ngữ cảnh (Context Engineering)](#chương-5-kỹ-thuật-ngữ-cảnh-context-engineering)
6. [Chương 6: Tác tử AI (AI Agents)](#chương-6-tác-tử-ai-ai-agents)
7. [Chương 7: Giao thức Ngữ cảnh Mô hình (MCP)](#chương-7-giao-thức-ngữ-cảnh-mô-hình-mcp)
8. [Chương 8: Tối ưu hóa LLM (LLM Optimization)](#chương-8-tối-ưu-hóa-llm-llm-optimization)
9. [Chương 9: Đánh giá LLM (LLM Evaluation)](#chương-9-đánh-giá-llm-llm-evaluation)
10. [Chương 10: Triển khai LLM (LLM Deployment)](#chương-10-triển-khai-llm-llm-deployment)
11. [Chương 11: Khả năng Quan sát LLM (LLM Observability)](#chương-11-khả-năng-quan-sát-llm-llm-observability)

---

## Chương 1: Mô hình Ngôn ngữ Lớn (LLMs)

### 1.1. LLM là gì?

Hãy tưởng tượng ai đó bắt đầu một câu: *"Ngày xửa ngày..."* — bạn tự nhiên nghĩ ngay tới *"xưa"*. Hoặc họ nói: *"Thủ đô của Pháp là..."* — bạn lập tức nghĩ tới *"Paris"*. Hành động đơn giản là **dự đoán từ tiếp theo** chính là nền tảng vận hành của các Mô hình Ngôn ngữ Lớn (*Large Language Models — LLMs*).

![Minh họa dự đoán từ tiếp theo 1](../../images/guidebook/p008_185.png)
![Minh họa dự đoán từ tiếp theo 2](../../images/guidebook/p008_186.png)

Chúng học cách đưa ra các dự đoán này bằng việc đọc một lượng văn bản khổng lồ: sách, bài báo, công trình khoa học, mã nguồn, hội thoại và các bản hướng dẫn. Khi được tiếp xúc đủ nhiều, mô hình trở nên đặc biệt giỏi trong việc viết tiếp bất kỳ đoạn văn bản nào một cách mạch lạc và có ý nghĩa.

Ở cấp độ kỹ thuật, LLM xử lý văn bản theo các đơn vị nhỏ gọi là **token**. Một token có thể là một từ, một phần của từ hoặc thậm chí là dấu câu. Mô hình nhìn vào các token đã xuất hiện trước đó và dự đoán token tiếp theo. Lặp lại quá trình này sẽ tạo ra câu trả lời hoàn chỉnh, lời giải thích hoặc mã nguồn. Mọi thứ LLM làm được — từ tóm tắt tài liệu, sinh hàm code cho đến giải thích khái niệm — đều nảy sinh từ việc chọn token tiếp theo khớp nhất với các mẫu hình nó đã học.

![Token hóa văn bản](../../images/guidebook/p009_193.png)
![Vòng lặp sinh token tiếp theo](../../images/guidebook/p009_194.png)

Nói một cách chính thức, **Mô hình Ngôn ngữ Lớn (LLM)** là một mạng nơ-ron dựa trên kiến trúc Transformer được huấn luyện trên các kho ngữ liệu văn bản khổng lồ để dự đoán token tiếp theo trong một chuỗi, và thông qua quá trình này mô hình đạt được khả năng hiểu, tạo sinh và suy luận với ngôn ngữ tự nhiên.

![Định nghĩa LLM](../../images/guidebook/p010_202.png)

### 1.2. Tại sao chúng ta cần LLM?

Trước khi có LLM, các hệ thống AI được xây dựng riêng lẻ cho từng tác vụ cụ thể:
- Một hệ thống dịch máy chỉ làm được việc dịch thuật.
- Một bộ tóm tắt chỉ biết tóm tắt.
- Một bộ phân loại cảm xúc chỉ nhận diện được cảm xúc.

Mỗi bài toán mới lại đòi hỏi một mô hình mới và một pipeline mới, tạo ra một hệ sinh thái phân mảnh không thể mở rộng. LLM đã thay đổi điều đó. Bằng cách học cấu trúc tổng quát của ngôn ngữ trên hàng triệu lĩnh vực, **một mô hình duy nhất** bỗng nhiên có thể thực hiện nhiều tác vụ mà không cần lập trình tường minh cho từng việc. Ngôn ngữ tự nhiên vốn mã hóa sẵn các bước suy luận, tri thức thực tế, lời giải thích và mẫu giao tiếp; việc huấn luyện trên kho văn bản đủ lớn cho phép một hệ thống duy nhất trả lời câu hỏi, viết code, phân tích văn bản chỉ bằng cách dự đoán phần tiếp theo của đầu vào.

![Hệ thống chuyên biệt vs LLM đa năng](../../images/guidebook/p011_209.png)
![Khả năng đa tác vụ từ ngôn ngữ](../../images/guidebook/p012_215.png)

### 1.3. Điều gì làm nên chữ "Lớn" (Large) của LLM?

Khi gọi một mô hình ngôn ngữ là "lớn", ta đang nói tới quy mô của 3 yếu tố:
- **Số lượng tham số (*parameters*)** mà mô hình chứa.
- **Lượng dữ liệu (*data*)** mô hình được huấn luyện.
- **Năng lực tính toán (*compute*)** dùng để huấn luyện.

![Ba yếu tố quy mô LLM](../../images/guidebook/p013_221.png)
![Tham số và quy mô](../../images/guidebook/p013_222.png)

Tham số là các giá trị nội tại mà mô hình tự điều chỉnh trong lúc huấn luyện; mỗi tham số đại diện cho một mảnh nhỏ trong các mẫu hình đã học. Các mô hình ngôn ngữ đời trước nhỏ hơn nhiều và chỉ nắm bắt được mẫu hình bề mặt (bắt chước văn phong nhưng chật vật khi cần suy luận, trừu tượng hóa hay tổng quát hóa). Khi tăng kích thước mô hình, độ đa dạng dữ liệu và năng lực tính toán, một sự chuyển biến rõ rệt xuất hiện (**emergent capabilities**): mô hình lớn bắt đầu tuân theo chỉ dẫn chi tiết, thực hiện suy luận nhiều bước và giải quyết những bài toán chưa từng gặp trực tiếp trong tập huấn luyện.

![Sự trỗi dậy năng lực theo quy mô](../../images/guidebook/p014_228.png)

### 1.4. LLM được xây dựng như thế nào?

Kiến trúc cốt lõi của các LLM hiện đại là **Transformer**, được thiết kế để quan sát toàn bộ các token đầu vào cùng lúc và xác định những phần nào trong văn bản liên quan mật thiết nhất tới nhau — giúp theo dõi câu dài và các tham chiếu ở xa.

Quá trình xử lý gồm các thành phần cốt lõi:
1. **Tokenization:** Văn bản được tách thành các token (một từ hoặc mảnh từ tùy tần suất xuất hiện) để giữ kích thước từ vựng vừa phải và xử lý mọi ngôn ngữ, sau đó ánh xạ sang biểu diễn số.
2. **Transformer Layers:** Nhiều tầng Transformer xếp chồng lên nhau; mỗi tầng tinh chỉnh biểu diễn token bằng cách kết hợp ngữ cảnh từ các token xung quanh.
3. **Self-Attention:** Cơ chế cốt lõi giúp mô hình quyết định mỗi token cần "chú ý" nhiều hay ít tới các token khác trong câu.

![Tokenization và các tầng Transformer](../../images/guidebook/p016_240.png)
![Kiến trúc đầy đủ của Transformer Decoder](../../images/guidebook/transformer_architecture.png)
![Positional Embedding và Transformer Decoder Block](../../images/guidebook/p017_247.png)

### 1.5. Huấn luyện một LLM từ đầu qua 4 giai đoạn

1. **Tiền huấn luyện (*Pre-training*):** Khởi tạo trọng số ngẫu nhiên và cho mô hình học dự đoán token tiếp theo trên hàng nghìn tỷ token văn bản. Giai đoạn này tạo ra **Base Model** (rất giàu tri thức nhưng chưa biết trò chuyện hay tuân lệnh — nếu bạn hỏi một câu, nó có thể viết tiếp... một câu hỏi khác giống như trong đề thi!).
2. **Tinh chỉnh theo chỉ dẫn (*Instruction Fine-tuning / SFT*):** Huấn luyện mô hình trên hàng chục nghìn đến hàng triệu cặp *(Hướng dẫn / Câu hỏi → Câu trả lời mẫu)* để biến Base Model thành trợ lý biết nghe lệnh.
3. **Tinh chỉnh theo sở thích (*Preference Fine-tuning — RLHF / PPO*):** Người đánh giá chọn phương án tốt hơn giữa 2 câu trả lời để huấn luyện **Reward Model**, sau đó cập nhật LLM bằng thuật toán học tăng cường **PPO** giúp mô hình an toàn và hữu ích hơn ngay cả khi không có một đáp án đúng duy nhất.
4. **Tinh chỉnh suy luận (*Reasoning Fine-tuning — RLVR / GRPO*):** Với các bài toán có đáp án kiểm chứng được (toán, logic, code), ta so sánh kết quả mô hình sinh ra với đáp án đúng để gán phần thưởng trực tiếp (*Reinforcement Learning with Verifiable Rewards*, tiêu biểu là **GRPO** của DeepSeek).

![Giai đoạn Pre-training](../../images/guidebook/p019_258.png)
![Base Model và dự đoán tiếp văn bản](../../images/guidebook/p020_264.png)
![Base Model vs Instruction Model](../../images/guidebook/p020_265.png)
![Instruction Fine-tuning](../../images/guidebook/p021_271.png)
![Tinh chỉnh dữ liệu chỉ dẫn](../../images/guidebook/p022_277.png)
![So sánh phản hồi trước và sau SFT](../../images/guidebook/p022_278.png)
![Preference Fine-tuning RLHF](../../images/guidebook/p023_284.png)

### 1.6. LLM hoạt động và sinh văn bản như thế nào?

Nền tảng toán học của LLM là **Xác suất có điều kiện $P(A \mid B)$**: xác suất sự kiện $A$ xảy ra khi đã biết sự kiện $B$ đã xảy ra. Khi sinh văn bản, mô hình tính phân phối xác suất có điều kiện cho mọi token tiếp theo dựa trên chuỗi ngữ cảnh đứng trước.

![Xác suất có điều kiện trực quan](../../images/guidebook/p024_290.png)
![Ví dụ xác suất có điều kiện](../../images/guidebook/p025_298.png)
![Dự đoán từ tiếp theo theo xác suất](../../images/guidebook/p026_305.png)
![Phân phối xác suất trên từ vựng](../../images/guidebook/p026_306.png)
![Quá trình huấn luyện phân phối](../../images/guidebook/p027_314.png)

Tuy nhiên, nếu lúc nào cũng chọn từ có xác suất cao nhất (Greedy), văn bản sẽ bị lặp đi lặp lại và thiếu sáng tạo. Vì vậy LLM dùng bước **lấy mẫu (*sampling*)** kết hợp tham số **Temperature** điều chỉnh hàm Softmax:
- **Temperature thấp (`~0`):** Xác suất dồn chặt vào token đỉnh nhất $\rightarrow$ đầu ra gần như tất định.
- **Temperature cao:** Phân phối phẳng ra $\rightarrow$ đầu ra đa dạng, ngẫu nhiên và sáng tạo hơn (nhưng dễ nhiễu hơn).

![Sampling khi sinh token](../../images/guidebook/p028_321.png)
![Minh họa ảnh hưởng của Temperature](../../images/guidebook/p028_322.png)
![Công thức Softmax với Temperature](../../images/guidebook/p029_330.png)
![Ví dụ code Temperature](../../images/guidebook/p029_331.png)
![Tổng kết cơ chế sinh văn bản LLM](../../images/guidebook/p030_339.png)

### 1.7. 7 Tham số Sinh văn bản Quan trọng của LLM (+ Bonus: `min-p`)

1. **`max_tokens`:** Giới hạn cứng số token tối đa được sinh trong một lượt trả lời. Quá thấp gây cụt ý; quá cao gây lãng phí tính toán.
2. **`temperature`:** Điều khiển độ ngẫu nhiên (`~0` cho QA/code, `0.7–1.0` cho sáng tạo).
3. **`top_k`:** Chỉ giữ lại $k$ token có xác suất cao nhất để lấy mẫu (vd `k=5`).
4. **`top_p` (*Nucleus Sampling*):** Chọn tập nhỏ nhất các token đứng đầu sao cho tổng xác suất tích lũy đạt ngưỡng $p$ (vd `top_p=0.9`), linh hoạt hơn `top_k`.
5. **`frequency_penalty`:** Giảm xác suất tái sử dụng những token đã xuất hiện nhiều lần (dương $\rightarrow$ chống lặp khi tóm tắt; âm $\rightarrow$ khuyến khích lặp).
6. **`presence_penalty`:** Khuyến khích mô hình đưa vào các token chưa từng xuất hiện trong đoạn văn để mở rộng chủ đề mới.
7. **`stop` sequences:** Danh sách chuỗi ký tự tùy chỉnh buộc mô hình dừng sinh ngay lập tức (rất quan trọng để chặn văn bản thừa khi sinh JSON).
- **Bonus — `min-p sampling`:** Thay vì giữ khối xác suất cộng dồn cố định, `min-p` nhìn vào xác suất của token cao nhất $p_{\max}$ và chỉ giữ các token đạt ít nhất một tỷ lệ phần trăm so với đỉnh đó (vd $\ge 10\% \times p_{\max}$), tự động thu hẹp khi mô hình chắc chắn và nới rộng khi mô hình phân vân.

![Max tokens và Temperature](../../images/guidebook/p031_348.png)
![Top-k sampling](../../images/guidebook/p031_349.png)
![Minh họa Top-k](../../images/guidebook/p031_350.png)
![Top-p nucleus sampling](../../images/guidebook/p032_359.png)
![Frequency penalty](../../images/guidebook/p032_360.png)
![Presence penalty](../../images/guidebook/p032_361.png)
![Stop sequences và min-p](../../images/guidebook/p033_373.png)

### 1.8. 4 Chiến lược Giải mã Văn bản (+ Bonus: `SLED`)

1. **Greedy Strategy:** Chọn token xác suất cao nhất ở mỗi bước — đơn giản nhưng hay lặp câu.
2. **Multinomial Sampling:** Lấy mẫu ngẫu nhiên theo phân phối xác suất (điều chỉnh bởi Temperature).
3. **Beam Search:** Ở mỗi bước giữ lại `k` chuỗi dở dang (*beams*) có tổng xác suất tích lũy cao nhất nhằm xấp xỉ cực đại toàn cục (rất tốt cho dịch máy).
4. **Contrastive Search:** Phạt các token quá giống với phần văn bản đã sinh, cân bằng độ trôi chảy và tính đa dạng để tránh kẹt vòng lặp ở văn bản dài.
- **Bonus — `SLED` (*Self-Logits Evolution Decoding*):** Thay vì chỉ dùng logits ở tầng Transformer cuối cùng (nơi tín hiệu sự thật ở các tầng sớm đôi khi bị mờ đi), SLED đối chiếu sự tiến hóa của logits qua mọi tầng để điều hướng token cuối bám sát tri thức thực tế hơn mà không cần huấn luyện lại.

![4 chiến lược giải mã văn bản](../../images/guidebook/p034_381.png)
![Greedy vs Multinomial Sampling](../../images/guidebook/p035_388.png)
![Hạn chế chọn cục bộ](../../images/guidebook/p035_389.png)
![Beam Search](../../images/guidebook/p036_399.png)
![Contrastive Search](../../images/guidebook/p036_400.png)
![SLED - Self-Logits Evolution Decoding](../../images/guidebook/p037_409.png)

### 1.9. 3 Kỹ thuật Huấn luyện LLM bằng một LLM khác (*Distillation*)

LLM không chỉ học từ văn bản thô mà còn học từ chính các LLM lớn hơn (như Llama 4 Scout/Maverick học từ Llama 4 Behemoth, Gemma học từ Gemini, hay DeepSeek-R1 chưng cất sang Qwen/Llama):
1. **Soft-label Distillation:** Teacher đã train xong sinh phân phối xác suất Softmax đầy đủ để Student học khớp theo. *Hạn chế:* cần quyền truy cập trọng số Teacher và lưu soft-label trên kho `5 nghìn tỷ` token tốn dung lượng khổng lồ.
2. **Hard-label Distillation:** Dùng Teacher sinh câu trả lời mẫu cuối cùng (one-hot / chuỗi văn bản) rồi huấn luyện Student khớp theo — cách DeepSeek chưng cất R1 sang Qwen và Llama 3.1.
3. **Co-distillation:** Huấn luyện đồng thời Teacher và Student trên từng batch (Teacher học nhãn cứng, Student học kết hợp nhãn cứng + soft-label tức thời của Teacher), không phải lưu soft-label ra đĩa.

![3 kỹ thuật Distillation LLM](../../images/guidebook/p038_415.png)
![Pre-training vs Post-training Distillation](../../images/guidebook/p039_422.png)
![Soft-label vs Hard-label Distillation](../../images/guidebook/p040_429.png)
![Co-distillation](../../images/guidebook/p041_437.png)

### 1.10. 4 Cách Chạy LLM Cục bộ (*Local LLMs*)

Chạy LLM cục bộ giúp bảo vệ quyền riêng tư dữ liệu và thử nghiệm nhanh trước khi lên cloud:
1. **Ollama:** Cài đặt nhanh gọn và chạy bằng dòng lệnh đơn giản, hỗ trợ tích hợp Python và các framework.
2. **LM Studio:** Ứng dụng desktop có giao diện giống ChatGPT, giữ 100% dữ liệu trên máy cá nhân.
3. **vLLM:** Thư viện phục vụ suy luận tốc độ cao với API tương thích chuẩn OpenAI.
4. **llama.cpp:** Cài đặt tối giản, hiệu năng cao trên CPU/GPU cá nhân với định dạng `GGUF`.

![Chạy LLM với Ollama](../../images/guidebook/p042_444.png)
![Lệnh tải và chạy model Ollama](../../images/guidebook/p042_445.png)
![Tích hợp Python Ollama](../../images/guidebook/p042_446.png)
![LM Studio và vLLM](../../images/guidebook/p043_456.png)
![LlamaCPP 1](../../images/guidebook/p044_462.png)
![LlamaCPP 2](../../images/guidebook/p044_463.png)

### 1.11. Transformer vs Mixture of Experts (`MoE`) trong LLM

Để mở rộng dung lượng mô hình mà không khiến chi phí suy luận tăng tương ứng theo số tham số, kiến trúc **Mixture of Experts (`MoE`)** thay khối `Feed-Forward Network` đơn lẻ trong Transformer bằng nhiều mạng chuyên gia (`Experts`) nhỏ hơn và chỉ kích hoạt `Top-K` chuyên gia cho mỗi token thông qua bộ định tuyến **Router** (tính điểm Softmax).

![So sánh kiến trúc Transformer và Mixture of Experts](../../images/guidebook/p046_474.png)
![Chi tiết Router và các Expert](../../images/guidebook/p046_475.png)
![Luồng xử lý token qua các tầng MoE](../../images/guidebook/p047_483.png)

**Hai thách thức khi huấn luyện MoE và cách khắc phục:**
1. *Một số chuyên gia bị bỏ đói không được học:* Nếu Expert 2 được chọn sớm và tốt hơn chút, Router tiếp tục chọn mãi Expert 2. **Giải pháp:** Thêm nhiễu (*noise*) vào đầu ra Router và đặt mọi logits ngoài Top-K về `-infinity` để các chuyên gia khác có cơ hội được chọn và cập nhật.
2. *Quá tải không cân bằng token:* Giới hạn số token tối đa một chuyên gia được xử lý; token dư được chuyển sang chuyên gia phù hợp kế tiếp (tiêu biểu như **Mixtral 8x7B** của MistralAI).

![Thách thức mất cân bằng chuyên gia trong MoE](../../images/guidebook/p048_490.png)
![Vòng lặp thiên vị Expert](../../images/guidebook/p048_491.png)
![Giải pháp cân bằng tải MoE](../../images/guidebook/p049_500.png)

---

## Chương 2: Kỹ thuật Thiết kế Lời nhắc (Prompt Engineering)

### 2.1. Prompt Engineering là gì?

Prompt Engineering là cách đơn giản và ít tốn kém nhất để điều khiển LLM mà không phải sửa đổi trọng số bên trong mô hình — giống như vô-lăng lái mô hình đi đúng hướng: suy nghĩ từng bước, tuân thủ ràng buộc, tập trung vào trọng tâm và tránh câu trả lời hời hợt.

![Vai trò của Prompt Engineering](../../images/guidebook/p051_512.png)

### 2.2. 3 Kỹ thuật Prompting tăng cường Suy luận (+ Bonus: `ARQ`)

![3 kỹ thuật prompting cho suy luận](../../images/guidebook/p052_518.png)

1. **Chain-of-Thought (CoT):** Khuyến khích LLM suy luận từng bước trước khi chốt đáp án cuối.
2. **Self-Consistency (Majority Voting over CoT):** Chạy nhiều đường suy luận CoT khác nhau (với `temperature > 0`) rồi chọn đáp án xuất hiện nhiều nhất.
3. **Tree of Thoughts (ToT):** Tại mỗi bước suy luận, mô hình mở ra nhiều nhánh hướng đi dạng cây và dùng bộ đánh giá chọn nhánh triển vọng nhất — mạnh hơn CoT nhưng tốn tài nguyên hơn.

![Minh họa Chain of Thought](../../images/guidebook/p053_525.png)
![Ví dụ CoT](../../images/guidebook/p053_526.png)
![Self-Consistency](../../images/guidebook/p054_533.png)
![Tree of Thoughts](../../images/guidebook/p054_534.png)

- **Bonus — `ARQ` (*Attentive Reasoning Queries*):** Trong hội thoại dài với system prompt hàng nghìn chữ, suy luận tự do kiểu CoT dễ khiến mô hình quên quy tắc ở giữa chừng. ARQ ép mô hình trả lời các câu hỏi kiểm tra chuyên biệt có cấu trúc bên trong **JSON schema** trước khi gọi tool hay phản hồi (đạt `90.2%` thành công trên 87 kịch bản so với `86.1%` của CoT và `81.5%` của trả lời trực tiếp; được tích hợp trong framework **Parlant**).

![Attentive Reasoning Queries (ARQ)](../../images/guidebook/p056_547.png)
![Kết quả thực nghiệm ARQ vs CoT](../../images/guidebook/p057_555.png)
![Cấu trúc 3 module của ARQ trong Parlant](../../images/guidebook/p057_556.png)
![Tổng kết ARQ](../../images/guidebook/p058_563.png)

### 2.3. Verbalized Sampling (Khắc phục *Mode Collapse* sau căn chỉnh)

Các phương pháp căn chỉnh như RLHF giúp mô hình an toàn nhưng vô tình làm sụt giảm mạnh độ đa dạng đầu ra (*mode collapse*) do **thiên kiến điển hình (*typicality bias*)** của người gán nhãn (thường ưu tiên câu trả lời quen thuộc, dễ đọc). Tuy nhiên, phân phối đa dạng học được lúc Pre-training vẫn nằm nguyên trong trọng số mô hình!

**Verbalized Sampling** dùng chính prompt làm "công tắc": thay vì hỏi *"Hãy kể một câu chuyện cười"*, hãy yêu cầu *"Hãy sinh 5 phương án trả lời kèm xác suất tương ứng của từng phương án"* — ép mô hình khai thác lại toàn bộ phân phối phong phú thời Pre-training, tăng độ đa dạng lên `1.6–2.1×` và khôi phục khoảng `66.8%` độ đa dạng gốc.

![Hiện tượng Mode Collapse và Typicality Bias](../../images/guidebook/p059_571.png)
![Cơ chế căn chỉnh RLHF thu hẹp phân phối](../../images/guidebook/p059_572.png)
![Hai nhân cách của LLM sau alignment](../../images/guidebook/p060_580.png)
![Cơ chế Verbalized Sampling](../../images/guidebook/p061_587.png)

### 2.4. JSON Prompting cho LLM

Lời nhắc ngôn ngữ tự nhiên dễ mơ hồ và khiến định dạng đầu ra thay đổi thất thường. **JSON Prompting** tận dụng việc LLM đã được huấn luyện rất kỹ trên dữ liệu API/web để mang lại 3 lợi ích: (1) cấu trúc tạo sự chắc chắn, (2) kiểm soát chặt đầu ra, và (3) tái sử dụng làm template cho hệ thống phần mềm. Ngoài JSON, nhiều mô hình cũng xử lý rất tốt **XML** (đặc biệt là Claude) hoặc **Markdown**.

![So sánh Prompt tự nhiên vs JSON Prompt](../../images/guidebook/p063_599.png)
![Ví dụ JSON Prompting](../../images/guidebook/p063_600.png)
![Cấu trúc JSON mang lại độ chính xác](../../images/guidebook/p064_607.png)
![Tái sử dụng JSON Template 1](../../images/guidebook/p065_615.png)
![Tái sử dụng JSON Template 2](../../images/guidebook/p065_616.png)
![So sánh định dạng JSON, XML và Markdown](../../images/guidebook/p066_624.png)

---

## Chương 3: Tinh chỉnh Mô hình (Fine-tuning)

### 3.1. Fine-tuning là gì?

Trước kỷ nguyên LLM, mỗi khi một mô hình hữu ích được mã nguồn mở, người dùng thường tinh chỉnh (*fine-tune*) mô hình đó cho bài toán riêng. **Fine-tuning** nghĩa là điều chỉnh trọng số của mô hình đã tiền huấn luyện trên một tập dữ liệu mới để cải thiện hiệu năng. Dữ liệu gốc khi tiền huấn luyện có thể khác về phân phối, mẫu hình hoặc mức độ nhiễu so với dữ liệu thực tế của bạn (ví dụ: điều chỉnh BERT cho một tác vụ chuyên ngành cụ thể).

![Quá trình Fine-tuning truyền thống](../../images/guidebook/p068_636.png)

### 3.2. Vấn đề của Fine-tuning truyền thống trên LLM

Khi áp dụng tinh chỉnh toàn bộ trọng số lên các mô hình lớn hàng trăm tỷ tham số như GPT-3 (`175B` tham số), bài toán trở nên bất khả thi với đa số hạ tầng:
- Riêng việc lưu trọng số ở độ chính xác `float16` đã tốn **`350 GB` bộ nhớ**.
- Nếu 10 người dùng fine-tune $\rightarrow$ `3.500 GB`; 1.000 người $\rightarrow$ `350.000 GB`; 100.000 người $\rightarrow$ `35 triệu GB`, chưa kể chi phí giữ nóng hàng trăm GB trên RAM/GPU để phục vụ yêu cầu bất chợt.

![So sánh BERT-large và GPT-3](../../images/guidebook/p069_642.png)
![Bài toán lưu trữ khi nhiều người dùng fine-tune](../../images/guidebook/p070_648.png)

### 3.3. 5 Kỹ thuật Fine-tuning LLM Hiệu quả (+ Bonus: `LoRA-drop`, `QLoRA`, `DoRA`)

![5 kỹ thuật Fine-tuning LLM](../../images/guidebook/p071_654.png)

1. **LoRA (*Low-Rank Adaptation*):** Gắn thêm hai ma trận hạng thấp $A$ và $B$ song song với ma trận trọng số đóng băng $W$; toàn bộ cập nhật chỉ huấn luyện trên $A$ và $B$.
2. **LoRA-FA (*Frozen-A*):** Đóng băng luôn ma trận $A$ và chỉ cập nhật ma trận $B$ để giảm thêm bộ nhớ kích hoạt (*activation memory*).
3. **VeRA:** Giữ nguyên cặp $A, B$ ngẫu nhiên đóng băng và **dùng chung qua mọi tầng**, chỉ học các vector tỉ lệ nhỏ `b` và `d` riêng cho từng tầng.
4. **Delta-LoRA:** Ngoài việc huấn luyện $A$ và $B$, cộng thêm hiệu số (*delta*) giữa tích $AB$ ở hai bước liên tiếp vào chính ma trận $W$.
5. **LoRA+:** Đặt tốc độ học (*learning rate*) cho ma trận $B$ cao hơn ma trận $A$ để hội tụ tối ưu hơn.

![Cơ chế LoRA](../../images/guidebook/p072_661.png)
![LoRA-FA](../../images/guidebook/p073_669.png)
![VeRA](../../images/guidebook/p073_670.png)
![Delta-LoRA](../../images/guidebook/p074_678.png)
![LoRA+](../../images/guidebook/p074_679.png)

- **Bonus — `LoRA-drop`:** Không phải tầng nào cũng hưởng lợi ngang nhau từ LoRA. Sau vài bước thử nghiệm, đo độ lớn kích hoạt LoRA ở từng tầng và loại bỏ LoRA ở các tầng có kích hoạt gần `0` để giảm chi phí mà vẫn giữ nguyên độ chính xác.
- **Bonus — `QLoRA` (*Quantized LoRA*):** Lượng tử hóa ma trận trọng số gốc $W$ từ `32-bit` / `16-bit` xuống `8-bit` hoặc `4-bit` (tiết kiệm ~75%+ bộ nhớ lưu $W$) rồi mới gắn adapter LoRA lên trên.
- **Bonus — `DoRA` (*Weight-Decomposed Low-Rank Adaptation*):** Phân rã trọng số tiền huấn luyện $W$ thành hai thành phần độc lập là **độ lớn ($m$)** và **hướng ($V$)** để tinh chỉnh chính xác hơn trong khi vẫn giữ hiệu quả tham số của LoRA.

![LoRA-drop 1](../../images/guidebook/p075_687.png)
![LoRA-drop 2](../../images/guidebook/p075_688.png)
![QLoRA 1](../../images/guidebook/p076_695.png)
![QLoRA 2](../../images/guidebook/p076_696.png)
![Lượng tử hóa trong QLoRA 1](../../images/guidebook/p077_702.png)
![Lượng tử hóa trong QLoRA 2](../../images/guidebook/p077_703.png)
![Đánh đổi dung lượng và độ chính xác](../../images/guidebook/p078_709.png)
![DoRA - Phân rã độ lớn và hướng 1](../../images/guidebook/p079_716.png)
![DoRA - Phân rã độ lớn và hướng 2](../../images/guidebook/p079_717.png)

### 3.4. Tự Cài đặt LoRA từ Đầu (*Implementing LoRA From Scratch*)

Xét ma trận trọng số $W \in \mathbb{R}^{d \times k}$ được giữ đóng băng. Thay vì lưu $\Delta W \in \mathbb{R}^{d \times k}$ kích thước khổng lồ ngang $W$, LoRA tách $\Delta W = A \cdot B$ với $A \in \mathbb{R}^{d \times r}$ và $B \in \mathbb{R}^{r \times k}$ (với hạng $r \ll \min(d, k)$). Thực nghiệm cho thấy các cấu hình lý tưởng nằm ở góc dưới bên trái (hạng $r$ nhỏ vẫn đạt hiệu năng ngang ngửa fine-tune toàn bộ).

![Quy tắc cập nhật ΔW](../../images/guidebook/p080_723.png)
![Giữ W tĩnh và cập nhật ΔW](../../images/guidebook/p080_724.png)
![Phân rã hạng thấp A và B](../../images/guidebook/p081_731.png)
![Lưới cấu hình hạng r và tham số](../../images/guidebook/p082_737.png)
![Kết quả thực nghiệm cấu hình LoRA](../../images/guidebook/p083_743.png)

Trong lớp `LoRAWeights(d, k, r, alpha)`:
- Ma trận $A$ được khởi tạo theo phân phối Gaussian.
- Ma trận $B$ được khởi tạo bằng **ma trận toàn số `0`** để đảm bảo ở bước 0 thì $AB = 0$ (giữ nguyên hành vi ban đầu của mô hình gốc).
- Hệ số tỉ lệ `alpha` kiểm soát mức độ ảnh hưởng của nhánh LoRA lên đầu ra gốc.

![Code lớp LoRAWeights](../../images/guidebook/p084_750.png)
![Khởi tạo A, B và hệ số alpha](../../images/guidebook/p084_751.png)
![Mạng Neural Network mẫu trước khi gắn LoRA](../../images/guidebook/p085_757.png)
![Đóng băng model gốc và huấn luyện A, B](../../images/guidebook/p086_763.png)
![Gắn LoRAWeights vào các tầng fc1, fc2, fc3](../../images/guidebook/p086_764.png)

### 3.5. Tự Tạo Bộ Dữ liệu Tinh chỉnh Chỉ dẫn (*IFT Synthetic Dataset*)

Sử dụng **Distilabel** (framework mã nguồn mở) cùng mô hình Llama-3 chạy qua Ollama để tự động sinh dữ liệu IFT:
1. Đưa vào một chỉ dẫn (*instruction*) từ tập hạt giống.
2. Hai LLM cùng sinh câu trả lời ứng viên.
3. Một Judge LLM chấm điểm chọn câu trả lời tốt nhất ghép cặp thành bộ dữ liệu huấn luyện.

![Hành vi Base Model vs Instruction Dataset](../../images/guidebook/p088_775.png)
![Quy trình sinh dữ liệu IFT với Distilabel](../../images/guidebook/p088_776.png)
![Luồng Distilabel 2 Generator + 1 Judge](../../images/guidebook/p089_785.png)
![Code IFT bước 1: Imports](../../images/guidebook/p090_792.png)
![Code IFT bước 2: Load Ollama](../../images/guidebook/p090_793.png)
![Code IFT bước 3: Định nghĩa Pipeline](../../images/guidebook/p090_794.png)
![Code IFT bước 4: Thực thi Pipeline](../../images/guidebook/p091_803.png)
![Kết quả mẫu sinh bởi Distilabel 1](../../images/guidebook/p091_804.png)
![Kết quả mẫu sinh bởi Distilabel 2](../../images/guidebook/p092_812.png)

### 3.6. SFT vs RFT & Xây dựng Reasoning LLM bằng `GRPO`

- **SFT (*Supervised Fine-Tuning*):** Huấn luyện trên tập cặp *(prompt → completion)* tĩnh có sẵn nhãn; thường thiên về ghi nhớ mẫu trả lời.
- **RFT (*Reinforcement Fine-Tuning*):** Không cần nhãn tĩnh cứng; mô hình tự khám phá nhiều câu trả lời, hàm phần thưởng (*Reward Function*) chấm điểm độ đúng và cập nhật bằng thuật toán như **GRPO** (*Group Relative Policy Optimization*).
- **Sơ đồ quyết định:** Không có dữ liệu nhãn & không kiểm chứng tự động được $\rightarrow$ **RLHF**; không có nhãn nhưng kiểm chứng tự động được (toán/code) $\rightarrow$ **RFT**; có nhiều dữ liệu nhãn $\rightarrow$ **SFT**; ít nhãn nhưng suy luận CoT hữu ích $\rightarrow$ **RFT**.

![Quy trình SFT vs RFT 1](../../images/guidebook/p093_818.png)
![Quy trình SFT vs RFT 2](../../images/guidebook/p093_819.png)
![Sơ đồ quyết định chọn SFT / RFT / RLHF](../../images/guidebook/p094_825.png)

**Thực hành GRPO với UnslothAI + HuggingFace TRL (`Qwen3-4B-Base` trên tập Open R1 Math):**
1. Tải mô hình và tokenizer bằng Unsloth.
2. Cấu hình LoRA (`r`, các module mục tiêu).
3. Định dạng dataset kèm system prompt ép suy luận từng bước.
4. Viết các hàm thưởng tất định (*khớp format chính xác, khớp format gần đúng, kiểm tra đáp án cuối, kiểm tra số*).
5. Chạy `GRPOConfig` và `GRPOTrainer`.

![Cơ chế GRPO](../../images/guidebook/p096_836.png)
![Code GRPO bước 1: Load model 1](../../images/guidebook/p097_845.png)
![Code GRPO bước 1: Load model 2](../../images/guidebook/p097_846.png)
![Code GRPO bước 2-3: LoRA & Dataset](../../images/guidebook/p098_855.png)
![Code GRPO bước 3: Định dạng prompt](../../images/guidebook/p099_862.png)
![Code GRPO bước 4: Reward Functions](../../images/guidebook/p100_869.png)
![Code GRPO bước 5: GRPOTrainer 1](../../images/guidebook/p101_876.png)
![Kết quả so sánh trước và sau GRPO](../../images/guidebook/p101_877.png)

### 3.7. Môi trường RL: `OpenEnv` & `ART` (*Agent Reinforcement Trainer*)

- **Nút thắt môi trường RL & `PyTorch OpenEnv`:** Mỗi dự án RL tự viết API môi trường riêng (`reset()`, `step(action)`, `state()`). OpenEnv chuẩn hóa giao diện chạy bên trong Docker container giao tiếp qua HTTP/FastAPI để tái lập và dùng lại dễ dàng.
- **`ART` (*Agent Reinforcement Trainer* của OpenPipe):** Khi tác tử là LLM tạo chuỗi suy luận nhiều bước và gọi công cụ, ART bọc quanh agent hiện có để chạy rollout thu thập quỹ đạo, chấm điểm ở mức quỹ đạo (*trajectory-level rewards*) và cập nhật policy bằng GRPO.

![Kiến trúc PyTorch OpenEnv](../../images/guidebook/p103_889.png)
![Luồng hoạt động Agent Reinforcement Trainer (ART)](../../images/guidebook/p104_897.png)

---

## Chương 4: Tạo sinh Tăng cường Truy xuất (RAG)

### 4.1. RAG là gì & Vai trò của Vector Database?

Prompt Engineering và Fine-tuning đều có chung một giới hạn: **mô hình chỉ biết tri thức đã học tới mốc thời gian huấn luyện** (*training cutoff*), không biết dữ liệu riêng tư hay sự kiện mới phát sinh. **RAG (*Retrieval-Augmented Generation*)** giải quyết bài toán này bằng 3 bước: **Retrieval** (truy xuất tri thức từ nguồn ngoài) $\rightarrow$ **Augmented** (bổ sung vào ngữ cảnh prompt) $\rightarrow$ **Generation** (LLM sinh câu trả lời có căn cứ thực tế, giảm ảo giác).

![Khái niệm RAG](../../images/guidebook/p107_914.png)
![RAG giúp LLM bám sát tri thức mới](../../images/guidebook/p108_920.png)

**Vector Database** lưu trữ dữ liệu phi cấu trúc (văn bản, ảnh, âm thanh, video) dưới dạng **vector nhúng (*embeddings*)**, nơi các khái niệm cùng ngữ nghĩa nằm gần nhau trong không gian vector (trái cây tụ thành cụm riêng, thành phố tụ thành cụm riêng) để tìm kiếm láng giềng gần đúng (*ANN*) siêu nhanh.

![Không gian Embedding 1](../../images/guidebook/p109_926.png)
![Không gian Embedding 2](../../images/guidebook/p109_927.png)
![Mục đích Vector DB bổ sung tri thức sau training cutoff 1](../../images/guidebook/p110_933.png)
![Mục đích Vector DB bổ sung tri thức sau training cutoff 2](../../images/guidebook/p110_934.png)
![Dữ liệu riêng tư với Vector DB 1](../../images/guidebook/p111_940.png)
![Dữ liệu riêng tư với Vector DB 2](../../images/guidebook/p111_941.png)
![Vượt giới hạn cửa sổ ngữ cảnh bằng Vector DB 1](../../images/guidebook/p112_947.png)
![Vượt giới hạn cửa sổ ngữ cảnh bằng Vector DB 2](../../images/guidebook/p112_948.png)
![Truy xuất ngữ cảnh và payload 1](../../images/guidebook/p113_955.png)
![Truy xuất ngữ cảnh và payload 2](../../images/guidebook/p113_956.png)

### 4.2. Quy trình 8 Bước của một Hệ thống RAG

1. **Create chunks:** Chia tài liệu lớn thành các đoạn nhỏ vừa kích thước đầu vào mô hình embedding.
2. **Generate embeddings:** Biến từng chunk thành vector ngữ cảnh (thường dùng **Bi-encoder**).
3. **Store embeddings in Vector DB:** Lưu vector kèm payload văn bản gốc và metadata.
4. **User input query:** Nhận câu hỏi người dùng.
5. **Embed the query:** Mã hóa câu hỏi bằng **cùng** mô hình embedding ở Bước 2.
6. **Retrieve similar chunks:** Tìm Top-$k$ đoạn gần nhất qua tìm kiếm tương đồng.
7. **Re-rank the chunks:** *(Tùy chọn)* Dùng mô hình mạnh hơn (**Cross-encoder**) chấm lại cặp `(query, chunk)` để ưu tiên đoạn chuẩn xác nhất lên đầu.
8. **Generate final response:** Ghép câu hỏi + các đoạn đã xếp hạng vào prompt template để LLM tổng hợp câu trả lời.

![Kết hợp ngữ cảnh truy xuất vào prompt 1](../../images/guidebook/p114_962.png)
![Kiến trúc tổng quan Workflow RAG](../../images/guidebook/p114_963.png)
![Bước 1: Chunking](../../images/guidebook/p115_969.png)
![Bước 2: Embeddings](../../images/guidebook/p115_970.png)
![Chi tiết Bi-encoder](../../images/guidebook/p115_971.png)
![Bước 3: Lưu vào Vector DB 1](../../images/guidebook/p116_977.png)
![Bước 3: Lưu vào Vector DB 2](../../images/guidebook/p116_978.png)
![Bước 4: Query đầu vào](../../images/guidebook/p117_984.png)
![Bước 5: Embed Query](../../images/guidebook/p117_985.png)
![Bước 6: Retrieve Top-K](../../images/guidebook/p117_986.png)
![Bước 7: Re-rank bằng Cross-encoder 1](../../images/guidebook/p118_992.png)
![Bước 7: Re-rank bằng Cross-encoder 2](../../images/guidebook/p118_993.png)
![Bước 8: Sinh câu trả lời cuối 1](../../images/guidebook/p119_999.png)
![Bước 8: Sinh câu trả lời cuối 2](../../images/guidebook/p119_1000.png)

### 4.3. 5 Chiến lược Chunking cho RAG

![5 Chiến lược Chunking cho RAG](../../images/guidebook/p120_1007.png)

1. **Fixed-size chunking:** Cắt đều theo số ký tự/từ/token cố định kèm phần chồng lấp (*overlap*) — đơn giản, dễ batch nhưng dễ cắt ngang câu/ý.
2. **Semantic chunking:** Tính embedding từng câu/đoạn rồi gộp liên tiếp cho tới khi độ tương đồng Cosine tụt mạnh thì tách sang chunk mới — giữ trọn ý nhưng phụ thuộc ngưỡng.
3. **Recursive chunking:** Chia theo dấu phân tách tự nhiên (đoạn văn, mục) trước, đoạn nào vượt giới hạn kích thước mới chia nhỏ tiếp.
4. **Document structure-based chunking:** Chia bám đúng tiêu đề, chương mục cấu trúc sẵn của tài liệu (có thể kết hợp thêm Recursive nếu một mục quá dài).
5. **LLM-based chunking:** Nhờ LLM đọc và tách thành các khối ngữ nghĩa độc lập — chính xác nhất nhưng tốn chi phí tính toán cao nhất.

![Fixed-size chunking](../../images/guidebook/p121_1015.png)
![Overlap trong Fixed-size](../../images/guidebook/p121_1016.png)
![Semantic chunking 1](../../images/guidebook/p122_1024.png)
![Semantic chunking 2](../../images/guidebook/p122_1025.png)
![Recursive chunking 1](../../images/guidebook/p123_1033.png)
![Recursive chunking 2](../../images/guidebook/p123_1034.png)
![Document structure chunking 1](../../images/guidebook/p124_1042.png)
![LLM-based chunking](../../images/guidebook/p124_1043.png)

### 4.4. Prompting vs RAG vs Fine-tuning & 8 Kiến trúc RAG

Quyết định dựa trên 2 trục: **lượng tri thức ngoài cần bổ sung** và **mức độ cần thay đổi hành vi/văn phong mô hình**.

![Ma trận quyết định Prompting vs RAG vs Fine-tuning](../../images/guidebook/p126_1056.png)
![8 Kiến trúc RAG](../../images/guidebook/p127_1063.png)

**8 kiến trúc RAG tiêu biểu:**
1. **Naive RAG:** Truy xuất thuần túy theo độ tương đồng vector.
2. **Multimodal RAG:** Truy xuất đa phương thức (văn bản, ảnh, âm thanh).
3. **HyDE:** Sinh tài liệu trả lời giả định rồi embed đoạn giả đó để tìm tài liệu thật.
4. **Corrective RAG:** Đối chiếu kiểm tra kết quả truy xuất với nguồn tin cậy (vd: web search) để lọc/sửa ngữ cảnh nhiễu.
5. **Graph RAG:** Chuyển nội dung thành đồ thị tri thức nắm bắt thực thể & quan hệ.
6. **Hybrid RAG:** Kết hợp truy xuất Vector đặc với truy xuất Đồ thị / từ khóa.
7. **Adaptive RAG:** Tự định tuyến linh hoạt câu đơn giản vs suy luận nhiều bước.
8. **Agentic RAG:** Dùng AI Agent lập kế hoạch, suy luận (ReAct/CoT), gọi nhiều nguồn dữ liệu và tự kiểm chứng lặp lại câu trả lời.

![Hạn chế của RAG truyền thống 1](../../images/guidebook/p129_1076.png)
![Kiến trúc Agentic RAG](../../images/guidebook/p130_1084.png)

### 4.5. Traditional RAG vs `HyDE` & Full Fine-tuning vs `LoRA` vs `RAG`

Câu hỏi của người dùng thường rất ngắn và khác cấu trúc với đoạn văn bản chứa câu trả lời. **`HyDE`** giải quyết bằng cách: (1) dùng LLM viết một câu trả lời giả định $H$ (có thể chứa chi tiết bịa nhẹ), (2) dùng mô hình **Contriever** (học tương phản như bộ nén lọc nhiễu) chuyển $H$ thành vector $E$, rồi (3) lấy $E$ đi tìm tài liệu thật $C$ trong Vector DB!

![Traditional RAG vs HyDE](../../images/guidebook/p132_1097.png)
![Vấn đề lệch ngữ nghĩa câu hỏi và câu trả lời](../../images/guidebook/p133_1104.png)
![Chi tiết luồng HyDE 1](../../images/guidebook/p134_1112.png)
![Chi tiết luồng HyDE 2](../../images/guidebook/p134_1113.png)
![So sánh Full Fine-tuning](../../images/guidebook/p135_1123.png)
![Chi phí Full Fine-tuning](../../images/guidebook/p136_1130.png)
![LoRA chỉ cập nhật số kết nối rất nhỏ](../../images/guidebook/p137_1138.png)
![Quy trình 7 bước RAG](../../images/guidebook/p138_1145.png)
![Tổng kết 3 bước RAG](../../images/guidebook/p139_1153.png)

### 4.6. `RAG` vs `REFRAG`, `RAG` vs `CAG` & Tiến hóa tới `AI Memory`

- **`REFRAG` (Meta AI):** Thay vì nhồi hàng trăm token embedding của mọi chunk vào LLM, REFRAG nén mỗi chunk thành **1 vector nén duy nhất**; một chính sách RL nhẹ lọc chọn chunk thực sự liên quan để **chỉ giải nén chọn lọc** các chunk đó về token embedding đầy đủ — giúp đạt **TTFT nhanh hơn `30.85×`** và mở rộng cửa sổ ngữ cảnh **`16×`** với cùng độ chính xác.
- **`CAG` (*Cache-Augmented Generation*):** Lưu sẵn tri thức **tĩnh, ít thay đổi** (chính sách công ty, tài liệu chuẩn) trực tiếp vào **KV Cache** của LLM để không phải truy xuất lặp lại; kết hợp **RAG + CAG** tách tầng dữ liệu *"lạnh (cacheable)"* và *"nóng (retrievable)"*.
- **Từ RAG $\rightarrow$ Agentic RAG $\rightarrow$ AI Memory:** RAG truyền thống chỉ đọc 1 lần (*read-only, one-shot*); Agentic RAG đọc thông minh qua tool call; **AI Memory** vừa **đọc vừa ghi (*read-write*)** để tích lũy sở thích và ngữ cảnh cá nhân qua nhiều phiên trò chuyện mà không cần train lại mô hình.

![Kiến trúc REFRAG của Meta AI](../../images/guidebook/p141_1165.png)
![RAG vs RAG + CAG](../../images/guidebook/p143_1176.png)
![Tiến hóa: RAG -> Agentic RAG -> AI Memory](../../images/guidebook/p145_1189.png)

---

## Chương 5: Kỹ thuật Ngữ cảnh (Context Engineering) *(trang 147–176)*

> *"Prompt engineering chỉ là nghệ thuật viết câu lệnh tốt; Context Engineering là khoa học cung cấp đúng thông tin, đúng công cụ và đúng bộ nhớ tại đúng thời điểm cho LLM."*

### 5.1 Context Engineering là gì & 4 thành phần cốt lõi

Trong kỷ nguyên Agentic AI, một mô hình ngôn ngữ lớn (LLM) hiếm khi hoạt động đơn lẻ với một câu prompt tĩnh. **Context Engineering** là toàn bộ quy trình thiết kế, thu thập, lọc, cấu trúc và quản lý luồng thông tin đưa vào cửa sổ ngữ cảnh (Context Window) của LLM để mô hình có đủ dữ liệu chính xác nhằm suy luận và hành động.

![Tổng quan Context Engineering](../../images/guidebook/p148_1206.png)

Một hệ thống Context Engineering hoàn chỉnh gồm **4 thành phần cốt lõi**:

1. **Dynamic Information Flow (Luồng thông tin động):** Thông tin ngữ cảnh không cố định mà thay đổi theo từng lượt tương tác (turn), bao gồm dữ liệu truy xuất từ RAG, trạng thái hệ thống hiện tại, kết quả từ API bên ngoài và lịch sử hội thoại.
2. **Smart Tool Access (Truy cập công cụ thông minh):** Không nhồi nhét hàng trăm định nghĩa công cụ (Tool Schema) vào prompt cùng lúc làm loãng sự chú ý (Attention Dilution) và tốn token. Thay vào đó, chỉ nạp động các công cụ liên quan nhất tới tác vụ hiện tại.
3. **Memory Management (Quản lý bộ nhớ):** Phân tách rõ bộ nhớ ngắn hạn (Working Memory trong phiên hiện tại) và bộ nhớ dài hạn (Episodic/Semantic Memory lưu ngoài trong Vector DB hoặc Knowledge Graph), tự động tóm tắt hoặc loại bỏ thông tin cũ không còn giá trị.
4. **Format Optimization (Tối ưu định dạng):** Tổ chức dữ liệu đầu vào bằng cấu trúc rõ ràng (XML tags, JSON, Markdown có phân cấp) để LLM dễ phân biệt ranh giới giữa chỉ thị hệ thống (System Instructions), dữ liệu tham chiếu (Context) và câu hỏi người dùng (User Query).

![4 thành phần của Context Engineering](../../images/guidebook/p149_1213.png)

![Kiến trúc luồng ngữ cảnh](../../images/guidebook/p150_1219.png)

---

### 5.2 Context Engineering cho AI Agents (LLM = CPU, Context Window = RAM)

Một phép ẩn dụ kinh điển giúp hiểu bản chất của Context Engineering trong AI Agents:

- **LLM** đóng vai trò như **CPU** (bộ xử lý trung tâm thực hiện suy luận).
- **Context Window** đóng vai trò như **RAM** (bộ nhớ làm việc dung lượng giới hạn, tốc độ truy cập tức thì nhưng chi phí cao và bị nhiễu nếu quá đầy).
- **Ổ đĩa / Cơ sở dữ liệu ngoài** (Vector DB, SQL, File System) đóng vai trò như **Disk / Storage**.

![LLM như CPU và Context Window như RAM](../../images/guidebook/p151_1226.png)

![Quản lý bộ nhớ ngữ cảnh cho Agent](../../images/guidebook/p152_1233.png)

Để "RAM" (Context Window) không bị tràn hoặc suy giảm chất lượng (Context Rot / Lost in the Middle), quy trình Context Engineering cho Agent chia làm **4 giai đoạn**:

1. **Writing (Ghi ngữ cảnh):** Lưu trữ các phát hiện quan trọng, trạng thái trung gian, hoặc bài học kinh nghiệm ra bộ nhớ ngoài (Scratchpad, Memory Store) thay vì giữ toàn bộ chuỗi suy nghĩ thô trong Context Window.
2. **Reading (Đọc ngữ cảnh):** Khi cần giải quyết bước tiếp theo, Agent chủ động truy xuất (Fetch / Retrieve) đúng phần ký ức, tài liệu hoặc hồ sơ người dùng liên quan từ bộ nhớ ngoài nạp vào Context Window.
3. **Compressing (Nén ngữ cảnh):** Khi lịch sử hội thoại hoặc kết quả trả về từ công cụ quá dài (ví dụ log hệ thống, nội dung HTML), áp dụng kỹ thuật tóm tắt (Summarization), trích xuất ý chính (Extraction) hoặc cắt tỉa (Trimming) để giảm số lượng token mà vẫn giữ nguyên ngữ nghĩa cốt lõi.
4. **Isolating (Cô lập ngữ cảnh):** Phân tách ngữ cảnh giữa các tác vụ con (Sub-agents). Mỗi Sub-agent chỉ nhận đúng phần ngữ cảnh cần cho nhiệm vụ của nó, tránh việc thông tin nhiễu từ bước A làm sai lệch suy luận ở bước B.

![Giai đoạn Writing và Reading](../../images/guidebook/p153_1241.png)

![Giai đoạn Compressing](../../images/guidebook/p154_1248.png)

![Giai đoạn Isolating](../../images/guidebook/p155_1255.png)

![Cô lập ngữ cảnh giữa các Sub-agent](../../images/guidebook/p155_1256.png)

![Tổng hợp 4 chiến lược Context Engineering cho Agent](../../images/guidebook/p156_1264.png)

![So sánh tác động lên Context Window](../../images/guidebook/p156_1265.png)

---

### 5.3 6 loại Context cho AI Agents

Khi thiết kế một AI Agent thực chiến, toàn bộ dữ liệu đưa vào prompt được phân thành **6 loại Context**:

1. **Instructions (Chỉ thị hệ thống):** System prompt định nghĩa vai trò, quy tắc hành xử, ranh giới an toàn (Guardrails) và định dạng đầu ra mong muốn.
2. **Examples (Ví dụ mẫu / Few-shot):** Các cặp đầu vào – đầu ra minh họa cách Agent nên suy luận, gọi công cụ hoặc xử lý tình huống biên.
3. **Knowledge (Tri thức nền / RAG):** Dữ liệu chuyên ngành, tài liệu nội bộ, văn bản quy định được truy xuất động từ Vector DB hoặc Knowledge Graph.
4. **Memory (Bộ nhớ):** Lịch sử tương tác trước đó, sở thích cá nhân của người dùng (User Preferences), và các sự kiện đã xảy ra trong phiên hoặc các phiên trước.
5. **Tools (Công cụ):** Danh sách tên hàm, mô tả chức năng và JSON Schema của các tham số đầu vào mà Agent được phép gọi.
6. **Tool Results (Kết quả từ công cụ):** Dữ liệu thực tế trả về sau khi thực thi công cụ (kết quả tìm kiếm web, truy vấn SQL, đầu ra Python, phản hồi API).

![6 loại Context cho AI Agents](../../images/guidebook/p157_1273.png)

![Cách tổ chức 6 loại Context trong một lần gọi LLM](../../images/guidebook/p159_1285.png)

---

### 5.4 Xây dựng Workflow Context Engineering hoàn chỉnh

Sách minh họa một hệ thống **Context Engineering Workflow** đa nguồn (Multi-source) kết hợp **4 nguồn dữ liệu** khác nhau để phục vụ một trợ lý nghiên cứu AI:

- **Tài liệu (Docs / PDF) qua Tensorlake:** Phân tích cấu trúc tài liệu phức tạp (bảng biểu, sơ đồ, văn bản đa cột) thành các đoạn văn bản sạch giữ nguyên ngữ cảnh.
- **Bộ nhớ hội thoại qua Zep:** Lưu trữ và truy xuất bộ nhớ dài hạn theo thời gian (Temporal Knowledge Graph), ghi nhớ ngữ cảnh người dùng qua nhiều phiên làm việc.
- **Dữ liệu Web qua Firecrawl:** Thu thập và chuyển đổi trang web trực tiếp thành Markdown sạch để đưa vào ngữ cảnh.
- **Bài báo khoa học qua ArXiv:** Tìm kiếm và trích xuất metadata, tóm tắt (abstract) và nội dung nghiên cứu mới nhất.

Tất cả các tài liệu và tri thức thu thập được lưu chỉ mục trong **Milvus (Vector Database)**, kết hợp với framework **CrewAI** để điều phối các Agent chuyên trách, và đóng gói thành giao diện tương tác bằng **Streamlit**.

![Kiến trúc Workflow Context Engineering đa nguồn](../../images/guidebook/p160_1292.png)

![Tích hợp Tensorlake xử lý tài liệu](../../images/guidebook/p161_1300.png)

![Lưu trữ Vector trong Milvus](../../images/guidebook/p162_1307.png)

![Quản lý bộ nhớ hội thoại với Zep](../../images/guidebook/p163_1314.png)

![Thu thập dữ liệu Web bằng Firecrawl](../../images/guidebook/p164_1321.png)

![Truy vấn bài báo từ ArXiv](../../images/guidebook/p165_1328.png)

![Điều phối Agent bằng CrewAI](../../images/guidebook/p166_1335.png)

![Luồng tổng hợp ngữ cảnh trước khi sinh câu trả lời](../../images/guidebook/p167_1342.png)

![Giao diện ứng dụng Streamlit](../../images/guidebook/p168_1349.png)

![Kết quả thực thi Workflow Context Engineering](../../images/guidebook/p168_1350.png)

---

### 5.5 Context Engineering trong Claude Skills (Nạp tuần tự 3 tầng)

Một kỹ thuật Context Engineering hiện đại được minh họa qua cơ chế **Claude Skills** (hay còn gọi là **SOPs for Agents** — Quy trình vận hành chuẩn cho Agent) nhằm giải quyết bài toán quá tải token khi hệ thống có hàng chục kỹ năng phức tạp:

Cơ chế **Progressive Loading (Nạp tuần tự 3 tầng)**:
1. **Tầng 1 – Main Context (Ngữ cảnh chính):** Chứa System Prompt cốt lõi và lịch sử hội thoại hiện tại.
2. **Tầng 2 – Skill Metadata (`YAML` < 200 tokens):** Ở trạng thái chờ, Agent chỉ nhìn thấy danh sách siêu dữ liệu rất gọn (tên kỹ năng + mô tả ngắn dưới 200 tokens cho mỗi skill) để biết khi nào cần kích hoạt kỹ năng nào.
3. **Tầng 3 – Active Skill (`SKILL.md` + Scripts / Templates):** Chỉ khi Agent xác định người dùng đang yêu cầu đúng tác vụ thuộc kỹ năng đó, hệ thống mới nạp toàn bộ file hướng dẫn chi tiết `SKILL.md`, các script thực thi và mẫu (templates) tương ứng vào Context Window.

![Cơ chế nạp tuần tự 3 tầng trong Claude Skills](../../images/guidebook/p170_1364.png)

![Cấu trúc thư mục và SOPs cho Agents](../../images/guidebook/p172_1376.png)

---

### 5.6 Manual RAG Pipeline vs. Agentic Context Engineering

Sách đối chiếu sự chuyển dịch từ **Manual RAG Pipeline truyền thống** sang **Agentic Context Engineering** thông qua kiến trúc **3 tầng** (Ingestion – Retrieval – Generation) và nền tảng **Airweave**:

- **Manual RAG truyền thống:** Quy trình cứng nhắc theo đường thẳng (cắt chunk cố định → nhúng vector → lấy top-k → đưa vào prompt). Dễ thất bại khi câu hỏi cần kết hợp nhiều nguồn dữ liệu sống (Slack, Notion, GitHub, Google Drive) hoặc cần truy vấn lặp lại nhiều bước.
- **Agentic Context Engineering:** Agent tự quyết định chiến lược truy xuất, kết hợp đồng bộ dữ liệu theo thời gian thực với cơ chế **Source-specific Hashing** (chỉ cập nhật phần dữ liệu thay đổi theo từng nguồn, tránh re-index toàn bộ), tự kiểm chứng độ đầy đủ của ngữ cảnh và thực hiện truy vấn bổ sung nếu thiếu thông tin.

![So sánh Manual RAG Pipeline và Agentic Context Engineering](../../images/guidebook/p173_1383.png)

![Kiến trúc 3 tầng: Ingestion, Retrieval, Generation](../../images/guidebook/p175_1395.png)

![Đồng bộ hóa dữ liệu với Airweave và Source-specific Hashing](../../images/guidebook/p175_1396.png)

---

## Chương 6: Tác tử AI (AI Agents) *(trang 177–264)*

### 6.1 AI Agent là gì? So sánh Agent vs. LLM vs. RAG

Một **AI Agent** là một hệ thống có khả năng **nhận thức môi trường, tự lập kế hoạch, suy luận qua nhiều bước, sử dụng công cụ bên ngoài và điều chỉnh hành động dựa trên kết quả quan sát được** để đạt mục tiêu đề ra.

| Tiêu chí | LLM thuần túy | Hệ thống RAG | AI Agent |
| :--- | :--- | :--- | :--- |
| **Cách hoạt động** | Nhận prompt → sinh văn bản 1 lần | Truy xuất tài liệu tĩnh → sinh câu trả lời | Vòng lặp Suy luận → Hành động → Quan sát |
| **Tương tác bên ngoài** | Không có | Chỉ đọc từ Vector DB cố định | Gọi API, chạy code, truy vấn DB, thao tác UI |
| **Ra quyết định** | Không tự chủ lộ trình | Theo luồng cố định (Pipeline) | Tự quyết định bước tiếp theo và chọn công cụ |
| **Khả năng tự sửa lỗi** | Không | Hạn chế | Có thể đọc lỗi từ công cụ và thử lại cách khác |

![AI Agent là gì](../../images/guidebook/p178_1416.png)

![So sánh LLM truyền thống và AI Agent](../../images/guidebook/p179_1422.png)

![Vòng lặp tương tác của AI Agent](../../images/guidebook/p179_1423.png)

![Kiến trúc RAG cơ bản](../../images/guidebook/p179_1424.png)

![Sự tiến hóa từ LLM đến RAG và Agent](../../images/guidebook/p180_1431.png)

![Agent kết hợp suy luận và công cụ](../../images/guidebook/p180_1432.png)

![Khi nào dùng LLM, RAG hay AI Agent](../../images/guidebook/p181_1438.png)

![Độ tự chủ của hệ thống AI](../../images/guidebook/p181_1439.png)

![Ví dụ bài toán thực tế giữa RAG và Agent](../../images/guidebook/p182_1445.png)

![Tổng kết kiến trúc AI Agent](../../images/guidebook/p182_1446.png)

---

### 6.2 6 Khối xây dựng cốt lõi (6 Building Blocks of AI Agents)

Để xây dựng một hệ thống AI Agent hoàn chỉnh (như trong CrewAI hoặc các framework hiện đại), cần 6 khối thành phần sau:

1. **Role-playing (Đóng vai):** Gán cho Agent một vai trò, chuyên môn và mục tiêu cụ thể (ví dụ: *Senior Data Analyst*) giúp thu hẹp không gian tìm kiếm xác suất của LLM về đúng miền tri thức chuyên sâu.
2. **Focus / Tasks (Tập trung / Nhiệm vụ):** Chia nhỏ bài toán lớn thành các nhiệm vụ rõ ràng (Tasks) với đầu ra kỳ vọng (Expected Output) cụ thể, tránh việc một Agent phải ôm đồm quá nhiều việc gây rối.
3. **Tools (Công cụ):** Trang bị cho Agent khả năng tương tác thế giới thực (Web Search, Code Interpreter, Database Query). Có thể tự viết **Custom Tools** trong CrewAI hoặc kết nối chuẩn hóa thông qua **MCP (Model Context Protocol)** bằng decorator `@mcp.tool()` chạy qua giao thức SSE (`http://localhost:8081/sse`).
4. **Cooperation (Hợp tác):** Cơ chế giao tiếp và chuyển giao công việc (Delegation) giữa nhiều Agent có chuyên môn khác nhau.
5. **Guardrails (Hàng rào bảo vệ):** Kiểm soát đầu vào/đầu ra (Pydantic validation, lọc nội dung nhạy cảm, giới hạn số vòng lặp tối đa `max_iter`) để ngăn Agent đi lạc hướng hoặc lặp vô hạn.
6. **Memory (Bộ nhớ):** Lưu giữ ngữ cảnh ngắn hạn trong phiên và tri thức dài hạn qua nhiều phiên làm việc.

![6 khối xây dựng AI Agent](../../images/guidebook/p183_1452.png)

![Khối 1: Role-playing](../../images/guidebook/p184_1458.png)

![Khối 2: Focus và Task](../../images/guidebook/p185_1465.png)

![Khối 3: Tools](../../images/guidebook/p186_1471.png)

![Tạo Custom Tools trong CrewAI](../../images/guidebook/p187_1477.png)

![Định nghĩa Tool Schema](../../images/guidebook/p187_1478.png)

![Thực thi Tool và xử lý kết quả](../../images/guidebook/p187_1479.png)

![Tích hợp Tool vào Agent](../../images/guidebook/p187_1480.png)

![Tạo Custom Tools qua MCP Server](../../images/guidebook/p188_1487.png)

![Decorator @mcp.tool() trong Python](../../images/guidebook/p188_1488.png)

![Kết nối Agent với MCP qua SSE](../../images/guidebook/p188_1489.png)

![Ví dụ kết nối MCP tại localhost:8081/sse](../../images/guidebook/p189_1495.png)

![Kiểm thử công cụ MCP](../../images/guidebook/p189_1496.png)

![Luồng gọi hàm qua MCP](../../images/guidebook/p189_1497.png)

![Khối 4: Cooperation giữa các Agent](../../images/guidebook/p190_1503.png)

![Cơ chế chuyển giao nhiệm vụ](../../images/guidebook/p190_1504.png)

![Phối hợp đa tác tử](../../images/guidebook/p190_1505.png)

![Khối 5: Guardrails bảo vệ hệ thống](../../images/guidebook/p191_1511.png)

![Kiểm tra đầu ra bằng Guardrails](../../images/guidebook/p191_1512.png)

![Ngăn chặn vòng lặp vô hạn và ảo giác](../../images/guidebook/p191_1513.png)

![Khối 6: Memory trong Agent](../../images/guidebook/p192_1520.png)

![Kiến trúc lưu trữ Memory](../../images/guidebook/p192_1521.png)

![Tổng hợp 6 Building Blocks trong thực tế](../../images/guidebook/p193_1528.png)

![Sơ đồ luồng dữ liệu qua 6 khối](../../images/guidebook/p193_1529.png)

![Triển khai Agent hoàn chỉnh](../../images/guidebook/p193_1530.png)

![Kết quả chạy Agent](../../images/guidebook/p193_1531.png)

![Tối ưu hóa các Building Blocks](../../images/guidebook/p194_1539.png)

![Kinh nghiệm thiết kế Agent ổn định](../../images/guidebook/p195_1545.png)

![Tóm tắt 6 thành phần cốt lõi](../../images/guidebook/p196_1551.png)

---

### 6.3 Các loại bộ nhớ trong AI Agent (Memory Types)

Bộ nhớ của AI Agent được phân loại theo **khoa học nhận thức** và **kiến trúc kỹ thuật**:

- **Theo khoa học nhận thức:**
  1. **Semantic Memory (Bộ nhớ ngữ nghĩa):** Lưu trữ các sự thật, khái niệm và tri thức tổng quát (ví dụ: *"Thủ đô của Pháp là Paris"*, quy trình nghiệp vụ công ty).
  2. **Episodic Memory (Bộ nhớ sự kiện):** Lưu trữ các trải nghiệm và chuỗi tương tác quá khứ cụ thể (ví dụ: *"Hôm qua người dùng đã yêu cầu sửa lỗi SQL ở bảng orders"*).
  3. **Procedural Memory (Bộ nhớ quy trình):** Lưu trữ cách thức thực hiện kỹ năng, thói quen, hoặc chính System Prompt và trọng số/quy tắc đã được tinh chỉnh qua kinh nghiệm.
- **Theo kiến trúc hệ thống Agent:**
  - **Short-Term Memory:** Bộ nhớ tạm trong phiên hiện tại (thường lưu trong Context Window hoặc cache tạm).
  - **Long-Term Memory:** Lưu bền vững ngoài DB qua nhiều phiên.
  - **Entity Memory:** Theo dõi thông tin về từng thực thể cụ thể (khách hàng, dự án, sản phẩm) xuất hiện trong hội thoại.
  - **Contextual Memory:** Tổng hợp ngữ cảnh hiện thời từ các loại bộ nhớ trên trước mỗi lượt suy luận.
  - **User Memory:** Hồ sơ cá nhân hóa (ngôn ngữ ưa thích, phong cách trả lời, múi giờ) của từng người dùng.

![Phân loại bộ nhớ Agent theo khoa học nhận thức](../../images/guidebook/p197_1557.png)

![Semantic Memory vs Episodic Memory](../../images/guidebook/p198_1563.png)

![Procedural Memory trong Agent](../../images/guidebook/p198_1564.png)

![Short-Term và Long-Term Memory](../../images/guidebook/p199_1572.png)

![Entity Memory và Contextual Memory](../../images/guidebook/p199_1573.png)

![User Memory và kiến trúc tổng thể](../../images/guidebook/p200_1581.png)

---

### 6.4 5 Mẫu thiết kế Agentic AI (5 Design Patterns)

1. **Reflection (Tự phản chiếu):** Agent tự đánh giá đầu ra của chính mình (hoặc nhờ một Agent phê bình – Critic Agent), phát hiện lỗi sai/thiếu sót và lặp lại bước chỉnh sửa cho đến khi đạt tiêu chuẩn.
2. **Tool Use (Sử dụng công cụ):** Agent nhận biết khi nào cần tri thức hoặc hành động bên ngoài, sinh lời gọi hàm có cấu trúc và tích hợp kết quả trả về vào câu trả lời.
3. **ReAct (Reasoning + Acting):** Kết hợp đan xen giữa **suy luận từng bước (Thought)** và **hành động gọi công cụ (Action)** rồi **quan sát kết quả (Observation)** trước khi đưa ra kết luận cuối.
4. **Planning (Lập kế hoạch):** Agent phân rã một mục tiêu phức tạp thành đồ thị hoặc danh sách các bước con (Sub-tasks) trước khi bắt tay vào thực thi từng bước.
5. **Multi-Agent (Đa tác tử):** Chia hệ thống thành nhiều Agent chuyên biệt phối hợp với nhau (ví dụ: Researcher, Coder, Reviewer) thay vì dồn mọi trách nhiệm vào một prompt khổng lồ.

![5 mẫu thiết kế Agentic AI](../../images/guidebook/p201_1589.png)

![Pattern 1: Reflection](../../images/guidebook/p202_1595.png)

![Cơ chế tự sửa lỗi của Reflection](../../images/guidebook/p202_1596.png)

![Pattern 2: Tool Use](../../images/guidebook/p203_1602.png)

![Pattern 3: ReAct](../../images/guidebook/p203_1603.png)

![Pattern 4: Planning](../../images/guidebook/p204_1609.png)

![Pattern 5: Multi-Agent](../../images/guidebook/p205_1616.png)

![So sánh ưu nhược điểm 5 Design Patterns](../../images/guidebook/p205_1617.png)

---

### 6.5 Tự cài đặt ReAct Agent từ đầu (Implementing ReAct from Scratch)

Để hiểu bản chất bên dưới các framework như LangChain hay CrewAI, sách hướng dẫn tự xây dựng một **ReAct Agent** thuần túy chỉ dùng `litellm` (gọi LLM) và vòng lặp Python:

- **Bước 1 – Thiết kế `system_prompt`:** Quy định rõ định dạng vòng lặp gồm các thẻ: `Thought:` (suy nghĩ), `Action:` (tên hàm + tham số JSON/text), `PAUSE` (dừng sinh chữ để hệ thống chạy tool), `Observation:` (kết quả tool trả về), và `Answer:` (câu trả lời cuối cùng).
- **Bước 2 – Lớp `MyAgent` (Manual Execution):** Lưu danh sách `messages` (lịch sử hội thoại), gọi `litellm.completion(...)` với tham số `stop=["PAUSE"]` để LLM tự dừng ngay sau khi đề xuất hành động.
- **Bước 3 – Tự động hóa với `agent_loop()`:** Dùng biểu thức chính quy (Regex) để phân tích chuỗi `Action:` từ đầu ra của LLM, ánh xạ tới hàm Python tương ứng trong `known_actions`, lấy kết quả đưa ngược lại vào `messages` dưới dạng `Observation: ...` và lặp cho đến khi gặp `Answer:` hoặc chạm ngưỡng vòng lặp tối đa.
- **Lưu ý kỹ thuật quan trọng (Caveat):** Việc phân tích `Action` bằng **Regex rất dễ vỡ (brittle)** nếu LLM sinh sai định dạng dấu ngoặc kép hoặc xuống dòng bất thường. Trong môi trường thực tế, nên chuyển sang **Native Tool Calling / Structured Outputs** (JSON Schema) của LLM API để đảm bảo tính ổn định.

![Kiến trúc ReAct tự cài đặt từ đầu](../../images/guidebook/p207_1629.png)

![Định nghĩa vòng lặp Thought - Action - Observation](../../images/guidebook/p207_1630.png)

![Thiết kế System Prompt cho ReAct](../../images/guidebook/p208_1636.png)

![Lớp MyAgent quản lý lịch sử hội thoại](../../images/guidebook/p209_1643.png)

![Tích hợp LiteLLM và tham số stop](../../images/guidebook/p209_1644.png)

![Định nghĩa các hàm công cụ Python](../../images/guidebook/p210_1651.png)

![Chạy thử nghiệm thủ công từng bước](../../images/guidebook/p211_1657.png)

![Quan sát đầu ra Thought và Action ở lượt 1](../../images/guidebook/p215_1679.png)

![Truyền Observation ở lượt 2](../../images/guidebook/p215_1680.png)

![Hoàn tất câu trả lời thủ công](../../images/guidebook/p217_1693.png)

![Tự động hóa bằng hàm agent_loop](../../images/guidebook/p219_1704.png)

![Phân tích chuỗi Action bằng Regex](../../images/guidebook/p220_1710.png)

![Xử lý lỗi và giới hạn vòng lặp](../../images/guidebook/p222_1721.png)

![Kiểm thử agent_loop với câu hỏi nhiều bước](../../images/guidebook/p223_1727.png)

![Theo dõi dấu vết suy luận ReAct Trace](../../images/guidebook/p224_1733.png)

![Xử lý trường hợp công cụ trả về lỗi](../../images/guidebook/p225_1740.png)

![Cơ chế tự phục hồi của ReAct](../../images/guidebook/p225_1741.png)

![So sánh Manual ReAct và Automated ReAct](../../images/guidebook/p226_1747.png)

![Hạn chế của Regex Parsing](../../images/guidebook/p227_1753.png)

![Chuyển đổi sang Native Tool Calling](../../images/guidebook/p228_1759.png)

![Tối ưu hóa prompt cho ReAct](../../images/guidebook/p229_1765.png)

![Quản lý Token trong vòng lặp ReAct](../../images/guidebook/p230_1771.png)

![Tổng kết cài đặt ReAct](../../images/guidebook/p231_1777.png)

![Lưu đồ hoàn chỉnh của ReAct Agent](../../images/guidebook/p231_1778.png)

---

### 6.6 5 Cấp độ của Agentic AI (5 Levels of Agentic AI)

Mức độ tự chủ của hệ thống AI được phân chia thành **5 cấp độ tăng dần**:

1. **Level 1 – Basic Responder (Phản hồi cơ bản):** LLM nhận đầu vào và trả lời trực tiếp, không có trạng thái hay công cụ.
2. **Level 2 – Router (Bộ định tuyến):** LLM phân loại ý định người dùng và điều hướng sang một nhánh xử lý cố định (Workflow).
3. **Level 3 – Tool Calling (Gọi công cụ):** LLM tự quyết định gọi hàm nào, truyền tham số gì để lấy dữ liệu động và hoàn thành tác vụ.
4. **Level 4 – Multi-Agent (Hệ thống đa tác tử):** Nhiều Agent chuyên biệt phối hợp, phản biện và chuyển giao kết quả cho nhau.
5. **Level 5 – Autonomous (Tự trị hoàn toàn):** Agent tự đặt mục tiêu con, tự viết/sửa mã nguồn hoặc quy trình mới, tự kiểm thử và vận hành dài hạn với sự giám sát tối thiểu từ con người.

![5 cấp độ của Agentic AI](../../images/guidebook/p233_1790.png)

![Level 1 và Level 2: Basic Responder & Router](../../images/guidebook/p234_1796.png)

![Level 3: Tool Calling](../../images/guidebook/p234_1797.png)

![Level 4: Multi-Agent](../../images/guidebook/p235_1803.png)

![Level 5: Autonomous Agent](../../images/guidebook/p235_1804.png)

![Lộ trình nâng cấp cấp độ Agent trong doanh nghiệp](../../images/guidebook/p236_1810.png)

---

### 6.7 30 Thuật ngữ Agentic AI bắt buộc phải biết

Chương này tổng hợp từ điển 30 thuật ngữ cốt lõi trong kỹ thuật Agentic AI, bao gồm: *Agent Loop, Tool/Function Calling, Structured Output, Grounding, Hallucination, Scratchpad, Short-term/Long-term Memory, Handoff, Supervisor/Orchestrator, Guardrails, Human-in-the-Loop (HITL), Tracing, Trajectory Evaluation, Sandboxing, MCP, A2A...*

![30 thuật ngữ Agentic AI (Phần 1)](../../images/guidebook/p237_1816.png)

![30 thuật ngữ Agentic AI (Phần 2)](../../images/guidebook/p238_1823.png)

![30 thuật ngữ Agentic AI (Phần 3)](../../images/guidebook/p239_1834.png)

![Minh họa khái niệm Agentic](../../images/guidebook/p056_547.png)

![30 thuật ngữ Agentic AI (Phần 4)](../../images/guidebook/p240_1846.png)

![30 thuật ngữ Agentic AI (Phần 5)](../../images/guidebook/p241_1859.png)

---

### 6.8 4 Tầng kiến trúc Agentic AI & 7 Mẫu hình Multi-Agent Systems

Hệ sinh thái Agentic AI được tổ chức thành **4 tầng (4 Layers)**:
1. **LLMs:** Các mô hình nền tảng đóng vai trò bộ não suy luận.
2. **AI Agents:** Từng đơn vị tác tử có vai trò, bộ nhớ và công cụ riêng.
3. **Agentic Systems:** Kiến trúc điều phối nhiều Agent, trạng thái và luồng dữ liệu.
4. **Agentic Infrastructure:** Hạ tầng vận hành (Sandbox chạy code, Tracing, Observability, Vector DB, Gateway).

![4 tầng kiến trúc của Agentic AI](../../images/guidebook/p244_1876.png)

Khi thiết kế hệ thống **Multi-Agent**, có **7 mẫu hình (7 Patterns)** phổ biến:
1. **Parallel (Song song):** Nhiều Agent xử lý các phần việc độc lập cùng lúc để giảm độ trễ.
2. **Sequential (Tuần tự):** Đầu ra của Agent trước là đầu vào trực tiếp cho Agent sau (Pipeline).
3. **Loop (Vòng lặp):** Lặp lại giữa Agent thực thi và Agent kiểm duyệt cho đến khi đạt chất lượng.
4. **Router (Định tuyến):** Một Agent điều phối phân loại yêu cầu và gửi đúng tới Agent chuyên môn.
5. **Aggregator (Tổng hợp):** Thu gom kết quả từ nhiều Agent con và hợp nhất thành báo cáo hoàn chỉnh.
6. **Network (Mạng lưới):** Các Agent tự do giao tiếp ngang hàng và chuyển quyền kiểm soát (Handoff) cho nhau.
7. **Hierarchical (Phân cấp):** Có Agent quản lý cấp cao (Supervisor) phân việc cho các nhóm Agent cấp dưới.

![7 mẫu hình trong hệ thống Multi-Agent](../../images/guidebook/p246_1888.png)

---

### 6.9 Các giao thức Agent (Agent Protocols: A2A, AG-UI & CopilotKit)

Để các Agent và giao diện người dùng không bị khóa chặt vào một framework duy nhất, hệ sinh thái chuẩn hóa bằng các giao thức mở:

- **MCP (Model Context Protocol):** Chuẩn hóa kết nối giữa **Agent ↔ Tools/Data** (chi tiết ở Chương 7).
- **A2A (Agent-to-Agent Protocol):** Chuẩn hóa giao tiếp giữa **Agent ↔ Agent** từ các nhà cung cấp hoặc framework khác nhau. Mỗi Agent công bố một **`AgentCard`** (JSON mô tả năng lực, endpoint và cơ chế xác thực) để các Agent khác khám phá và giao việc.
- **AG-UI (Agent-User Interaction Protocol):** Chuẩn hóa giao tiếp thời gian thực giữa **Agent Backend ↔ Frontend UI** thông qua **Server-Sent Events (SSE)** với các sự kiện chuẩn như `TEXT_MESSAGE_CONTENT`, `TOOL_CALL_START`, `STATE_DELTA`, `AGENT_HANDOFF`, được hỗ trợ mạnh bởi nền tảng **CopilotKit**.

![Bức tranh tổng thể các giao thức Agent](../../images/guidebook/p247_1894.png)

![Giao thức A2A (Agent-to-Agent)](../../images/guidebook/p248_1900.png)

![Cấu trúc AgentCard trong A2A](../../images/guidebook/p248_1901.png)

![So sánh MCP và A2A](../../images/guidebook/p249_1908.png)

![Giao thức AG-UI kết nối Agent với Frontend](../../images/guidebook/p250_1914.png)

![Các sự kiện SSE trong AG-UI](../../images/guidebook/p250_1915.png)

![Tích hợp AG-UI với CopilotKit](../../images/guidebook/p252_1929.png)

![Luồng truyền STATE_DELTA và TOOL_CALL_START](../../images/guidebook/p253_1935.png)

![Kiến trúc ứng dụng tương tác với CopilotKit](../../images/guidebook/p254_1941.png)

![Tổng kết hệ sinh thái Agent Protocols](../../images/guidebook/p255_1947.png)

---

### 6.10 Tối ưu hóa Agent với Opik & 4 Chiến lược triển khai (Deployment Strategies)

#### Tối ưu hóa Prompt cho Agent tự động với Opik
Thay vì chỉnh sửa prompt thủ công theo cảm tính, sách hướng dẫn dùng **Opik** kết hợp các hàm đánh giá như `LevenshteinRatio` và bộ tối ưu `MetaPromptOptimizer` để tự động thử nghiệm, đo điểm trên tập dữ liệu kiểm thử và tiến hóa câu lệnh hệ thống cho Agent đạt độ chính xác cao nhất.

![Đánh giá và tối ưu hóa Agent với Opik](../../images/guidebook/p256_1953.png)

![Cài đặt Metric LevenshteinRatio](../../images/guidebook/p256_1954.png)

![Sử dụng MetaPromptOptimizer](../../images/guidebook/p257_1964.png)

![Vòng lặp tối ưu Prompt tự động](../../images/guidebook/p257_1965.png)

![Theo dõi kết quả tối ưu trên Dashboard Opik](../../images/guidebook/p258_1973.png)

![So sánh hiệu năng trước và sau tối ưu](../../images/guidebook/p258_1974.png)

![Phân tích các ca lỗi còn sót lại](../../images/guidebook/p258_1975.png)

![Tinh chỉnh ngưỡng và tập dữ liệu đánh giá](../../images/guidebook/p259_1984.png)

![Kiểm chứng lại trên tập Test độc lập](../../images/guidebook/p259_1985.png)

![Lưu phiên bản Prompt tốt nhất](../../images/guidebook/p259_1986.png)

#### 4 Chiến lược triển khai AI Agent (Deployment Strategies)
Tùy theo yêu cầu độ trễ, chi phí và băng thông, AI Agent được triển khai theo 4 mô hình:
1. **Batch Deployment (Xử lý theo lô):** Chạy định kỳ trên lượng lớn dữ liệu không yêu cầu phản hồi tức thì (ví dụ: tổng hợp báo cáo ban đêm), tối ưu chi phí API/GPU.
2. **Stream Deployment (Xử lý luồng):** Kết nối với hàng đợi sự kiện (Kafka, RabbitMQ) để xử lý liên tục từng sự kiện phát sinh theo thời gian thực gần.
3. **Real-Time Deployment (Thời gian thực):** Triển khai qua REST API / WebSocket / SSE phục vụ tương tác trực tiếp với người dùng, ưu tiên độ trễ thấp (TTFT – Time to First Token).
4. **Edge Deployment (Triển khai tại biên):** Đưa mô hình nhỏ (SLM đã lượng tử hóa) chạy trực tiếp trên thiết bị người dùng (điện thoại, trình duyệt, IoT) để đảm bảo riêng tư dữ liệu và hoạt động ngoại tuyến.

![Tổng quan 4 chiến lược triển khai AI Agent](../../images/guidebook/p260_1995.png)

![Batch vs Stream Deployment](../../images/guidebook/p260_1996.png)

![Real-Time Deployment với SSE/WebSocket](../../images/guidebook/p261_2004.png)

![Edge Deployment trên thiết bị cục bộ](../../images/guidebook/p262_2010.png)

![Bảng so sánh Trade-off giữa 4 chiến lược](../../images/guidebook/p262_2011.png)

![Hướng dẫn chọn chiến lược triển khai phù hợp](../../images/guidebook/p263_2017.png)

![Tổng kết Chương 6: AI Agents](../../images/guidebook/p263_2018.png)

---

## Chương 7: Giao thức Ngữ cảnh Mô hình – MCP (Model Context Protocol) *(trang 265–304)*

### 7.1 MCP là gì & Bài toán $M \times N$

Hãy tưởng tượng bạn chỉ biết tiếng Anh, nhưng cần trao đổi với người chỉ biết tiếng Pháp, người chỉ biết tiếng Đức... Học từng ngôn ngữ một sẽ là cơn ác mộng. Nếu có một **thông dịch viên chung**, bạn chỉ cần nói qua một giao diện duy nhất. **MCP (Model Context Protocol)** chính là "thông dịch viên" đó — được ví như chuẩn **USB-C cho các hệ thống AI**, chuẩn hóa cách LLM / AI Agent giao tiếp với công cụ (Tools), dữ liệu (Resources) và môi trường bên ngoài.

![Ẩn dụ thông dịch viên cho MCP](../../images/guidebook/p266_2035.png)

![MCP như chuẩn kết nối USB-C cho AI](../../images/guidebook/p266_2036.png)

![Tổng quan giao thức MCP](../../images/guidebook/p267_2042.png)

#### Vấn đề trước khi có MCP ($M \times N$)
Nếu có **$M$ ứng dụng AI** (ChatGPT, Claude, Cursor, Custom App...) và **$N$ nguồn dữ liệu/công cụ** (Database, Filesystem, GitHub, Slack...), lập trình viên phải viết **$M \times N$ module tích hợp riêng lẻ** vì mỗi bên dùng một API khác nhau.

![Bài toán tích hợp M x N trước khi có MCP](../../images/guidebook/p268_2048.png)

![Minh họa sự phức tạp của M x N](../../images/guidebook/p269_2054.png)

#### Giải pháp của MCP ($M + N$)
MCP đưa ra một lớp giao thức chuẩn ở giữa: mỗi ứng dụng AI chỉ cần cài đặt **MCP Client** 1 lần ($M$), và mỗi công cụ chỉ cần cài đặt **MCP Server** 1 lần ($N$). Tổng số tích hợp giảm từ $M \times N$ xuống còn **$M + N$**.

![So sánh trước và sau khi dùng MCP: từ M×N xuống M+N](../../images/guidebook/p270_2060.png)

---

### 7.2 Kiến trúc MCP: Host, Client, Server

MCP hoạt động theo mô hình **Client–Server** gồm 3 thành phần chính:

1. **Host:** Ứng dụng AI giao tiếp trực tiếp với người dùng (ví dụ: Claude Desktop, Cursor IDE, ứng dụng Chainlit/web). Host quản lý lịch sử hội thoại, khởi tạo kết nối tới các MCP Server và điều phối luồng gọi LLM.
2. **MCP Client:** Thành phần nằm bên trong Host, đảm nhận giao tiếp tầng thấp theo đúng chuẩn MCP (bắt tay khả năng – capability handshake, gửi yêu cầu JSON-RPC, nhận phản hồi/stream) với một MCP Server cụ thể.
3. **MCP Server:** Chương trình hoặc dịch vụ bên ngoài (chạy cục bộ trên máy hoặc từ xa trên cloud) bọc quanh các chức năng/dữ liệu thực tế và công bố chúng theo định dạng chuẩn để mọi MCP Client đều có thể tự động khám phá và sử dụng.

![Kiến trúc tổng quan Host - Client - Server](../../images/guidebook/p271_2067.png)

![Vai trò của MCP Client trong Host](../../images/guidebook/p272_2073.png)

![Luồng giao tiếp giữa Client và Server](../../images/guidebook/p272_2074.png)

![Vai trò của MCP Server](../../images/guidebook/p273_2082.png)

---

### 7.3 Tools, Resources, Prompts & So sánh API vs Function Calling vs MCP

Ba năng lực cốt lõi mà MCP Server cung cấp:

- **Tools (Model-controlled):** Các hàm thực thi hành động có tác dụng phụ hoặc truy vấn động (ví dụ: `get_weather`, ghi DB, gửi email), đăng ký bằng `@mcp.tool()`. Do LLM tự quyết định gọi (nhưng thường cần người dùng phê duyệt quyền lần đầu để đảm bảo an toàn).
- **Resources (Application-controlled):** Nguồn dữ liệu chỉ đọc (Read-only), định danh qua URI template như `@mcp.resource("file://{path}")`. Không có tác dụng phụ, do ứng dụng Host chủ động nạp làm ngữ cảnh tham khảo cho mô hình.
- **Prompts (User-controlled):** Các mẫu câu lệnh hoặc quy trình hội thoại định sẵn trên Server (ví dụ: template *Code Review*, *Tóm tắt cuộc họp*) giúp tái sử dụng các chiến lược prompting chuẩn hóa mà không cần sửa code Client.

![Ba thành phần Tools, Resources và Prompts](../../images/guidebook/p274_2088.png)

![Ví dụ định nghĩa Tool với @mcp.tool()](../../images/guidebook/p275_2094.png)

![Ví dụ định nghĩa Resource chỉ đọc](../../images/guidebook/p276_2100.png)

![Ví dụ định nghĩa Prompt Template trong MCP](../../images/guidebook/p278_2111.png)

#### API truyền thống vs. MCP
- **API truyền thống:** Hợp đồng cứng (hardcoded contract). Nếu server thêm một tham số bắt buộc mới (ví dụ thêm `unit` vào API thời tiết), toàn bộ ứng dụng client phải sửa code và deploy lại.
- **MCP:** Hỗ trợ **Capability Negotiation (Thương lượng khả năng động)**. Client kết nối sẽ hỏi Server hiện có những tool/tham số nào; khi Server cập nhật, Client tự động thích nghi ngay ở lần trao đổi tiếp theo mà không cần viết lại code.

![API truyền thống khi thay đổi tham số](../../images/guidebook/p280_2122.png)

![Hậu quả gãy kết nối ở API truyền thống](../../images/guidebook/p280_2123.png)

![So sánh hợp đồng cứng và động](../../images/guidebook/p280_2124.png)

![Cơ chế khám phá khả năng động của MCP](../../images/guidebook/p281_2131.png)

![MCP Client tự thích nghi khi Server cập nhật](../../images/guidebook/p281_2132.png)

#### Function Calling vs. MCP
Function Calling gắn chặt định nghĩa hàm vào từng ứng dụng riêng lẻ (vẫn gặp bài toán $M \times N$ khi mở rộng), trong khi MCP tách rời hoàn toàn phần cài đặt công cụ (Server) khỏi phần tiêu thụ (Host/LLM) qua một giao thức chung.

![So sánh Function Calling và MCP](../../images/guidebook/p282_2138.png)

---

### 7.4 6 Primitives cốt lõi của MCP

MCP không chỉ là gọi hàm một chiều mà là giao tiếp **hai chiều (two-way communication)** gồm 6 thành phần nguyên thủy (Primitives):

- **Phía Client cung cấp (3):**
  1. **Sampling:** Cho phép MCP Server nhờ LLM phía Client sinh văn bản/ra quyết định ngay giữa luồng xử lý (while Client vẫn kiểm soát quyền và an toàn).
  2. **Roots:** Client quy định ranh giới thư mục/tài nguyên mà Server được phép chạm tới (Sandboxing & Scoping).
  3. **Elicitations:** Cho phép Server hỏi thêm thông tin có cấu trúc từ người dùng ngay giữa tác vụ (ví dụ: hỏi chọn ghế máy bay, số điện thoại để hoàn tất đặt vé).
- **Phía Server cung cấp (3):**
  4. **Tools** (hành động, Model-controlled)
  5. **Resources** (dữ liệu chỉ đọc, App-controlled)
  6. **Prompts** (mẫu hướng dẫn, User-controlled)

![6 Primitives cốt lõi trong giao tiếp hai chiều MCP](../../images/guidebook/p284_2149.png)

---

### 7.5 Xây dựng MCP Agent, Client & Server với `mcp-use`

Framework mã nguồn mở **`mcp-use`** giúp xây dựng trọn bộ MCP Agent, Client và Server chỉ với vài dòng code:

#### Tạo MCP Agent & Giải quyết Tool Overload bằng `Server Manager`
Chỉ cần ~6 dòng Python để nối Agent với MCP Server (như Playwright). Tuy nhiên, khi kết nối nhiều Server với hàng chục công cụ, LLM dễ mắc 3 lỗi (**Tool Overload**):
1. *Ảo giác tên công cụ (Tool-name hallucinations)*
2. *Nhầm lẫn giữa các công cụ tương tự*
3. *Suy giảm chất lượng ra quyết định*

Giải pháp là bật **`use_server_manager=True`**: `Server Manager` sẽ tìm kiếm ngữ nghĩa (semantic search) trên toàn bộ công cụ, chỉ nạp động đúng Server và tập công cụ nhỏ gọn liên quan tới tác vụ hiện tại.

![Hệ sinh thái mcp-use](../../images/guidebook/p286_2161.png)

![Tạo MCP Agent chỉ với 6 dòng code](../../images/guidebook/p287_2167.png)

![Vấn đề Tool Overload và giải pháp Server Manager](../../images/guidebook/p289_2179.png)

![Cơ chế nạp tool động của Server Manager](../../images/guidebook/p289_2180.png)

#### Tạo & Kiểm tra MCP Client
Có thể cấu hình MCP Client từ file JSON (tiện quản lý phiên bản nhiều môi trường) hoặc từ Python Dictionary, đồng thời kiểm tra danh sách công cụ/khả năng đã khám phá trực tiếp.

![Cấu hình MCP Client từ file](../../images/guidebook/p291_2192.png)

![Cấu hình MCP Client từ Python Dictionary](../../images/guidebook/p291_2193.png)

![Kiểm tra khả năng của MCP Client](../../images/guidebook/p292_2199.png)

#### Tạo, Debug & Triển khai MCP Server (TypeScript)
Với `create-mcp-use-app`, ta khởi tạo nhanh dự án MCP Server TypeScript hỗ trợ đầy đủ 6 primitives, đi kèm:
- **MCP Inspector (`npm run dev`):** Giao diện web kiểm thử Tool, Resource, Prompt, xem JSON-RPC traffic trực tiếp.
- **MCP-UI & OpenAI Apps SDK:** Trả về các widget giao diện React tương tác (thẻ, biểu đồ, trạng thái) trực tiếp bên trong cửa sổ chat thay vì chỉ văn bản thuần.
- **Tunneling & Deployment:** Tạo đường hầm công khai tạm thời để test với Claude/ChatGPT từ xa, hoặc triển khai lên Docker, Cloud VM, Serverless, `mcp-use Cloud` qua endpoint `/mcp`.

![Khởi tạo dự án với create-mcp-use-app](../../images/guidebook/p293_2206.png)

![Đăng ký Tool trên MCP Server](../../images/guidebook/p294_2212.png)

![Đăng ký Resource trên MCP Server](../../images/guidebook/p295_2218.png)

![Đăng ký Prompt trên MCP Server](../../images/guidebook/p295_2219.png)

![Cài đặt Sampling từ Server](../../images/guidebook/p296_2225.png)

![Cài đặt Elicitation hỏi người dùng](../../images/guidebook/p296_2226.png)

![Gửi Notifications bất đồng bộ](../../images/guidebook/p297_2233.png)

![Tổng hợp 6 Primitives trên Server](../../images/guidebook/p297_2234.png)

![Giao diện MCP Inspector](../../images/guidebook/p298_2240.png)

![Tích hợp MCP-UI Widget](../../images/guidebook/p299_2246.png)

![Tích hợp OpenAI Apps SDK Widget](../../images/guidebook/p300_2252.png)

![Cơ chế Tunneling cho MCP Server cục bộ](../../images/guidebook/p301_2258.png)

![Lệnh chạy Tunnel trong mcp-use](../../images/guidebook/p301_2259.png)

![Bật Tunnel tự động khi dev](../../images/guidebook/p301_2260.png)

![Dùng ngrok làm Tunnel cho /mcp](../../images/guidebook/p302_2266.png)

![Kiểm thử qua endpoint công khai](../../images/guidebook/p302_2267.png)

![Triển khai MCP Server lên Cloud](../../images/guidebook/p303_2273.png)

![Cập nhật và khám phá khả năng tức thì sau deploy](../../images/guidebook/p303_2274.png)

---

## Chương 8: Tối ưu hóa LLM (LLM Optimization) *(trang 305–331)*

### 8.1 Tại sao cần tối ưu hóa & 4 Kỹ thuật Nén mô hình (Model Compression)

Trong nghiên cứu, mục tiêu hàng đầu là độ chính xác (Accuracy). Nhưng trong môi trường **Production**, một mô hình quá lớn, phản hồi chậm hoặc ngốn VRAM sẽ không thể phục vụ người dùng thực tế (ví dụ: Model B nhẹ hơn, nhanh hơn thường được chọn thay cho Model A nặng nề dù độ chính xác nhỉnh hơn chút ít).

![Yêu cầu giữa thí nghiệm và Production](../../images/guidebook/p306_2291.png)

![Đánh đổi giữa kích thước, độ trễ và độ chính xác](../../images/guidebook/p306_2292.png)

![So sánh Model A và Model B trong thực tế](../../images/guidebook/p307_2298.png)

![Mục tiêu của Model Compression](../../images/guidebook/p308_2304.png)

![4 kỹ thuật nén mô hình cốt lõi](../../images/guidebook/p308_2305.png)

#### 1. Knowledge Distillation (Chưng cất tri thức)
Huấn luyện một mô hình nhỏ (**Student**) bắt chước hành vi và phân phối xác suất đầu ra của mô hình lớn (**Teacher**). Ví dụ kinh điển: **DistilBERT** nhỏ hơn BERT ~40%, suy luận nhanh hơn ~60% nhưng vẫn giữ được ~97% năng lực hiểu ngôn ngữ của BERT.

![Khái niệm Knowledge Distillation](../../images/guidebook/p309_2311.png)

![Quy trình 2 bước Teacher - Student](../../images/guidebook/p310_2317.png)

![Truyền tri thức từ Teacher sang Student](../../images/guidebook/p310_2318.png)

![Ví dụ thực tế DistilBERT](../../images/guidebook/p311_2324.png)

#### 2. Pruning (Cắt tỉa)
Loại bỏ các nhánh, nơ-ron hoặc kết nối ít đóng góp vào đầu ra:
- **Neuron Pruning (Cắt tỉa nơ-ron):** Xóa hẳn toàn bộ node → thu nhỏ kích thước ma trận trọng số → tăng tốc suy luận và giảm bộ nhớ trực tiếp.
- **Weight Pruning (Cắt tỉa trọng số):** Đặt các cạnh không quan trọng về `0` → ma trận giữ nguyên kích thước hình học nhưng trở thành **ma trận thưa (sparse matrix)**, tiết kiệm dung lượng lưu trữ.

![Cắt tỉa trong cây quyết định](../../images/guidebook/p312_2332.png)

![Chuyển sang cắt tỉa trong mạng nơ-ron](../../images/guidebook/p312_2333.png)

![Neuron Pruning thu nhỏ kích thước ma trận](../../images/guidebook/p313_2340.png)

![So sánh cấu trúc trước và sau Neuron Pruning](../../images/guidebook/p313_2341.png)

![Weight Pruning tạo ma trận thưa](../../images/guidebook/p314_2347.png)

![Lợi ích của Pruning](../../images/guidebook/p314_2348.png)

#### 3. Low-Rank Factorization (Phân rã hạng thấp)
Xấp xỉ ma trận trọng số kích thước lớn $W$ bằng tích của các ma trận có hạng (rank) thấp hơn (ví dụ dùng SVD, Truncated SVD hoặc NMF) với tham số hạng $k$ điều chỉnh mức đánh đổi giữa độ nén và lượng thông tin giữ lại.

![Ý tưởng Low-Rank Factorization](../../images/guidebook/p315_2356.png)

![Chọn hạng k trong SVD](../../images/guidebook/p317_2368.png)

![Tái cấu trúc ma trận trọng số hạng thấp](../../images/guidebook/p317_2369.png)

#### 4. Quantization (Lượng tử hóa)
Giảm độ chính xác bit của trọng số từ 32-bit floating-point (`FP32`) xuống 16-bit, 8-bit (`INT8`), 4-bit (`INT4`) hoặc thậm chí 1-bit. Ví dụ: chuyển từ `FP32` xuống 8-bit giúp giảm **~75% bộ nhớ** tiêu thụ, đặc biệt hiệu quả khi triển khai trên thiết bị biên (Edge/Mobile).

![Giảm dung lượng bộ nhớ nhờ Quantization](../../images/guidebook/p077_703.png)

---

### 8.2 Suy luận ML thông thường vs. Suy luận LLM (Regular ML vs. LLM Inference)

Suy luận LLM khác biệt hoàn toàn với ML truyền thống (như CNN nhận ảnh cố định, trả về 1 nhãn cố định) nên đòi hỏi các Inference Engine chuyên dụng như **vLLM, LMCache, SGLang, TensorRT-LLM**:

1. **Continuous Batching (Gom lô liên tục):** Vì độ dài prompt và số token sinh ra khác nhau, batching tĩnh khiến GPU phải chờ câu dài nhất xong mới nhận lượt mới. Continuous Batching rút ngay câu đã gặp `<EOS>` ra khỏi batch và chèn truy vấn mới vào chỗ trống, giữ GPU luôn đầy tải.
2. **Prefill–Decode Disaggregation (Tách biệt Prefill và Decode):**
   - Pha **Prefill** xử lý song song toàn bộ token đầu vào → nặng về tính toán (Compute-heavy).
   - Pha **Decode** sinh tuần tự từng token một → nhạy cảm với độ trễ (Latency-sensitive / Memory-bandwidth bound).
   Tách 2 pha này chạy trên 2 nhóm GPU riêng biệt giúp Prefill không làm nghẽn độ trễ của Decode.
3. **GPU Memory Management + KV Caching & PagedAttention:** Lưu trữ KV Cache liền kề (contiguous) gây phân mảnh và lãng phí VRAM. **PagedAttention** chia KV Cache thành các trang nhỏ không liên tục (non-contiguous blocks) và dùng bảng tra cứu để nạp đúng block cần thiết.
4. **Prefix-Aware Routing:** Các request dùng chung System Prompt dài có thể tái sử dụng phần KV Cache đã tính sẵn nếu bộ định tuyến gửi đúng về GPU Replica đang giữ tiền tố (prefix) đó.
5. **Model Sharding & Expert Parallelism (MoE):** Với các mô hình **Mixture of Experts (MoE)**, các lớp Attention được nhân bản trên mọi GPU, còn các chuyên gia (**Experts**) được chia mảnh (sharded) qua nhiều GPU; mạng cổng (Gating Network) sẽ định tuyến động từng token tới đúng GPU chứa Expert được kích hoạt.

![So sánh Regular ML Inference và LLM Inference](../../images/guidebook/p320_2385.png)

![Vấn đề GPU bị rỗi khi batching tĩnh](../../images/guidebook/p320_2386.png)

![Cơ chế Continuous Batching](../../images/guidebook/p320_2387.png)

![Sự khác biệt giữa pha Prefill và pha Decode](../../images/guidebook/p321_2397.png)

![Tách biệt GPU cho Prefill và Decode](../../images/guidebook/p321_2398.png)

![Quản lý bộ nhớ GPU và KV Cache](../../images/guidebook/p322_2406.png)

![Vấn đề phân mảnh bộ nhớ khi lưu KV Cache liền kề](../../images/guidebook/p322_2407.png)

![Tái sử dụng KV Cache cho System Prompt chung](../../images/guidebook/p323_2414.png)

![PagedAttention lưu KV Cache không liên tục](../../images/guidebook/p323_2415.png)

![Prefix-Aware Routing định tuyến về đúng Replica](../../images/guidebook/p324_2423.png)

![Các chiến lược phân mảnh mô hình (Model Sharding)](../../images/guidebook/p325_2430.png)

![Kiến trúc Mixture of Experts (MoE)](../../images/guidebook/p046_474.png)

![Expert Parallelism trong mô hình MoE](../../images/guidebook/p326_2437.png)

![Định tuyến động token tới Expert trên các GPU](../../images/guidebook/p327_2445.png)

---

### 8.3 Cơ chế hoạt động của KV Caching trong LLM

**KV Caching** giúp tăng tốc suy luận vượt bậc (ví dụ trong sách: **9 giây** khi bật KV Cache so với **40 giây** — chậm hơn ~4.5 lần — khi tắt KV Cache, và khoảng cách càng giãn rộng khi chuỗi dài hơn).

**Bản chất bên trong:**
1. Khi sinh token tiếp theo, ta chỉ cần **hidden state của token cuối cùng**, đồng nghĩa trong phép Attention chỉ cần **vector Query ($q$) của token cuối** nhân với **toàn bộ ma trận Key ($K$) và Value ($V$)** của ngữ cảnh.
2. Quan trọng hơn: vector $K$ và $V$ của tất cả các token trước đó **không thay đổi** qua các bước sinh token kế tiếp.
3. Do đó, ở mỗi bước ta chỉ tính $Q, K, V$ cho đúng **1 token mới nhất**, lấy toàn bộ $K, V$ cũ từ bộ nhớ đệm (Cache), tính Attention rồi ghi nối $K, V$ mới vào Cache. (Đây cũng là lý do token đầu tiên — TTFT — mất thời gian chờ lâu hơn vì phải tính KV Cache cho toàn bộ prompt ban đầu).
4. **Chi phí bộ nhớ:** KV Cache tăng tuyến tính theo độ dài chuỗi và số người dùng. Ví dụ với **Llama-3 70B** (80 layers, hidden size 8k, max output 4k): mỗi token tốn ~2.5 MB trong KV Cache, tương đương **~10.5 GB VRAM** cho một chuỗi 4k token.

![So sánh tốc độ có và không có KV Caching](../../images/guidebook/p328_2451.png)

![Quy trình LLM sinh token tiếp theo](../../images/guidebook/p328_2452.png)

![Chỉ cần hidden state của token cuối cùng](../../images/guidebook/p328_2453.png)

![Phép nhân Query cuối với toàn bộ Key](../../images/guidebook/p329_2460.png)

![Kết quả Attention chỉ dùng hàng cuối](../../images/guidebook/p329_2461.png)

![Vector KV của các token cũ không đổi](../../images/guidebook/p330_2467.png)

![Cơ chế lấy KV cũ từ Cache và chỉ tính cho token mới](../../images/guidebook/p330_2468.png)

![Tính toán dung lượng VRAM của KV Cache trên Llama-3 70B](../../images/guidebook/p331_2474.png)

---

## Chương 9: Đánh giá LLM (LLM Evaluation) *(trang 332–358)*

> *"Tối ưu hóa giúp mô hình nhanh hơn và rẻ hơn, nhưng không cho bạn biết hệ thống có thực sự tốt hay không. Đánh giá (Evaluation) mới trả lời được câu hỏi đó."*

### 9.1 G-Eval (LLM-as-a-Judge với Opik)

Các chỉ số truyền thống (BLEU, ROUGE, Exact Match) thường thất bại với LLM vì cùng một ý nghĩa có thể được diễn đạt bằng vô số cách khác nhau, và nhiều tiêu chí (độ lịch sự, tính logic, tuân thủ quy tắc) khó viết thành hàm định lượng cứng.

**Giải pháp G-Eval (trong nền tảng mã nguồn mở Opik):**
- Sử dụng chính một LLM làm giám khảo (**LLM-as-a-Judge**).
- Người kỹ sư chỉ cần mô tả tiêu chí đánh giá bằng ngôn ngữ tự nhiên (ví dụ tiếng Anh).
- Bên dưới, G-Eval dùng **Chain-of-Thought (CoT)** để tự động sinh ra các bước chấm điểm (Evaluation Steps), sau đó áp dụng lên đầu ra thực tế để trả về **điểm số (score)** kèm **lý do giải thích (reason)** (ví dụ: ngữ cảnh liên quan → điểm cao; ngữ cảnh không liên quan → điểm thấp).
- Opik có thể tự lưu trữ (self-host) và tích hợp mượt mà với CrewAI, LlamaIndex, LangChain, HayStack.

![Vấn đề của các chỉ số đánh giá truyền thống với LLM](../../images/guidebook/p334_2491.png)

![Khái niệm G-Eval LLM-as-a-Judge trong Opik](../../images/guidebook/p334_2492.png)

![Chấm điểm G-Eval với ngữ cảnh liên quan](../../images/guidebook/p335_2501.png)

![Chấm điểm G-Eval với ngữ cảnh không liên quan](../../images/guidebook/p335_2502.png)

![Cơ chế Chain-of-Thought bên dưới G-Eval](../../images/guidebook/p336_2510.png)

---

### 9.2 LLM Arena-as-a-Judge (So sánh đối đầu A vs. B)

Chấm điểm đơn lẻ từng đầu ra dễ gây hiểu nhầm: nếu Prompt A đạt `0.72` và Prompt B đạt `0.74`, rất khó khẳng định B thực sự tốt hơn A vì thiếu ngữ cảnh đối chiếu trực tiếp.

**LLM Arena-as-a-Judge (trong DeepEval):** Thay vì chấm điểm độc lập, đưa cả hai câu trả lời vào đấu trường **A vs. B** để LLM giám khảo chọn bên tốt hơn dựa trên tiêu chí định sẵn (hữu ích hơn, súc tích hơn, lịch sự hơn).
Quy trình 3 bước:
1. Tạo `ArenaTestCase` chứa danh sách các ứng viên ("contestants") và tương tác của chúng.
2. Định nghĩa tiêu chí so sánh với metric `Arena G-Eval` (có thể có hoặc không cần đáp án tham chiếu `expected_output`).
3. Chạy đánh giá để nhận kết quả thắng/thua khách quan.

![Hạn chế khi chấm điểm đơn lẻ từng Prompt](../../images/guidebook/p337_2518.png)

![Quy trình 3 bước của LLM Arena-as-a-Judge trong DeepEval](../../images/guidebook/p338_2526.png)

---

### 9.3 Đánh giá hội thoại nhiều lượt (Multi-turn Evals)

Chatbot và AI Agent không chỉ trả lời một câu rồi thôi — hội thoại kéo dài qua nhiều lượt (turns), đòi hỏi mô hình phải giữ sự nhất quán, nhớ ngữ cảnh và tuân thủ quy định xuyên suốt cuộc trò chuyện.

Với **DeepEval**, ta kiểm thử Multi-turn bằng 3 bước:
1. Tạo `ConversationalTestCase` truyền vào danh sách các lượt hội thoại (theo chuẩn message của OpenAI).
2. Định nghĩa metric bằng `ConversationalGEval` (ví dụ: kiểm tra trợ lý tài chính có tránh đưa lời khuyên đầu tư trái phép và khéo léo hướng người dùng tới chuyên gia hay không).
3. Chạy `evaluate()` để xem tỷ lệ đạt/trượt, phân phối điểm số và kiểm tra chi tiết từng lượt hội thoại trên giao diện UI.

![Sự khác biệt giữa Single-turn và Multi-turn Evaluation](../../images/guidebook/p339_2533.png)

![Định nghĩa ConversationalTestCase trong DeepEval](../../images/guidebook/p339_2534.png)

![Cài đặt metric ConversationalGEval](../../images/guidebook/p340_2543.png)

![Chạy đánh giá đa lượt](../../images/guidebook/p340_2544.png)

![Báo cáo kết quả Multi-turn Evals](../../images/guidebook/p341_2552.png)

![Phân phối điểm số trên các ca kiểm thử](../../images/guidebook/p341_2553.png)

![Giao diện inspect từng lượt hội thoại](../../images/guidebook/p342_2562.png)

---

### 9.4 Đánh giá ứng dụng LLM dùng MCP (Evaluating MCP-powered Apps)

Với ứng dụng tích hợp MCP, cần đánh giá **2 yếu tố then chốt**:
1. Mô hình có **chọn đúng công cụ (Tool)** không?
2. Mô hình có **chuẩn bị đúng tham số (Arguments)** khi gọi công cụ không?

Quy trình 7 bước với **`MCPUseMetric`** của DeepEval:
1. Cài đặt DeepEval.
2. Tạo MCP Server (trong ví dụ minh họa của sách, tác giả cố tình *không viết docstring mô tả* cho tool để làm khó LLM).
3. Kết nối Client Session tới MCP Server.
4. Gửi truy vấn qua Claude Opus và ghi lại toàn bộ danh sách công cụ gọi được thành các đối tượng `MCPToolCall`.
5. Tạo `LLMTestCase` gồm truy vấn, danh sách tool khả dụng, các tool đã gọi và câu trả lời cuối.
6. Định nghĩa `MCPUseMetric` (lấy giá trị nhỏ nhất của điểm sử dụng khả năng MCP và điểm độ chính xác tham số).
7. Chạy `evaluate()` (ngưỡng mặc định `0.5`). Kết quả thực nghiệm cho thấy: khi thiếu docstring rõ ràng, ứng dụng chỉ đạt 1–2/24 test cases; sau khi bổ sung docstring chuẩn, tỷ lệ thành công vọt lên **100% (24/24)**.

![Quy trình đánh giá ứng dụng MCP với DeepEval](../../images/guidebook/p343_2569.png)

![Cài đặt DeepEval cho MCP Evals](../../images/guidebook/p343_2570.png)

![Tạo MCP Server kiểm thử](../../images/guidebook/p344_2577.png)

![Kết nối Client Session tới MCP Server](../../images/guidebook/p345_2585.png)

![Theo dõi tương tác MCPToolCall](../../images/guidebook/p346_2592.png)

![Tạo LLMTestCase từ lịch sử gọi công cụ](../../images/guidebook/p347_2599.png)

![Định nghĩa MCPUseMetric](../../images/guidebook/p347_2600.png)

![Chạy evaluate() và xem điểm số](../../images/guidebook/p348_2608.png)

![Phân tích nguyên nhân lỗi trên DeepEval Dashboard](../../images/guidebook/p348_2609.png)

![Cải thiện docstring giúp tăng tỷ lệ đạt lên 100%](../../images/guidebook/p349_2617.png)

![Báo cáo 24/24 test cases đạt chuẩn sau tối ưu](../../images/guidebook/p349_2618.png)

---

### 9.5 Đánh giá cấp độ thành phần (Component-level Evals)

Đánh giá đầu cuối (End-to-end) xem toàn hệ thống như một "hộp đen", không chỉ ra được lỗi nằm ở Retriever, Tool Call hay ở LLM Generator.

Với DeepEval, ta đánh giá từng thành phần bên trong bằng 3 bước:
1. Gắn decorator **`@observe`** lên từng hàm thành phần (Retriever, Generator, Tool).
2. Gắn các metric riêng phù hợp cho từng thành phần (ví dụ: *Contextual Precision/Recall* cho Retriever, *Faithfulness/Answer Relevancy* cho Generator).
3. Chạy kiểm thử để nhận báo cáo chi tiết ở cả mức tổng thể lẫn mức từng component.

![Hộp đen End-to-end vs Component-level Tracing](../../images/guidebook/p350_2626.png)

![Import thư viện cho Component-level Evals](../../images/guidebook/p351_2635.png)

![Gắn decorator @observe cho từng thành phần RAG](../../images/guidebook/p351_2636.png)

![Đính kèm metric riêng cho Retriever và Generator](../../images/guidebook/p351_2637.png)

![Chạy kiểm thử Component-level](../../images/guidebook/p352_2646.png)

![Xem báo cáo lỗi chi tiết theo từng thành phần](../../images/guidebook/p352_2647.png)

![Phân tích sâu từng test case đạt/trượt](../../images/guidebook/p353_2657.png)

---

### 9.6 Red Teaming ứng dụng LLM (Kiểm thử đối kháng với DeepTeam)

Một mô hình đạt điểm cao về độ chính xác vẫn có thể bị khai thác để rò rỉ dữ liệu cá nhân (PII), sinh nội dung độc hại hoặc làm lộ System Prompt thông qua **Prompt Injection** và **Jailbreaking** (đặc biệt qua nhiều lượt hội thoại thao túng tâm lý – *conversational grooming*).

**DeepTeam** (mã nguồn mở) tự động hóa quy trình Red Teaming mà **không cần chuẩn bị sẵn bộ dữ liệu tấn công** (các cuộc tấn công đối kháng được giả lập động lúc chạy):
- Khai báo các lỗ hổng cần rà soát (**Vulnerabilities**): ví dụ `Bias` (Gender, Politics, Religion) và `Toxicity` (profanity, insults, threats, mockery).
- Khai báo chiến lược tấn công (**Attack Strategy**): ví dụ `PromptInjection`.
- Chạy `uv run llm_tests.py` để thu về báo cáo đánh giá rủi ro (`risk_assessment`), xem chính xác câu prompt tấn công, phản hồi của LLM và bật **Guardrails** phòng thủ trong Production.
- *Thông điệp cốt lõi:* **An toàn LLM là bài toán Red Teaming (tư duy như kẻ tấn công ngay từ ngày đầu), không phải bài toán Benchmarking.**

![Tại sao cần Red Teaming cho LLM](../../images/guidebook/p354_2664.png)

![Cài đặt framework DeepTeam](../../images/guidebook/p355_2673.png)

![Định nghĩa hàm mục tiêu LLM cần kiểm thử](../../images/guidebook/p355_2674.png)

![Cấu hình Vulnerabilities (Bias, Toxicity) và Prompt Injection](../../images/guidebook/p356_2682.png)

![Kết quả chạy Red Teaming với DeepTeam](../../images/guidebook/p357_2689.png)

![Tổng hợp báo cáo Risk Assessment](../../images/guidebook/p357_2690.png)

![Theo dõi bảo mật trên Confident AI Dashboard](../../images/guidebook/p358_2700.png)

---

## Chương 10: Triển khai LLM (LLM Deployment) *(trang 359–370)*

### 10.1 Tại sao triển khai LLM khác biệt & Inference Engine `vLLM`

Khi đưa LLM lên môi trường thật phục vụ người dùng, ta đối mặt đồng thời với độ trễ, thông lượng (throughput), giới hạn VRAM và chi phí. Một hệ thống Production cần:
1. **Inference Engine** thực thi token hiệu quả.
2. **Chiến lược triển khai** dễ mở rộng (scale) mà không phải quản lý hạ tầng thủ công quá phức tạp.

**`vLLM`** là Inference Engine mã nguồn mở phổ biến giải quyết triệt để 6 thách thức của LLM Deployment:
1. **Continuous Batching:** Đẩy ngay chuỗi đã xong (`<EOS>`) ra khỏi batch và nạp request mới vào, không để GPU nhàn rỗi.
2. **PagedAttention:** Quản lý KV Cache theo các trang bộ nhớ không liên tục, triệt tiêu phân mảnh VRAM, tăng kích thước batch và độ dài ngữ cảnh.
3. **Smart Scheduling (Prefill vs. Decode):** Gom nhóm tác vụ Prefill để tăng thông lượng và xen kẽ các bước Decode để giữ phản hồi mượt mà.
4. **Prefix-Aware Routing:** Điều phối các request dùng chung tiền tố (như System Prompt) về cùng worker đang giữ KV Cache của tiền tố đó.
5. **LoRA & Multi-Model Support:** Nạp mô hình gốc một lần và áp dụng động nhiều LoRA Adapter theo từng request (tiết kiệm VRAM cho cá nhân hóa hoặc A/B testing).
6. **OpenAI-Compatible API (`/v1`):** Chỉ cần đổi `base_url` trong OpenAI SDK là chuyển sang dùng mô hình tự host mà không phải viết lại code ứng dụng.

#### Quy trình 6 bước triển khai với vLLM:
1. Khởi chạy vLLM Server (`vllm serve ...`).
2. Gửi request qua OpenAI Python Client trỏ tới `base_url` cục bộ.
3. Mở rộng đa GPU (`--tensor-parallel-size 4`).
4. Nạp đồng thời nhiều **LoRA Adapters** trên một base model.
5. Tự động hưởng lợi từ Continuous Batching mà không cần cấu hình thêm.
6. Phục vụ nhiều mô hình khác nhau cùng lúc.

![Khởi chạy máy chủ vLLM với OpenAI-Compatible API](../../images/guidebook/p363_2730.png)

![Gửi yêu cầu bằng OpenAI Client tới vLLM](../../images/guidebook/p364_2736.png)

![Kết quả phản hồi từ vLLM Server](../../images/guidebook/p364_2737.png)

![Mở rộng quy mô trên nhiều GPU với Tensor Parallelism](../../images/guidebook/p365_2743.png)

![Phân phối mô hình trên 4 GPU](../../images/guidebook/p365_2744.png)

![Nạp động nhiều LoRA Adapters trên vLLM](../../images/guidebook/p366_2751.png)

---

### 10.2 Xây dựng Application Serving Layer tùy biến với `LitServe`

Trong thực tế, ngoài việc chạy mô hình, hệ thống còn cần kiểm tra hợp lệ đầu vào (validation), tiền xử lý/hậu xử lý, định tuyến tùy chỉnh (custom routing), xác thực (authentication) và logging. **`LitServe`** là framework mã nguồn mở giúp bọc mô hình (text, vision, audio, multimodal) thành một API Server linh hoạt với **5 bước chuẩn hóa**:

1. **`setup()`:** Chạy một lần khi khởi động server để nạp mô hình (ví dụ Llama 3) vào bộ nhớ.
2. **`decode_request()`:** Trích xuất dữ liệu cần thiết (như `prompt`) từ JSON đầu vào.
3. **`predict()`:** Thực thi suy luận và có thể `yield` từng token để hỗ trợ **Streaming**.
4. **`encode_response()`:** Đóng gói từng chunk trả về thành JSON phản hồi hoàn chỉnh.
5. **Launch Server:** Khởi tạo đối tượng API và chạy `LitServer` để mở HTTP endpoint.

![Kiến trúc ví dụ triển khai Llama 3 bằng LitServe](../../images/guidebook/p367_2757.png)

![Bước 1: Nạp mô hình trong setup()](../../images/guidebook/p368_2763.png)

![Bước 2: Giải mã JSON request trong decode_request()](../../images/guidebook/p368_2764.png)

![Bước 3: Chạy suy luận và stream token trong predict()](../../images/guidebook/p369_2772.png)

![Bước 4: Đóng gói đầu ra trong encode_response()](../../images/guidebook/p369_2773.png)

![Bước 5: Khởi chạy HTTP Server với LitServe](../../images/guidebook/p370_2779.png)

---

## Chương 11: Khả năng Quan sát LLM (LLM Observability) *(trang 371–384)*

### 11.1 Evaluation vs. Observability

Sau khi mô hình lên Production, hành vi của nó chịu tác động trực tiếp bởi người dùng thật, các ca biên bất ngờ và tải hệ thống. Câu hỏi chuyển từ *"Mô hình có tốt không?"* sang *"Bên trong hệ thống đang thực sự xảy ra chuyện gì?"*.

| Tiêu chí | Evaluation (Đánh giá) | Observability (Quan sát hệ thống) |
| :--- | :--- | :--- |
| **Mục đích** | Đo lường hệ thống đạt chuẩn chất lượng kỳ vọng chưa | Giám sát hệ thống có giữ vững chuẩn đó khi chạy thật không |
| **Thời điểm** | Trước khi deploy hoặc chạy định kỳ offline | Liên tục theo thời gian thực khi hệ thống đang vận hành |
| **Dữ liệu** | Bộ dữ liệu kiểm thử chuẩn hóa (Curated Datasets) | Đầu vào thật, đầu ra thật, ngữ cảnh truy xuất, độ trễ, chi phí, trace |
| **Giá trị** | Thiết lập chuẩn mực (Expectations) | Phát hiện suy giảm chất lượng (Regression), nghẽn cổ chai, drift |

![Mục đích của LLM Observability trong Production](../../images/guidebook/p372_2790.png)

![Sự khác biệt giữa Evaluation và Observability](../../images/guidebook/p373_2796.png)

![Vai trò của Evaluation trước triển khai](../../images/guidebook/p373_2797.png)

![Vai trò của Observability khi vận hành thực tế](../../images/guidebook/p374_2803.png)

---

### 11.2 Thực hành Tracing & Monitoring với `Opik`

**Opik** cho phép ghi lại toàn bộ dấu vết thực thi (Execution Traces), prompt, token sử dụng, độ trễ và chi phí mà gần như không cần viết code rườm rà:

#### 1. Theo dõi hàm Python bất kỳ với `@track`
Chỉ cần gắn decorator `@track` lên hàm Python, Opik tự động tạo project trên Dashboard, ghi lại toàn bộ lịch sử các lần gọi, thời gian thực thi, input và output dưới dạng YAML rõ ràng.

![Định nghĩa hàm Python với decorator @track](../../images/guidebook/p375_2809.png)

![Khởi tạo theo dõi tự động với Opik](../../images/guidebook/p375_2810.png)

![Dashboard Opik trước khi chạy hàm](../../images/guidebook/p376_2816.png)

![Project tự động xuất hiện trên Opik Dashboard](../../images/guidebook/p376_2817.png)

![Chi tiết một lần gọi hàm được ghi lại](../../images/guidebook/p377_2824.png)

![Gọi hàm nhiều lần để theo dõi lịch sử](../../images/guidebook/p377_2825.png)

![Danh sách các Trace trên Dashboard](../../images/guidebook/p378_2831.png)

![Kiểm tra Input/Output định dạng YAML](../../images/guidebook/p378_2832.png)

#### 2. Theo dõi lời gọi OpenAI (bao gồm Multimodal: Text + Image URL)
Bọc OpenAI Client bằng hàm **`track_openai(client)`**. Mọi lời gọi `chat.completions.create` (kể cả đầu vào đa phương thức gồm văn bản và URL ảnh với `gpt-4o-mini`) đều tự động được log đầy đủ **input, output, số lượng token và chi phí (cost)** lên Opik Dashboard.

![Cấu hình API Key cho OpenAI](../../images/guidebook/p379_2838.png)

![Import tích hợp track_openai từ Opik](../../images/guidebook/p379_2839.png)

![Bọc OpenAI Client bằng track_openai](../../images/guidebook/p379_2840.png)

![Tạo prompt đa phương thức (Text + Image URL)](../../images/guidebook/p380_2846.png)

![Gọi Chat Completions API với gpt-4o-mini](../../images/guidebook/p380_2847.png)

![Hiển thị Trace đa phương thức trên Opik Dashboard](../../images/guidebook/p381_2853.png)

![Thống kê chi tiết Token và Chi phí trên Opik](../../images/guidebook/p381_2854.png)

#### 3. Theo dõi mô hình chạy cục bộ với Ollama
Quy trình hoàn toàn tương tự: khởi tạo OpenAI Client với `base_url="http://localhost:11434/v1"` (cổng mặc định của Ollama) rồi bọc bằng `track_openai(client)`. Toàn bộ tương tác với LLM nội bộ (local LLM) cũng được giám sát tập trung giống hệt mô hình cloud.

![Tích hợp Opik với Ollama qua OpenAI-compatible client](../../images/guidebook/p382_2861.png)

![Trỏ base_url tới Ollama cục bộ](../../images/guidebook/p382_2862.png)

![Bọc Ollama Client bằng track_openai](../../images/guidebook/p383_2869.png)

![Gọi mô hình Local LLM](../../images/guidebook/p383_2870.png)

![Trace mới từ Ollama xuất hiện trên Dashboard](../../images/guidebook/p383_2871.png)

![Chi tiết Trace của Local LLM trên Opik](../../images/guidebook/p384_2877.png)

---

> **Hoàn thành toàn văn 11 Chương — AI Engineering Guidebook (2025 Edition)**
> *Biên dịch đầy đủ sang tiếng Việt và giữ nguyên toàn bộ hình ảnh minh họa gốc từ sách.*
