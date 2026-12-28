# Bài 01. Kiến trúc Máy tính (CPU, RAM, GPU) và Biểu diễn Dữ liệu từ Bit đến Số thực

> **Một câu tóm tắt cốt lõi:** Mọi văn bản, bức ảnh và mô hình Trí tuệ nhân tạo suy cho cùng đều là những dãy bit `0` và `1` hữu hạn nằm trong bộ nhớ vật lý và di chuyển qua các nút thắt băng thông giữa Ổ cứng, RAM, CPU và GPU.

- **Mục tiêu học tập (Learning Objectives):**
  - Giải thích được hành trình thực thi một chương trình qua Ổ cứng (*Storage*), Bộ nhớ chính (*RAM*), Bộ vi xử lý trung tâm (*CPU*), Bộ xử lý đồ họa/song song (*GPU*) và Hệ điều hành (*Operating System*).
  - Đổi thành thạo giữa hệ thập phân, nhị phân (*Binary*) và thập lục phân (*Hexadecimal*); hiểu cách máy tính biểu diễn số âm (bù 2 — *Two's Complement*), văn bản đa ngôn ngữ (**UTF-8**) và số thực dấu phẩy động (**IEEE 754**).
  - Tính tay được dung lượng bộ nhớ của một mảng dữ liệu hoặc mô hình AI và lý giải hiện tượng sai số làm tròn số thực.
- **Kiến thức tiên quyết (Prerequisites):** Không yêu cầu kiến thức trước (bài mở đầu toàn khóa học).
- **Thời lượng tự học ước tính:** ~75 phút.

---

## 1. Đặt vấn đề thực tế (Problem Statement)

Người mới học AI rất thường gặp ba tình huống gây bối rối ngay trong tuần đầu tiên thực hành:
1. Máy tính cá nhân có ổ cứng trống `500 GB` và `16 GB RAM`, nhưng khi tải một mô hình ngôn ngữ chỉ nặng `14 GB` lên card đồ họa có `8 GB VRAM`, chương trình lập tức sập với lỗi `CUDA Out of Memory`. Tại sao `500 GB` ổ cứng không cứu được `8 GB VRAM`?
2. Khi mở một tệp dữ liệu tiếng Việt trên Windows mà quên chỉ định bảng mã, chữ `"Trí tuệ nhân tạo"` biến thành chuỗi ký tự vỡ nát `"TrÃ­ tuá»‡ nhÃ¢n táº¡o"` hoặc ném lỗi `UnicodeDecodeError`.
3. Khi gõ phép tính tiểu học `0.1 + 0.2 == 0.3` vào Python (hoặc C++, Java, JavaScript), máy tính trả về **`False`** (`0.1 + 0.2` ra `0.30000000000000004`), và khi huấn luyện mạng nơ-ron ở độ chính xác 16-bit (`float16`), một giá trị vượt `65504` biến thẳng thành vô cực (`inf`) rồi kéo cả quá trình huấn luyện thành `NaN` (*Not a Number*).

Nếu không hiểu phần cứng vận chuyển dữ liệu ra sao và các con số được mã hóa thành bit như thế nào, bạn sẽ coi những hiện tượng trên là "lỗi khó hiểu của ngôn ngữ lập trình". Thực chất, đó là những quy luật vật lý và toán học tất yếu của kiến trúc máy tính hiện đại.

---

## 2. Trực giác & Mô hình tư duy (Intuition)

Hãy hình dung một xưởng chế biến lớn (chính là chiếc máy tính của bạn):
- **Ổ cứng SSD / HDD (*Persistent Storage*):** Là **nhà kho khổng lồ** ở xa xưởng. Chứa được hàng trăm Gigabyte đến hàng Terabyte và không mất dữ liệu khi cúp điện, nhưng việc đi lấy hàng rất chậm.
- **Bộ nhớ RAM (*Random Access Memory*):** Là **mặt bàn làm việc** ngay trước tay người thợ. Muốn chế biến bất kỳ nguyên liệu nào, phải bốc từ nhà kho (SSD) đặt lên bàn (RAM) trước. Bàn nhỏ hơn kho nhiều (ví dụ 16–64 GB) và tắt điện là mặt bàn trống trơn (*volatile memory*).
- **CPU (*Central Processing Unit*):** Là **vị bếp trưởng lão luyện** (gồm 4–32 nhân mạnh). Bếp trưởng suy nghĩ logic phức tạp cực giỏi (`nếu điều kiện A thì rẽ nhánh B, ngược lại xử lý ngoại lệ C`), có các ngăn gia vị siêu tốc ngay sát tay (**Bộ nhớ đệm Cache L1/L2/L3**), nhưng mỗi lúc chỉ thái được vài củ hành.
- **GPU (*Graphics Processing Unit / AI Accelerator*):** Là **đội quân 5.000 phụ bếp đồng loạt** đứng quanh một mặt bàn riêng biệt gọi là **VRAM (Video RAM / HBM)**, nối với bàn chính (CPU RAM) qua một cây cầu hẹp gọi là khe **PCIe**. Từng phụ bếp không giỏi xử lý rẽ nhánh phức tạp như bếp trưởng, nhưng khi nhận khẩu lệnh *"Nhân toàn bộ 10 triệu cặp số cùng lúc!"*, cả 5.000 người làm đồng thời và hoàn tất nhanh gấp hàng chục đến hàng trăm lần một bếp trưởng đơn độc!

```mermaid
flowchart LR
    SSD["Ổ cứng NVMe SSD<br/>Dung lượng: 512 GB – 4 TB<br/>Băng thông: ~3–7 GB/s<br/>(Lưu file code, dataset, checkpoint)"]
    RAM["Bộ nhớ chính CPU DRAM<br/>Dung lượng: 16 – 128 GB<br/>Băng thông: ~40–90 GB/s"]
    CACHE["CPU L1/L2/L3 Cache & Thanh ghi<br/>Dung lượng: KB – vài chục MB<br/>Độ trễ: ~1–15 nano-giây"]
    CPU["CPU (8–32 nhân phức tạp)<br/>Tối ưu: Điều phối, OS, I/O, rẽ nhánh"]
    VRAM["Bộ nhớ GPU VRAM (GDDR6 / HBM3)<br/>Dung lượng: 8 – 80 GB<br/>Băng thông nội bộ: ~300 – 3.350 GB/s!"]
    GPU["GPU (Hàng nghìn nhân ALU / Tensor Cores)<br/>Tối ưu: Nhân ma trận song song dữ liệu"]

    SSD <-->|"Đọc file chậm"| RAM
    RAM <--> CACHE <--> CPU
    RAM <-->|"Cầu nối PCIe (~16–64 GB/s — Nút thắt cổ chai!)"| VRAM
    VRAM <-->|"Băng thông cực lớn"| GPU
```

> **Bài học hệ thống đầu tiên:** GPU **không thể** tính toán trực tiếp ở tốc độ cao trên dữ liệu còn nằm ở ổ cứng SSD hay CPU RAM. Toàn bộ trọng số mô hình và lô dữ liệu hiện tại phải nằm vừa bên trong **GPU VRAM**; việc chép dữ liệu qua lại cầu PCIe giữa CPU RAM và GPU VRAM đắt đỏ gấp hàng chục lần phép tính bên trong GPU!

---

## 3. Lý thuyết Hệ thống: Hệ điều hành, Tiến trình và Biểu diễn Dữ liệu

### 3.1. Hệ điều hành (*Operating System — OS*), Tiến trình (*Process*) và Luồng (*Thread*)
Khi bạn gõ lệnh chạy một chương trình Python, phần cứng không tự biết tệp `.py` là gì. **Hệ điều hành** (Linux, Windows, macOS) đứng giữa làm người quản lý tài nguyên:
- **Tiến trình (*Process*):** Mỗi chương trình đang chạy được OS cấp một không gian địa chỉ bộ nhớ ảo riêng biệt (*Virtual Address Space* — tiến trình A không được phép tự ý đọc/ghi đè vào vùng RAM của tiến trình B).
- **Luồng (*Thread*):** Là đơn vị thực thi lệnh bên trong một tiến trình. Nhiều luồng thuộc cùng một tiến trình **dùng chung không gian RAM** của tiến trình đó.

### 3.2. Từ Bóng bán dẫn đến Bit, Byte và Tiền tố Dung lượng (`GB` vs `GiB`)
Bên trong chip điện tử chỉ có hai mức điện áp ổn định: thấp (`0`) và cao (`1`).
- **Bit (*Binary Digit*):** Đơn vị thông tin nhỏ nhất, nhận giá trị `0` hoặc `1`.
- **Byte:** Gồm **8 bits** ghép lại, biểu diễn được $2^8 = 256$ trạng thái khác nhau (`00000000` đến `11111111`).
- **Phân biệt Hệ thập phân SI (`KB, MB, GB`) và Hệ nhị phân IEC (`KiB, MiB, GiB`):**
  - Nhà sản xuất ổ cứng và đơn giá mạng thường tính theo lũy thừa của $10$: $1\text{ KB} = 10^3 = 1{,}000\text{ B}$, $1\text{ MB} = 10^6\text{ B}$, $1\text{ GB} = 10^9\text{ B}$.
  - Bộ nhớ RAM/VRAM và hệ điều hành đánh địa chỉ theo lũy thừa của $2$: $1\text{ KiB} = 2^{10} = 1{,}024\text{ B}$, $1\text{ MiB} = 2^{20} = 1{,}048{,}576\text{ B}$, $1\text{ GiB} = 2^{30} = 1{,}073{,}741{,}824\text{ B}$. *(Đó là lý do một tệp nặng $61.44 \times 10^9$ byte bằng `61.44 GB` theo hệ thập phân nhưng hiển thị là `57.22 GiB` trên công cụ đo RAM nhị phân!)*

### 3.3. Văn bản được lưu thành số như thế nào? (ASCII, Unicode và UTF-8)
Máy tính không lưu hình vẽ chữ `"A"` hay chữ `"ệ"` trong RAM — nó chỉ lưu số nguyên:
- **ASCII (1963):** Dùng 7 bit (trong 1 byte) ánh xạ 128 ký tự tiếng Anh cơ bản (`'A' -> 65`, `'a' -> 97`, `'0' -> 48`). Không có chỗ cho tiếng Việt, tiếng Nhật hay ký hiệu toán học!
- **Unicode & Chuẩn mã hóa UTF-8 (*8-bit Unicode Transformation Format*):** Unicode gán cho mỗi ký tự của mọi ngôn ngữ một mã số duy nhất gọi là *Code Point* (ví dụ `'A'` là `U+0041`, `'ệ'` là `U+1EC7`). **UTF-8** là cách biến Code Point đó thành dãy từ **1 đến 4 bytes** có độ dài linh hoạt:
  - Ký tự tiếng Anh ASCII (`U+0000`..`U+007F`): tốn đúng **1 byte** (tương thích ngược hoàn toàn với ASCII!).
  - Các chữ có dấu đơn giản như `'í'` (`U+00ED`): tốn **2 bytes**.
  - Nhiều chữ tiếng Việt tổ hợp dấu như `'ệ'` (`U+1EC7`): tốn **3 bytes**.
  - Biểu tượng cảm xúc emoji: tốn **4 bytes**.
  - *Hệ quả khi sai bảng mã (Mojibake):* Nếu một tệp đã được ghi xuống đĩa bằng UTF-8 (chữ `'í'` gồm 2 byte `0xC3 0xAD`), nhưng lúc đọc lên chương trình lại giải mã bằng bảng mã 1-byte kiểu cũ của Windows (`cp1252` / `latin-1`), nó sẽ đọc rời từng byte thành hai ký tự rác `'Ã'` và `'­'`!

---

## 4. Nền tảng Toán học: Hệ Nhị phân, Số âm Bù 2 và Số thực IEEE 754

### 4.1. Đổi cơ số Nhị phân (*Binary*) và Thập lục phân (*Hexadecimal*)
Trong hệ thập phân quen thuộc, chữ số ở vị trí $k$ (đếm từ phải sang trái, bắt đầu từ $0$) nhân với $10^k$ (ví dụ $205 = 2\cdot 10^2 + 0\cdot 10^1 + 5\cdot 10^0$). Hoàn toàn tương tự, một dãy $n$ bit không dấu $(b_{n-1} b_{n-2} \dots b_1 b_0)_2$ với $b_k \in \{0, 1\}$ có giá trị là:

$$V_{\text{unsigned}} = \sum_{k=0}^{n-1} b_k \cdot 2^k$$

*(Giải thích ký hiệu $\sum_{k=0}^{n-1}$ dành cho người mới: chữ Sigma viết hoa $\sum$ chỉ đơn giản là **"cộng dồn tất cả các số hạng"** khi chỉ số $k$ chạy lần lượt từ $0, 1, 2$ cho tới $n-1$).*

- **Ví dụ tính tay 1 (Số không dấu 8-bit):** Đổi `(00101101)_2` sang thập phân:
  $$0\cdot 2^7 + 0\cdot 2^6 + 1\cdot 2^5 + 0\cdot 2^4 + 1\cdot 2^3 + 1\cdot 2^2 + 0\cdot 2^1 + 1\cdot 2^0 = 32 + 8 + 4 + 1 = \mathbf{45}$$
  Để viết gọn 8 bit, kỹ sư gom mỗi cụm **4 bit** thành 1 chữ số hệ 16 (**Hexadecimal**: `0..9` và `A=10, B=11, C=12, D=13, E=14, F=15`): `0010` là `2`, `1101` ($8+4+1=13$) là `D` $\Rightarrow$ `0x2D`.

### 4.2. Biểu diễn Số nguyên Có dấu bằng Mã Bù 2 (*Two's Complement*)
Với $n$ bit có dấu (như kiểu `int8` dùng trong lượng tử hóa mô hình AI), bit ngoài cùng bên trái $b_{n-1}$ mang trọng số **âm** $-2^{n-1}$, các bit còn lại mang trọng số dương:

$$V_{\text{signed}} = -b_{n-1}\cdot 2^{n-1} + \sum_{k=0}^{n-2} b_k \cdot 2^k \;\in\; \big[-2^{n-1},\; 2^{n-1} - 1\big]$$

- Với `int8` ($n = 8$): miền giá trị là $[-2^7, 2^7 - 1] = \mathbf{[-128,\; +127]}$.
- *Ví dụ:* `(11111101)_2` trong `int8` có giá trị: $-128 + (64 + 32 + 16 + 8 + 4 + 0 + 1) = -128 + 125 = \mathbf{-3}$. Thiết kế bù 2 giúp mạch phần cứng CPU/GPU dùng **cùng một bộ cộng nhị phân duy nhất** cho cả phép cộng lẫn phép trừ!

### 4.3. Chuẩn Số thực Dấu phẩy động IEEE 754 (`float32`, `float16`, `bfloat16`)
Tương tự cách viết ký hiệu khoa học thập phân $-6.25 \times 10^3$, chuẩn **IEEE 754** chia một số thực nhị phân thành **3 trường bit**:

$$x = (-1)^S \times (1 + M) \times 2^{E - \text{Bias}}$$

trong đó:
- $S \in \{0, 1\}$ (**1 bit dấu — Sign**): $S = 0$ là số dương, $S = 1$ là số âm.
- $E$ (**Trường số mũ — Exponent**): số nguyên không dấu gồm $w_e$ bit, trừ đi hằng số lệch $\text{Bias} = 2^{w_e - 1} - 1$ để biểu diễn được cả số mũ âm lẫn dương (quyết định **độ lớn cực đại / Dynamic Range**).
- $M = \sum_{j=1}^{w_m} m_j \cdot 2^{-j} \in [0, 1)$ (**Phần định trị lẻ — Mantissa / Fraction** gồm $w_m$ bit, cộng với chữ số `1.` ngầm định ở đầu đối với số chuẩn hóa; quyết định **độ mịn / Precision**).

| Kiểu số thực trong AI | Tổng số bit (Bytes) | Bit dấu $S$ | Bit mũ $w_e$ (Miền lớn nhất) | Bit định trị $w_m$ (Chữ số thập phân chính xác) | Vai trò đặc trưng trong AI Engineering |
|---|---|---|---|---|---|
| **`float64` (`FP64`)** | 64 bits (**8 B**) | 1 | 11 ($\sim 1.8 \times 10^{308}$) | 52 (~15–17 chữ số) | Mặc định của kiểu `float` Python, tính thống kê/tài chính/tọa độ cần độ chính xác cao |
| **`float32` (`FP32`)** | 32 bits (**4 B**) | 1 | 8 ($\sim 3.4 \times 10^{38}$) | 23 (~7.2 chữ số) | Trọng số chuẩn truyền thống của Deep Learning và Vector Database |
| **`float16` (`FP16`)** | 16 bits (**2 B**) | 1 | **5** (**Chỉ tới `65.504`!**) | 10 (~3.3 chữ số) | Nhẹ VRAM gấp đôi FP32 nhưng **rất dễ tràn số (`inf`) khi vượt `65.504`** |
| **`bfloat16` (`BF16`)** | 16 bits (**2 B**) | 1 | **8** ($\sim 3.4 \times 10^{38}$, bằng FP32!) | 7 (~2.4 chữ số) | **Chuẩn ưa chuộng khi huấn luyện LLM hiện đại**: giữ nguyên miền mũ 8-bit của FP32 nên hầu như không bị tràn `inf`, dù phần lẻ thô hơn FP16! |

- **Ví dụ tính tay 2 (Giải mã 32 bit IEEE 754 `float32`):**
  Cho chuỗi 32 bit: `S = 1` | `E = 10000001` (8 bit) | `M = 10100000000000000000000` (23 bit):
  1. Dấu: $(-1)^1 = -1$.
  2. Số mũ: $E = (10000001)_2 = 128 + 1 = 129$. Với `float32`, $\text{Bias} = 2^{8-1} - 1 = 127 \implies E - \text{Bias} = 129 - 127 = \mathbf{2}$.
  3. Định trị: $1 + M = 1 + 1\cdot 2^{-1} + 0\cdot 2^{-2} + 1\cdot 2^{-3} = 1 + 0.5 + 0.125 = \mathbf{1.625}$.
  4. Giá trị số thực: $x = -1 \times 1.625 \times 2^2 = \mathbf{-6.5}$.
- **Tại sao `0.1 + 0.2 != 0.3`?** Giống như phân số $\frac{1}{3} = 0.3333\dots$ vô hạn tuần hoàn trong hệ cơ số 10, phân số $\frac{1}{10} = (0.0001100110011\dots)_2$ là **số thập phân vô hạn tuần hoàn trong hệ cơ số 2**! Khi cắt cụt vào 52 bit định trị của `float64`, máy tính phải làm tròn nhẹ ngay từ lúc lưu `0.1` và `0.2`, dẫn tới tổng bị lệch ở chữ số thập phân thứ 17 (`0.30000000000000004`).

---

## 5. Cơ chế hoạt động bên trong: Tính toán Bộ nhớ Mô hình AI

Khi bạn nghe một mô hình ngôn ngữ có **$B = 7$ tỷ tham số ($7 \times 10^9$ con số thực)**, mỗi tham số chính là một ô số trong bảng trên. Chỉ bằng phép nhân cơ bản, bạn đã tự dự toán được phần cứng cần thiết cho phần trọng số tĩnh:
- Nếu lưu ở `float32` (`4 bytes/số`): $7 \times 10^9 \times 4\text{ B} = 28 \times 10^9\text{ B} = 28.0\text{ GB}$ ($\approx \mathbf{26.08\text{ GiB VRAM}}$).
- Nếu lưu ở `bfloat16` / `float16` (`2 bytes/số`): $7 \times 10^9 \times 2\text{ B} = 14.0\text{ GB}$ ($\approx \mathbf{13.04\text{ GiB VRAM}}$ — đó là lý do card `8 GB VRAM` ở Mục 1 không thể chứa nổi mô hình `14 GB`, buộc quá trình cấp phát trên GPU thất bại ngay lập tức!).
- Nếu nén lượng tử hóa xuống `4-bit` (`0.5 bytes/số` + ~15% hệ số phụ): $\approx 3.5 \times 1.15 \approx \mathbf{4.0\text{ GB}}$ — lúc này mới vừa vặn chạy trên card `8 GB VRAM`!

---

## 6. Triển khai từ đầu (Implementation From Scratch)

Đoạn mã Python dưới đây chỉ dùng thư viện chuẩn (`struct` để đọc đúng các bit vật lý trong RAM, không cần cài đặt thêm gói nào). Ngay cả khi bạn mới nhìn thấy code Python lần đầu, hãy chú ý cách mỗi hàm mô phỏng trực tiếp công thức toán học ở Mục 4:

```python
from __future__ import annotations
import math
import struct


def unsigned_to_binary(n: int, num_bits: int = 8) -> str:
    """Chuyển số nguyên không âm sang chuỗi bit nhị phân độ dài cố định bằng phép chia lấy dư cho 2."""
    if n < 0 or n >= (1 << num_bits):
        raise ValueError(f"Số {n} nằm ngoài miền không dấu {num_bits}-bit [0, {(1 << num_bits) - 1}]")
    bits: list[str] = []
    val = n
    for _ in range(num_bits):
        bits.append(str(val % 2))
        val //= 2
    bits.reverse()
    return "".join(bits)


def decode_twos_complement(bit_str: str) -> int:
    """Tính giá trị số nguyên có dấu từ chuỗi bit bù 2 theo công thức trọng số âm ở bit đầu."""
    if not bit_str or any(ch not in ("0", "1") for ch in bit_str):
        raise ValueError("bit_str phải là chuỗi không rỗng chỉ gồm '0' và '1'")
    n = len(bit_str)
    value = -(int(bit_str[0]) * (1 << (n - 1)))
    for idx in range(1, n):
        power = (n - 1) - idx
        value += int(bit_str[idx]) * (1 << power)
    return value


def inspect_ieee754_float32(x: float) -> dict[str, object]:
    """Trích xuất chính xác 32 bit IEEE 754 trong bộ nhớ của một số thực và khôi phục lại giá trị."""
    # Đóng gói số thực thành 4 bytes chuẩn big-endian IEEE 754 float32 rồi đọc ra số nguyên 32-bit
    packed_bytes = struct.pack(">f", x)
    raw_u32 = struct.unpack(">I", packed_bytes)[0]
    bits = unsigned_to_binary(raw_u32, num_bits=32)

    sign_bit = int(bits[0])
    exp_bits = bits[1:9]
    mantissa_bits = bits[9:32]

    exp_val = int(exp_bits, 2)
    frac = sum(int(b) * (2.0 ** -i) for i, b in enumerate(mantissa_bits, start=1))

    if exp_val == 255:
        reconstructed = math.nan if frac != 0.0 else ((-1.0) ** sign_bit) * math.inf
    elif exp_val == 0:
        # Số dưới chuẩn (subnormal) hoặc số 0
        reconstructed = ((-1.0) ** sign_bit) * frac * (2.0 ** -126)
    else:
        reconstructed = ((-1.0) ** sign_bit) * (1.0 + frac) * (2.0 ** (exp_val - 127))

    return {
        "sign_bit": sign_bit,
        "exponent_bits": exp_bits,
        "exponent_unbiased": exp_val - 127,
        "mantissa_bits": mantissa_bits,
        "mantissa_1_plus_m": 1.0 + frac if 0 < exp_val < 255 else frac,
        "reconstructed": reconstructed,
    }


def inspect_utf8_bytes(text: str) -> dict[str, object]:
    """So sánh số lượng ký tự con người đọc được với số lượng bytes thực tế lưu trong RAM/đĩa theo UTF-8."""
    encoded = text.encode("utf-8")
    return {
        "text": text,
        "char_count": len(text),
        "utf8_byte_count": len(encoded),
        "hex_bytes": encoded.hex(" "),
    }


if __name__ == "__main__":
    assert unsigned_to_binary(45, 8) == "00101101"
    assert decode_twos_complement("11111101") == -3
    assert decode_twos_complement("10000000") == -128

    f_info = inspect_ieee754_float32(-6.5)
    assert f_info["sign_bit"] == 1
    assert f_info["exponent_bits"] == "10000001" and f_info["exponent_unbiased"] == 2
    assert f_info["mantissa_1_plus_m"] == 1.625 and f_info["reconstructed"] == -6.5

    en_info = inspect_utf8_bytes("AI Engine")
    vi_info = inspect_utf8_bytes("Trí tuệ AI")
    assert en_info["char_count"] == 9 and en_info["utf8_byte_count"] == 9
    assert vi_info["char_count"] == 10 and vi_info["utf8_byte_count"] == 13  # 'í' (+1B), 'ệ' (+2B)

    print("IEEE 754 (-6.5):", f_info)
    print("UTF-8 EN vs VI:", en_info, "|", vi_info)
```

---

## 7. Đối chiếu với Công cụ Thực tế (Practical Implementation)

Trong công việc hàng ngày, Python và thư viện tính toán khoa học cung cấp sẵn các hàm cấp C cho các phép biến đổi trên:
- Đổi cơ số trong Python chuẩn: `bin(45)` (`'0b10101101'`), `hex(45)` (`'0x2d'`), `format(45, "08b")` (`'00101101'`).
- So sánh hai số thực có sai số làm tròn: **không bao giờ dùng `a == b`**, mà dùng **`math.isclose(0.1 + 0.2, 0.3, rel_tol=1e-9, abs_tol=1e-12)`** (trả về `True` an toàn!).
- Kiểm tra giới hạn phần cứng của từng kiểu số thực trong NumPy (sẽ học sâu ở Module 01 Chương 04): `np.finfo(np.float16).max` trả về đúng `65504.0`, `np.finfo(np.bfloat16)` / `np.float32` trả về `3.4028235e+38`.

---

## 8. Giải thích Mã nguồn chi tiết (Code Explanation)

- **`unsigned_to_binary(n, num_bits)`:** Nhận số nguyên không âm `n` và bề rộng bit `num_bits`; lặp `num_bits` lần lấy phần dư `val % 2` (bit thấp nhất trước) và chia nguyên `val //= 2`, cuối cùng đảo ngược danh sách để bit trọng số lớn nhất đứng bên trái. Độ phức tạp thời gian và không gian đều là $O(\text{num\_bits})$.
- **`decode_twos_complement(bit_str)`:** Hiện thực trực tiếp công thức bù 2: chữ số đầu `bit_str[0]` mang dấu âm `- (1 << (n - 1))` (phép dịch bit trái `1 << k` chính là $2^k$), cộng với tổng các bit dương phía sau.
- **`inspect_ieee754_float32(x)`:** Dùng `struct.pack(">f", x)` ép số thực `x` thành đúng 4 byte chuẩn IEEE 754 `float32`, giải nén ra số nguyên 32-bit không dấu để cắt lát 3 vùng `[0]` (dấu), `[1:9]` (mũ) và `[9:32]` (định trị), xử lý đầy đủ cả 3 trạng thái đặc biệt của chuẩn IEEE 754: `exp == 255` (`inf`/`nan`), `exp == 0` (số 0 hoặc số cực nhỏ *subnormal*), và `1 <= exp <= 254` (số chuẩn hóa khớp chính xác ví dụ tính tay `-6.5`!).
- **`inspect_utf8_bytes(text)`:** Minh họa rõ ràng `len("Trí tuệ AI") == 10` ký tự Unicode nhưng `len("Trí tuệ AI".encode("utf-8")) == 13` bytes (`'í'` tốn 2 bytes `c3 ad`, `'ệ'` tốn 3 bytes `e1 bb 87`).

---

## 9. Thiết kế Thực nghiệm (Experiment): Hiện tượng "Nuốt số nhỏ" trong `float32`

Khi cộng một số rất lớn với hàng triệu số rất nhỏ ở độ chính xác thấp (ví dụ tích lũy tổng hàm mất mát trong huấn luyện AI), chuyện gì xảy ra?
- Trong `float32` (24 bit chính xác), số `16_777_216.0` ($= 2^{24}$) có khoảng cách tới số `float32` kế tiếp là $\text{ULP} = 2^{24 - 23} = 2.0$!
- Nếu bạn cộng `16_777_216.0 + 1.0` trong `float32`, kết quả bị làm tròn ngược về **`16_777_216.0`** (con số `1.0` bị **biến mất hoàn toàn** dù bạn cộng lặp lại 10 triệu lần!). Đó chính là lý do trong huấn luyện Mixed Precision hiện đại, trọng số có thể nhân ở `FP16`/`BF16` nhưng **bộ cộng tích lũy (Accumulator / Master Weights) luôn phải giữ ở `FP32` hoặc `FP64`**.

---

## 10. Các lỗi thường gặp (Common Mistakes)

| Triệu chứng lỗi | Nguyên nhân gốc rễ | Cách khắc phục chuẩn |
|---|---|---|
| Điều kiện `if total == 0.3:` chạy sai dù in ra gần giống `0.3` | So sánh bằng tuyệt đối `==` trên số thực dấu phẩy động nhị phân IEEE 754 | Luôn dùng `math.isclose(a, b, rel_tol=..., abs_tol=...)` hoặc `abs(a - b) <= tol` |
| `UnicodeDecodeError` khi đọc tệp `.txt` / `.csv` / `.jsonl` trên Windows | Python trên Windows cũ có thể mặc định dùng bảng mã hệ thống (`cp1252`) thay vì `utf-8` | **Luôn khai báo tường minh** `encoding="utf-8"` trong mọi lệnh mở tệp (`open(..., encoding="utf-8")`) |
| Tưởng mô hình 8 tỷ tham số "chỉ cần 8 GB VRAM là vừa khít để train" | Quên nhân số byte của kiểu dữ liệu (`FP16` = 2 bytes $\Rightarrow$ 16 GB riêng trọng số!) và quên phần bộ nhớ cho Gradient + Trạng thái Optimizer + Activations | Tính đủ: `Số tham số × Bytes/tham số` cho riêng trọng số, cộng thêm bộ nhớ đệm động (hoặc dùng lượng tử hóa 4-bit) |

---

## 11. Bài tập thực hành & Tự kiểm tra (Exercises & Knowledge Check)

- Làm bài tập Bài `0.1` – `0.3` và trắc nghiệm tại [exercises/module-00-exercises.md](../exercises/module-00-exercises.md), sau đó đối chiếu [solutions/module-00-solutions.md](../solutions/module-00-solutions.md).
- **Câu hỏi tự kiểm tra nhanh:**
  1. Một ma trận chứa `10.000 × 1.024` con số lưu ở kiểu `float32` chiếm bao nhiêu `MB` (thập phân) và bao nhiêu `MiB` (nhị phân) trong RAM?
  2. Vì sao khi huấn luyện mô hình ngôn ngữ lớn, kiểu `bfloat16` an toàn trước lỗi tràn số `inf` hơn nhiều so với `float16` dù cả hai đều chỉ tốn đúng `2 bytes` mỗi con số?

---

## 12. Tài liệu tham khảo

Xem danh mục nguồn chính thức đã xác minh tại [references.md](../references.md) (*Python Floating-Point Arithmetic: Issues and Limitations*, *Python Unicode HOWTO*, module `struct`).

---
⬅️ [Mục lục Module 00](../README.md) · ➡️ [Bài 02 – Tư duy Giải thuật & Độ phức tạp Big-O](02-algorithmic-thinking-and-big-o-from-scratch.md)
