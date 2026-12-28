# Bài 03. Dòng lệnh Terminal, Linux thiết yếu cho AI, Môi trường ảo và Git/GitHub

> **Một câu tóm tắt cốt lõi:** Hơn 95% máy chủ huấn luyện GPU và container đám mây vận hành không có giao diện chuột đồ họa — làm chủ dòng lệnh CLI, cách ly môi trường ảo và quản lý phiên bản Git là kỹ năng sinh tồn cơ bản của mọi kỹ sư AI.

- **Mục tiêu học tập (Learning Objectives):**
  - Hiểu cơ chế hoạt động của **Shell / Terminal**, luồng vào/ra chuẩn (`stdin`, `stdout`, `stderr`), mã thoát tiến trình (*Exit Code*) và **Biến môi trường (*Environment Variables*)**.
  - Sử dụng thành thạo nhóm lệnh **Linux / POSIX** cốt lõi khi làm việc trên máy chủ huấn luyện AI và container.
  - Hiểu cơ chế cách ly `sys.path` của **Môi trường ảo (*Virtual Environment* — `venv` / `uv`)** để giải quyết xung đột thư viện, và vận hành đúng quy trình **Git / GitHub** bảo mật (`.gitignore`).
- **Kiến thức tiên quyết (Prerequisites):** [Bài 01 – Kiến trúc Máy tính](01-computer-architecture-cpu-ram-gpu-and-data-representation.md).
- **Thời lượng tự học ước tính:** ~70 phút.

---

## 1. Đặt vấn đề thực tế (Problem Statement)

Ba tai nạn kinh điển mà hầu như người mới học AI nào cũng từng vấp phải khi chưa được trang bị nền tảng môi trường phát triển:
1. **"Dependency Hell" (Địa ngục xung đột thư viện):** Dự án A cần `numpy==1.26`, dự án B cần `numpy==2.2`. Bạn chạy `pip install` thẳng vào Python toàn cục của máy tính → cài cho dự án B xong thì dự án A hỏng, thậm chí làm hỏng cả công cụ hệ thống!
2. **Đẩy nhầm khóa API trả phí hoặc tệp mô hình 4 GB lên GitHub:** Sau 3 phút đẩy tệp `.env` chứa `OPENAI_API_KEY` lên repository công khai, các bot quét tự động trên Internet phát hiện và tiêu tốn hàng trăm USD hạn mức của bạn; hoặc `git push` bị từ chối cứng vì bạn lỡ `git add` một tệp trọng số `.pt` vượt giới hạn 100 MB của GitHub.
3. **Bối rối khi SSH vào máy chủ GPU Linux:** Thuê được một máy chủ đám mây gắn card NVIDIA A100, màn hình chỉ hiện duy nhất dấu nhắc nhấp nháy `ubuntu@gpu-node:~$` — không có biểu tượng thư mục, không có nút bấm để xem VRAM còn trống bao nhiêu hay tiến trình huấn luyện nào đang treo.

---

## 2. Trực giác & Mô hình tư duy (Intuition)

1. **Giao diện đồ họa (GUI) vs Dòng lệnh (CLI — *Command-Line Interface*):** Dùng chuột bấm trên màn hình giống như chỉ tay gọi món qua hình ảnh — thân thiện ban đầu nhưng không thể tự động hóa *"hãy lặp lại thao tác này trên 500 tệp trên máy chủ ở xa và tự khởi động lại nếu lỗi"*. Dòng lệnh là ngôn ngữ văn bản trực tiếp ra lệnh cho Hệ điều hành, có thể ghép nối như các ống dẫn nước (`|`) và lưu thành kịch bản tự chạy.
2. **Môi trường ảo (`venv`):** Thay vì đổ chung mọi hóa chất của 10 thí nghiệm vào một cái nồi duy nhất trong bếp (Python hệ thống), mỗi dự án được cấp **một phòng thí nghiệm đóng kín riêng** (`.venv/`) có kệ đựng thư viện riêng biệt — nâng cấp hay xóa thư viện của dự án này không bao giờ chạm tới dự án kia.
3. **Hệ thống quản lý phiên bản Git:** Không phải là việc sao chép thư mục thành `do_an_final_v1`, `do_an_final_sua_lan_cuoi_v2`! Git là một **cỗ máy thời gian dạng đồ thị có hướng (*Commit DAG*)** chụp lại ảnh trạng thái chính xác của mã nguồn ở từng mốc có ghi chú lý do, cho phép thử nghiệm trên nhánh riêng (*Branch*) và quay ngược về bất kỳ mốc sạch nào trong 1 giây.

```mermaid
flowchart LR
    WT["1. Working Directory<br/>(Tệp bạn đang gõ sửa trên ổ đĩa)"] -->|"git add <file><br/>(Kiểm tra kỹ qua .gitignore!)"| ST["2. Staging Area / Index<br/>(Khu vực chọn lọc thay đổi sạch)"]
    ST -->|"git commit -m '...'<br/>(Chụp mốc lịch sử cục bộ + mã SHA)"| LC["3. Local Repository (.git/)<br/>(Lưu đầy đủ lịch sử trên máy bạn)"]
    LC -->|"git push origin main"| RM["4. Remote Repository (GitHub)<br/>(Chia sẻ cộng đồng & chạy CI tự động)"]
```

---

## 3. Lý thuyết & Cơ chế Hoạt động Bên trong

### 3.1. Cài đặt Python & Cơ chế biến `PATH`, Luồng Chuẩn, Mã Thoát
- **Cài đặt chuẩn:** Tải bản chính thức Python `3.11`, `3.12` hoặc `3.13` từ `python.org` (trên Windows nhớ tích chọn *"Add python.exe to PATH"*; trên Ubuntu/Debian dùng `sudo apt update && sudo apt install python3 python3-venv python3-pip`; hoặc dùng trình quản lý hiện đại tốc độ cao **`uv`**).
- **Cơ chế tìm lệnh qua biến môi trường `PATH`:** Khi bạn gõ `python` trong Terminal, Shell không quét toàn bộ ổ cứng; nó tách danh sách các thư mục lưu trong biến môi trường `PATH` từ trái sang phải, lấy tệp thực thi `python` đầu tiên mà nó bắt gặp!
- **Ba đường ống giao tiếp chuẩn của mọi tiến trình:**
  - `stdin` (luồng `0`): Nhận dữ liệu đầu vào.
  - `stdout` (luồng `1`): Xuất kết quả bình thường.
  - `stderr` (luồng `2`): Xuất thông báo lỗi / log chẩn đoán tách riêng để không làm bẩn kết quả dữ liệu trên `stdout`.
  - **Exit Code (Mã thoát):** Khi tiến trình kết thúc, nó trả về hệ điều hành một số nguyên: **`0` quy ước là Thành công**, khác `0` (`1`, `2`, `137` — bị OS giết do tràn RAM OOM!) là **Thất bại**. Công cụ tự động hóa CI/CD dựa hoàn toàn vào con số này để biết bài kiểm thử đạt hay trượt.

### 3.2. Cơ chế Cách ly Bên trong của Virtual Environment (`venv`)
Nhiều người tưởng tạo `python -m venv .venv` sẽ chép hàng trăm MB bộ cài Python cho mỗi dự án. Thực tế tinh gọn hơn nhiều:
1. Thư mục `.venv/` chỉ chứa một tệp cấu hình siêu nhẹ `pyvenv.cfg` (trỏ về bộ thông dịch Python gốc), một bản liên kết/shim thực thi nhỏ trong `.venv/bin/python` (Linux/macOS) hoặc `.venv\Scripts\python.exe` (Windows), và một thư mục trống `.venv/lib/.../site-packages/`.
2. Khi Python khởi động, nó tự động kiểm tra có tệp `pyvenv.cfg` ở thư mục cha hay không. Nếu có, nó đổi biến `sys.prefix` trỏ vào `.venv` và đặt `.venv/.../site-packages` làm nơi cài đặt/tìm kiếm thư viện bên thứ ba, **bỏ qua hoàn toàn** `site-packages` toàn cục!
3. Lệnh `source .venv/bin/activate` (Linux/macOS) hoặc `.venv\Scripts\Activate.ps1` (Windows PowerShell) thực chất chỉ **chèn đường dẫn `.venv/bin` lên ĐẦU biến môi trường `PATH`** của phiên Terminal hiện tại.

### 3.3. Bảng Lệnh Linux / CLI Thiết yếu trên Máy chủ Huấn luyện AI

| Nhóm tác vụ | Câu lệnh chuẩn trên Linux (và ghi chú tương đương) | Mục đích thực tế trong AI Engineering |
|---|---|---|
| **Điều hướng & Tệp** | `pwd`, `ls -lh`, `cd path`, `mkdir -p data/raw`, `cp -r`, `mv`, `rm` | Kiểm tra vị trí hiện tại, xem kích thước tệp dễ đọc (`-h`: MB/GB), tạo cây thư mục dữ liệu |
| **Xem nhanh dữ liệu lớn** | `head -n 5 train.jsonl`, `tail -n 20 -f train.log`, `wc -l train.jsonl` | Xem 5 dòng đầu của tệp JSONL 20 GB **mà không mở cả tệp gây treo máy**; theo dõi trực tiếp log huấn luyện (`-f`); đếm tổng số dòng |
| **Tìm kiếm văn bản** | `grep -rn "ERROR" logs/` | Quét đệ quy tìm dòng và số dòng chứa lỗi trong thư mục log |
| **Giám sát CPU, RAM, Đĩa** | `htop` / `top`, `free -h`, `df -h`, `du -sh checkpoints/*` | Kiểm tra RAM còn trống, ổ đĩa có bị đầy bởi checkpoint mô hình hay không |
| **Giám sát GPU NVIDIA** | `nvidia-smi` hoặc `watch -n 1 nvidia-smi` | Xem mức tiêu thụ **GPU VRAM (`MiB`)**, hiệu suất nhân tính toán (`GPU-Util %`), nhiệt độ và mã tiến trình `PID` đang chiếm GPU |
| **Giữ phiên chạy nền qua SSH** | `tmux new -s train` (`Ctrl+B` rồi `D` để tách; `tmux attach -t train` để vào lại) | Giữ quá trình huấn luyện kéo dài nhiều giờ **không bị chết** khi máy cá nhân của bạn rớt mạng Wi-Fi! |
| **Biến môi trường bí mật** | `export API_KEY="..."` (Linux) / `$env:API_KEY="..."` (PowerShell) | Truyền khóa cấu hình vào `os.environ` tại runtime thay vì viết cứng vào mã nguồn |

---

## 4. Quy trình Git An toàn & Thiết kế `.gitignore` cho Dự án AI

Trước khi thực hiện `git add` lần đầu tiên trong bất kỳ dự án AI nào, **bắt buộc** tạo tệp `.gitignore` ở gốc dự án để chặn 4 nhóm tệp không bao giờ được đưa lên kho mã nguồn:
1. **Bí mật & Khóa truy cập:** `.env`, `*.pem`, `*credentials*.json` (chỉ đưa tệp mẫu rỗng `.env.example` lên Git!).
2. **Môi trường ảo & Bộ đệm bytecode:** `.venv/`, `venv/`, `__pycache__/`, `*.pyc`, `.pytest_cache/`.
3. **Tệp trọng số mô hình & Dữ liệu thô nặng:** `*.pt`, `*.pth`, `*.bin`, `*.safetensors`, `*.onnx`, `data/raw/`, `outputs/` (trọng số và tập dữ liệu lớn được quản lý riêng trên Object Storage S3/GCS, Hugging Face Hub hoặc DVC).
4. **Rác hệ điều hành / IDE:** `.DS_Store`, `Thumbs.db`.

> **Cảnh báo bảo mật quan trọng:** Nếu bạn đã lỡ `git commit` và `git push` một khóa bí mật lên GitHub, việc xóa tệp đó rồi commit lần nữa **KHÔNG làm mất khóa** (vì khóa vẫn nằm nguyên trong lịch sử commit cũ!). Hành động bắt buộc số 1 là **đăng nhập vào trang nhà cung cấp để thu hồi/vô hiệu hóa (Revoke/Rotate) khóa đó ngay lập tức**.

---

## 5. Triển khai Thực hành: Kịch bản Tự Kiểm định Môi trường & An toàn Dự án

Đoạn mã Python chuẩn dưới đây giúp người học tự kiểm tra cấu hình thông dịch hiện tại, xác minh xem mình đã kích hoạt môi trường ảo hay chưa (`sys.prefix != sys.base_prefix`), và quét kiểm tra tính an toàn của `.gitignore` để chống rò rỉ bí mật:

```python
from __future__ import annotations
import os
from pathlib import Path
import sys


def check_virtualenv_and_runtime() -> dict[str, object]:
    """Kiểm tra phiên bản Python và xác định tiến trình có đang chạy trong môi trường ảo không."""
    # Khi chạy trong venv, sys.prefix trỏ vào .venv còn sys.base_prefix trỏ vào Python gốc
    in_virtualenv = sys.prefix != sys.base_prefix
    return {
        "python_version": f"{sys.version_info.major}.{sys.version_info.minor}.{sys.version_info.micro}",
        "executable": sys.executable,
        "in_virtualenv": in_virtualenv,
        "sys_path_top": sys.path[0] if sys.path else "",
    }


def audit_gitignore_content(gitignore_text: str) -> tuple[bool, list[str]]:
    """Kiểm tra nội dung .gitignore của dự án AI đã chặn đủ các nhóm rủi ro cốt lõi chưa."""
    required_patterns = (".env", ".venv", "__pycache__", "*.safetensors", "*.pt")
    active_lines = {
        line.strip().rstrip("/")
        for line in gitignore_text.splitlines()
        if line.strip() and not line.strip().startswith("#")
    }
    missing: list[str] = []
    for pat in required_patterns:
        normalized = pat.rstrip("/")
        if normalized not in active_lines and f"{normalized}/*" not in active_lines:
            missing.append(pat)
    return (len(missing) == 0), missing


def load_required_env_var(name: str, env_mapping: dict[str, str] | None = None) -> str:
    """Đọc biến môi trường an toàn (không hardcode secret trong code); báo lỗi rõ nếu thiếu."""
    source = os.environ if env_mapping is None else env_mapping
    val = source.get(name, "").strip()
    if not val:
        raise RuntimeError(
            f"Thiếu biến môi trường bắt buộc '{name}'. "
            f"Hãy sao chép '.env.example' thành '.env' và thiết lập giá trị trước khi chạy."
        )
    return val


if __name__ == "__main__":
    runtime_info = check_virtualenv_and_runtime()
    assert sys.version_info >= (3, 10)

    good_ignore = "# AI project\n.env\n.venv/\n__pycache__/\n*.safetensors\n*.pt\n"
    ok, missing = audit_gitignore_content(good_ignore)
    assert ok is True and missing == []

    bad_ignore = "__pycache__/\n"
    ok_bad, missing_bad = audit_gitignore_content(bad_ignore)
    assert ok_bad is False and ".env" in missing_bad

    assert load_required_env_var("MODEL_NAME", {"MODEL_NAME": "qwen2.5-7b"}) == "qwen2.5-7b"
    print("Runtime audit:", runtime_info)
```

---

## 6. Các lỗi thường gặp (Common Mistakes)

| Tình huống lỗi | Nguyên nhân gốc rễ | Giải pháp chuẩn |
|---|---|---|
| Cài gói bằng `pip install X` xong nhưng chạy `python main.py` vẫn báo `ModuleNotFoundError: No module named 'X'` | Lệnh `pip` trên `PATH` thuộc về một bản Python khác với lệnh `python` bạn đang gọi | Luôn kích hoạt `.venv` trước và gọi **`python -m pip install X`** để ép `pip` cài đúng vào trình thông dịch `python` đó |
| Mở tệp dữ liệu 15 GB bằng `cat corpus.jsonl` hoặc trình soạn thảo văn bản làm đơ cả máy | Tải toàn bộ 15 GB lên bộ đệm hiển thị cùng lúc | Dùng `head -n 10 corpus.jsonl` hoặc `less corpus.jsonl` để chỉ đọc từng trang nhỏ |
| Quên khóa phiên bản thư viện khiến 3 tháng sau đồng nghiệp kéo code về không chạy được | Chỉ ghi tên gói trống không có phiên bản cố định | Khóa phiên bản rõ ràng trong `pyproject.toml` + `uv.lock` (hoặc `requirements.txt` đã ghim phiên bản kiểm chứng) |

---

## 7. Bài tập thực hành & Tài liệu tham khảo

- Làm bài tập Bài `0.6` tại [exercises/module-00-exercises.md](../exercises/module-00-exercises.md) và đối chiếu [solutions/module-00-solutions.md](../solutions/module-00-solutions.md).
- Nguồn chính thức tại [references.md](../references.md) (*Python `venv` Official Docs*, *Pro Git Book — Official Git Documentation*).

---
⬅️ [Bài 02 – Tư duy Giải thuật & Độ phức tạp Big-O](02-algorithmic-thinking-and-big-o-from-scratch.md) · ➡️ [Bài 04 – Đọc Traceback, Gỡ lỗi, Kiểm thử & Cấu trúc Dự án](04-debugging-reading-tracebacks-testing-and-project-structure.md)
