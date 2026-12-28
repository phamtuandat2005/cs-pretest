# Bài tập Thực hành — Module 04: Nền tảng Học Sâu (Deep Learning Foundations)

> **Hướng dẫn làm bài:** Bao gồm **(Phần A)** Tính tay tham số, đạo hàm ma trận, khởi tạo trọng số & ngân sách bộ nhớ VRAM Optimizer; **(Phần B)** Chẩn đoán lỗi huấn luyện & Tự lập trình trên khung **Starter Code có Automated Tests**; và **(Phần C)** Trắc nghiệm phân tích phương án nhiễu & Câu hỏi phỏng vấn.

⬅️ [Mục lục Module 04](../README.md) · ✅ [Lời giải Chi tiết (`solutions/`)](../solutions/module-04-solutions.md) · 📚 [Tài liệu tham khảo](../references.md)

---

## Phần A — Tính tay Tham số, Đạo hàm Ma trận & Bộ nhớ Huấn luyện

- **Bài 4.1 (Đếm Tham số & Bộ nhớ Tĩnh/Trạng thái MLP — Bài 01 & 04):**
  Một mạng MLP phân loại ảnh xám $28 \times 28$ (`784` pixel) gồm cấu trúc: `Linear(784, 512) -> LayerNorm(512) -> GELU -> Linear(512, 256) -> GELU -> Linear(256, 10)` *(chú ý `LayerNorm(d)` có `d` tham số tỉ lệ $\gamma$ và `d` tham số dịch $\beta$)*.
  1. Tính chính xác tổng số tham số học được của từng tầng và toàn mạng.
  2. Nếu huấn luyện ở `float32` (`4 B/số`) bằng **AdamW** (lưu `params + grads + m + v`), riêng 4 vùng bộ nhớ này chiếm bao nhiêu **MiB** (`2^20 B`)?

- **Bài 4.2 (Đạo hàm `SiLU` & `Label Smoothing` — Bài 02):**
  1. Chứng minh đạo hàm của $\text{SiLU}(z) = z \cdot \sigma(z)$ là $\sigma(z) + z\sigma(z)(1 - \sigma(z))$ và tính giá trị chính xác tại $z = 0$.
  2. Với bài toán $C = 5$ lớp, nhãn thật là lớp `2` và hệ số làm trơn $\epsilon = 0.15$, viết vector nhãn mục tiêu $\tilde{\mathbf{y}}$ sau khi áp `Label Smoothing`.

- **Bài 4.3 (Tính tay Backprop Dạng Ma trận — Bài 03):**
  Cho lô $B = 2$: $X = \begin{bmatrix} 2 & -1 \\ 0 & 3 \end{bmatrix}$, $W = \begin{bmatrix} 1 & 2 \\ -1 & 0 \end{bmatrix}$, $\mathbf{b} = [0, 0]^\top$, $Y = XW + \mathbf{b}$, $H = \text{ReLU}(Y)$, và đạo hàm thượng nguồn từ tầng trên $G_H = \begin{bmatrix} 1 & -2 \\ 3 & 4 \end{bmatrix}$. Tính tay đầy đủ $Y, H, G_Y, \frac{\partial \mathcal{L}}{\partial W}, \frac{\partial \mathcal{L}}{\partial \mathbf{b}}$ và $\frac{\partial \mathcal{L}}{\partial X}$.

- **Bài 4.4 (Khởi tạo He vs Xavier & Bước đầu AdamW — Bài 04 & 05):**
  1. Một tầng ẩn `Linear(1024, 256)` dùng hàm kích hoạt **`ReLU`**: hãy tính độ lệch chuẩn khởi tạo $\sigma_W$ theo **He/Kaiming** và so sánh với **Xavier/Glorot**.
  2. Tại bước $t = 1$ của AdamW ($\beta_1 = 0.9, \beta_2 = 0.999, \eta = 0.01, \lambda = 0.1, \epsilon = 0$ để nhẩm tay), một trọng số 2D $w_0 = 5.0$ nhận gradient $g_1 = -4.0$. Tính giá trị $w_1$ sau đúng 1 bước cập nhật (có bias correction và decoupled weight decay).

---

## Phần B — Săn Lỗi Huấn luyện & Lập trình từ Starter Code (Kèm Automated Tests)

### Bài 4.5 — Chẩn đoán 2 Lỗi Kinh điển trong Vòng lặp Deep Learning

1. Sau khi chuyển một mạng `CNN + BatchNorm + Dropout(0.5)` sang môi trường phục vụ (*inference*), kỹ sư quên gọi `model.eval()` và chỉ truyền `1` ảnh mỗi request (`batch_size = 1`). Giải thích **2 thảm họa xảy ra cùng lúc** khiến kết quả dự đoán nhảy loạn xạ!
2. Một kỹ sư thấy `loss` giảm đều từ `2.3` về `0.001` khi chạy trên `1` mini-batch nhỏ gồm 8 mẫu (*overfit sanity check*), nhưng khi chạy trên toàn tập 50.000 mẫu, `loss` ở Epoch 10 vẫn cao ngất và `grad` các lớp đầu rất nhỏ (`~1e-7`). Bạn nghi ngờ kiến trúc dùng sai hàm kích hoạt hoặc thiếu kết nối nào?

### Bài 4.6 — Lập trình từ Starter Code (Kèm Bộ Kiểm thử Tự động)

Hoàn thiện 4 hàm trong phần `STARTER CODE` (không sửa `run_automated_tests`) và chạy kiểm chứng:

```python
from __future__ import annotations
import math
import numpy as np


# ==================== STARTER CODE (HỌC VIÊN HOÀN THIỆN) ====================
def linear_backward_scratch(
    x: np.ndarray, W: np.ndarray, grad_out: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Trả về (grad_x, grad_W, grad_b) cho lớp Y = X @ W + b.

    - x: (B, D_in), W: (D_in, D_out), grad_out: (B, D_out)
    """
    raise NotImplementedError("Hãy tự cài đặt hàm linear_backward_scratch")


def layer_norm_forward(
    x: np.ndarray, gamma: np.ndarray, beta: np.ndarray, eps: float = 1e-5
) -> np.ndarray:
    """Tính LayerNorm trên trục cuối D: y = ((x - mean) / sqrt(var + eps)) * gamma + beta (var dùng ddof=0)."""
    raise NotImplementedError("Hãy tự cài đặt hàm layer_norm_forward")


def bce_with_logits_stable(logits: np.ndarray, targets: np.ndarray) -> float:
    """Tính trung bình Binary Cross-Entropy ổn định số học trực tiếp từ logits (không dùng sigmoid rời rạc)."""
    raise NotImplementedError("Hãy tự cài đặt hàm bce_with_logits_stable")


def estimate_adamw_training_bytes_mib(num_params: int, bytes_per_param: int = 4) -> float:
    """Tính dung lượng MiB (chia 2^20) cho 4 buffer cùng dtype: (params + grads + m + v)."""
    raise NotImplementedError("Hãy tự cài đặt hàm estimate_adamw_training_bytes_mib")


# ==================== AUTOMATED TESTS (KHÔNG CHỈNH SỬA) ====================
def run_automated_tests() -> None:
    # 1. Test linear_backward_scratch (khớp Bài 4.3!)
    X = np.array([[2.0, -1.0], [0.0, 3.0]])
    W = np.array([[1.0, 2.0], [-1.0, 0.0]])
    G_Y = np.array([[1.0, 0.0], [3.0, 4.0]])  # Sau ReLU trên Y = [[3, 4], [-3, 0]] -> mask [[1,1],[0,0]]!
    G_Y_masked = G_Y * ((X @ W) > 0.0)
    dX, dW, db = linear_backward_scratch(X, W, G_Y_masked)
    assert np.allclose(dW, [[2.0, 0.0], [-1.0, 0.0]])
    assert np.allclose(db, [1.0, 0.0])
    assert np.allclose(dX, [[1.0, -1.0], [0.0, 0.0]])

    # 2. Test layer_norm_forward: mỗi hàng sau chuẩn hóa (gamma=1, beta=0) có mean=0 và var=1!
    x_ln = np.array([[1.0, 2.0, 3.0, 4.0], [10.0, 10.0, 20.0, 20.0]])
    y_ln = layer_norm_forward(x_ln, np.ones(4), np.zeros(4), eps=1e-12)
    assert np.allclose(np.mean(y_ln, axis=-1), [0.0, 0.0], atol=1e-12)
    assert np.allclose(np.var(y_ln, axis=-1, ddof=0), [1.0, 1.0], atol=1e-9)

    # 3. Test BCE ổn định ở logits ±1000
    assert abs(bce_with_logits_stable(np.array([1000.0, -1000.0]), np.array([1.0, 0.0]))) < 1e-12
    assert math.isclose(bce_with_logits_stable(np.array([0.0]), np.array([1.0])), math.log(2.0), rel_tol=1e-12)

    # 4. Test bộ nhớ AdamW cho đúng 2^20 tham số float32 -> 4 * 2^20 * 4 B = 16 MiB!
    assert math.isclose(estimate_adamw_training_bytes_mib(2 ** 20, bytes_per_param=4), 16.0, rel_tol=1e-12)
    print("ALL MODULE 04 AUTOMATED TESTS PASSED!")
```

---

## Phần C — Trắc nghiệm Phân tích & Câu hỏi Phỏng vấn AI Engineer

**Câu 1:** Vì sao mạng sâu `Transformer / LLM` chọn **`LayerNorm / RMSNorm`** thay vì **`BatchNorm`**?
- **A.** `BatchNorm` không có tham số học được $\gamma$.
- **B.** `BatchNorm` tính thống kê dọc theo trục batch nên rất nhạy với `batch_size` nhỏ và chuỗi token có độ dài biến thiên (nhiều token đệm `<pad>`), trong khi `LayerNorm/RMSNorm` chuẩn hóa độc lập từng token trên chiều đặc trưng `D` nên nhất quán giữa `train` và `eval` (kể cả khi `B = 1` lúc sinh văn bản!).
- **C.** `LayerNorm` luôn đảm bảo đầu ra nằm trong đoạn `[0, 1]`.
- **D.** `BatchNorm` không thể lan truyền ngược qua phép nhân ma trận.

**Câu 2:** Nếu bạn quên hiệu chỉnh độ chệch (*Bias Correction*) trong **Adam** khi khởi tạo $m_0 = 0, v_0 = 0$ với $\beta_2 = 0.999$, hiện tượng gì xảy ra ở bước $t = 1$?
- **A.** $v_1$ bị chệch thấp hơn giá trị thực đúng 1.000 lần, làm bước cập nhật hiệu dụng đầu tiên bị phóng đại quá mức.
- **B.** Trọng số đứng yên không đổi bằng đúng `0`.
- **C.** Adam biến thành Newton–Raphson bậc hai.
- **D.** Tốc độ học tự động giảm về `0` sau đúng 1 bước.

**Câu 3:** Trong **Inverted Dropout** với tỷ lệ tắt $p = 0.4$ (giữ lại $60\%$ nơ-ron), lúc `train()` các phần tử được giữ lại phải nhân với hệ số nào để lúc `eval()` không cần nhân thêm bất kỳ hằng số nào?
- **A.** $0.4$
- **B.** $0.6$
- **C.** $\dfrac{1}{0.6} \approx 1.6667$
- **D.** $\dfrac{1}{0.4} = 2.5$

### Câu hỏi Phỏng vấn AI Engineer ("Tại sao?")
1. Giải thích vì sao **AdamW** thường tổng quát hóa tốt hơn **Adam + $L_2$ Regularization** trên các kiến trúc Transformer và Vision Transformer hiện đại.
2. Nếu bạn có một card GPU `24 GiB VRAM`, vì sao **không thể huấn luyện Full Fine-Tuning bằng AdamW FP32** cho một mô hình LLM `7 tỷ` tham số ngay cả khi `batch_size = 1`? Hãy chứng minh bằng con số dung lượng bộ nhớ cụ thể.
