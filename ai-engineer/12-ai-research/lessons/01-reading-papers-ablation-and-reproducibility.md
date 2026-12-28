# Bài 01. Đọc Phản biện Paper (3-Pass Method), Ablation Study & Kiểm định Ý nghĩa Thống kê

> **Một câu tóm tắt cốt lõi:** Đừng bao giờ tin mù quáng vào một bảng kết quả tăng `+0.5%` trên 1 lần chạy duy nhất! **Ablation Study** trả lời *"đóng góp thật sự đến từ thành phần nào?"*, còn **Paired Bootstrap Confidence Interval** trả lời *"cải tiến đó có ý nghĩa thống kê thật hay chỉ do hên xui trên tập test nhỏ?"*

- **Mục tiêu học tập (Learning Objectives):**
  - Áp dụng **Phương pháp 3 Lượt Đọc Paper (*Three-Pass Method* — Keshav, 2007)** để lọc nhanh giá trị cốt lõi và phát hiện giả định yếu của bài báo AI.
  - Thiết kế **Ablation Study** cô lập từng thành phần một (*one-change-at-a-time*) cùng kiểm soát công bằng **ngân sách FLOPs / token / tuning**.
  - Tự cài đặt kiểm định **Paired Bootstrap Test** (ko giả định phân phối Chuẩn!) từ đầu bằng NumPy cho 2 mô hình A và B cùng chạy trên tập Test.
- **Thời lượng tự học ước tính:** ~65 phút.

---

## 1. Quy trình 3 Lượt Đọc Paper & 5 Câu hỏi Phản biện Bắt buộc

1. **Lượt 1 (5–10 phút — Quét toàn cảnh):** Đọc Title, Abstract, Introduction, sơ đồ kiến trúc, kết luận và bảng kết quả chính. *Hỏi:* Bài toán là gì? Điểm mới thật sự là gì?
2. **Lượt 2 (30–45 phút — Nắm cốt lõi):** Đọc kỹ phương pháp, công thức chính, dữ liệu và Ablation Table (bỏ qua phần chứng minh phụ lục dài dòng). *Hỏi:* So sánh với baseline có cùng số tham số/dữ liệu/tuning không?
3. **Lượt 3 (1–2 giờ — Tái tạo tư duy):** Tưởng tượng bạn phải **tự cài lại từ đầu** bài báo đó: ghi ra mọi chi tiết bị tác giả bỏ sót (như learning rate, seed, data cleaning, benchmark contamination).

---

## 2. Triển khai Từ Đầu: Kiểm định Thống kê `Paired Bootstrap Test`

```python
from __future__ import annotations
import numpy as np


def paired_bootstrap_delta_ci(
    scores_a: np.ndarray,
    scores_b: np.ndarray,
    num_resamples: int = 2000,
    alpha: float = 0.05,
    seed: int = 42,
) -> dict[str, float | bool]:
    """Kiểm định Bootstrap ghép cặp cho hiệu năng trung bình Delta = mean(B) - mean(A) (B tốt hơn A nếu > 0)."""
    a = np.asarray(scores_a, dtype=np.float64)
    b = np.asarray(scores_b, dtype=np.float64)
    assert a.shape == b.shape and len(a) > 0
    diffs = b - a
    observed = float(np.mean(diffs))

    rng = np.random.default_rng(seed)
    n = len(diffs)
    boot_means = np.empty(num_resamples, dtype=np.float64)
    for i in range(num_resamples):
        idx = rng.integers(0, n, size=n)
        boot_means[i] = float(np.mean(diffs[idx]))

    ci_low = float(np.quantile(boot_means, alpha / 2.0))
    ci_high = float(np.quantile(boot_means, 1.0 - alpha / 2.0))
    # Một phía: xác suất B không thắng A (boot_mean <= 0)
    p_one_sided = float(np.mean(boot_means <= 0.0))
    return {
        "observed_delta": round(observed, 4),
        "ci_low": round(ci_low, 4),
        "ci_high": round(ci_high, 4),
        "p_value_one_sided": round(p_one_sided, 4),
        "is_stat_significant_95": bool(ci_low > 0.0),
    }


if __name__ == "__main__":
    # Kịch bản 1: B hơn A tới +0.02 nhưng trên tập Test nhỏ 30 mẫu nhiễu mạnh -> KHÔNG có ý nghĩa thống kê!
    rng = np.random.default_rng(1)
    a_noisy = rng.integers(0, 2, size=30).astype(np.float64)
    b_noisy = a_noisy.copy(); b_noisy[0] = 1.0 - b_noisy[0]  # Chỉ khác đúng 1 câu!
    res_noise = paired_bootstrap_delta_ci(a_noisy, b_noisy)
    assert res_noise["is_stat_significant_95"] is False

    # Kịch bản 2: B thực sự thắng A ổn định trên 200 câu Test -> CÓ ý nghĩa thống kê 95%!
    a_real = np.zeros(200); a_real[:120] = 1.0
    b_real = a_real.copy(); b_real[120:145] = 1.0  # B sửa đúng thêm 25 câu, không làm hỏng câu nào!
    res_real = paired_bootstrap_delta_ci(a_real, b_real)
    assert res_real["is_stat_significant_95"] is True and res_real["p_value_one_sided"] < 0.01
    print("Lesson 01 Paired Bootstrap verified!\n  Noisy:", res_noise, "\n  Real:", res_real)
```

---
⬅️ [Mục lục Module 12](../README.md) · ➡️ [Bài 02 – AI Safety, Privacy & Responsible AI](02-ai-safety-privacy-and-responsible-ai.md)
