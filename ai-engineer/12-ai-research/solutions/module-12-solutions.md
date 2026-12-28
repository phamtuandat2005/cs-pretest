# Lời giải Chi tiết — Module 12: AI Research & Responsible AI

⬅️ [Quay lại Đề bài Tập (`exercises/`)](../exercises/module-12-exercises.md) · 🏠 [Mục lục Module 12](../README.md)

---

## Phần A — Reference Solution (Đã chạy kiểm chứng `RC=0`)

```python
from __future__ import annotations
import math
import numpy as np


def equal_opportunity_gap(y_true: np.ndarray, y_pred: np.ndarray, group_attr: np.ndarray) -> float:
    pos_g0 = y_pred[(y_true == 1) & (group_attr == 0)]
    pos_g1 = y_pred[(y_true == 1) & (group_attr == 1)]
    if len(pos_g0) == 0 or len(pos_g1) == 0:
        raise ValueError("Mỗi nhóm phải có ít nhất 1 mẫu dương thật")
    return abs(float(np.mean(pos_g0 == 1)) - float(np.mean(pos_g1 == 1)))


def run_automated_tests() -> None:
    y_true = np.array([1, 1, 1, 1, 0, 1, 1, 1, 1, 0])
    y_pred = np.array([1, 1, 1, 0, 0, 1, 0, 0, 0, 1])
    groups = np.array([0, 0, 0, 0, 0, 1, 1, 1, 1, 1])
    assert math.isclose(equal_opportunity_gap(y_true, y_pred, groups), 0.5, rel_tol=1e-12)
    print("ALL MODULE 12 AUTOMATED TESTS PASSED!")


if __name__ == "__main__":
    run_automated_tests()
```

## Phần B — Đáp án Phản biện Nghiên cứu
1. **(a) Thiếu kiểm định ý nghĩa thống kê:** Trên `1.000` câu hỏi, độ lệch chuẩn nhị thức đã là $\sqrt{0.72 \times 0.28 / 1000} \approx \mathbf{1.4\%}$ — chênh lệch `+0.5%` hoàn toàn nằm lọt trong nhiễu ngẫu nhiên! **(b) So sánh thiếu công bằng (*Unfair Prompt/Tuning Budget*):** Chỉ tinh chỉnh prompt cho mô hình mới. **(c) Thiếu kiểm tra nhiễm bẩn dữ liệu (*Data Contamination*):** Không chứng minh câu hỏi MMLU chưa lọt vào tập tiền huấn luyện!
