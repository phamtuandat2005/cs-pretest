# Bài tập Thực hành — Module 12: AI Research & Responsible AI

⬅️ [Mục lục Module 12](../README.md) · ✅ [Lời giải Chi tiết (`solutions/`)](../solutions/module-12-solutions.md)

---

## Phần A — Starter Code (Kèm Automated Tests)

```python
from __future__ import annotations
import math
import numpy as np


# ==================== STARTER CODE (HỌC VIÊN HOÀN THIỆN) ====================
def equal_opportunity_gap(y_true: np.ndarray, y_pred: np.ndarray, group_attr: np.ndarray) -> float:
    """Tính chênh lệch True Positive Rate (Recall) giữa nhóm 0 và nhóm 1:
    |P(y_pred=1 | y_true=1, g=0) - P(y_pred=1 | y_true=1, g=1)|.
    """
    raise NotImplementedError("Hãy tự cài đặt equal_opportunity_gap")


# ==================== AUTOMATED TESTS (KHÔNG CHỈNH SỬA) ====================
def run_automated_tests() -> None:
    y_true = np.array([1, 1, 1, 1, 0, 1, 1, 1, 1, 0])
    y_pred = np.array([1, 1, 1, 0, 0, 1, 0, 0, 0, 1])  # Nhóm 0 TPR=3/4=0.75; Nhóm 1 TPR=1/4=0.25!
    groups = np.array([0, 0, 0, 0, 0, 1, 1, 1, 1, 1])
    assert math.isclose(equal_opportunity_gap(y_true, y_pred, groups), 0.5, rel_tol=1e-12)
    print("ALL MODULE 12 AUTOMATED TESTS PASSED!")
```

## Phần B — Câu hỏi Phản biện Nghiên cứu
1. Một bài báo giới thiệu mô hình LLM mới đạt `MMLU = 72.1%` vượt baseline `71.6%` (`+0.5%`), nhưng không báo cáo `standard deviation` qua nhiều seed, không kiểm tra rò rỉ dữ liệu benchmark và dùng prompt tối ưu riêng cho mô hình mới. Hãy chỉ ra **3 lỗi phương pháp luận** làm kết luận này thiếu tin cậy.
