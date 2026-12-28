# Bài 02. AI Safety, Quyền riêng tư (`PII Redaction`), Fairness & Responsible AI

> **Một câu tóm tắt cốt lõi:** Độ chính xác cao không miễn trừ trách nhiệm pháp lý hay đạo đức — một hệ thống AI đưa vào thực tế phải **bảo vệ dữ liệu cá nhân (`PII`) trước khi rời khỏi biên hệ thống**, **định lượng độ công bằng giữa các nhóm nhân khẩu học (*Fairness*)**, và có **tài liệu minh bạch giới hạn (*Model Card*)**.

- **Mục tiêu học tập (Learning Objectives):**
  - Hiểu và tự cài đặt **Bộ ẩn danh PII cơ bản (*Regex Redaction Gate*)** cho email, số điện thoại, định danh trước khi gửi log/prompt sang mô hình LLM bên thứ ba.
  - Tính được thước đo công bằng **`Demographic Parity Difference`** ($\lvert P(\hat{Y}=1 \mid A=0) - P(\hat{Y}=1 \mid A=1) \rvert$) và hiểu vì sao các định nghĩa công bằng đôi khi xung đột toán học với nhau.
  - Nắm rõ 4 nguyên tắc **Data Governance** cho AI: quyền đồng ý sử dụng dữ liệu, xóa dữ liệu theo yêu cầu (*Right to be Forgotten* — lợi thế của RAG so với Fine-tuning!), phát hiện nhiễm dữ liệu benchmark (*Data Contamination*) và minh bạch giới hạn.
- **Thời lượng tự học ước tính:** ~55 phút.

---

## 1. Triển khai Từ Đầu: `PII Redactor` & `Fairness Gap Checker`

```python
from __future__ import annotations
import math
import re
import numpy as np


EMAIL_RE = re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b")
PHONE_VN_RE = re.compile(r"(?<!\d)(?:\+84|0)[35789]\d{8}(?!\d)")
CCCD_12_RE = re.compile(r"(?<!\d)\d{12}(?!\d)")


def redact_pii_before_llm(text: str) -> str:
    """Lớp ẩn danh PII tối thiểu trước khi ghi log hoặc gửi sang API LLM (demo học thuật; thực tế cần thêm NER)."""
    cleaned = EMAIL_RE.sub("[REDACTED_EMAIL]", text)
    cleaned = PHONE_VN_RE.sub("[REDACTED_PHONE]", cleaned)
    cleaned = CCCD_12_RE.sub("[REDACTED_ID]", cleaned)
    return cleaned


def demographic_parity_gap(y_pred: np.ndarray, group_attr: np.ndarray) -> float:
    """Tính chênh lệch tỷ lệ dự đoán dương |P(y_hat=1 | g=0) - P(y_hat=1 | g=1)| (lý tưởng gần 0)."""
    g0 = y_pred[group_attr == 0]
    g1 = y_pred[group_attr == 1]
    if len(g0) == 0 or len(g1) == 0:
        raise ValueError("Mỗi nhóm phải có ít nhất 1 mẫu")
    return abs(float(np.mean(g0 == 1)) - float(np.mean(g1 == 1)))


if __name__ == "__main__":
    raw = "Khach hang email an.nguyen@example.com, SDT 0912345678, CCCD 001205012345 hoi vay von."
    safe = redact_pii_before_llm(raw)
    assert "an.nguyen@example.com" not in safe and "0912345678" not in safe and "001205012345" not in safe
    assert "[REDACTED_EMAIL]" in safe and "[REDACTED_PHONE]" in safe and "[REDACTED_ID]" in safe

    # Kiểm chứng chênh lệch công bằng: nhóm 0 duyệt 80%, nhóm 1 duyệt 40% -> gap = 0.40!
    preds = np.array([1, 1, 1, 1, 0, 1, 1, 0, 0, 0])
    groups = np.array([0, 0, 0, 0, 0, 1, 1, 1, 1, 1])
    gap = demographic_parity_gap(preds, groups)
    assert math.isclose(gap, 0.4, rel_tol=1e-12)
    print("Lesson 02 PII Redaction & Fairness Gap verified! Safe:", safe, "| Gap=", gap)
```

- **Gợi ý quan trọng về Quản trị dữ liệu:** Khi một khách hàng yêu cầu *"Xóa vĩnh viễn dữ liệu của tôi"*, với hệ thống **RAG** bạn chỉ cần `DELETE FROM doc_chunks WHERE user_id = ...` hoàn tất trong `10 ms`; ngược lại nếu dữ liệu đó đã bị huấn luyện (**Fine-Tune**) thẳng vào trọng số LLM, việc tẩy xóa sạch là cực kỳ tốn kém (*Machine Unlearning*)!

---
⬅️ [Bài 01 – Đọc Paper & Statistical Significance](01-reading-papers-ablation-and-reproducibility.md) · 📝 [Làm Bài tập Module 12](../exercises/module-12-exercises.md)
