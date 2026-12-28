# Bài 01. Biểu diễn Văn bản, `TF-IDF`, `N-gram` & BPE Tokenization từ Đầu

> **Một câu tóm tắt cốt lõi:** Mọi mô hình ngôn ngữ (từ bộ lọc spam cổ điển tới GPT/Claude/LLaMA) đều không bao giờ "đọc chữ cái" trực tiếp — bước đầu tiên bắt buộc là **Tokenization** chuyển văn bản thô thành dãy số nguyên (**Token IDs**), và thuật toán **Subword (`BPE`)** đạt điểm ngọt hoàn hảo giữa kích thước từ vựng gọn gàng và khả năng biểu diễn mọi từ mới chưa từng gặp!

- **Mục tiêu học tập (Learning Objectives):**
  - So sánh 3 cấp độ tách token: **Word-level** (gặp bùng nổ `<unk>`), **Character-level** (chuỗi quá dài $O(T^2)$), và **Subword-level (`BPE` / `WordPiece` / `Unigram`)**.
  - Tự cài đặt từ đầu thuật toán huấn luyện và mã hóa/giải mã **Byte-Pair Encoding (`BPE`)** bằng Python chuẩn.
  - Hiểu mô hình xác suất **N-gram LM**, công thức **Perplexity** $\operatorname{PPL} = \exp\left(-\frac{1}{N}\sum \ln P(w_t \mid w_{<t})\right)$ và bài toán **Named Entity Recognition (gán nhãn `BIO`)** / **TF-IDF**.
- **Kiến thức tiên quyết (Prerequisites):** [Module 01 – Chương 00b (Dict & Unicode)](../../01-python-for-ai/chapters/00b-core-containers-mutability-files-and-modules.md), [Module 02 – Bài 05 (Cross-Entropy)](../../02-mathematics-for-ml/lessons/05-probability-statistics-and-bayes-for-ai.md).
- **Thời lượng tự học ước tính:** ~75 phút.

---

## 1. So sánh 3 Chiến lược Tokenization & Cơ chế `BPE`

| Cấp độ Token | Kích thước Từ vựng `V` | Độ dài chuỗi `T` | Điểm yếu chí tử |
|---|---|---|---|
| **Theo từ (*Word-level*)** | Rất lớn (`500K+`) | Ngắn | Gặp từ mới/lỗi chính tả/từ ghép tiếng Anh (`unbelievable`) bị biến thành `<unk>` mất hết nghĩa! |
| **Theo ký tự (*Char-level*)** | Rất nhỏ (`~100–256`) | **Rất dài (gấp 4–6×)** | Attention $O(T^2)$ phình chi phí gấp **16–36 lần**! Mô hình vất vả học lại chính tả. |
| **Theo mảnh từ (*Subword: BPE*)** | Vừa vặn (`32K–128K`) | Gọn gàng | Chuẩn của **GPT, LLaMA, Qwen, DeepSeek**: từ quen giữ nguyên 1 token, từ hiếm tách thành các mảnh có nghĩa (`"un" + "believ" + "able"`), **tỷ lệ `<unk>` = `0%`** khi dùng mức byte (**Byte-level BPE**)! |

- **Thuật toán huấn luyện `BPE`:** Bắt đầu từ các ký tự/byte riêng lẻ. Ở mỗi bước lặp: (1) đếm tần suất mọi cặp token kề nhau `(a, b)`, (2) tìm cặp `(a*, b*)` xuất hiện nhiều nhất, (3) **gộp** mọi lần xuất hiện `(a*, b*)` thành 1 token mới `a*b*` và ghi quy tắc gộp vào danh sách `merges`. Lúc `encode` văn bản mới, **áp dụng lại đúng thứ tự `merges` đã học**!
- **Thước đo chất lượng Mô hình Ngôn ngữ — `Perplexity` (`PPL`):** $\operatorname{PPL} = \exp(\text{Cross-Entropy Loss})$. Trực giác: `PPL = 12` nghĩa là tại mỗi vị trí tiếp theo, độ bối rối của mô hình tương đương phải đoán mù giữa `12` ứng viên đồng xác suất!

---

## 2. Triển khai Từ Đầu: `TinyBPETokenizer` (Train / Encode / Decode)

```python
from __future__ import annotations
from collections import Counter


class TinyBPETokenizer:
    """Bộ tách mảnh từ Byte-Pair Encoding (BPE) tự cài từ đầu bằng Python chuẩn (học thuật)."""

    def __init__(self) -> None:
        self.merges: list[tuple[str, str]] = []
        self.vocab: dict[str, int] = {}
        self.id_to_token: dict[int, str] = {}

    def train(self, texts: list[str], num_merges: int = 12) -> None:
        # Tách mỗi từ thành danh sách ký tự kèm ký hiệu kết từ '_'
        word_freqs: Counter[tuple[str, ...]] = Counter()
        for line in texts:
            for word in line.strip().split():
                word_freqs[tuple(list(word) + ["_"])] += 1

        symbols: set[str] = {ch for w in word_freqs for ch in w}
        self.merges = []

        for _ in range(num_merges):
            pair_counts: Counter[tuple[str, str]] = Counter()
            for word_syms, freq in word_freqs.items():
                for i in range(len(word_syms) - 1):
                    pair_counts[(word_syms[i], word_syms[i + 1])] += freq
            if not pair_counts:
                break
            best_pair, best_freq = pair_counts.most_common(1)[0]
            if best_freq < 2:
                break
            merged_sym = best_pair[0] + best_pair[1]
            self.merges.append(best_pair)
            symbols.add(merged_sym)

            # Thay thế mọi cặp best_pair kề nhau trong từ điển
            new_freqs: Counter[tuple[str, ...]] = Counter()
            for word_syms, freq in word_freqs.items():
                new_word: list[str] = []
                i = 0
                while i < len(word_syms):
                    if i < len(word_syms) - 1 and (word_syms[i], word_syms[i + 1]) == best_pair:
                        new_word.append(merged_sym)
                        i += 2
                    else:
                        new_word.append(word_syms[i])
                        i += 1
                new_freqs[tuple(new_word)] += freq
            word_freqs = new_freqs

        sorted_syms = sorted(symbols)
        self.vocab = {tok: idx for idx, tok in enumerate(sorted_syms)}
        self.id_to_token = {idx: tok for tok, idx in self.vocab.items()}

    def encode(self, text: str) -> list[int]:
        ids: list[int] = []
        for word in text.strip().split():
            syms = list(word) + ["_"]
            for a, b in self.merges:
                merged = a + b
                new_syms: list[str] = []
                i = 0
                while i < len(syms):
                    if i < len(syms) - 1 and syms[i] == a and syms[i + 1] == b:
                        new_syms.append(merged)
                        i += 2
                    else:
                        new_syms.append(syms[i])
                        i += 1
                syms = new_syms
            for s in syms:
                ids.append(self.vocab[s])
        return ids

    def decode(self, token_ids: list[int]) -> str:
        raw = "".join(self.id_to_token[i] for i in token_ids)
        return raw.replace("_", " ").strip()


if __name__ == "__main__":
    corpus = ["low lower lowest", "low low newer newer wider", "lower lowest"]
    tok = TinyBPETokenizer()
    tok.train(corpus, num_merges=10)
    encoded = tok.encode("low lower")
    decoded = tok.decode(encoded)
    assert decoded == "low lower"
    # Sau khi gộp, độ dài chuỗi token của "lower" phải ngắn hơn số ký tự gốc (6 ký tự kèm '_')!
    assert len(tok.encode("lower")) < 6
    print("Lesson 01 BPE Tokenizer verified! Merges[:4]=", tok.merges[:4], "| 'lower' len=", len(tok.encode("lower")))
```

- **Lưu ý thực tế với tiếng Việt & con số:** Nếu tokenizer có ít dữ liệu tiếng Việt lúc huấn luyện, một từ tiếng Việt có dấu bị cắt vụn thành **2–3× nhiều token** hơn tiếng Anh tương đương (gây tốn tiền API và cạn cửa sổ ngữ cảnh nhanh hơn!).

---
⬅️ [Mục lục Module 07](../README.md) · ➡️ [Bài 02 – Word Embeddings & Word2Vec (Skip-Gram + Negative Sampling)](02-word-embeddings-and-word2vec-skipgram-from-scratch.md)
