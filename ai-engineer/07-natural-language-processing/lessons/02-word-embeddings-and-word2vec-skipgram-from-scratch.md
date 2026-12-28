# Bài 02. Word Embeddings & Word2Vec (Skip-Gram + Negative Sampling) từ Đầu

> **Một câu tóm tắt cốt lõi:** Biểu diễn **One-Hot** coi hai từ `"chó"` và `"cún"` vuông góc xa lạ y hệt `"chó"` và `"máy_bay"`; **Word2Vec** học ra các vector đặc (*dense embeddings*) dựa trên giả thuyết phân bố (*"Những từ xuất hiện trong ngữ cảnh giống nhau thì có nghĩa gần nhau"*) và dùng **Negative Sampling** để tăng tốc huấn luyện từ $O(V)$ xuống chỉ còn $O(K)$ (`K = 5..10`)!

- **Mục tiêu học tập (Learning Objectives):**
  - Hiểu bản chất của bảng tra **Embedding Layer** (`W[token_id]` tương đương nhân vector one-hot với `W` nhưng nhanh hơn $V$ lần!).
  - Hiểu hàm mục tiêu **Skip-Gram with Negative Sampling (SGNS — Mikolov et al., 2013)**: kéo gần cặp `(target, positive_context)` và đẩy xa $K$ cặp nhiễu ngẫu nhiên `(target, negative_word)`.
  - Tự cài đặt và huấn luyện **SGNS bằng thuần NumPy** chứng minh hai từ cùng ngữ cảnh thực sự có độ tương đồng Cosine cao hơn hẳn từ khác chủ đề!
- **Kiến thức tiên quyết (Prerequisites):** [Bài 01 – Tokenization](01-text-representation-ngram-and-bpe-tokenization-from-scratch.md), [Module 02 – Bài 01 (Cosine Similarity)](../../02-mathematics-for-ml/lessons/01-vectors-norms-inner-products-and-geometric-intuition.md).
- **Thời lượng tự học ước tính:** ~75 phút.

---

## 1. Hàm Mục tiêu SGNS (`Skip-Gram with Negative Sampling`)

Cho từ trung tâm $w_t$ (vector $\mathbf{v}_t \in \mathbb{R}^d$) và 1 từ ngữ cảnh thật $w_c$ nằm trong cửa sổ lân cận (vector ngữ cảnh $\mathbf{u}_c \in \mathbb{R}^d$). Thay vì tính mẫu số Softmax trên toàn bộ $V = 100.000$ từ, **SGNS** biến bài toán thành **$1 + K$ bài phân loại nhị phân Logistic Regression**:

$$\mathcal{L}_{\text{SGNS}} = -\ln \sigma\big(\mathbf{u}_c^\top \mathbf{v}_t\big) - \sum_{k=1}^{K} \ln \sigma\big(-\mathbf{u}_{n_k}^\top \mathbf{v}_t\big)$$

trong đó $n_1, \dots, n_K$ được lấy mẫu từ phân phối Unigram lũy thừa **`0.75`** ($P_n(w) \propto f(w)^{0.75}$ — nâng xác suất cho các từ hiếm so với lấy mẫu đều theo tần suất gốc!).

---

## 2. Triển khai Từ Đầu bằng NumPy (`Word2Vec SGNS`)

```python
from __future__ import annotations
import numpy as np


def sigmoid_scalar(x: float) -> float:
    if x >= 0.0:
        return 1.0 / (1.0 + float(np.exp(-x)))
    ex = float(np.exp(x))
    return ex / (1.0 + ex)


def cosine_sim(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.dot(a, b) / max(float(np.linalg.norm(a) * np.linalg.norm(b)), 1e-12))


def train_word2vec_sgns(
    pairs: list[tuple[int, int]],
    vocab_size: int,
    dim: int = 16,
    neg_samples: int = 4,
    lr: float = 0.08,
    epochs: int = 120,
    seed: int = 42,
) -> np.ndarray:
    """Huấn luyện Skip-Gram with Negative Sampling từ đầu bằng NumPy."""
    rng = np.random.default_rng(seed)
    W_in = rng.normal(0.0, 0.2, size=(vocab_size, dim))   # Embedding từ trung tâm
    W_out = np.zeros((vocab_size, dim), dtype=np.float64) # Embedding từ ngữ cảnh

    # Phân phối lấy mẫu nhiễu ~ freq^0.75
    counts = np.ones(vocab_size, dtype=np.float64)
    for _, ctx in pairs:
        counts[ctx] += 1.0
    neg_probs = counts ** 0.75
    neg_probs /= np.sum(neg_probs)

    for _ in range(epochs):
        rng.shuffle(pairs)
        for center, ctx in pairs:
            v = W_in[center].copy()
            # 1. Cặp dương (label = 1): dL/d(u·v) = sigmoid(u·v) - 1
            p_pos = sigmoid_scalar(float(np.dot(W_out[ctx], v)))
            g_pos = p_pos - 1.0
            grad_v = g_pos * W_out[ctx]
            W_out[ctx] -= lr * g_pos * v

            # 2. K cặp âm (label = 0): dL/d(u·v) = sigmoid(u·v)
            negs = rng.choice(vocab_size, size=neg_samples, replace=True, p=neg_probs)
            for neg in negs:
                if neg == ctx:
                    continue
                p_neg = sigmoid_scalar(float(np.dot(W_out[neg], v)))
                grad_v += p_neg * W_out[neg]
                W_out[neg] -= lr * p_neg * v
            W_in[center] -= lr * grad_v
    return W_in


if __name__ == "__main__":
    # Tập ngữ liệu 2 miền hoàn toàn tách biệt:
    # - Hai từ "cho" và "meo" xuất hiện trong CÙNG ngữ cảnh {"chay", "ngu", "sua"}
    # - Từ "oto" xuất hiện trong ngữ cảnh {"duong", "xang", "banh"}
    vocab = ["cho", "meo", "chay", "ngu", "sua", "oto", "duong", "xang", "banh"]
    w2i = {w: i for i, w in enumerate(vocab)}
    sentences = [
        ["cho", "chay"], ["cho", "ngu"], ["cho", "sua"],
        ["meo", "chay"], ["meo", "ngu"], ["meo", "sua"],
        ["oto", "duong"], ["oto", "xang"], ["oto", "banh"],
    ]
    pairs: list[tuple[int, int]] = []
    for s in sentences:
        pairs.append((w2i[s[0]], w2i[s[1]]))
        pairs.append((w2i[s[1]], w2i[s[0]]))

    E = train_word2vec_sgns(pairs, len(vocab), dim=12, epochs=180, seed=7)
    sim_cho_meo = cosine_sim(E[w2i["cho"]], E[w2i["meo"]])
    sim_cho_oto = cosine_sim(E[w2i["cho"]], E[w2i["oto"]])
    assert sim_cho_meo > 0.6 and sim_cho_meo > sim_cho_oto + 0.5
    print(f"Lesson 02 Word2Vec SGNS verified! cos(cho, meo)={sim_cho_meo:.3f} vs cos(cho, oto)={sim_cho_oto:.3f}")
```

- **Giới hạn của Word2Vec / GloVe (Lý do ra đời RNN & Transformer):** Mỗi từ chỉ có **1 vector tĩnh duy nhất (*static embedding*)** — từ `"ngân_hàng"` trong *"ngân hàng nhà nước"* và *"ngồi bên bờ sông"* bị nhét chung vào đúng 1 tọa độ! Các mô hình theo ngữ cảnh (*contextualized embeddings* như LSTM, BERT, GPT) ở Bài 03–05 giải quyết triệt để điều này.

---
⬅️ [Bài 01 – BPE Tokenization](01-text-representation-ngram-and-bpe-tokenization-from-scratch.md) · ➡️ [Bài 03 – Mô hình Chuỗi: RNN, LSTM, GRU & Seq2Seq Attention](03-sequence-modeling-rnn-lstm-gru-and-seq2seq-attention.md)
