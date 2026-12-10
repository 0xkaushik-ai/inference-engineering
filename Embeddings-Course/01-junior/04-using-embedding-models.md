# Chapter 4 — Using Embedding Models in Practice

> **Level:** 🟢 Junior · **Goal:** use embedding models correctly: limits, normalization, batching, prefixes, and choosing a model.

## 4.1 The basics you must know about any model

| Property | Why it matters | `all-MiniLM-L6-v2` |
|---|---|---|
| **Dimensions** | Memory and speed of search | 384 |
| **Max sequence length** | Text beyond it is **silently cut off** | 256 tokens |
| **Normalization** | Whether dot product == cosine | Built in (has a Normalize layer) |
| **Similarity function** | Cosine vs dot product | Cosine |
| **Query/document prefixes** | Some models need instructions | None |
| **Languages** | Most small models are English-only | English |
| **License** | Commercial use? | Apache 2.0 |

<!-- include: ch04_encode_basics.py -->
```python
# code/ch04_encode_basics.py
"""Chapter 4: using an embedding model: dimensions, normalization, batching, max length."""
import time
import numpy as np
from sentence_transformers import SentenceTransformer
from data import DOCS

model = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")
print("Max tokens per input:", model.max_seq_length, "(longer text is silently truncated!)")

emb = model.encode(DOCS)
print("Shape:", emb.shape, "dtype:", emb.dtype)
print("Vector lengths (no normalize flag):", np.linalg.norm(emb, axis=1)[:3].round(3))
print("Model pipeline:", [type(m).__name__ for m in model])
print("  -> this model ends with a Normalize layer, so vectors are already length 1.")
print("     Many models do NOT; pass normalize_embeddings=True so dot product == cosine.")

# Batching: one call with many texts is much faster than many calls with one text
t = time.perf_counter(); [model.encode([d]) for d in DOCS]; one_by_one = time.perf_counter() - t
t = time.perf_counter(); model.encode(DOCS, batch_size=32); batched = time.perf_counter() - t
print(f"One at a time: {one_by_one:.2f}s   batched: {batched:.2f}s   "
      f"speedup: {one_by_one / batched:.1f}x")

# Truncation demo: a very long text only uses its first max_seq_length tokens
long_text = "The cat sleeps. " * 200 + "Finally, the stock market crashed."
short_text = "The cat sleeps. " * 200
a, b = model.encode([long_text, short_text], normalize_embeddings=True)
print(f"Long text with a different ending vs without it: cosine={a @ b:.4f} "
      "(1.0 = the ending was cut off and ignored)")
```
<!-- /include -->

**What you should see:**

```
Max tokens per input: 256 (longer text is silently truncated!)
Shape: (40, 384) dtype: float32
Model pipeline: ['Transformer', 'Pooling', 'Normalize']
One at a time: 0.31s   batched: 0.08s   speedup: 4.0x
Long text with a different ending vs without it: cosine=1.0000 (1.0 = the ending was cut off and ignored)
```

Two lessons that bite everyone once:
1. **Truncation is silent.** A 2,000-word document embedded with a 256-token model only "sees" the first ~200 words. Split long text into chunks (Chapter 8).
2. **Batch your calls.** Embedding many texts in one call is several times faster than one at a time (much more on a GPU). See Chapter 11.

## 4.2 Different models, different behaviour

<!-- include: ch04_compare_models.py -->
```python
# code/ch04_compare_models.py
"""Chapter 4: different models, different vectors.

- Dimensions differ (384 vs 384 here, but often 768 / 1024 / 3072).
- Some models expect an instruction prefix on queries (BGE: "Represent this sentence...").
- Vectors from different models are NOT comparable: never mix them in one index.
"""
from sentence_transformers import SentenceTransformer

query = "how long does a kitty snooze"
docs = ["Cats are independent pets that sleep up to sixteen hours a day.",
        "Dogs need daily walks and enjoy playing fetch in the park."]

for name, prefix in [("sentence-transformers/all-MiniLM-L6-v2", ""),
                     ("BAAI/bge-small-en-v1.5",
                      "Represent this sentence for searching relevant passages: ")]:
    m = SentenceTransformer(name)
    q = m.encode(prefix + query, normalize_embeddings=True)
    d = m.encode(docs, normalize_embeddings=True)
    print(f"{name}: dim={q.shape[0]}  scores={(d @ q).round(3)}")

a = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2").encode(docs[0], normalize_embeddings=True)
b = SentenceTransformer("BAAI/bge-small-en-v1.5").encode(docs[0], normalize_embeddings=True)
print(f"Same text, two models, cosine = {a @ b:.3f}  <- meaningless: different vector spaces")
```
<!-- /include -->

**What you should see:**

```
sentence-transformers/all-MiniLM-L6-v2: dim=384  scores=[0.548 0.115]
BAAI/bge-small-en-v1.5: dim=384  scores=[0.684 0.422]
Same text, two models, cosine = 0.249  <- meaningless: different vector spaces
```

Observations:
- Both models rank the right document first, but **score ranges differ** (BGE gives 0.42 to an unrelated text — Chapter 2's "scores are relative" rule).
- BGE wants an **instruction prefix** on queries. E5 models use `"query: "` / `"passage: "`. Nomic uses `"search_query: "` / `"search_document: "`. Forgetting the prefix silently lowers quality. Newer sentence-transformers versions offer `model.encode_query()` / `model.encode_document()` that apply the right prompt when the model defines one.
- **Never mix vectors from two models** in one index — even with the same number of dimensions (Chapter 12 shows what happens).

## 4.3 Choosing a model

Decision factors:

| Factor | Question to ask |
|---|---|
| Quality on **your** data | Measure it (Chapter 7) — leaderboards like MTEB are a starting point, not an answer |
| Language(s) | Need multilingual? (e.g. multilingual-e5, bge-m3) |
| Text length | Need long inputs (8K+ tokens)? |
| Size / speed | Small (≈20–100M params) for CPU and high volume; large (300M–7B+) for best quality |
| Dimensions | Fewer dims = cheaper storage and search; Matryoshka models let you choose (Chapter 10) |
| Hosting | Open-weights (run yourself) vs API (OpenAI, Cohere, Voyage, Google, …) |
| License & data policy | Commercial use, data leaving your network |

A practical path: start with a small open model, build an evaluation set (Chapter 7), then test 2–4 candidates and pick on numbers.

## 4.4 API embedding models

Hosted APIs work the same way conceptually:

```python
# Example shape of an API call (not run in this course: needs a key and costs money)
# response = client.embeddings.create(model="<embedding-model>", input=["text one", "text two"])
# vectors = [item.embedding for item in response.data]
```

Trade-offs: no infrastructure and strong quality, but per-token cost, rate limits, network latency, data leaving your environment, and **vendor lock-in**: if the provider retires the model, you must re-embed everything.

## Key takeaways

- Know your model's **dimensions, max length, normalization, similarity function and prefixes**.
- Truncation is silent — chunk long text.
- Batch your encode calls.
- Pick models by measuring on your data; never mix models in one index.

## Exercises

1. Find the max sequence length and dimension of `BAAI/bge-small-en-v1.5` in code.
2. Remove the BGE query prefix in `ch04_compare_models.py`. Do the scores change? Does the ranking?
3. Embed the same sentence in English and another language with `all-MiniLM-L6-v2`. Are they close? Try a multilingual model if you have bandwidth.
