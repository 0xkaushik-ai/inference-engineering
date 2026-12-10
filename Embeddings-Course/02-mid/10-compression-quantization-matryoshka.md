# Chapter 10 — Compression: Quantization and Matryoshka Dimensions

> **Level:** 🟡 Mid · **Goal:** cut embedding storage 4–32× (or more) while keeping retrieval quality.

## 10.1 Why compress

Storage = `n_vectors × dims × bytes_per_dim`. For 100M chunks with 1024-dim float32 embeddings that's **410 GB** — usually held in RAM for fast search. Compression reduces RAM, cost, and often search time.

Two independent levers:
1. **Fewer bytes per dimension** — quantization (float32 → int8 → binary).
2. **Fewer dimensions** — Matryoshka truncation (1024 → 256 dims).

They multiply: 1024-d float32 (4 KB) → 256-d binary (32 bytes) = **128× smaller**.

## 10.2 Scalar (int8) quantization

Map each dimension's value range to 256 integer levels:

```
q = round( (x − min) / (max − min) × 255 ) − 128        → 1 byte per dimension (4× smaller)
```

Ranges (`min`, `max` per dimension) are learned from a **calibration set** of embeddings. Quality loss is usually small.

## 10.3 Binary quantization

Keep only the **sign** of each dimension: positive → 1, negative → 0, packed 8 per byte (**32× smaller**). Compare with **Hamming distance** (count differing bits) — extremely fast with CPU popcount instructions.

Binary loses more information, so use **rescoring**: retrieve e.g. the top 10× k candidates with binary vectors, then rescore them with the float32 (or int8) query against higher-precision document vectors, which can live on disk.

<!-- include: ch10_quantization.py -->
```python
# code/ch10_quantization.py
"""Chapter 10: shrinking embeddings with int8 and binary quantization.

float32: 4 bytes per dimension.  int8: 1 byte (4x smaller).
binary : 1 bit (32x smaller), compared with Hamming distance (very fast).
"Rescoring" fixes most of binary's quality loss: retrieve candidates with
binary vectors, then re-rank them with the full-precision query.
"""
import numpy as np
from sentence_transformers import SentenceTransformer
try:                                   # sentence-transformers >= 6
    from sentence_transformers.util.quantization import quantize_embeddings
except ImportError:                    # older versions
    from sentence_transformers.quantization import quantize_embeddings
from data import DOCS, QUERIES

model = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")
D = model.encode(DOCS, normalize_embeddings=True)
Q = model.encode([q for q, _ in QUERIES], normalize_embeddings=True)
labels = [rel for _, rel in QUERIES]

def mrr(score_matrix):
    total = 0
    for scores, relevant in zip(score_matrix, labels):
        ranking = np.argsort(-scores)
        total += next(1 / p for p, d in enumerate(ranking, 1) if d in relevant)
    return total / len(labels)

# int8: map each dimension's range to [-128, 127] using calibration data (the docs)
D8 = quantize_embeddings(D, precision="int8", calibration_embeddings=D)
Q8 = quantize_embeddings(Q, precision="int8", calibration_embeddings=D)
int8_scores = Q8.astype(np.int32) @ D8.astype(np.int32).T

# binary: keep only the sign of each dimension, pack 8 dims per byte
Db = quantize_embeddings(D, precision="ubinary")
Qb = quantize_embeddings(Q, precision="ubinary")
hamming = np.array([[np.unpackbits(q ^ d).sum() for d in Db] for q in Qb])
binary_scores = -hamming                                       # fewer differing bits = closer

# binary retrieval + float32 rescoring of the top 10 candidates
rescored = np.full_like(binary_scores, -1e9, dtype=np.float32)
for i, q in enumerate(Q):
    top = np.argsort(-binary_scores[i])[:10]
    rescored[i, top] = D[top] @ q

float_scores = Q @ D.T

def top5_agreement(scores):
    """How many of float32's top-5 documents does this method also put in its top-5?"""
    return np.mean([len(set(np.argsort(-s)[:5]) & set(np.argsort(-f)[:5])) / 5
                    for s, f in zip(scores, float_scores)])

print(f"{'precision':20s}{'bytes/vector':>14s}{'MRR':>8s}{'top-5 agreement':>18s}")
for name, size, scores in [("float32", D.nbytes // len(D), float_scores),
                           ("int8", D8.nbytes // len(D8), int8_scores),
                           ("binary", Db.nbytes // len(Db), binary_scores),
                           ("binary + rescore", Db.nbytes // len(Db), rescored)]:
    print(f"{name:20s}{size:>14d}{mrr(scores):>8.3f}{top5_agreement(scores):>18.2f}")
print("\nOn 40 docs the correct answer survives every method (same MRR), but the ranking "
      "below it\nchanges. On millions of vectors those changes cost real recall: "
      "measure on your data.")
```
<!-- /include -->

**What you should see:**

```
precision             bytes/vector     MRR   top-5 agreement
float32                       1536   0.950              1.00
int8                           384   0.950              0.90
binary                          48   0.950              0.78
binary + rescore                48   0.950              0.96
```

On our 40 documents the correct answer survives every method (same MRR), but the **ranking below it** changes: binary keeps only 78% of float32's top-5, and rescoring restores it to 96%. On millions of vectors, those differences become measurable recall loss — which is why the rescoring step matters.

> Binary quantization works best with high-dimensional models (768–1024+ dims) and models trained with it in mind; with a small 384-d model, test carefully.

## 10.4 Matryoshka embeddings (fewer dimensions)

**Matryoshka Representation Learning (MRL)** trains a model so that the **first** dimensions carry the most information — like nested dolls, the first 64, 128, 256… dims are each a usable embedding on their own. You can then truncate vectors (and re-normalize) to trade quality for size.

Many modern models are trained this way (e.g. nomic-embed-text-v1.5, several OpenAI / Google / Jina / Snowflake models). `all-MiniLM-L6-v2` is **not** — the script below shows what happens when you truncate a model that wasn't trained for it:

<!-- include: ch10_matryoshka.py -->
```python
# code/ch10_matryoshka.py
"""Chapter 10: reducing dimensions by truncation (Matryoshka embeddings).

Models trained with Matryoshka Representation Learning (MRL) put the most
important information in the first dimensions, so you can keep just the first
64-256 numbers. all-MiniLM-L6-v2 was NOT trained that way: watch how its
quality drops. That is the lesson: only truncate models trained for it.
"""
import numpy as np
from sentence_transformers import SentenceTransformer
from data import DOCS, QUERIES

model = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")
D_full = model.encode(DOCS)
Q_full = model.encode([q for q, _ in QUERIES])

def mrr(D, Q):
    D = D / np.linalg.norm(D, axis=1, keepdims=True)    # re-normalize after truncating
    Q = Q / np.linalg.norm(Q, axis=1, keepdims=True)
    total = 0
    for scores, (_, relevant) in zip(Q @ D.T, QUERIES):
        total += next(1 / p for p, d in enumerate(np.argsort(-scores), 1) if d in relevant)
    return total / len(QUERIES)

for dims in [384, 256, 128, 64, 32, 16]:
    print(f"first {dims:3d} dims  ({dims * 4:5d} bytes)  MRR = {mrr(D_full[:, :dims], Q_full[:, :dims]):.3f}")

print("\nWith an MRL-trained model (e.g. nomic-embed-text-v1.5, many newer models) the drop is "
      "much smaller.\nIn sentence-transformers: SentenceTransformer(name, truncate_dim=256).")
```
<!-- /include -->

**What you should see:**

```
first 384 dims  ( 1536 bytes)  MRR = 0.950
first 256 dims  ( 1024 bytes)  MRR = 0.950
first 128 dims  (  512 bytes)  MRR = 0.917
first  64 dims  (  256 bytes)  MRR = 0.887
first  32 dims  (  128 bytes)  MRR = 0.785
first  16 dims  (   64 bytes)  MRR = 0.701
```

Quality degrades steadily. An MRL-trained model keeps far more quality at 64–256 dims. You can make your own model Matryoshka-capable by fine-tuning with `MatryoshkaLoss` (Chapter 9).

## 10.5 A production compression recipe

```
1. Retrieve:  binary (or int8) vectors in RAM, truncated MRL dims  → top 100–400 candidates  (fast, small)
2. Rescore:   int8 / float32 full vectors from disk or cache       → top 20–50
3. Rerank:    cross-encoder on the top 20–50                       → final top-k
```

This multi-stage design is how large systems serve billions of vectors from modest hardware.

## 10.6 Other compression options

- **Product quantization** (Chapter 6): learned codebooks, 10–60× compression, built into FAISS / many vector DBs.
- **float16 / bfloat16**: 2× smaller, nearly lossless — an easy first step.
- **PCA**: reduce dimensions for models without MRL (works, but worse than MRL).

## Key takeaways

- int8 = 4× smaller with little loss; binary = 32× smaller, use with rescoring.
- Matryoshka models let you truncate dimensions; non-MRL models degrade.
- Combine compressed first-stage retrieval with full-precision rescoring and reranking.
- Measure top-k agreement and recall on your data, not just on toy sets.

## Exercises

1. Add float16 to `ch10_quantization.py` (`D.astype(np.float16)`). How much does ranking change?
2. In the binary + rescore step, retrieve the top 5 instead of 10 candidates. What happens to top-5 agreement?
3. Combine both levers: truncate to 128 dims, then binarize. How many bytes per vector, and what is the MRR?
