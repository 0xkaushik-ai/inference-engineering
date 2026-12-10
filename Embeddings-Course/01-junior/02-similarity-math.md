# Chapter 2 — Similarity Math: Dot Product, Cosine and Distance

> **Level:** 🟢 Junior · **Goal:** know exactly how "closeness" between vectors is measured, and why normalization matters.

## 2.1 The three measures

For two vectors **a** and **b**:

| Measure | Formula | Range | Bigger means |
|---|---|---|---|
| **Dot product** | `a·b = Σ aᵢ·bᵢ` | −∞ … +∞ | more similar (but grows with vector length) |
| **Cosine similarity** | `a·b / (‖a‖·‖b‖)` | −1 … +1 | more similar (ignores length — only angle matters) |
| **Euclidean distance** | `‖a − b‖ = √Σ(aᵢ − bᵢ)²` | 0 … +∞ | *less* similar |

where `‖a‖ = √(a·a)` is the length (norm) of a vector.

```
        b
       /
      /  θ        cosine = cos(θ): the angle between the arrows
     /___________ a
```

## 2.2 The normalization trick

If you **normalize** every vector to length 1 (divide by its norm):

```
cosine(a, b) = a · b                    (dot product becomes cosine)
‖a − b‖²     = 2 − 2 · cosine(a, b)     (distance is a simple function of cosine)
```

So all three measures produce **the same ranking**. That's why almost every system normalizes embeddings once and then uses the fastest operation: the dot product (often called **inner product**, "IP").

<!-- include: ch02_similarity_from_scratch.py -->
```python
# code/ch02_similarity_from_scratch.py
"""Chapter 2: dot product, cosine similarity and Euclidean distance from scratch.

Key fact: once vectors are normalized to length 1,
    cosine(a, b) == dot(a, b)   and   ||a - b||^2 == 2 - 2 * cosine(a, b)
so all three metrics give the same ranking.
"""
import numpy as np

a = np.array([3.0, 4.0])
b = np.array([4.0, 3.0])
c = np.array([30.0, 40.0])   # same direction as a, 10x longer

def dot(x, y):       return float(np.sum(x * y))
def norm(x):         return float(np.sqrt(dot(x, x)))
def cosine(x, y):    return dot(x, y) / (norm(x) * norm(y))
def euclidean(x, y): return norm(x - y)

print(f"dot(a,b)={dot(a,b):.1f}  dot(a,c)={dot(a,c):.1f}   <- dot grows with length")
print(f"cos(a,b)={cosine(a,b):.3f}  cos(a,c)={cosine(a,c):.3f}  <- cosine ignores length")
print(f"dist(a,b)={euclidean(a,b):.2f}  dist(a,c)={euclidean(a,c):.2f} <- distance punishes length")

# Normalize: divide by length
an, bn = a / norm(a), b / norm(b)
print("\nAfter normalizing:")
print(f"  dot      = {dot(an, bn):.4f}")
print(f"  cosine   = {cosine(an, bn):.4f}")
print(f"  2-2*cos  = {2 - 2*cosine(an, bn):.4f}  vs  dist^2 = {euclidean(an, bn)**2:.4f}")

# Vectorized: similarity of one query against many documents at once
rng = np.random.default_rng(0)
docs = rng.normal(size=(5, 8))
docs /= np.linalg.norm(docs, axis=1, keepdims=True)
query = docs[2] + 0.1 * rng.normal(size=8)          # a noisy copy of doc 2
query /= np.linalg.norm(query)
scores = docs @ query                                # one matrix-vector product
print("\nScores:", scores.round(3), "-> best doc:", int(scores.argmax()))
```
<!-- /include -->

**What you should see:**

```
dot(a,b)=24.0  dot(a,c)=250.0   <- dot grows with length
cos(a,b)=0.960  cos(a,c)=1.000  <- cosine ignores length
dist(a,b)=1.41  dist(a,c)=45.00 <- distance punishes length

After normalizing:
  dot      = 0.9600
  cosine   = 0.9600
  2-2*cos  = 0.0800  vs  dist^2 = 0.0800
```

Notice the last part: scoring **one query against many documents is a single matrix–vector product** (`docs @ query`). This one line is the heart of every vector search system.

## 2.3 Which measure should I use?

- **Use what the model was trained with.** Most text embedding models are trained with cosine similarity → normalize and use dot product.
- Some models are trained with raw dot product (length carries information, e.g. some recommender models). Then don't normalize.
- Check the model card. If unsure: normalize + dot product.

## 2.4 A similarity matrix with a real model

<!-- include: ch02_similarity_matrix.py -->
```python
# code/ch02_similarity_matrix.py
"""Chapter 2: a similarity matrix with a real model.

Paraphrases score high, unrelated sentences score low. Note that "low" is
rarely 0: each model has its own score range, so compare scores *relative*
to each other, never against a universal threshold.
"""
from sentence_transformers import SentenceTransformer

sentences = [
    "The cat sits on the mat.",
    "A kitten is resting on the rug.",
    "The stock market fell sharply today.",
    "Shares dropped a lot this afternoon.",
    "I love eating pizza.",
]
model = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")
emb = model.encode(sentences, normalize_embeddings=True)
sim = emb @ emb.T                         # cosine similarity (vectors are unit length)

print("      " + "  ".join(f"S{i}  " for i in range(len(sentences))))
for i, row in enumerate(sim):
    print(f"S{i}  " + "  ".join(f"{v:5.2f}" for v in row), " ", sentences[i])
```
<!-- /include -->

**What you should see:**

```
      S0    S1    S2    S3    S4
S0   1.00   0.64   0.09   0.03   0.02   The cat sits on the mat.
S1   0.64   1.00   0.10   0.03  -0.08   A kitten is resting on the rug.
S2   0.09   0.10   1.00   0.57  -0.01   The stock market fell sharply today.
S3   0.03   0.03   0.57   1.00  -0.02   Shares dropped a lot this afternoon.
S4   0.02  -0.08  -0.01  -0.02   1.00   I love eating pizza.
```

Paraphrases (S0/S1, S2/S3) score high even though they share almost no words.

## 2.5 Scores are relative, not absolute

A common beginner mistake: "anything above 0.7 is relevant". Each model has its **own score distribution** — for one model 0.5 is a strong match, for another (e.g. BGE, Chapter 4) unrelated texts can score 0.4. Rules:

- Compare scores **within the same model and the same query**.
- If you need a threshold ("is anything relevant at all?"), **calibrate it on labeled examples** from your data.

## Key takeaways

- Cosine = dot product on **normalized** vectors; distance gives the same ranking.
- Normalize once, then use the fast dot product.
- One matrix product scores a query against every document.
- Similarity scores are only meaningful **relative** to each other within one model.

## Exercises

1. Prove `‖a − b‖² = 2 − 2·cos(a, b)` for unit vectors by expanding `(a − b)·(a − b)`.
2. Add a negated sentence ("The cat is **not** on the mat") to `ch02_similarity_matrix.py`. How similar is it to S0? What does that tell you about embeddings and negation?
3. Time `docs @ query` for 1,000 vs 1,000,000 random 384-d vectors with NumPy.
