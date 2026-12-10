# Chapter 1 — What Are Embeddings?

> **Level:** 🟢 Junior · **Goal:** understand what an embedding is and why "meaning as geometry" is so useful.
> **Run the code:** `cd Embeddings-Course/code && python <script>.py`

## 1.1 The one-sentence definition

An **embedding** is a list of numbers (a vector) that represents a piece of data — a word, a sentence, an image, a product, a user — such that **things with similar meaning get similar vectors**.

```
"Cats sleep a lot"        → [ 0.11, -0.05,  0.02, ..., 0.07 ]   (384 numbers)
"Kittens nap all day"     → [ 0.10, -0.04,  0.03, ..., 0.06 ]   ← very close
"The stock market fell"   → [-0.08,  0.12, -0.09, ..., 0.01 ]   ← far away
```

Computers can't compare *meanings*, but they are very good at comparing *numbers*. Embeddings turn the first problem into the second.

## 1.2 Where embeddings are used

| Use | How embeddings help |
|---|---|
| **Semantic search** | Find documents that mean the same as the query, even with different words |
| **RAG** (retrieval-augmented generation) | Fetch relevant passages to give an LLM the right context |
| **Recommendations** | "Users who liked this item" → nearby item vectors |
| **Clustering / topic discovery** | Group similar texts without labels |
| **Classification** | Train a small classifier on top of embeddings |
| **Deduplication** | Near-identical vectors = near-duplicate content |
| **Anomaly detection** | Points far from everything else are unusual |
| **Multimodal search** | Search images with text (Chapter 13) |

## 1.3 Meaning as geometry: a hand-made example

Imagine we design 3-number embeddings by hand, where each number means something:
`[royalty, masculinity, is_a_person]`. Similar words get similar numbers, and the famous analogy *king − man + woman ≈ queen* falls out of plain arithmetic.

<!-- include: ch01_word_vectors_by_hand.py -->
```python
# code/ch01_word_vectors_by_hand.py
"""Chapter 1: embeddings are just lists of numbers where *direction means meaning*.

We hand-craft 3-dimensional "embeddings" with interpretable axes:
    [royalty, masculinity, is_a_person]
and see that similar things are close and that arithmetic can carry meaning.
"""
import numpy as np

words = {
    "king":   np.array([0.95, 0.90, 1.0]),
    "queen":  np.array([0.95, 0.05, 1.0]),
    "man":    np.array([0.05, 0.90, 1.0]),
    "woman":  np.array([0.05, 0.05, 1.0]),
    "castle": np.array([0.80, 0.50, 0.0]),
    "apple":  np.array([0.00, 0.50, 0.0]),
}

def cosine(a, b):
    return float(a @ b / (np.linalg.norm(a) * np.linalg.norm(b)))

print("Similarity to 'king':")
for w, v in words.items():
    print(f"  {w:7s} {cosine(words['king'], v):.3f}")

# The famous analogy: king - man + woman ≈ queen
target = words["king"] - words["man"] + words["woman"]
best = max((w for w in words if w not in {"king", "man", "woman"}),
           key=lambda w: cosine(target, words[w]))
print("\nking - man + woman =", np.round(target, 2), "-> closest word:", best)
```
<!-- /include -->

**What you should see:**

```
Similarity to 'king':
  king    1.000
  queen   0.857
  man     0.838
  ...
king - man + woman = [0.95 0.05 1.  ] -> closest word: queen
```

Real models learn hundreds of dimensions automatically from huge amounts of text. Individual dimensions are usually **not** human-interpretable, but the geometry works the same way: **direction encodes meaning**.

## 1.4 Real embeddings from a model

Now we use a real embedding model, `all-MiniLM-L6-v2` (small: ~90 MB, 384 dimensions, runs fine on a laptop CPU). We embed 40 short documents from 8 topics and squash the 384 dimensions to 2 with PCA so we can plot them.

<!-- include: ch01_plot_embeddings.py -->
```python
# code/ch01_plot_embeddings.py
"""Chapter 1: real embeddings from a model, squashed to 2-D so you can see them.

Similar sentences land near each other. Saves the plot to ch01_embeddings.png.
"""
import matplotlib
matplotlib.use("Agg")                    # no display needed
import matplotlib.pyplot as plt
from sklearn.decomposition import PCA
from sentence_transformers import SentenceTransformer
from data import DOCS, TOPICS

model = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")
emb = model.encode(DOCS)                 # shape: (40, 384)
print("Each document became a vector of", emb.shape[1], "numbers. First 8 of doc 0:")
print(emb[0][:8].round(3))

xy = PCA(n_components=2).fit_transform(emb)   # 384-D -> 2-D for plotting
plt.figure(figsize=(8, 6))
for topic in sorted(set(TOPICS)):
    idx = [i for i, t in enumerate(TOPICS) if t == topic]
    plt.scatter(xy[idx, 0], xy[idx, 1], label=topic)
plt.legend()
plt.title("40 documents, embedded and projected to 2-D (PCA)")
plt.savefig("ch01_embeddings.png", dpi=120)
print("Saved ch01_embeddings.png: documents on the same topic form clusters.")
```
<!-- /include -->

Open `ch01_embeddings.png`: documents about pets, cooking, finance, etc. form visible clusters — even though the model was never told the topics.

> The shared dataset used throughout the course lives in [`code/data.py`](../code/data.py): 40 documents, 20 test queries with the correct answers, and topic labels.

## 1.5 Key properties of embeddings

1. **Fixed size**: every input becomes the same number of dimensions (384, 768, 1024, 3072…), whatever its length.
2. **Dense**: almost every number is non-zero (unlike keyword vectors — Chapter 3).
3. **Model-specific**: vectors from two different models live in different "spaces" and **cannot be compared** (Chapter 4).
4. **Lossy**: a paragraph squeezed into 384 numbers loses detail. Long documents must be split (Chapter 8).
5. **Cheap to compare**: comparing two vectors is a few hundred multiplications — you can compare millions per second (Chapter 6).

## Key takeaways

- An embedding is a vector where **closeness = similarity of meaning**.
- Models learn these vectors from data; you use them through similarity math.
- Embeddings power search, RAG, recommendations, clustering and more.

## Exercises

1. In `ch01_word_vectors_by_hand.py`, add `"prince"` and `"princess"` with sensible numbers. Does `prince - man + woman` give `princess`?
2. In `ch01_plot_embeddings.py`, add 5 sentences about music. Do they form their own cluster?
3. Print the full 384 numbers of one embedding. Can you interpret any single dimension? (Usually not — that's normal.)
