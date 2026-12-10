# Chapter 13 — Multimodal and Advanced Embeddings

> **Level:** 🔴 Senior · **Goal:** go beyond single-vector text embeddings: images and text together, multi-vector (late interaction), sparse, and LLM-based embedders.

## 13.1 Multimodal embeddings: one space for images and text

**CLIP**-style models train an image encoder and a text encoder together, so that an image and its caption land close together. Result: you can search images with text, text with images, or classify images "zero-shot" by comparing them with label descriptions.

```
"a red circle"  ── text encoder ──►  ●
                                      \  close
   [image]      ── image encoder ──►  ●
```

<!-- include: ch13_clip_image_text.py -->
```python
# code/ch13_clip_image_text.py
"""Chapter 13: multimodal embeddings with CLIP: images and text in ONE vector space.

We draw simple images, embed them, and search them with text, and vice versa.
(First run downloads the CLIP model, about 600 MB.)
"""
import numpy as np
from PIL import Image, ImageDraw
from sentence_transformers import SentenceTransformer

def draw(shape, color):
    img = Image.new("RGB", (224, 224), "white")
    d = ImageDraw.Draw(img)
    if shape == "circle":
        d.ellipse([40, 40, 184, 184], fill=color)
    elif shape == "square":
        d.rectangle([40, 40, 184, 184], fill=color)
    else:
        d.polygon([(112, 30), (194, 190), (30, 190)], fill=color)
    return img

items = [("circle", "red"), ("square", "blue"), ("triangle", "green"), ("circle", "yellow")]
images = [draw(s, c) for s, c in items]
names = [f"{c} {s}" for s, c in items]

model = SentenceTransformer("clip-ViT-B-32")
img_emb = model.encode(images, normalize_embeddings=True)
queries = ["a red circle", "a blue square", "a green triangle", "a yellow ball"]
txt_emb = model.encode(queries, normalize_embeddings=True)

print("Text -> image search:")
for q, row in zip(queries, txt_emb @ img_emb.T):
    print(f"  {q:18s} -> {names[int(np.argmax(row))]:16s} scores {row.round(3)}")

print("\nImage -> text (zero-shot classification):")
labels = ["a circle", "a square", "a triangle"]
lab_emb = model.encode(labels, normalize_embeddings=True)
for name, row in zip(names, img_emb @ lab_emb.T):
    print(f"  image '{name}' -> {labels[int(np.argmax(row))]}")
```
<!-- /include -->

**What you should see:**

```
Text -> image search:
  a red circle       -> red circle       scores [0.302 0.243 0.241 0.281]
  a blue square      -> blue square      scores [0.248 0.326 0.249 0.246]
  a green triangle   -> green triangle   scores [0.236 0.249 0.354 0.246]
  a yellow ball      -> yellow circle    scores [0.257 0.233 0.228 0.327]

Image -> text (zero-shot classification):
  image 'red circle' -> a circle
  ...
```

"a yellow ball" found the yellow circle — no labels, no training. Note how **close** all the scores are (0.23–0.35): CLIP's score range is narrow, another reminder that scores are only meaningful relative to each other.

Uses: photo search, e-commerce visual search, content moderation, image deduplication, document search over screenshots/PDF pages (ColPali-style models embed page images directly).

## 13.2 Late interaction (multi-vector) retrieval

Single-vector models squeeze a whole passage into one vector. **Late interaction** models (ColBERT and successors) keep **one vector per token** and score with **MaxSim**: each query token finds its best-matching document token, and the scores are summed.

```
score(q, d) = Σ over query tokens  max over doc tokens  (q_token · d_token)
```

<!-- include: ch13_late_interaction.py -->
```python
# code/ch13_late_interaction.py
"""Chapter 13: late interaction (ColBERT-style MaxSim) vs single-vector search.

Single vector: one embedding per text, score = dot product.
Late interaction: keep one embedding PER TOKEN; score = for each query token,
take its best match among the document tokens, then sum.
More precise matching, but you store tens to hundreds of vectors per document.

Note: all-MiniLM-L6-v2 was trained for single-vector use, so this only shows
the *mechanics* and the storage cost. Real systems use models trained for
MaxSim (ColBERT, ColPali...), which is where the quality gains come from.
"""
import numpy as np
import torch
from sentence_transformers import SentenceTransformer
from data import DOCS, QUERIES

model = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")

def token_vectors(texts):
    out = model.encode(texts, output_value="token_embeddings")
    return [torch.nn.functional.normalize(t, dim=-1).numpy() for t in out]

doc_tokens = token_vectors(DOCS)
query_tokens = token_vectors([q for q, _ in QUERIES])

def maxsim(q_tok, d_tok):
    return (q_tok @ d_tok.T).max(axis=1).sum()     # best doc token for each query token

def mrr(score_fn):
    total = 0
    for qi, (_, relevant) in enumerate(QUERIES):
        scores = np.array([score_fn(qi, di) for di in range(len(DOCS))])
        total += next(1 / p for p, d in enumerate(np.argsort(-scores), 1) if d in relevant)
    return total / len(QUERIES)

D = model.encode(DOCS, normalize_embeddings=True)
Q = model.encode([q for q, _ in QUERIES], normalize_embeddings=True)
print(f"Single-vector  MRR = {mrr(lambda q, d: Q[q] @ D[d]):.3f}   "
      f"storage = {D.size * 4 / 1024:.0f} KiB")
n_vectors = sum(len(t) for t in doc_tokens)
print(f"MaxSim (tokens) MRR = {mrr(lambda q, d: maxsim(query_tokens[q], doc_tokens[d])):.3f}   "
      f"storage = {n_vectors * 384 * 4 / 1024:.0f} KiB ({n_vectors} token vectors)")
```
<!-- /include -->

**What you should see:**

```
Single-vector  MRR = 0.950   storage = 60 KiB
MaxSim (tokens) MRR = 0.975   storage = 880 KiB (587 token vectors)
```

Even with a model not trained for it, token-level matching edged out single-vector search here — but at **~15× the storage**. Real late-interaction models are trained for MaxSim and use compression (residual quantization, token pruning) to manage storage. They shine on long or detailed documents and out-of-domain queries. Use them when quality matters more than storage, or as a reranking stage.

## 13.3 Sparse embeddings

Sparse models (e.g. **SPLADE**) output a vector the size of the vocabulary (~30K) where most values are zero; the non-zero entries are **learned term weights**, including related terms not in the text ("kitty" → also weights "cat").

- ✅ Works with inverted indexes (like BM25) — fast, interpretable, great on exact terms and rare words.
- ✅ Combines naturally with dense vectors in hybrid search.
- sentence-transformers provides a `SparseEncoder` class for these models; many vector databases store sparse vectors natively.

## 13.4 LLM-based embedding models

A recent trend: take a decoder LLM (1B–8B+ parameters), use last-token or mean pooling, and train it contrastively. These top many benchmarks and accept **instructions** ("Given a bug report, retrieve the fix…").

Trade-offs: much higher inference cost (an 8B embedder is ~350× the parameters of MiniLM), larger dimensions (often 2048–4096, usually Matryoshka-truncatable), and long context support. Serve them with LLM-grade infrastructure (the [Inference Engineering guide](../../Inference-Engineering-Docs/README.md) applies).

## 13.5 Other embedding families

| Family | Example uses |
|---|---|
| Code embeddings | Code search, duplicate detection |
| Audio / speech embeddings | Speaker ID, audio search |
| Graph embeddings | Social/knowledge graph links |
| User/item embeddings (two-tower models) | Recommendations, ads |
| Time-series embeddings | Similar-pattern search |

The same toolbox — similarity, ANN search, evaluation, compression — applies to all of them.

## Key takeaways

- CLIP-style models put images and text in one space: text→image search and zero-shot classification.
- Late interaction keeps per-token vectors: better matching, much more storage.
- Sparse learned embeddings bring keyword strengths with learned expansion.
- LLM-based embedders are powerful and instruction-aware, but expensive to serve.

## Exercises

1. Add a "purple star" image (draw a polygon) and the query "a violet star". Does CLIP find it?
2. Use CLIP to label 4 images as "photo" vs "drawing" — what prompt wording works best?
3. In `ch13_late_interaction.py`, drop the `[CLS]`/`[SEP]` and punctuation token vectors before MaxSim. How do MRR and storage change?
