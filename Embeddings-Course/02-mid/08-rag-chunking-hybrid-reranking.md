# Chapter 8 — RAG Retrieval: Chunking, Hybrid Search and Reranking

> **Level:** 🟡 Mid · **Goal:** build the retrieval half of a RAG system the way production systems do it.

## 8.1 Retrieval-Augmented Generation in one picture

```
               ┌──────────── INDEXING ────────────┐
documents ──► split into chunks ──► embed ──► vector index  (+ keyword index)
                                                   │
question ──► embed ──► retrieve top-k chunks ◄─────┘
                         │
                 (optional) rerank
                         │
                 prompt = question + chunks ──► LLM ──► answer with citations
```

The LLM can only be as good as the passages it receives. Most RAG quality problems are **retrieval** problems.

## 8.2 Chunking

Why split documents?
1. Models **truncate** long inputs (Chapter 4).
2. One vector for a long document **blurs** many topics together.
3. The LLM context is limited and costs money — send only the relevant passage.

Strategies:

| Strategy | How | Notes |
|---|---|---|
| Fixed-size | Every N tokens/words, with overlap | Simple; may cut sentences mid-way |
| Sentence / paragraph | Group whole sentences or paragraphs | Respects natural boundaries |
| Structure-aware | Split by headings, sections, code blocks, table rows | Best for docs, Markdown, HTML, code |
| Semantic | Split where embedding similarity between sentences drops | More compute; sometimes better |
| Parent–child | Search small chunks, return the larger parent section | Precise retrieval + enough context |

Typical starting point: 200–500 tokens per chunk, 10–20% overlap, and **prepend the document title/section heading** to each chunk so it keeps its context.

<!-- include: ch08_chunking.py -->
```python
# code/ch08_chunking.py
"""Chapter 8: chunking long documents before embedding.

A whole article squeezed into one vector blurs its topics together (and gets
truncated past the model's max length). Splitting into chunks lets search
find the exact passage that answers a question.
"""
import re
import numpy as np
from sentence_transformers import SentenceTransformer
from data import HANDBOOK as ARTICLE   # a ~200-word company handbook


def fixed_size_chunks(text, size=40, overlap=10):
    """Split by word count with overlap, so sentences cut at a boundary survive."""
    words = text.split()
    step = size - overlap
    return [" ".join(words[i:i + size]) for i in range(0, max(len(words) - overlap, 1), step)]

def sentence_chunks(text, max_sentences=2):
    """Group whole sentences: chunks never cut a sentence in half."""
    sentences = re.split(r"(?<=[.!?])\s+", " ".join(text.split()))
    return [" ".join(sentences[i:i + max_sentences]) for i in range(0, len(sentences), max_sentences)]

model = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")
question = "can I fly business class on a long trip?"
q = model.encode(question, normalize_embeddings=True)

whole = model.encode(ARTICLE, normalize_embeddings=True)
print(f"Whole article as one vector: score {whole @ q:.3f}  (one blurry vector)\n")

for name, chunks in [("fixed-size (40 words, 10 overlap)", fixed_size_chunks(ARTICLE)),
                     ("sentence-based (2 sentences)", sentence_chunks(ARTICLE))]:
    emb = model.encode(chunks, normalize_embeddings=True)
    scores = emb @ q
    best = int(np.argmax(scores))
    print(f"{name}: {len(chunks)} chunks, best score {scores[best]:.3f}")
    print(f"  -> {chunks[best]}\n")
```
<!-- /include -->

**What you should see:**

```
Whole article as one vector: score 0.521  (one blurry vector)

fixed-size (40 words, 10 overlap): 5 chunks, best score 0.650
  -> class is only allowed for flights longer than eight hours. Parking at the office is free ...

sentence-based (2 sentences): 6 chunks, best score 0.753
  -> Travel must be booked through the approved travel agency to be reimbursed. Business class is only allowed for flights longer than eight hours.
```

The fixed-size chunk starts mid-sentence ("class is only allowed…") and mixes in parking rules; the sentence-based chunk is a clean, complete answer.

## 8.3 Hybrid search and Reciprocal Rank Fusion

Chapter 5 showed that **keyword search (BM25)** and **semantic search** fail on different queries. Hybrid search runs both and merges the rankings. Scores from BM25 and cosine aren't comparable, so we merge **ranks** with **Reciprocal Rank Fusion (RRF)**:

```
RRF_score(doc) = Σ over rankers  weight / (k + rank_in_that_ranker)        (k ≈ 60 by default)
```

## 8.4 Reranking with a cross-encoder

| | Bi-encoder (embedding model) | Cross-encoder (reranker) |
|---|---|---|
| Input | Query and document **separately** | Query and document **together** |
| Speed | Documents pre-embedded → millisecond search over millions | One model call per (query, doc) pair → only for ~10–100 candidates |
| Accuracy | Good | Better: it sees word-level interactions between query and document |

So the standard pipeline is **retrieve many (fast) → rerank few (accurate)**.

## 8.5 Putting it together, and measuring honestly

We test four pipelines on two kinds of queries: the paraphrase queries from `data.py` and new **exact-term** queries (error codes, order numbers, product models) where similar-looking codes like `E4017`/`E4071` must not be confused.

<!-- include: ch08_hybrid_rerank.py -->
```python
# code/ch08_hybrid_rerank.py
"""Chapter 8: hybrid search (BM25 + embeddings) with Reciprocal Rank Fusion,
then a cross-encoder reranker on the top candidates.

Two kinds of queries:
  * paraphrase queries  ("kitty snooze")        -> embeddings shine, BM25 struggles
  * exact-term queries  ("error E4071", "88231") -> BM25 shines, embeddings confuse
                                                    near-identical codes
Real traffic has both, which is why hybrid search is the production default.
Measure on YOUR queries: a technique that helps one query type can hurt another.
"""
import numpy as np
from rank_bm25 import BM25Okapi
from sentence_transformers import SentenceTransformer, CrossEncoder
from data import DOCS as BASE_DOCS, QUERIES as PARAPHRASE_QUERIES

CODE_DOCS = [
    "Error code E4017 means the printer paper tray is empty.",
    "Error code E4071 means the printer is overheating.",
    "Error code E7041 means the printer ink cartridge is not recognized.",
    "Order #88213 was shipped to Berlin on Monday.",
    "Order #88231 was cancelled by the customer.",
    "Order #82831 is waiting for payment.",
    "The XR-200 router supports WPA3 encryption.",
    "The XR-220 router has four ethernet ports.",
]
DOCS = BASE_DOCS + CODE_DOCS
o = len(BASE_DOCS)                       # offset of the code docs
EXACT_QUERIES = [
    ("what does E4071 mean", {o + 1}),
    ("printer error E7041", {o + 2}),
    ("E4017", {o + 0}),
    ("status of order 88231", {o + 4}),
    ("order 82831", {o + 5}),
    ("XR-220 ports", {o + 7}),
]

def tok(s):
    return [w.strip(".,?!'#").lower() for w in s.split()]

bm25 = BM25Okapi([tok(d) for d in DOCS])
embedder = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")
reranker = CrossEncoder("cross-encoder/ms-marco-MiniLM-L6-v2")
D = embedder.encode(DOCS, normalize_embeddings=True)

def bm25_rank(q):
    return list(np.argsort(-bm25.get_scores(tok(q))))

def dense_rank(q):
    return list(np.argsort(-(D @ embedder.encode(q, normalize_embeddings=True))))

def rrf(rankings, weights=None, k=60):
    """Reciprocal Rank Fusion: score = sum over lists of weight / (k + rank)."""
    weights = weights or [1.0] * len(rankings)
    scores = {}
    for ranking, w in zip(rankings, weights):
        for rank, doc in enumerate(ranking, start=1):
            scores[doc] = scores.get(doc, 0) + w / (k + rank)
    return sorted(scores, key=scores.get, reverse=True)

def hybrid_rank(q):
    return rrf([bm25_rank(q), dense_rank(q)])

def weighted_hybrid_rank(q):
    return rrf([bm25_rank(q), dense_rank(q)], weights=[1.0, 3.0], k=10)

def reranked(q, top_n=10):
    candidates = hybrid_rank(q)[:top_n]
    scores = reranker.predict([(q, DOCS[i]) for i in candidates])
    return [candidates[i] for i in np.argsort(-scores)]

def mrr(rank_fn, queries):
    total = 0
    for q, relevant in queries:
        total += next((1 / p for p, d in enumerate(rank_fn(q), 1) if d in relevant), 0)
    return total / len(queries)

print(f"{'method':24s}{'paraphrase':>12s}{'exact-term':>12s}{'all':>8s}")
for name, fn in [("BM25", bm25_rank), ("Dense", dense_rank),
                 ("Hybrid (RRF)", hybrid_rank), ("Hybrid (weighted RRF)", weighted_hybrid_rank),
                 ("Hybrid + cross-encoder", reranked)]:
    a, b = mrr(fn, PARAPHRASE_QUERIES), mrr(fn, EXACT_QUERIES)
    both = mrr(fn, PARAPHRASE_QUERIES + EXACT_QUERIES)
    print(f"{name:24s}{a:>12.3f}{b:>12.3f}{both:>8.3f}")
```
<!-- /include -->

**What you should see:**

```
method                    paraphrase  exact-term     all
BM25                           0.494       1.000   0.611
Dense                          0.950       0.889   0.936
Hybrid (RRF)                   0.651       1.000   0.731
Hybrid (weighted RRF)          0.917       1.000   0.936
Hybrid + cross-encoder         0.917       1.000   0.936
```

This table teaches more than a "hybrid always wins" story would:
- **Dense** is great on paraphrases but confuses near-identical codes.
- **BM25** is perfect on exact codes and weak on paraphrases.
- **Plain RRF** fixes codes but lets the weak BM25 ranking drag paraphrase quality down.
- **Weighted RRF** (trust dense 3× more) keeps both strengths: perfect on codes, close to dense on paraphrases.
- The **reranker** brings the plain-RRF candidates back up, matching weighted RRF.

On a dataset this small several pipelines tie overall; on real traffic with a mix of query types, hybrid + reranking is the robust default. **Tune weights and k on your evaluation set (Chapter 7).**

## 8.6 Other retrieval improvements

- **Query rewriting**: use an LLM to turn a chatty question into a search query, or into several queries (multi-query).
- **HyDE**: generate a hypothetical answer and embed *that* (answers resemble documents more than questions do).
- **Metadata filters**: restrict by date, product, permissions (Chapter 12).
- **Contextual chunk headers**: prefix chunks with document title and section; or have an LLM write a one-line context for each chunk before embedding.
- **Diversity (MMR)**: avoid returning five near-duplicate chunks.

## Key takeaways

- Chunk along natural boundaries and keep chunks self-contained.
- Hybrid search covers both meaning (dense) and exact terms (BM25); weight the fusion.
- Rerank the top candidates with a cross-encoder for precision.
- Evaluate per query type — a change can help one type and hurt another.

## Exercises

1. Change `max_sentences` in `sentence_chunks` to 1 and 4. Which gives the best score for the business-class question? Why might the best size be different for an LLM prompt?
2. Sweep the dense weight in weighted RRF from 1 to 5 and plot MRR for each query type.
3. Rerank the **dense** top-10 instead of the hybrid top-10. What changes on exact-term queries?
