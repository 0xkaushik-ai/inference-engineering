# Chapter 5 — Building Semantic Search From Scratch

> **Level:** 🟢 Junior · **Goal:** build a working semantic search engine and see where it beats keyword search.

## 5.1 The two phases

```
INDEXING (once, offline)                 QUERYING (every request, online)
documents ──► embed ──► store vectors     query ──► embed ──► score vs all vectors ──► top-k
```

- **Indexing** is a batch job: embed every document once and store the matrix.
- **Querying** must be fast: embed one short query, one matrix product, sort.

## 5.2 A search engine in ~20 lines

<!-- include: ch05_semantic_search.py -->
```python
# code/ch05_semantic_search.py
"""Chapter 5: a complete semantic search engine in ~20 lines.

Index once (embed all docs), then for each query: embed it, score every doc,
return the top-k.
"""
import numpy as np
from sentence_transformers import SentenceTransformer
from data import DOCS

model = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")
index = model.encode(DOCS, normalize_embeddings=True)       # (n_docs, dim), done once

def search(query, k=3):
    q = model.encode(query, normalize_embeddings=True)
    scores = index @ q                                       # cosine similarity
    top = np.argsort(-scores)[:k]
    return [(int(i), float(scores[i]), DOCS[i]) for i in top]

for query in ["how long does a kitty snooze",
              "wifi keeps disconnecting",
              "why does the sea rise and fall"]:
    print(f"\nQuery: {query}")
    for i, score, text in search(query):
        print(f"  [{i:2d}] {score:.3f}  {text}")
```
<!-- /include -->

**What you should see:**

```
Query: how long does a kitty snooze
  [ 0] 0.548  Cats are independent pets that sleep up to sixteen hours a day.
  [ 2] 0.386  A kitten should visit the veterinarian for vaccinations in its first months.
  [16] 0.282  Adults should aim for seven to nine hours of sleep each night.

Query: wifi keeps disconnecting
  [12] 0.445  Restart your router if your home internet connection keeps dropping.
...
```

"kitty snooze" shares **no words** with "Cats … sleep", yet it is found first.

Notes:
- `np.argsort(-scores)[:k]` sorts everything; for large collections use `np.argpartition` (Chapter 6).
- The document matrix is computed once; only the query is embedded per request.

## 5.3 Keyword search vs semantic search

**BM25** is the classic keyword ranking algorithm (used by Elasticsearch, OpenSearch, Lucene). It scores documents by how many query words they contain, weighted by how rare each word is, with document-length normalization.

<!-- include: ch05_keyword_vs_semantic.py -->
```python
# code/ch05_keyword_vs_semantic.py
"""Chapter 5: keyword search (BM25) vs semantic search on the same queries.

Our queries use different words than the documents ("kitty" vs "cats"),
so keyword search struggles. Semantic search matches meaning.
Hit@1 = fraction of queries whose correct document is ranked first.
"""
import numpy as np
from rank_bm25 import BM25Okapi
from sentence_transformers import SentenceTransformer
from data import DOCS, QUERIES

def tokenize(text):
    return [w.strip(".,?!'").lower() for w in text.split()]

bm25 = BM25Okapi([tokenize(d) for d in DOCS])
model = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")
doc_emb = model.encode(DOCS, normalize_embeddings=True)

bm25_hits = sem_hits = 0
for query, relevant in QUERIES:
    bm25_top = int(np.argmax(bm25.get_scores(tokenize(query))))
    sem_top = int(np.argmax(doc_emb @ model.encode(query, normalize_embeddings=True)))
    bm25_hits += bm25_top in relevant
    sem_hits += sem_top in relevant
    mark = lambda ok: "✓" if ok else "✗"
    print(f"{query:45s} BM25 {mark(bm25_top in relevant)}  semantic {mark(sem_top in relevant)}")

n = len(QUERIES)
print(f"\nHit@1  BM25: {bm25_hits}/{n}   semantic: {sem_hits}/{n}")
```
<!-- /include -->

**What you should see:**

```
how long does a kitty snooze                  BM25 ✗  semantic ✓
my young cat needs shots                      BM25 ✗  semantic ✓
...
money saved for unexpected costs             BM25 ✗  semantic ✗
...
full body workout that is easy on the joints  BM25 ✓  semantic ✗

Hit@1  BM25: 8/20   semantic: 18/20
```

Our test queries were written with **different words than the documents** on purpose, which is where semantic search shines. But look at the last line: there are queries where BM25 wins. Keyword search is still better for:
- exact identifiers (error codes, SKUs, order numbers, names),
- rare technical terms the embedding model never learned,
- queries where the user really means "this exact word".

That is why production systems combine both — **hybrid search** (Chapter 8).

## 5.4 What a real system adds

Our 40-document toy keeps everything in a NumPy array. Real systems add:

| Need | Solution | Chapter |
|---|---|---|
| Millions/billions of vectors | Approximate nearest-neighbour indexes (HNSW, IVF) | 6 |
| Knowing if it's good | Evaluation metrics and test sets | 7 |
| Long documents | Chunking | 8 |
| Better ranking | Hybrid search + reranking | 8 |
| Domain jargon | Fine-tuning | 9 |
| Memory cost | Quantization, fewer dimensions | 10 |
| Throughput | Batching, serving | 11 |
| Filters, updates, persistence | Vector databases | 12 |

## Key takeaways

- Semantic search = embed documents once, embed the query, score with one matrix product, take the top-k.
- It finds matches **without shared words**; keyword search finds **exact terms**.
- Neither wins everywhere — measure, and usually combine them.

## Exercises

1. Add 10 documents of your own to `data.py` and write 5 queries for them. Does semantic search find them?
2. Write a query that BM25 gets right and semantic search gets wrong. What kind of query is it?
3. Change the search to return only results with score above a threshold. Why is choosing that threshold hard? (Hint: Chapter 2.)
