# Chapter 15 — Capstone: A Complete, Evaluated Retrieval System

> **Level:** 🔴 Senior · **Goal:** combine everything into one small but production-shaped system, then extend it.

## 15.1 What we build

```
handbook + 40 docs ──► sentence chunking ──► embed (cached on disk, fingerprinted by model + content)
                                                    │
question ──► BM25 ranking ─┐                        │
         └─► dense ranking ┴──► weighted RRF ──► top 10 ──► cross-encoder rerank ──► top 3 passages
                                                                      │
                                            evaluation: hit@1, MRR, latency on labeled questions
```

Concepts used: embeddings and normalization (Ch. 1–4), semantic search (Ch. 5), evaluation (Ch. 7), chunking + hybrid + reranking (Ch. 8), serving concerns like caching and versioning (Ch. 11–12).

## 15.2 The code

<!-- include: ch15_capstone.py -->
```python
# code/ch15_capstone.py
"""Chapter 15 capstone: a complete, evaluated retrieval system.

Pipeline:  chunk -> embed (cached to disk, model-versioned) -> hybrid retrieval
           (BM25 + dense, weighted RRF) -> cross-encoder rerank -> answer passages
Usage:
    python ch15_capstone.py                      # run the evaluation
    python ch15_capstone.py "can I fly business class?"   # ask a question
"""
import hashlib
import re
import sys
import time
from pathlib import Path
import numpy as np
from rank_bm25 import BM25Okapi
from sentence_transformers import SentenceTransformer, CrossEncoder
from data import DOCS, HANDBOOK

EMBED_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
RERANK_MODEL = "cross-encoder/ms-marco-MiniLM-L6-v2"
CACHE = Path("ch15_index_cache.npz")

def tokenize(text):
    return [w.strip(".,?!'#").lower() for w in text.split()]

def chunk(text, max_sentences=2):
    sentences = re.split(r"(?<=[.!?])\s+", " ".join(text.split()))
    return [" ".join(sentences[i:i + max_sentences]) for i in range(0, len(sentences), max_sentences)]

class SearchSystem:
    def __init__(self, passages):
        self.passages = passages
        self.embedder = SentenceTransformer(EMBED_MODEL)
        self.reranker = CrossEncoder(RERANK_MODEL)
        self.bm25 = BM25Okapi([tokenize(p) for p in passages])
        self.vectors = self._load_or_embed()

    def _load_or_embed(self):
        # Re-use cached vectors only if model AND content are unchanged.
        content = hashlib.sha256("\n".join(self.passages).encode()).hexdigest()[:16]
        fingerprint = f"{EMBED_MODEL}|{content}"
        if CACHE.exists():
            data = np.load(CACHE, allow_pickle=False)
            if str(data["fingerprint"]) == fingerprint:
                print("Loaded cached embeddings.")
                return data["vectors"]
        vectors = self.embedder.encode(self.passages, normalize_embeddings=True, batch_size=64)
        np.savez(CACHE, vectors=vectors, fingerprint=fingerprint)
        print(f"Embedded {len(self.passages)} passages and cached them.")
        return vectors

    def search(self, query, k=3, candidates=10):
        dense = np.argsort(-(self.vectors @ self.embedder.encode(query, normalize_embeddings=True)))
        sparse = np.argsort(-self.bm25.get_scores(tokenize(query)))
        fused = {}
        for ranking, weight in [(sparse, 1.0), (dense, 3.0)]:     # weighted RRF
            for rank, i in enumerate(ranking[:50], start=1):
                fused[int(i)] = fused.get(int(i), 0) + weight / (10 + rank)
        top = sorted(fused, key=fused.get, reverse=True)[:candidates]
        scores = self.reranker.predict([(query, self.passages[i]) for i in top])
        order = np.argsort(-scores)[:k]
        return [(self.passages[top[i]], float(scores[i])) for i in order]

EVAL = [  # (question, a phrase the correct passage must contain)
    ("can I fly business class on a long trip?", "Business class"),
    ("how many days can I work from home?", "remotely"),
    ("deadline for submitting expenses", "thirty days"),
    ("rules for password length", "twelve characters"),
    ("how long does a kitty snooze", "sixteen hours"),
    ("wifi keeps disconnecting", "router"),
]

def evaluate(system):
    hits, mrr, t = 0, 0.0, time.perf_counter()
    for question, must_contain in EVAL:
        results = system.search(question, k=5)
        ranks = [r for r, (p, _) in enumerate(results, 1) if must_contain.lower() in p.lower()]
        hits += bool(ranks and ranks[0] == 1)
        mrr += 1 / ranks[0] if ranks else 0
    ms = (time.perf_counter() - t) / len(EVAL) * 1000
    print(f"hit@1 = {hits}/{len(EVAL)}   MRR = {mrr / len(EVAL):.3f}   latency ~ {ms:.0f} ms/query")

if __name__ == "__main__":
    system = SearchSystem(chunk(HANDBOOK) + DOCS)
    if len(sys.argv) > 1:
        for passage, score in system.search(" ".join(sys.argv[1:])):
            print(f"{score:6.2f}  {passage}")
    else:
        evaluate(system)
```
<!-- /include -->

## 15.3 Running it

```bash
cd Embeddings-Course/code
python ch15_capstone.py                                  # evaluation
python ch15_capstone.py "how many days can I work remotely"
```

**What you should see:**

```
Embedded 46 passages and cached them.
hit@1 = 6/6   MRR = 1.000   latency ~ 52 ms/query
```

Run it again — it now prints `Loaded cached embeddings.`: the vectors are reused because the **fingerprint** (model name + hash of the content) matches. Change one passage or the model and it re-embeds automatically: a tiny version of Chapter 12's versioning discipline.

Asking a question:

```
  5.67  Unused holiday days can be carried over until the end of March of the following year.
        Employees may work remotely up to three days per week with manager approval.
 -9.77  Adults should aim for seven to nine hours of sleep each night.
 -9.82  The office is open from 7 am to 8 pm on weekdays and closed on public holidays. ...
```

The reranker's score gap (5.67 vs −9.77) shows high confidence in the first passage — reranker scores are much better at telling "relevant" from "not relevant" than raw embedding similarity.

## 15.4 Extension projects (pick several)

| # | Extension | Skills practised |
|---|---|---|
| 1 | Replace the NumPy search with a FAISS HNSW index; measure recall vs exact | Ch. 6 |
| 2 | Grow the evaluation set to 30+ questions, including exact-term ones; add Recall@5 and nDCG | Ch. 7 |
| 3 | Add metadata (topic, date) and pre-filtering to `search()` | Ch. 12 |
| 4 | Store int8 or binary vectors and rescore with float32; compare quality and size | Ch. 10 |
| 5 | Wrap `SearchSystem` in the FastAPI server from Chapter 11 with micro-batching | Ch. 11 |
| 6 | Fine-tune the embedder on 50 synthetic (question, passage) pairs; compare before/after | Ch. 9 |
| 7 | Send the top-3 passages to an LLM to produce an answer with citations (RAG) | Ch. 8 |
| 8 | Load the passages into pgvector or Qdrant instead of memory | Ch. 12 |
| 9 | Swap the embedder for `BAAI/bge-small-en-v1.5` (remember the query prefix!) and evaluate | Ch. 4, 7 |
| 10 | Write a design doc for scaling this to 10M documents | Ch. 14 |

## 15.5 Self-assessment checklist

You've mastered the course when you can:

- [ ] Explain what an embedding is and why cosine = dot product on normalized vectors.
- [ ] Build semantic search and explain when keyword search beats it.
- [ ] Choose and tune an ANN index for a recall target.
- [ ] Build an evaluation set and pick a model with numbers, not leaderboards.
- [ ] Design chunking, hybrid retrieval and reranking for a RAG system.
- [ ] Fine-tune an embedding model with in-batch and hard negatives.
- [ ] Compress embeddings 4–32× with quantization/MRL and recover quality with rescoring.
- [ ] Serve embeddings with micro-batching, caching and versioning.
- [ ] Run a safe re-embedding migration and size a system's cost.

## Key takeaways

- A good retrieval system is a pipeline: chunk → embed → hybrid retrieve → rerank → evaluate.
- Version and cache embeddings by model + content.
- Every change should be judged by the evaluation set.
