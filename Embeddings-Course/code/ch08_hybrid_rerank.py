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
