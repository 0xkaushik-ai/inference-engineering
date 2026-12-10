"""Chapter 7: measuring retrieval quality with Recall@k, MRR and nDCG@k.

Never pick an embedding model by leaderboard alone: build a small labeled set
from YOUR data and measure.
"""
import numpy as np
from rank_bm25 import BM25Okapi
from sentence_transformers import SentenceTransformer
from data import DOCS, QUERIES

def recall_at_k(ranking, relevant, k):
    return len(set(ranking[:k]) & relevant) / len(relevant)

def reciprocal_rank(ranking, relevant):
    for pos, doc in enumerate(ranking, start=1):
        if doc in relevant:
            return 1.0 / pos
    return 0.0

def ndcg_at_k(ranking, relevant, k):
    dcg = sum(1 / np.log2(pos + 1) for pos, d in enumerate(ranking[:k], 1) if d in relevant)
    ideal = sum(1 / np.log2(pos + 1) for pos in range(1, min(len(relevant), k) + 1))
    return dcg / ideal

def evaluate(name, rank_fn):
    r1, r5, mrr, ndcg = [], [], [], []
    for query, relevant in QUERIES:
        ranking = rank_fn(query)
        r1.append(recall_at_k(ranking, relevant, 1))
        r5.append(recall_at_k(ranking, relevant, 5))
        mrr.append(reciprocal_rank(ranking, relevant))
        ndcg.append(ndcg_at_k(ranking, relevant, 10))
    print(f"{name:32s} R@1 {np.mean(r1):.2f}  R@5 {np.mean(r5):.2f}  "
          f"MRR {np.mean(mrr):.3f}  nDCG@10 {np.mean(ndcg):.3f}")

tok = lambda s: [w.strip(".,?!'").lower() for w in s.split()]
bm25 = BM25Okapi([tok(d) for d in DOCS])
evaluate("BM25 (keywords)", lambda q: list(np.argsort(-bm25.get_scores(tok(q)))))

for name, prefix in [("sentence-transformers/all-MiniLM-L6-v2", ""),
                     ("BAAI/bge-small-en-v1.5",
                      "Represent this sentence for searching relevant passages: ")]:
    model = SentenceTransformer(name)
    D = model.encode(DOCS, normalize_embeddings=True)
    evaluate(name.split("/")[1],
             lambda q: list(np.argsort(-(D @ model.encode(prefix + q, normalize_embeddings=True)))))
