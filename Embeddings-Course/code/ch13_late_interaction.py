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
