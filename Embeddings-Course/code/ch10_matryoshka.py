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
