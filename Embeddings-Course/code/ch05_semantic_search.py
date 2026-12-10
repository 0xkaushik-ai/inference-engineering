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
