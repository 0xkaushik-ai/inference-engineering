"""Chapter 12: updating an index and versioning the embedding model.

1. Add / update / delete documents by ID (FAISS IndexIDMap2).
2. Store the model name with the index and check it at query time:
   querying an index with a *different* model silently degrades results.
"""
import faiss
import numpy as np
from sentence_transformers import SentenceTransformer
from data import DOCS, QUERIES

INDEX_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
model = SentenceTransformer(INDEX_MODEL)

# 1. CRUD by ID ---------------------------------------------------------------
index = faiss.IndexIDMap2(faiss.IndexFlatIP(384))
ids = np.arange(1000, 1000 + len(DOCS), dtype=np.int64)     # your own database IDs
index.add_with_ids(model.encode(DOCS, normalize_embeddings=True), ids)
print("Vectors in index:", index.ntotal)

index.remove_ids(np.array([1000], dtype=np.int64))            # delete doc 1000
new_text = "Cats are curious pets that nap for most of the day."
index.remove_ids(np.array([1001], dtype=np.int64))            # update = delete + re-add
index.add_with_ids(model.encode([new_text], normalize_embeddings=True), np.array([1001]))
print("After delete + update:", index.ntotal, "vectors")

_, found = index.search(model.encode(["sleepy kitty"], normalize_embeddings=True), 1)
print("Search 'sleepy kitty' ->", int(found[0][0]), "(the updated document)")

# 2. Model versioning ----------------------------------------------------------
metadata = {"model": INDEX_MODEL, "dim": 384, "normalized": True}

def hit_at_1(query_model_name):
    if query_model_name != metadata["model"]:
        print(f"  WARNING: index built with {metadata['model']}, query uses {query_model_name}")
    m = SentenceTransformer(query_model_name)
    D = model.encode(DOCS, normalize_embeddings=True)                 # index vectors
    Q = m.encode([q for q, _ in QUERIES], normalize_embeddings=True)  # query vectors
    best = (Q @ D.T).argmax(axis=1)
    return np.mean([b in rel for b, (_, rel) in zip(best, QUERIES)])

print(f"\nSame model for index and queries:  hit@1 = {hit_at_1(INDEX_MODEL):.2f}")
print(f"Different model (same dim 384!):   hit@1 = {hit_at_1('BAAI/bge-small-en-v1.5'):.2f}")
print("Both models output 384 numbers, so nothing crashes: quality just silently drops\n"
      "(often much further than here). Changing models means re-embedding the whole corpus.")
