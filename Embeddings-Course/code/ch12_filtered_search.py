"""Chapter 12: metadata filtering: post-filtering vs pre-filtering.

Query: "how much sleep do I need", but only within the 'pets' topic.
Post-filter: search the top-k of everything, then drop non-matching results.
             With a selective filter you may get fewer than k results (or none).
Pre-filter : restrict the search to matching IDs from the start (FAISS IDSelector).
"""
import faiss
import numpy as np
from sentence_transformers import SentenceTransformer
from data import DOCS, TOPICS

model = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")
emb = model.encode(DOCS, normalize_embeddings=True)
index = faiss.IndexFlatIP(emb.shape[1])
index.add(emb)

query, topic, k = "how much sleep do I need", "pets", 3
q = model.encode([query], normalize_embeddings=True)

_, ids = index.search(q, k)
post = [i for i in ids[0] if TOPICS[i] == topic]
print(f"Post-filter (top-{k} overall, then keep '{topic}'): {len(post)} result(s)")
for i in post:
    print("   ", DOCS[i])

allowed = np.array([i for i, t in enumerate(TOPICS) if t == topic], dtype=np.int64)
params = faiss.SearchParameters(sel=faiss.IDSelectorBatch(allowed))
scores, ids = index.search(q, k, params=params)
print(f"\nPre-filter (search only '{topic}' docs): {len(ids[0])} result(s)")
for s, i in zip(scores[0], ids[0]):
    print(f"    {s:.3f}  {DOCS[i]}")

print("\nTip: post-filtering with a larger k ('over-fetch') is a cheap middle ground; "
      "vector databases\n(Qdrant, pgvector, Weaviate...) implement filtered HNSW so "
      "pre-filtering stays fast.")
