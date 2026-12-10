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
