# Chapter 12 — Vector Databases in Production

> **Level:** 🔴 Senior · **Goal:** run vector search as a reliable data system: filtering, updates, versioning, scaling.

## 12.1 What a vector database adds to an ANN index

A FAISS index is an algorithm in memory. A vector database adds:

| Capability | Why you need it |
|---|---|
| Persistence, backups, replication | Survive restarts and failures |
| Metadata storage + **filtering** | "Only documents this user may see", "only 2025", "only product=X" |
| CRUD by ID | Documents change and get deleted |
| Hybrid search (keyword + vector) | Chapter 8 |
| Sharding and horizontal scaling | Beyond one machine's RAM |
| Multi-tenancy, access control | Isolation between customers |
| APIs, monitoring | Operations |

Options include dedicated systems (Qdrant, Weaviate, Milvus, Pinecone, Chroma, LanceDB, Vespa), vector features in existing databases (**pgvector** for PostgreSQL, Elasticsearch/OpenSearch, MongoDB, Redis, SQLite extensions), and libraries (FAISS, hnswlib, ScaNN, USearch).

**Senior advice:** if you already run PostgreSQL and have under tens of millions of vectors, **pgvector** keeps vectors next to your data with transactions and joins — often the simplest correct choice. Reach for a dedicated system when scale, filtering performance or operational features demand it.

## 12.2 Filtering: pre-filter vs post-filter

<!-- include: ch12_filtered_search.py -->
```python
# code/ch12_filtered_search.py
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
```
<!-- /include -->

**What you should see:**

```
Post-filter (top-3 overall, then keep 'pets'): 1 result(s)
    Cats are independent pets that sleep up to sixteen hours a day.

Pre-filter (search only 'pets' docs): 3 result(s)
    0.420  Cats are independent pets that sleep up to sixteen hours a day.
    0.005  Dogs need daily walks and enjoy playing fetch in the park.
    -0.031  A kitten should visit the veterinarian for vaccinations in its first months.
```

- **Post-filtering** asked for 3 results and got 1 — the filter removed the rest. With very selective filters (one user's documents out of millions) you can get **zero** results.
- **Pre-filtering** restricts the search to allowed IDs and always fills the result list.
- With HNSW, naive pre-filtering can break graph traversal when few nodes are allowed; good vector databases implement **filter-aware HNSW** and switch to brute force over the allowed set when it is small.
- **Security**: permission filters must be enforced in the retrieval layer, not by the LLM afterwards.

## 12.3 Updates, deletes and model versions

<!-- include: ch12_index_updates_and_versions.py -->
```python
# code/ch12_index_updates_and_versions.py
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
```
<!-- /include -->

**What you should see:**

```
Vectors in index: 40
After delete + update: 39 vectors
Search 'sleepy kitty' -> 1001 (the updated document)

Same model for index and queries:  hit@1 = 0.90
Different model (same dim 384!):   hit@1 = 0.65
Both models output 384 numbers, so nothing crashes: quality just silently drops ...
```

Lessons:
- Use **your own stable IDs** (database primary keys) so you can update and delete.
- In ANN indexes, deletes are often **tombstones** cleaned up by periodic compaction/rebuilds — monitor index health.
- **Store the model name/version with the index** and check it at query time. A model mismatch doesn't crash; it silently ruins quality.

## 12.4 Changing the embedding model (re-embedding)

Every model change (new version, fine-tune, provider change) requires re-embedding the whole corpus. A safe migration:

```
1. Create index v2 alongside v1 (dual-write new/changed docs to both)
2. Backfill: re-embed all documents into v2 (batch job, checkpointed)
3. Evaluate v2 offline (Chapter 7) and shadow real queries
4. Switch reads to v2 (feature flag / gradual rollout); keep v1 for rollback
5. Delete v1 after a safe period
```

Budget for this from the start: storage for two indexes during migration, and embedding compute for the full corpus (Chapter 14's calculator).

## 12.5 Scaling out

- **Sharding**: split vectors across machines (by hash, tenant or time); query all shards in parallel and merge top-k.
- **Replication**: copies of each shard for availability and read throughput.
- **Tiering**: hot data in RAM, cold data on SSD (DiskANN-style indexes, compressed vectors with on-disk rescoring — Chapter 10).
- **Multi-tenancy**: one collection with a tenant filter (simple; noisy-neighbour risk) vs one collection/partition per tenant (isolation; overhead with many small tenants).

## 12.6 Freshness and consistency

- How fast must a new document become searchable? (Seconds → streaming ingestion; hours → batch.)
- Embedding is a step in your ingestion pipeline: changes → chunk → embed → upsert. Make it **idempotent** (re-processing the same document gives the same IDs) so retries are safe.
- Keep the **source of truth** (original text) in your main database; the vector index can always be rebuilt from it.

## Key takeaways

- A vector DB = ANN index + persistence, metadata filtering, CRUD, scaling and operations.
- Prefer pre-filtering (filter-aware ANN); enforce permissions in retrieval.
- Version embeddings with the model name; migrations require a full re-embed with a dual-index rollout.
- Keep original text as the source of truth so indexes are rebuildable.

## Exercises

1. In `ch12_filtered_search.py`, implement "over-fetch" post-filtering: search top-20, filter, keep 3. When does it still fail?
2. Install PostgreSQL + pgvector (or use Docker) and load the 40 documents. Write the SQL for a filtered top-3 search.
3. Write a migration script that builds a v2 index with `BAAI/bge-small-en-v1.5` alongside v1 and compares their evaluation scores before switching.
