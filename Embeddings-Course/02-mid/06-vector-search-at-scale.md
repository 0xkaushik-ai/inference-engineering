# Chapter 6 — Vector Search at Scale: Exact vs Approximate

> **Level:** 🟡 Mid · **Goal:** understand how vector search scales to millions/billions of vectors, and the recall–speed–memory trade-off of ANN indexes.

## 6.1 Exact search and its cost

Exact (brute-force, "flat") search computes the score against **every** vector. It's perfectly accurate and, thanks to fast matrix math, surprisingly good up to ~1M vectors. But cost grows linearly with collection size, and memory is `n × dim × 4 bytes` in float32.

<!-- include: ch06_bruteforce_numpy.py -->
```python
# code/ch06_bruteforce_numpy.py
"""Chapter 6: exact (brute-force) vector search and what it costs.

Exact search = one matrix multiply against every vector. Simple and perfectly
accurate, but cost grows linearly with the number of vectors.
"""
import time
import numpy as np

rng = np.random.default_rng(0)
dim, k = 384, 10

def unit(x):
    return x / np.linalg.norm(x, axis=-1, keepdims=True)

for n in [10_000, 100_000, 300_000]:
    db = unit(rng.normal(size=(n, dim)).astype(np.float32))
    queries = unit(rng.normal(size=(100, dim)).astype(np.float32))

    t = time.perf_counter()
    for q in queries:                                   # one query at a time
        scores = db @ q
        top = np.argpartition(-scores, k)[:k]           # O(n), cheaper than full sort
        top = top[np.argsort(-scores[top])]
    single = (time.perf_counter() - t) / len(queries) * 1000

    t = time.perf_counter()
    scores = queries @ db.T                             # all 100 queries in one GEMM
    top_batch = np.argpartition(-scores, k, axis=1)[:, :k]
    batched = (time.perf_counter() - t) / len(queries) * 1000

    print(f"n={n:>7,}  memory={db.nbytes/1e6:7.1f} MB  "
          f"{single:6.2f} ms/query (one by one)  {batched:6.2f} ms/query (batched)")

print("\nMemory = n x dim x 4 bytes. 100M vectors x 384 dims = 154 GB: "
      "that is why chapter 6 introduces approximate indexes and chapter 10 compression.")
```
<!-- /include -->

**What you should see** (laptop CPU; your numbers will differ):

```
n= 10,000  memory=   15.4 MB    0.47 ms/query (one by one)    0.12 ms/query (batched)
n=100,000  memory=  153.6 MB    4.08 ms/query (one by one)    1.04 ms/query (batched)
n=300,000  memory=  460.8 MB   13.06 ms/query (one by one)    2.81 ms/query (batched)
```

Two lessons: time grows linearly with `n`, and **batching queries** turns many matrix–vector products into one matrix–matrix product (much more efficient — the same principle as in LLM inference).

Rule of thumb: exact search is fine up to roughly 10⁵–10⁶ vectors (or more on a GPU). Beyond that, or with tight latency budgets, use an **approximate nearest neighbour (ANN)** index.

## 6.2 The main ANN index families

### HNSW (Hierarchical Navigable Small World) — graph-based
Each vector is a node linked to its nearest neighbours, in several layers (sparse top layers for long jumps, dense bottom layer for precision). Search = greedy walk through the graph.

```
layer 2:   A ─────────────── F
layer 1:   A ───── C ─────── F ───── H
layer 0:   A ─ B ─ C ─ D ─ E ─ F ─ G ─ H ─ I     (each node links to ~2M neighbours)
```

- Parameters: `M` (links per node: memory vs quality), `efConstruction` (build quality), **`efSearch`** (query-time accuracy vs speed).
- ✅ Excellent recall/latency, supports incremental inserts. ❌ Extra memory for the graph, slow to build at huge scale, deletes are awkward.
- The default in most vector databases.

### IVF (Inverted File) — clustering-based
Cluster all vectors with k-means into `nlist` cells. At query time, only search the **`nprobe`** closest cells.

- ✅ Small memory overhead, fast build, easy to shard. ❌ Needs training (k-means); recall drops if `nprobe` is too small.

### PQ (Product Quantization) — compression
Split each vector into `m` sub-vectors and replace each with the id of its nearest centroid (1 byte). A 128-dim float32 vector (512 bytes) becomes 16 bytes.

- ✅ 10–60× less memory. ❌ Approximate distances → lower recall, usually fixed by **re-ranking** candidates with the exact vectors.

Combinations are common: **IVF-PQ** (billion-scale on modest RAM), **HNSW + PQ/SQ**, **DiskANN** (graph on SSD).

## 6.3 Benchmark: FAISS indexes side by side

[FAISS](https://github.com/facebookresearch/faiss) is Meta's library for vector search, used inside many systems. We build each index on 100,000 clustered 128-dim vectors and measure **recall@10** — the fraction of the true top-10 that the index finds.

<!-- include: ch06_faiss_indexes.py -->
```python
# code/ch06_faiss_indexes.py
"""Chapter 6: approximate nearest neighbour (ANN) indexes with FAISS.

We compare exact search with HNSW (graph), IVF (clustering) and IVF-PQ
(clustering + compression) on 100k synthetic clustered vectors.
recall@10 = fraction of the true top-10 that the index returns.
"""
import time
import numpy as np
import faiss

rng = np.random.default_rng(0)
n, dim, nq, k = 100_000, 128, 500, 10

# Clustered data looks more like real embeddings than uniform noise
centers = rng.normal(size=(500, dim))
db = centers[rng.integers(0, 500, n)] + 0.5 * rng.normal(size=(n, dim))
queries = centers[rng.integers(0, 500, nq)] + 0.5 * rng.normal(size=(nq, dim))
db = (db / np.linalg.norm(db, axis=1, keepdims=True)).astype(np.float32)
queries = (queries / np.linalg.norm(queries, axis=1, keepdims=True)).astype(np.float32)

exact = faiss.IndexFlatIP(dim)
exact.add(db)
_, truth = exact.search(queries, k)

def recall(found):
    return np.mean([len(set(f) & set(t)) / k for f, t in zip(found, truth)])

def evaluate(name, index, train=False, **params):
    t = time.perf_counter()
    if train:
        index.train(db)
    index.add(db)
    build = time.perf_counter() - t
    for attr, value in params.items():
        faiss.ParameterSpace().set_index_parameter(index, attr, value)
    t = time.perf_counter()
    _, found = index.search(queries, k)
    ms = (time.perf_counter() - t) / nq * 1000
    size = faiss.serialize_index(index).nbytes / 1e6
    print(f"{name:28s} build {build:5.1f}s  {ms:6.3f} ms/query  "
          f"recall@10 {recall(found):.3f}  size {size:6.1f} MB")

evaluate("Flat (exact)", faiss.IndexFlatIP(dim))
evaluate("HNSW32, efSearch=16", faiss.IndexHNSWFlat(dim, 32, faiss.METRIC_INNER_PRODUCT), efSearch=16)
evaluate("HNSW32, efSearch=128", faiss.IndexHNSWFlat(dim, 32, faiss.METRIC_INNER_PRODUCT), efSearch=128)
for nprobe in [1, 8, 32]:
    q = faiss.IndexFlatIP(dim)
    evaluate(f"IVF1024, nprobe={nprobe}",
             faiss.IndexIVFFlat(q, dim, 1024, faiss.METRIC_INNER_PRODUCT), train=True, nprobe=nprobe)
q = faiss.IndexFlatIP(dim)
evaluate("IVF1024+PQ16, nprobe=32",
         faiss.IndexIVFPQ(q, dim, 1024, 16, 8, faiss.METRIC_INNER_PRODUCT), train=True, nprobe=32)

# PQ alone compresses 512 bytes -> 16 bytes per vector and loses a lot of recall.
# Standard fix: fetch more candidates with PQ, then re-rank them with exact vectors.
q = faiss.IndexFlatIP(dim)
refined = faiss.IndexRefineFlat(faiss.IndexIVFPQ(q, dim, 1024, 16, 8, faiss.METRIC_INNER_PRODUCT))
refined.k_factor = 20                    # re-rank 20 x k candidates exactly
evaluate("IVF-PQ16 + exact re-rank", refined, train=True, nprobe=32)
print("(the re-rank version keeps the full vectors too, so its size includes them; in "
      "practice they can live on disk/SSD)")

print("\nTrade-off: every index buys speed or memory with some recall. Tune "
      "efSearch / nprobe to reach your recall target.")
```
<!-- /include -->

**What you should see** (approximately):

```
Flat (exact)                 build   0.0s   0.228 ms/query  recall@10 1.000  size   51.2 MB
HNSW32, efSearch=16          build   1.4s   0.013 ms/query  recall@10 0.938  size   78.4 MB
HNSW32, efSearch=128         build   1.2s   0.011 ms/query  recall@10 0.992  size   78.4 MB
IVF1024, nprobe=1            build   3.0s   0.007 ms/query  recall@10 0.807  size   52.5 MB
IVF1024, nprobe=8            build   3.1s   0.008 ms/query  recall@10 1.000  size   52.5 MB
IVF1024, nprobe=32           build   3.0s   0.023 ms/query  recall@10 1.000  size   52.5 MB
IVF1024+PQ16, nprobe=32      build   4.0s   0.015 ms/query  recall@10 0.283  size    3.1 MB
IVF-PQ16 + exact re-rank     build   4.0s   0.017 ms/query  recall@10 1.000  size   54.3 MB
```

How to read it:
- ANN indexes are **10–30× faster** than exact search here, and the gap grows with `n`.
- **HNSW** costs ~50% extra memory for its graph; raising `efSearch` buys recall.
- **IVF** with `nprobe=1` misses neighbours that sit in adjacent cells; `nprobe=8` fixes it.
- **PQ** shrinks the index 16× but recall collapses to 0.28 — until we **re-rank** the candidates with exact vectors, which restores recall to 1.0. (Those exact vectors can live on SSD in production.)

> Synthetic data is easier than real data; always benchmark on your own embeddings.

## 6.4 Tuning procedure

1. Compute exact results for a few hundred real queries → ground truth.
2. Pick a **recall target** (e.g. recall@10 ≥ 0.95).
3. Sweep the query-time knob (`efSearch` or `nprobe`) and pick the fastest setting meeting the target.
4. Re-check after the data grows — optimal settings drift.

## 6.5 Where ANN fits in the stack

You rarely use FAISS directly in production; vector databases (Chapter 12) wrap these algorithms with persistence, filtering, replication and APIs. But they expose the same knobs (`M`, `ef`, `nprobe`, quantization), so understanding them here is what lets you tune any system.

## Key takeaways

- Exact search is linear in `n`; fine for small collections, too slow/expensive at scale.
- **HNSW** = best general-purpose recall/latency; **IVF** = cheap and shardable; **PQ** = compression.
- Every ANN index trades **recall** for speed or memory — measure recall against exact results.
- Re-ranking with exact vectors recovers most of the quality lost to compression.

## Exercises

1. Run `ch06_faiss_indexes.py` with `n = 300_000`. How do exact and HNSW query times change?
2. Plot recall@10 vs ms/query for HNSW with `efSearch` in [8, 16, 32, 64, 128, 256].
3. Replace the synthetic data with real embeddings of a few thousand sentences (e.g. repeat `DOCS` with variations) and redo the comparison.
