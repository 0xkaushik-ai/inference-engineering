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
