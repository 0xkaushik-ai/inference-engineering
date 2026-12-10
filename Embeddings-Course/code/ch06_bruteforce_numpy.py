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
