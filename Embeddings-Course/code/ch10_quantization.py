"""Chapter 10: shrinking embeddings with int8 and binary quantization.

float32: 4 bytes per dimension.  int8: 1 byte (4x smaller).
binary : 1 bit (32x smaller), compared with Hamming distance (very fast).
"Rescoring" fixes most of binary's quality loss: retrieve candidates with
binary vectors, then re-rank them with the full-precision query.
"""
import numpy as np
from sentence_transformers import SentenceTransformer
try:                                   # sentence-transformers >= 6
    from sentence_transformers.util.quantization import quantize_embeddings
except ImportError:                    # older versions
    from sentence_transformers.quantization import quantize_embeddings
from data import DOCS, QUERIES

model = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")
D = model.encode(DOCS, normalize_embeddings=True)
Q = model.encode([q for q, _ in QUERIES], normalize_embeddings=True)
labels = [rel for _, rel in QUERIES]

def mrr(score_matrix):
    total = 0
    for scores, relevant in zip(score_matrix, labels):
        ranking = np.argsort(-scores)
        total += next(1 / p for p, d in enumerate(ranking, 1) if d in relevant)
    return total / len(labels)

# int8: map each dimension's range to [-128, 127] using calibration data (the docs)
D8 = quantize_embeddings(D, precision="int8", calibration_embeddings=D)
Q8 = quantize_embeddings(Q, precision="int8", calibration_embeddings=D)
int8_scores = Q8.astype(np.int32) @ D8.astype(np.int32).T

# binary: keep only the sign of each dimension, pack 8 dims per byte
Db = quantize_embeddings(D, precision="ubinary")
Qb = quantize_embeddings(Q, precision="ubinary")
hamming = np.array([[np.unpackbits(q ^ d).sum() for d in Db] for q in Qb])
binary_scores = -hamming                                       # fewer differing bits = closer

# binary retrieval + float32 rescoring of the top 10 candidates
rescored = np.full_like(binary_scores, -1e9, dtype=np.float32)
for i, q in enumerate(Q):
    top = np.argsort(-binary_scores[i])[:10]
    rescored[i, top] = D[top] @ q

float_scores = Q @ D.T

def top5_agreement(scores):
    """How many of float32's top-5 documents does this method also put in its top-5?"""
    return np.mean([len(set(np.argsort(-s)[:5]) & set(np.argsort(-f)[:5])) / 5
                    for s, f in zip(scores, float_scores)])

print(f"{'precision':20s}{'bytes/vector':>14s}{'MRR':>8s}{'top-5 agreement':>18s}")
for name, size, scores in [("float32", D.nbytes // len(D), float_scores),
                           ("int8", D8.nbytes // len(D8), int8_scores),
                           ("binary", Db.nbytes // len(Db), binary_scores),
                           ("binary + rescore", Db.nbytes // len(Db), rescored)]:
    print(f"{name:20s}{size:>14d}{mrr(scores):>8.3f}{top5_agreement(scores):>18.2f}")
print("\nOn 40 docs the correct answer survives every method (same MRR), but the ranking "
      "below it\nchanges. On millions of vectors those changes cost real recall: "
      "measure on your data.")
