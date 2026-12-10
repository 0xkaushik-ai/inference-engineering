"""Chapter 2: dot product, cosine similarity and Euclidean distance from scratch.

Key fact: once vectors are normalized to length 1,
    cosine(a, b) == dot(a, b)   and   ||a - b||^2 == 2 - 2 * cosine(a, b)
so all three metrics give the same ranking.
"""
import numpy as np

a = np.array([3.0, 4.0])
b = np.array([4.0, 3.0])
c = np.array([30.0, 40.0])   # same direction as a, 10x longer

def dot(x, y):       return float(np.sum(x * y))
def norm(x):         return float(np.sqrt(dot(x, x)))
def cosine(x, y):    return dot(x, y) / (norm(x) * norm(y))
def euclidean(x, y): return norm(x - y)

print(f"dot(a,b)={dot(a,b):.1f}  dot(a,c)={dot(a,c):.1f}   <- dot grows with length")
print(f"cos(a,b)={cosine(a,b):.3f}  cos(a,c)={cosine(a,c):.3f}  <- cosine ignores length")
print(f"dist(a,b)={euclidean(a,b):.2f}  dist(a,c)={euclidean(a,c):.2f} <- distance punishes length")

# Normalize: divide by length
an, bn = a / norm(a), b / norm(b)
print("\nAfter normalizing:")
print(f"  dot      = {dot(an, bn):.4f}")
print(f"  cosine   = {cosine(an, bn):.4f}")
print(f"  2-2*cos  = {2 - 2*cosine(an, bn):.4f}  vs  dist^2 = {euclidean(an, bn)**2:.4f}")

# Vectorized: similarity of one query against many documents at once
rng = np.random.default_rng(0)
docs = rng.normal(size=(5, 8))
docs /= np.linalg.norm(docs, axis=1, keepdims=True)
query = docs[2] + 0.1 * rng.normal(size=8)          # a noisy copy of doc 2
query /= np.linalg.norm(query)
scores = docs @ query                                # one matrix-vector product
print("\nScores:", scores.round(3), "-> best doc:", int(scores.argmax()))
