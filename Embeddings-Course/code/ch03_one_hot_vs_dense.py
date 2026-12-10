"""Chapter 3: why we moved from one-hot / bag-of-words vectors to dense embeddings.

One-hot: every word is orthogonal to every other word, so 'cat' and 'kitten'
have similarity 0. Bag-of-words sentence vectors only match on shared words.
"""
import numpy as np
from sentence_transformers import SentenceTransformer

vocab = ["cat", "kitten", "dog", "car"]
one_hot = np.eye(len(vocab))
print("One-hot similarity cat vs kitten:", one_hot[0] @ one_hot[1])   # always 0

def bag_of_words(sentence, vocab):
    words = sentence.lower().replace(".", "").split()
    return np.array([words.count(w) for w in vocab], dtype=float)

s1, s2 = "the kitten sleeps", "a cat naps"
vocab2 = sorted(set((s1 + " " + s2).split()))
v1, v2 = bag_of_words(s1, vocab2), bag_of_words(s2, vocab2)
print("Bag-of-words similarity:", v1 @ v2, "(no shared words -> 0)")

model = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")
e = model.encode([s1, s2], normalize_embeddings=True)
print(f"Dense embedding similarity: {e[0] @ e[1]:.3f} (meaning is captured)")
