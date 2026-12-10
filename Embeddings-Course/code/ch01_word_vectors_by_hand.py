"""Chapter 1: embeddings are just lists of numbers where *direction means meaning*.

We hand-craft 3-dimensional "embeddings" with interpretable axes:
    [royalty, masculinity, is_a_person]
and see that similar things are close and that arithmetic can carry meaning.
"""
import numpy as np

words = {
    "king":   np.array([0.95, 0.90, 1.0]),
    "queen":  np.array([0.95, 0.05, 1.0]),
    "man":    np.array([0.05, 0.90, 1.0]),
    "woman":  np.array([0.05, 0.05, 1.0]),
    "castle": np.array([0.80, 0.50, 0.0]),
    "apple":  np.array([0.00, 0.50, 0.0]),
}

def cosine(a, b):
    return float(a @ b / (np.linalg.norm(a) * np.linalg.norm(b)))

print("Similarity to 'king':")
for w, v in words.items():
    print(f"  {w:7s} {cosine(words['king'], v):.3f}")

# The famous analogy: king - man + woman ≈ queen
target = words["king"] - words["man"] + words["woman"]
best = max((w for w in words if w not in {"king", "man", "woman"}),
           key=lambda w: cosine(target, words[w]))
print("\nking - man + woman =", np.round(target, 2), "-> closest word:", best)
