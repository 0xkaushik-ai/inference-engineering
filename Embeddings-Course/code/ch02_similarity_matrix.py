"""Chapter 2: a similarity matrix with a real model.

Paraphrases score high, unrelated sentences score low. Note that "low" is
rarely 0: each model has its own score range, so compare scores *relative*
to each other, never against a universal threshold.
"""
from sentence_transformers import SentenceTransformer

sentences = [
    "The cat sits on the mat.",
    "A kitten is resting on the rug.",
    "The stock market fell sharply today.",
    "Shares dropped a lot this afternoon.",
    "I love eating pizza.",
]
model = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")
emb = model.encode(sentences, normalize_embeddings=True)
sim = emb @ emb.T                         # cosine similarity (vectors are unit length)

print("      " + "  ".join(f"S{i}  " for i in range(len(sentences))))
for i, row in enumerate(sim):
    print(f"S{i}  " + "  ".join(f"{v:5.2f}" for v in row), " ", sentences[i])
