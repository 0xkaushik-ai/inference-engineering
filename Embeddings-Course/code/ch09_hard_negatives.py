"""Chapter 9: mining hard negatives.

A *hard negative* is a document that looks relevant to the model but is wrong.
Training on (query, positive, hard_negative) triplets teaches fine distinctions
that random negatives never would.
"""
import numpy as np
from sentence_transformers import SentenceTransformer
from data import DOCS, QUERIES

model = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")
D = model.encode(DOCS, normalize_embeddings=True)
rng = np.random.default_rng(0)

triplets = []
for query, relevant in QUERIES[:6]:
    scores = D @ model.encode(query, normalize_embeddings=True)
    ranking = np.argsort(-scores)
    hard = next(int(i) for i in ranking if i not in relevant)      # best-scoring wrong doc
    easy = int(rng.choice([i for i in range(len(DOCS)) if i not in relevant]))
    pos = next(iter(relevant))
    triplets.append((query, DOCS[pos], DOCS[hard]))
    print(f"Query: {query}")
    print(f"  positive      ({scores[pos]:.2f}): {DOCS[pos]}")
    print(f"  hard negative ({scores[hard]:.2f}): {DOCS[hard]}")
    print(f"  easy negative ({scores[easy]:.2f}): {DOCS[easy]}\n")

print(f"Built {len(triplets)} (anchor, positive, negative) triplets. Feed them to "
      "MultipleNegativesRankingLoss as a 3-column dataset.")
print("Caution: check that 'hard negatives' are truly irrelevant: unlabeled positives "
      "(false negatives) hurt training.")
