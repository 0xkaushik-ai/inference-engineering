"""Chapter 8: chunking long documents before embedding.

A whole article squeezed into one vector blurs its topics together (and gets
truncated past the model's max length). Splitting into chunks lets search
find the exact passage that answers a question.
"""
import re
import numpy as np
from sentence_transformers import SentenceTransformer
from data import HANDBOOK as ARTICLE   # a ~200-word company handbook


def fixed_size_chunks(text, size=40, overlap=10):
    """Split by word count with overlap, so sentences cut at a boundary survive."""
    words = text.split()
    step = size - overlap
    return [" ".join(words[i:i + size]) for i in range(0, max(len(words) - overlap, 1), step)]

def sentence_chunks(text, max_sentences=2):
    """Group whole sentences: chunks never cut a sentence in half."""
    sentences = re.split(r"(?<=[.!?])\s+", " ".join(text.split()))
    return [" ".join(sentences[i:i + max_sentences]) for i in range(0, len(sentences), max_sentences)]

model = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")
question = "can I fly business class on a long trip?"
q = model.encode(question, normalize_embeddings=True)

whole = model.encode(ARTICLE, normalize_embeddings=True)
print(f"Whole article as one vector: score {whole @ q:.3f}  (one blurry vector)\n")

for name, chunks in [("fixed-size (40 words, 10 overlap)", fixed_size_chunks(ARTICLE)),
                     ("sentence-based (2 sentences)", sentence_chunks(ARTICLE))]:
    emb = model.encode(chunks, normalize_embeddings=True)
    scores = emb @ q
    best = int(np.argmax(scores))
    print(f"{name}: {len(chunks)} chunks, best score {scores[best]:.3f}")
    print(f"  -> {chunks[best]}\n")
