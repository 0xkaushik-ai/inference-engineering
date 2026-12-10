"""Chapter 4: using an embedding model: dimensions, normalization, batching, max length."""
import time
import numpy as np
from sentence_transformers import SentenceTransformer
from data import DOCS

model = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")
print("Max tokens per input:", model.max_seq_length, "(longer text is silently truncated!)")

emb = model.encode(DOCS)
print("Shape:", emb.shape, "dtype:", emb.dtype)
print("Vector lengths (no normalize flag):", np.linalg.norm(emb, axis=1)[:3].round(3))
print("Model pipeline:", [type(m).__name__ for m in model])
print("  -> this model ends with a Normalize layer, so vectors are already length 1.")
print("     Many models do NOT; pass normalize_embeddings=True so dot product == cosine.")

# Batching: one call with many texts is much faster than many calls with one text
t = time.perf_counter(); [model.encode([d]) for d in DOCS]; one_by_one = time.perf_counter() - t
t = time.perf_counter(); model.encode(DOCS, batch_size=32); batched = time.perf_counter() - t
print(f"One at a time: {one_by_one:.2f}s   batched: {batched:.2f}s   "
      f"speedup: {one_by_one / batched:.1f}x")

# Truncation demo: a very long text only uses its first max_seq_length tokens
long_text = "The cat sleeps. " * 200 + "Finally, the stock market crashed."
short_text = "The cat sleeps. " * 200
a, b = model.encode([long_text, short_text], normalize_embeddings=True)
print(f"Long text with a different ending vs without it: cosine={a @ b:.4f} "
      "(1.0 = the ending was cut off and ignored)")
