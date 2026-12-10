"""Chapter 11: embedding throughput, batch size and padding waste.

1. Bigger batches = more texts/second (until the hardware is saturated).
2. A batch is padded to its longest text. Mixing short and long texts wastes
   compute on padding tokens; sorting by length before batching avoids it.
   (SentenceTransformer.encode already sorts by length internally.)
"""
import random
import time
import torch
from sentence_transformers import SentenceTransformer

device = "cuda" if torch.cuda.is_available() else "cpu"
model = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2", device=device)
random.seed(0)
words = "the a cat dog GPU vector search model fast slow data query index memory".split()
texts = [" ".join(random.choices(words, k=random.choice([5, 10, 20, 80, 150])))
         for _ in range(1024)]

print(f"Device: {device}")
model.encode(texts[:64])                                  # warm-up
for bs in [1, 8, 32, 128]:
    t = time.perf_counter()
    model.encode(texts, batch_size=bs)
    dt = time.perf_counter() - t
    print(f"batch_size={bs:4d}  {len(texts) / dt:8.1f} texts/s")

# Padding waste: compare random batches with length-sorted batches
tok = model.tokenizer
lengths = [len(tok(t)["input_ids"]) for t in texts]
def padded_tokens(order, bs=32):
    total = 0
    for i in range(0, len(order), bs):
        batch = [lengths[j] for j in order[i:i + bs]]
        total += max(batch) * len(batch)
    return total
real = sum(lengths)
shuffled = list(range(len(texts))); random.shuffle(shuffled)
by_length = sorted(range(len(texts)), key=lambda j: lengths[j])
print(f"\nReal tokens: {real:,}")
print(f"Tokens computed, random batches: {padded_tokens(shuffled):,} "
      f"({padded_tokens(shuffled) / real:.1f}x the real work)")
print(f"Tokens computed, sorted batches: {padded_tokens(by_length):,} "
      f"({padded_tokens(by_length) / real:.2f}x)")
