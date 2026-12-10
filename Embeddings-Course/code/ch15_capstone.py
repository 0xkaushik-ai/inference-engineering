"""Chapter 15 capstone: a complete, evaluated retrieval system.

Pipeline:  chunk -> embed (cached to disk, model-versioned) -> hybrid retrieval
           (BM25 + dense, weighted RRF) -> cross-encoder rerank -> answer passages
Usage:
    python ch15_capstone.py                      # run the evaluation
    python ch15_capstone.py "can I fly business class?"   # ask a question
"""
import hashlib
import re
import sys
import time
from pathlib import Path
import numpy as np
from rank_bm25 import BM25Okapi
from sentence_transformers import SentenceTransformer, CrossEncoder
from data import DOCS, HANDBOOK

EMBED_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
RERANK_MODEL = "cross-encoder/ms-marco-MiniLM-L6-v2"
CACHE = Path("ch15_index_cache.npz")

def tokenize(text):
    return [w.strip(".,?!'#").lower() for w in text.split()]

def chunk(text, max_sentences=2):
    sentences = re.split(r"(?<=[.!?])\s+", " ".join(text.split()))
    return [" ".join(sentences[i:i + max_sentences]) for i in range(0, len(sentences), max_sentences)]

class SearchSystem:
    def __init__(self, passages):
        self.passages = passages
        self.embedder = SentenceTransformer(EMBED_MODEL)
        self.reranker = CrossEncoder(RERANK_MODEL)
        self.bm25 = BM25Okapi([tokenize(p) for p in passages])
        self.vectors = self._load_or_embed()

    def _load_or_embed(self):
        # Re-use cached vectors only if model AND content are unchanged.
        content = hashlib.sha256("\n".join(self.passages).encode()).hexdigest()[:16]
        fingerprint = f"{EMBED_MODEL}|{content}"
        if CACHE.exists():
            data = np.load(CACHE, allow_pickle=False)
            if str(data["fingerprint"]) == fingerprint:
                print("Loaded cached embeddings.")
                return data["vectors"]
        vectors = self.embedder.encode(self.passages, normalize_embeddings=True, batch_size=64)
        np.savez(CACHE, vectors=vectors, fingerprint=fingerprint)
        print(f"Embedded {len(self.passages)} passages and cached them.")
        return vectors

    def search(self, query, k=3, candidates=10):
        dense = np.argsort(-(self.vectors @ self.embedder.encode(query, normalize_embeddings=True)))
        sparse = np.argsort(-self.bm25.get_scores(tokenize(query)))
        fused = {}
        for ranking, weight in [(sparse, 1.0), (dense, 3.0)]:     # weighted RRF
            for rank, i in enumerate(ranking[:50], start=1):
                fused[int(i)] = fused.get(int(i), 0) + weight / (10 + rank)
        top = sorted(fused, key=fused.get, reverse=True)[:candidates]
        scores = self.reranker.predict([(query, self.passages[i]) for i in top])
        order = np.argsort(-scores)[:k]
        return [(self.passages[top[i]], float(scores[i])) for i in order]

EVAL = [  # (question, a phrase the correct passage must contain)
    ("can I fly business class on a long trip?", "Business class"),
    ("how many days can I work from home?", "remotely"),
    ("deadline for submitting expenses", "thirty days"),
    ("rules for password length", "twelve characters"),
    ("how long does a kitty snooze", "sixteen hours"),
    ("wifi keeps disconnecting", "router"),
]

def evaluate(system):
    hits, mrr, t = 0, 0.0, time.perf_counter()
    for question, must_contain in EVAL:
        results = system.search(question, k=5)
        ranks = [r for r, (p, _) in enumerate(results, 1) if must_contain.lower() in p.lower()]
        hits += bool(ranks and ranks[0] == 1)
        mrr += 1 / ranks[0] if ranks else 0
    ms = (time.perf_counter() - t) / len(EVAL) * 1000
    print(f"hit@1 = {hits}/{len(EVAL)}   MRR = {mrr / len(EVAL):.3f}   latency ~ {ms:.0f} ms/query")

if __name__ == "__main__":
    system = SearchSystem(chunk(HANDBOOK) + DOCS)
    if len(sys.argv) > 1:
        for passage, score in system.search(" ".join(sys.argv[1:])):
            print(f"{score:6.2f}  {passage}")
    else:
        evaluate(system)
