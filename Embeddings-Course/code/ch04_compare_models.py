"""Chapter 4: different models, different vectors.

- Dimensions differ (384 vs 384 here, but often 768 / 1024 / 3072).
- Some models expect an instruction prefix on queries (BGE: "Represent this sentence...").
- Vectors from different models are NOT comparable: never mix them in one index.
"""
from sentence_transformers import SentenceTransformer

query = "how long does a kitty snooze"
docs = ["Cats are independent pets that sleep up to sixteen hours a day.",
        "Dogs need daily walks and enjoy playing fetch in the park."]

for name, prefix in [("sentence-transformers/all-MiniLM-L6-v2", ""),
                     ("BAAI/bge-small-en-v1.5",
                      "Represent this sentence for searching relevant passages: ")]:
    m = SentenceTransformer(name)
    q = m.encode(prefix + query, normalize_embeddings=True)
    d = m.encode(docs, normalize_embeddings=True)
    print(f"{name}: dim={q.shape[0]}  scores={(d @ q).round(3)}")

a = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2").encode(docs[0], normalize_embeddings=True)
b = SentenceTransformer("BAAI/bge-small-en-v1.5").encode(docs[0], normalize_embeddings=True)
print(f"Same text, two models, cosine = {a @ b:.3f}  <- meaningless: different vector spaces")
