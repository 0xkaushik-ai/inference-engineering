"""Chapter 1: real embeddings from a model, squashed to 2-D so you can see them.

Similar sentences land near each other. Saves the plot to ch01_embeddings.png.
"""
import matplotlib
matplotlib.use("Agg")                    # no display needed
import matplotlib.pyplot as plt
from sklearn.decomposition import PCA
from sentence_transformers import SentenceTransformer
from data import DOCS, TOPICS

model = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")
emb = model.encode(DOCS)                 # shape: (40, 384)
print("Each document became a vector of", emb.shape[1], "numbers. First 8 of doc 0:")
print(emb[0][:8].round(3))

xy = PCA(n_components=2).fit_transform(emb)   # 384-D -> 2-D for plotting
plt.figure(figsize=(8, 6))
for topic in sorted(set(TOPICS)):
    idx = [i for i, t in enumerate(TOPICS) if t == topic]
    plt.scatter(xy[idx, 0], xy[idx, 1], label=topic)
plt.legend()
plt.title("40 documents, embedded and projected to 2-D (PCA)")
plt.savefig("ch01_embeddings.png", dpi=120)
print("Saved ch01_embeddings.png: documents on the same topic form clusters.")
