# Embeddings: A Hands-On Course From Junior to Senior

Learn embeddings by **running code**. Every concept in this course is followed by a short Python script (10–90 lines) that you can run on a normal laptop CPU, with no API keys and only small free models. Every script was run before publishing, and each chapter shows the output you should see.

You'll go from "what is a vector?" to designing, evaluating, compressing and serving production retrieval systems.

---

## Quick start

```bash
git clone https://github.com/0xkaushik-ai/inference-engineering.git
cd inference-engineering/Embeddings-Course

python -m venv .venv && source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install torch --index-url https://download.pytorch.org/whl/cpu   # optional: small CPU-only PyTorch
pip install -r requirements.txt

cd code
python ch05_semantic_search.py        # build a search engine in 20 lines
```

Run every script and check they pass:

```bash
python tools/run_all.py               # from the Embeddings-Course folder
```

**Models used** (downloaded automatically on first run):

| Model | Size | Used for |
|---|---|---|
| `sentence-transformers/all-MiniLM-L6-v2` | ~90 MB | Main embedding model |
| `BAAI/bge-small-en-v1.5` | ~130 MB | Model comparisons |
| `cross-encoder/ms-marco-MiniLM-L6-v2` | ~90 MB | Reranking |
| `clip-ViT-B-32` | ~600 MB | Image + text (Chapter 13 only) |

---

## Course map

### 🟢 Part 1 — Junior: Foundations

| # | Chapter | Hands-on scripts |
|---|---|---|
| 1 | [What Are Embeddings?](01-junior/01-what-are-embeddings.md) | Hand-made word vectors (king − man + woman); plot real embeddings |
| 2 | [Similarity Math](01-junior/02-similarity-math.md) | Dot, cosine and distance from scratch; similarity matrix |
| 3 | [From Words to Sentences](01-junior/03-from-words-to-sentences.md) | One-hot vs dense; rebuild tokenization → pooling by hand |
| 4 | [Using Embedding Models](01-junior/04-using-embedding-models.md) | Max length, batching, truncation; comparing two models |
| 5 | [Semantic Search From Scratch](01-junior/05-semantic-search.md) | 20-line search engine; BM25 vs semantic |

### 🟡 Part 2 — Mid-level: Building Real Retrieval

| # | Chapter | Hands-on scripts |
|---|---|---|
| 6 | [Vector Search at Scale](02-mid/06-vector-search-at-scale.md) | Brute-force cost; FAISS Flat vs HNSW vs IVF vs PQ (+ re-rank) |
| 7 | [Measuring Retrieval Quality](02-mid/07-retrieval-evaluation.md) | Recall@k, MRR and nDCG implemented; model comparison |
| 8 | [RAG: Chunking, Hybrid Search, Reranking](02-mid/08-rag-chunking-hybrid-reranking.md) | Chunking strategies; BM25 + dense with RRF; cross-encoder |
| 9 | [Fine-Tuning Embedding Models](02-mid/09-fine-tuning-embeddings.md) | Fine-tune on codenames (hit@1 0.33 → 1.00); hard-negative mining |
| 10 | [Compression: Quantization and Matryoshka](02-mid/10-compression-quantization-matryoshka.md) | int8 / binary + rescoring; dimension truncation |

### 🔴 Part 3 — Senior: Production Systems

| # | Chapter | Hands-on scripts |
|---|---|---|
| 11 | [Serving Embedding Models](03-senior/11-serving-embedding-models.md) | Batch size and padding benchmark; FastAPI server with micro-batching + cache |
| 12 | [Vector Databases in Production](03-senior/12-vector-databases-in-production.md) | Pre- vs post-filtering; updates, deletes, model versioning |
| 13 | [Multimodal and Advanced Embeddings](03-senior/13-multimodal-and-advanced-embeddings.md) | CLIP text ↔ image search; late interaction (MaxSim) |
| 14 | [Cost, Scale and System Design](03-senior/14-cost-scale-and-system-design.md) | Capacity and cost calculator |
| 15 | [Capstone Project](03-senior/15-capstone-project.md) | Complete hybrid + rerank system with caching and evaluation |

---

## Folder structure

```
Embeddings-Course/
├── README.md              ← you are here
├── requirements.txt
├── 01-junior/             chapters 1–5
├── 02-mid/                chapters 6–10
├── 03-senior/             chapters 11–15
├── code/                  every script (run from this folder)
│   ├── data.py            shared dataset: 40 docs, 20 labeled queries, a handbook text
│   └── chXX_*.py          one script per concept
└── tools/
    ├── run_all.py         runs every script, reports PASS/FAIL
    └── build_docs.py      copies the scripts into the chapters (keeps them in sync)
```

## How each chapter works

1. **Concept**: a short explanation with diagrams and tables.
2. **Code**: the full script, right after the concept it demonstrates.
3. **What you should see**: real output from a test run (yours may differ slightly).
4. **Key takeaways** and **exercises**: change the code and observe.

## Notes

- Numbers come from a laptop CPU (Python 3.12, sentence-transformers 6.3, FAISS 1.16). Timings will differ on your machine; quality numbers should be very close.
- The dataset is deliberately tiny so everything runs in seconds. Small evaluation sets are noisy (Chapter 7 explains why), so treat differences as illustrations, not benchmarks.
- If you edit a script, run `python tools/build_docs.py` to update the code shown in the chapters.

Related in this repository: [Inference Engineering guide](../Inference-Engineering-Docs/README.md) (serving LLMs) and [How Inference Works at DeepSeek](../DeepSeek-Inference-Docs/README.md).
