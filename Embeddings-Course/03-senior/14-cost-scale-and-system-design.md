# Chapter 14 — Cost, Scale and System Design

> **Level:** 🔴 Senior · **Goal:** size, price and design embedding systems — and lead the decisions.

## 14.1 The three cost centres

| Cost | Driven by | Main levers |
|---|---|---|
| **Embedding compute** (indexing + re-indexing) | corpus size × tokens per doc × model size | smaller model, GPU batching, incremental updates, avoid needless re-embeds |
| **Query compute** | QPS × model size (+ reranker) | caching, micro-batching, smaller query model |
| **Storage / RAM for search** | vectors × dims × bytes + index overhead | quantization, Matryoshka dims, disk tiers |

For large corpora, **RAM for the index** is usually the largest recurring cost; embedding is a large one-time (or per-migration) cost.

## 14.2 A capacity calculator

<!-- include: ch14_capacity_calculator.py -->
```python
# code/ch14_capacity_calculator.py
"""Chapter 14: back-of-envelope capacity and cost calculator for an embedding system.

Edit the SCENARIOS and PRICES below for your own case. All numbers are rough
planning estimates: always confirm with a benchmark.
"""
BYTES_PER_DIM = {"float32": 4, "float16": 2, "int8": 1, "binary": 1 / 8}
HNSW_M = 32                       # graph links per vector; ~2*M neighbours on level 0, 4 bytes each

PRICES = {
    "gpu_per_hour": 1.00,         # $ for one inference GPU (example value)
    "gpu_texts_per_sec": 2_000,   # measured throughput of your model on that GPU (example)
    "ram_gb_month": 5.0,          # $ per GB of RAM per month in your vector DB (example)
}

def plan(name, n_vectors, dim, precision, index="hnsw", queries_per_sec=50):
    vec_gb = n_vectors * dim * BYTES_PER_DIM[precision] / 1e9
    graph_gb = n_vectors * 2 * HNSW_M * 4 / 1e9 if index == "hnsw" else 0.0
    total_gb = (vec_gb + graph_gb) * 1.2              # +20% for metadata/overhead
    embed_hours = n_vectors / PRICES["gpu_texts_per_sec"] / 3600
    embed_cost = embed_hours * PRICES["gpu_per_hour"]
    ram_cost = total_gb * PRICES["ram_gb_month"]
    print(f"\n{name}")
    print(f"  {n_vectors:,} vectors x {dim} dims ({precision}, {index})")
    print(f"  vectors {vec_gb:8.1f} GB + graph {graph_gb:6.1f} GB  ->  ~{total_gb:8.1f} GB RAM")
    print(f"  (re-)embedding the corpus: {embed_hours:8.1f} GPU-hours  ~ ${embed_cost:,.0f}")
    print(f"  storage in RAM: ~ ${ram_cost:,.0f} / month")
    print(f"  query embedding load: {queries_per_sec} q/s ~ "
          f"{queries_per_sec / PRICES['gpu_texts_per_sec']:.2f} GPUs")

plan("Startup docs search", 1_000_000, 384, "float32")
plan("Large RAG corpus", 100_000_000, 1024, "float32")
plan("Large RAG corpus, int8", 100_000_000, 1024, "int8")
plan("Large RAG corpus, binary + rescore from disk", 100_000_000, 1024, "binary", index="flat")
plan("Web scale", 1_000_000_000, 768, "int8", queries_per_sec=2_000)
```
<!-- /include -->

**What you should see** (excerpt, with the example prices in the script):

```
Large RAG corpus
  100,000,000 vectors x 1024 dims (float32, hnsw)
  vectors    409.6 GB + graph   25.6 GB  ->  ~   522.2 GB RAM
  (re-)embedding the corpus:     13.9 GPU-hours  ~ $14
  storage in RAM: ~ $2,611 / month

Large RAG corpus, int8
  vectors    102.4 GB + graph   25.6 GB  ->  ~   153.6 GB RAM
  storage in RAM: ~ $768 / month

Large RAG corpus, binary + rescore from disk
  vectors     12.8 GB + graph    0.0 GB  ->  ~    15.4 GB RAM
  storage in RAM: ~ $77 / month
```

The same 100M-vector corpus costs **~34× less RAM** with binary vectors in memory and full vectors on disk for rescoring (Chapter 10) — usually for a small recall loss you can measure. The prices are placeholders: put in your own GPU throughput (benchmark it, Chapter 11) and storage prices.

## 14.3 Design reviews: questions to ask

**Data**
- How many documents/chunks now, and in 2 years? How often do they change?
- What languages, lengths, formats (text, PDFs, images, code)?

**Quality**
- Is there a labeled evaluation set? What are the target metrics (Recall@k for RAG)?
- What query types exist (paraphrase vs exact terms)? → dense, sparse or hybrid?

**Model**
- Open model vs API? License, data residency, lock-in, re-embedding cost if the vendor retires the model?
- Dimensions / Matryoshka / quantization plan?

**System**
- Latency budget per stage (embed query, ANN search, rerank, LLM)?
- Filtering and permissions — enforced where?
- Freshness requirement → streaming vs batch ingestion?
- Migration plan for the next model change?

**Operations**
- Metrics, alerts, index health, cost dashboards? Rebuild-from-source procedure?

## 14.4 A reference architecture

```
                ┌──────────── ingestion (async) ─────────────┐
 source DB ──► change events ──► chunk ──► embed (batch GPU) ──► upsert ──► vector DB (+ keyword index)
                                                 │                               │
                                       model + version tag                       │
 user query ──► API ──► cache? ──► embed query (micro-batched) ──► hybrid retrieve (filters, ACLs)
                                                                       │
                                                         rerank top 50 (cross-encoder)
                                                                       │
                                                        top 5 ──► LLM / UI, with citations
                         logs + feedback ──► evaluation set ──► offline eval / A/B tests
```

## 14.5 Common failure modes

| Symptom | Likely cause |
|---|---|
| Good offline scores, users unhappy | Eval set doesn't match real queries; measure on logs |
| Search quality slowly worse | New content types, drift in vocabulary; stale model |
| Sudden quality drop after deploy | Model/version mismatch, missing query prefix, changed chunking or normalization |
| Exact IDs/codes not found | Dense-only retrieval → add BM25/sparse (hybrid) |
| Relevant doc exists but never retrieved | Chunk too large/small, truncation, filter too strict, ANN recall too low |
| Latency spikes | Indexing traffic sharing the query model; HNSW `ef` too high; unbatched calls |
| Costs growing faster than data | Re-embedding unchanged docs, float32 everywhere, no caching |

## 14.6 Embedding drift and maintenance

- New vocabulary (product names, events) appears that the model never learned → periodic evaluation on recent queries; fine-tune or upgrade.
- Keep a **golden query set** and run it on every model, chunking or index change.
- Track recall of the ANN index vs exact search on a sample, as data grows.

## Key takeaways

- RAM for the index dominates recurring cost at scale; quantization and disk tiers cut it by an order of magnitude.
- Budget for re-embedding the whole corpus whenever the model changes.
- Run design reviews with explicit questions about data, quality, model, system and operations.
- Most production failures come from mismatches: versions, prefixes, chunking, eval sets vs real traffic.

## Exercises

1. Put your own numbers into `ch14_capacity_calculator.py`: your corpus size, model dims and measured texts/s.
2. Add the reranker cost to the calculator: QPS × candidates per query ÷ reranker pairs/s.
3. Write a one-page design doc for "semantic search over 5M support tickets, 50 QPS, results filtered by customer". Use the questions in 14.3.
