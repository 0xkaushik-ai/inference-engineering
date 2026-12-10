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
