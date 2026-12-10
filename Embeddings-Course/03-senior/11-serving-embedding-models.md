# Chapter 11 — Serving Embedding Models

> **Level:** 🔴 Senior · **Goal:** run embedding inference with high throughput and predictable latency.
> Related: the LLM-focused [Inference Engineering guide](../../Inference-Engineering-Docs/README.md).

## 11.1 Embedding inference is different from LLM inference

| | LLM generation | Embedding model |
|---|---|---|
| Passes per request | Prefill + hundreds of decode steps | **One** forward pass |
| Bottleneck | Memory bandwidth (decode) | **Compute** (it's all "prefill") |
| State | KV cache per request | None |
| Output | Streamed tokens | One vector |
| Typical model size | 1B–1T params | 20M–8B params |

So embedding serving is mostly about **batching well**, **not wasting compute on padding**, and handling two very different traffic types:

- **Online queries**: one short text, low latency (a search box waits on it).
- **Offline indexing**: millions of documents, maximum throughput (a batch job).

Serve them separately (or with priority queues) so indexing jobs never slow down user queries.

## 11.2 Batch size and padding

Each batch is padded to its **longest** text, so mixing short and long texts wastes compute. Sorting by length before batching (as `SentenceTransformer.encode` already does internally) removes most of that waste.

<!-- include: ch11_batch_benchmark.py -->
```python
# code/ch11_batch_benchmark.py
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
```
<!-- /include -->

**What you should see** (laptop CPU; a GPU shows far bigger gains from batching):

```
Device: cpu
batch_size=   1      98.6 texts/s
batch_size=   8     179.6 texts/s
batch_size=  32     192.9 texts/s
batch_size= 128     173.5 texts/s

Real tokens: 59,400
Tokens computed, random batches: 171,296 (2.9x the real work)
Tokens computed, sorted batches: 62,304 (1.05x)
```

- Throughput rises with batch size, then flattens (and can dip) when the hardware is saturated. On GPUs the best batch is usually much larger.
- Random batching computed **2.9× more tokens than necessary**; length-sorted batching only 1.05×. For servers that receive requests in arbitrary order, group by length buckets.

## 11.3 Dynamic micro-batching

Online requests arrive one at a time, but the model is efficient only on batches. A **micro-batcher** waits a few milliseconds to collect concurrent requests into one model call:

```
requests ─► queue ─► worker: take first item, keep collecting until
                              MAX_BATCH items OR MAX_WAIT_MS elapsed
                     ─► one model.encode(batch) ─► resolve each request's future
```

`MAX_WAIT_MS` is a direct latency-for-throughput knob: 2–10 ms is typical.

<!-- include: ch11_embedding_server.py -->
```python
# code/ch11_embedding_server.py
"""Chapter 11: a small production-style embedding server.

Features:
  * dynamic micro-batching: concurrent requests are grouped into one model call
    (wait at most MAX_WAIT_MS or until MAX_BATCH texts are collected)
  * an LRU cache for repeated texts
  * the model runs in a worker thread so the event loop stays responsive

Run it:   uvicorn ch11_embedding_server:app --port 8001
Call it:  curl -X POST localhost:8001/embed -H 'content-type: application/json' \
               -d '{"texts": ["hello world"]}'
Load-test it without starting a server: python ch11_load_test.py
"""
import asyncio
from collections import OrderedDict
from fastapi import FastAPI
from pydantic import BaseModel
from sentence_transformers import SentenceTransformer

MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"
MAX_BATCH, MAX_WAIT_MS, CACHE_SIZE = 64, 5, 10_000

model = SentenceTransformer(MODEL_NAME)
app = FastAPI()
queue: asyncio.Queue | None = None
cache: OrderedDict[str, list[float]] = OrderedDict()
stats = {"model_calls": 0, "texts_embedded": 0, "cache_hits": 0}

class EmbedRequest(BaseModel):
    texts: list[str]

async def batch_worker():
    loop = asyncio.get_running_loop()
    while True:
        items = [await queue.get()]                      # wait for the first text
        deadline = loop.time() + MAX_WAIT_MS / 1000
        while len(items) < MAX_BATCH:                    # collect more until the deadline
            timeout = deadline - loop.time()
            if timeout <= 0:
                break
            try:
                items.append(await asyncio.wait_for(queue.get(), timeout))
            except asyncio.TimeoutError:
                break
        texts = [text for text, _ in items]
        vectors = await asyncio.to_thread(model.encode, texts, normalize_embeddings=True)
        stats["model_calls"] += 1
        stats["texts_embedded"] += len(texts)
        for (text, future), vec in zip(items, vectors):
            future.set_result(vec.tolist())

async def embed_one(text: str) -> list[float]:
    global queue
    if queue is None:                                     # start the worker on first use
        queue = asyncio.Queue()
        asyncio.get_running_loop().create_task(batch_worker())
    if text in cache:
        stats["cache_hits"] += 1
        cache.move_to_end(text)
        return cache[text]
    future = asyncio.get_running_loop().create_future()
    await queue.put((text, future))
    vec = await future
    cache[text] = vec
    if len(cache) > CACHE_SIZE:
        cache.popitem(last=False)                         # evict least recently used
    return vec

@app.post("/embed")
async def embed(req: EmbedRequest):
    vectors = await asyncio.gather(*(embed_one(t) for t in req.texts))
    return {"model": MODEL_NAME, "dim": len(vectors[0]) if vectors else 0, "embeddings": vectors}

@app.get("/stats")
async def get_stats():
    calls = max(stats["model_calls"], 1)
    return {**stats, "avg_batch_size": round(stats["texts_embedded"] / calls, 1)}
```
<!-- /include -->

And a load test that runs the server in-process:

<!-- include: ch11_load_test.py -->
```python
# code/ch11_load_test.py
"""Chapter 11: load-test the embedding server in-process (no uvicorn needed).

Sends 300 concurrent single-text requests. Thanks to micro-batching, the server
makes far fewer model calls than requests. Then repeats the same texts to show
the cache.
"""
import asyncio
import time
import httpx
from ch11_embedding_server import app

async def main():
    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
        texts = [f"document number {i} about vector search" for i in range(300)]

        t = time.perf_counter()
        responses = await asyncio.gather(*(client.post("/embed", json={"texts": [x]}) for x in texts))
        dt = time.perf_counter() - t
        assert all(r.status_code == 200 for r in responses)
        print(f"300 concurrent requests in {dt:.2f}s  ({300 / dt:.0f} req/s)")
        print("Stats:", (await client.get("/stats")).json())

        t = time.perf_counter()
        await asyncio.gather(*(client.post("/embed", json={"texts": [x]}) for x in texts))
        print(f"Same 300 texts again (cached): {time.perf_counter() - t:.2f}s")
        print("Stats:", (await client.get("/stats")).json())

asyncio.run(main())
```
<!-- /include -->

**What you should see:**

```
300 concurrent requests in 0.66s  (457 req/s)
Stats: {'model_calls': 5, 'texts_embedded': 300, 'cache_hits': 0, 'avg_batch_size': 60.0}
Same 300 texts again (cached): 0.36s
Stats: {'model_calls': 5, 'texts_embedded': 300, 'cache_hits': 300, 'avg_batch_size': 60.0}
```

300 requests became **5 model calls** (average batch 60), and the repeated texts were served entirely from the **cache**. Caching is very effective for embeddings because identical inputs always give identical outputs (popular queries repeat constantly).

## 11.4 Making the model itself faster

| Technique | Typical gain | Notes |
|---|---|---|
| GPU instead of CPU | 10–50× throughput | Batch sizes 64–512 |
| fp16 / bf16 on GPU | ~2× | `model.half()`; nearly lossless |
| ONNX Runtime / OpenVINO (CPU) | 1.5–3× | `SentenceTransformer(name, backend="onnx")` (needs `optimum`) |
| int8 model quantization (CPU) | 2–4× | Check quality with Chapter 7 metrics |
| TensorRT / compiled models (GPU) | 1.5–3× | More build complexity |
| Smaller / distilled model | 2–10× | Often the biggest lever |
| Shorter max length | Linear-to-quadratic | Only if your texts are short |

Dedicated servers implement these for you: **Hugging Face Text Embeddings Inference (TEI)**, **Infinity**, **NVIDIA Triton / NIM**, **vLLM** (supports embedding models, including LLM-based embedders), and managed APIs.

## 11.5 Operational concerns

- **Metrics**: requests/s, texts/s, tokens/s, p50/p99 latency, batch size distribution, queue depth, cache hit rate, GPU utilization.
- **Limits**: maximum texts per request, maximum characters per text (protect against huge inputs).
- **Determinism**: different batch compositions can change vectors in the last decimal places — fine for search, but don't use exact equality checks.
- **Versioning**: return the model name/version with every response; clients must never mix versions (Chapter 12).
- **Backfills**: re-embedding a large corpus is a batch job with checkpoints, rate limits, and progress tracking.

## Key takeaways

- Embedding inference is one compute-bound forward pass: batching and padding control efficiency.
- Separate low-latency query traffic from high-throughput indexing traffic.
- Micro-batching turns many concurrent requests into a few efficient model calls; caching removes repeats.
- Use an optimized runtime/server before writing your own in production.

## Exercises

1. Set `MAX_WAIT_MS = 0` and `MAX_BATCH = 1` in the server and re-run the load test. What happens to `model_calls` and throughput?
2. Add a `/health` endpoint that embeds a fixed sentence and checks the vector length.
3. If you have a GPU, re-run `ch11_batch_benchmark.py` with batch sizes up to 1024. Where does throughput peak?
