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
