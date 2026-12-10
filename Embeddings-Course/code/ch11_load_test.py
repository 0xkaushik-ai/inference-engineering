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
