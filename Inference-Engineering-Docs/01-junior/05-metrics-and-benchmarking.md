# Chapter 5 — Metrics and Benchmarking Done Right

> **Level:** Junior → Mid · **Goal:** measure performance in a way that predicts production behavior. Most bad inference decisions come from bad benchmarks.

## 5.1 The core latency metrics

```
request sent                     first token              last token
    │◄────────── TTFT ────────────►│◄─ITL─►│◄─ITL─►│ ... │
    │◄──────────────────── E2E latency ─────────────────────►│
```

| Metric | Definition | What drives it |
|---|---|---|
| **TTFT** (Time To First Token) | Request arrival → first token received | Queueing + prefill time (prompt length) + network |
| **ITL** (Inter-Token Latency) | Time between consecutive streamed tokens | Decode step time; spikes when prefills interrupt |
| **TPOT** (Time Per Output Token) | (E2E − TTFT) / (output tokens − 1) | Average decode speed for one request |
| **E2E latency** | Request → final token | TTFT + TPOT × output length |
| **Output speed (per user)** | 1 / TPOT, tokens/s | What a user "feels" while reading |

Human reading speed is ~5–10 tokens/s; chat UIs feel good at ≥ 20–30 tokens/s per user. Agents and code generation want much faster.

## 5.2 Throughput metrics

| Metric | Definition |
|---|---|
| **Output token throughput** | Total generated tokens / second (per GPU or per replica) |
| **Total token throughput** | (Input + output tokens) / second |
| **Request throughput** | Completed requests / second (QPS/RPS) |
| **Goodput** | Requests/s that **meet the SLO** (e.g. TTFT < 1 s AND TPOT < 50 ms) |

**Goodput is the metric that matters.** A system that does 10,000 tokens/s but violates latency SLOs for 40% of users is worse than one that does 7,000 tokens/s while meeting them.

## 5.3 Always use percentiles

Averages hide pain. Report **p50, p90, p95, p99** (and max for debugging). One slow user in a hundred is one angry customer every few seconds at scale.

```
p50 TTFT = 180 ms   ← typical user
p99 TTFT = 2.4 s    ← the one that pages you
```

Also: percentiles don't average. You cannot average p99s across replicas; aggregate raw samples or histograms.

## 5.4 The throughput–latency curve

The most important chart in inference engineering. Sweep the load (concurrency or request rate) and plot throughput vs. latency:

```
 per-user        │●
 tokens/s        │  ●
 (↑ better)      │     ●
                 │        ●
                 │            ●
                 │                 ●  ← knee: latency starts collapsing
                 │                        ●
                 └─────────────────────────────────►
                     aggregate throughput (tokens/s per GPU)
```

- Left side: few users, each very fast, GPU underused.
- Right side: GPU saturated, per-user speed drops, queues grow, TTFT explodes.
- **Your operating point** is the highest throughput that still meets the SLO. Compare systems by plotting their curves together — never by a single number.

## 5.5 Closed-loop vs. open-loop load

| Load model | How it works | Represents |
|---|---|---|
| **Closed-loop (fixed concurrency)** | N virtual users; each sends the next request when the previous finishes | Batch jobs, internal pipelines |
| **Open-loop (fixed arrival rate, e.g. Poisson)** | Requests arrive at rate λ regardless of completion | Real public traffic |

Closed-loop hides overload: when the server slows, clients send less. Open-loop reveals queueing collapse when λ exceeds capacity. Use **open-loop** for SLO capacity planning.

## 5.6 Workload realism

Performance depends heavily on the **input/output length distribution**. Common mistakes:

- Benchmarking with fixed 128-in/128-out when production is 3,000-in/400-out (RAG) or 200-in/2,000-out (reasoning).
- Using identical prompts → unrealistic prefix-cache hit rates (or the reverse: random tokens with zero reuse when production has long shared system prompts).
- Ignoring `max_tokens` behavior — EOS vs. forced length.

Best practice: **sample real production traces** (lengths, arrival times, shared-prefix structure), anonymize, replay them. When unavailable, use datasets like ShareGPT for chat or synthetic distributions matched to your product.

Workload archetypes:

| Workload | Input | Output | Bottleneck |
|---|---|---|---|
| Chat | 500–4K | 200–800 | Balanced |
| RAG / summarization | 4K–100K | 100–500 | Prefill / TTFT |
| Code completion | 1K–8K | 20–200 | TTFT, very low latency |
| Reasoning / agents | 1K–30K (growing) | 2K–30K | Decode / KV capacity |
| Batch/offline | any | any | Pure throughput / cost |

## 5.7 Tools

```bash
# vLLM benchmark (serving mode, against a running server)
vllm bench serve \
  --backend openai-chat --base-url http://localhost:8000 \
  --endpoint /v1/chat/completions \
  --model meta-llama/Llama-3.1-8B-Instruct \
  --dataset-name random --random-input-len 2000 --random-output-len 300 \
  --request-rate 8 --num-prompts 500 \
  --percentile-metrics ttft,tpot,itl,e2el --metric-percentiles 50,90,99
```

Other options: SGLang's `bench_serving`, NVIDIA GenAI-Perf / AIPerf, LLMPerf, k6/Locust with SSE support, or a custom `asyncio` + `httpx` script.

A minimal custom client:

```python
import asyncio, time, httpx, json, numpy as np

URL = "http://localhost:8000/v1/chat/completions"

async def one(client, prompt):
    t0 = time.perf_counter(); first = None; times = []
    body = {"model": "m", "messages": [{"role": "user", "content": prompt}],
            "max_tokens": 256, "stream": True}
    async with client.stream("POST", URL, json=body) as r:
        async for line in r.aiter_lines():
            if not line.startswith("data: ") or line.endswith("[DONE]"):
                continue
            now = time.perf_counter()
            if json.loads(line[6:])["choices"][0]["delta"].get("content"):
                if first is None: first = now
                times.append(now)
    itl = np.diff(times)
    return first - t0, itl.mean() if len(itl) else 0

async def main(rate=5, n=200):
    async with httpx.AsyncClient(timeout=300) as c:
        tasks = []
        for i in range(n):
            tasks.append(asyncio.create_task(one(c, f"Write a story #{i}")))
            await asyncio.sleep(np.random.exponential(1 / rate))   # Poisson arrivals
        res = await asyncio.gather(*tasks)
    ttft = np.array([r[0] for r in res]); tpot = np.array([r[1] for r in res])
    print("TTFT p50/p99:", np.percentile(ttft, [50, 99]))
    print("TPOT p50/p99:", np.percentile(tpot, [50, 99]))

asyncio.run(main())
```

Note: some servers batch several tokens into one SSE chunk; measure tokens per chunk, not chunks, when computing ITL.

## 5.8 Benchmarking hygiene checklist

- [ ] Warm up the server (CUDA graphs, autotuning, caches) before measuring.
- [ ] Run long enough to reach steady state (minutes, hundreds+ requests).
- [ ] Pin versions: engine, driver, CUDA, model revision. Log every flag.
- [ ] Client on a separate machine (or at least separate cores) so it isn't the bottleneck.
- [ ] Control prefix-cache effects deliberately (reset cache, or model your real hit rate).
- [ ] Use the same sampling params and output lengths across compared systems (force `ignore_eos` for fixed-length comparisons, but remember it's artificial).
- [ ] Check GPU clocks/thermals/power capping (`nvidia-smi -q -d CLOCK,POWER`).
- [ ] Repeat runs; report variance.
- [ ] **Verify quality** hasn't changed (same outputs or eval scores) — a "faster" config that breaks outputs is not faster.

## 5.9 Server-side metrics to export

Engines expose Prometheus metrics. Watch at minimum:

- Running / waiting request counts (queue depth)
- KV-cache utilization (%) and preemption count
- Prefix-cache hit rate
- TTFT / ITL / E2E histograms
- Prompt and generation tokens/s
- Batch size per step
- GPU: SM active, memory bandwidth util, power, temperature, ECC/Xid errors

## 5.10 Quality is a metric too

Every optimization (quantization, speculative decoding, new kernels, new engine version) must be gated by **quality checks**:
- Deterministic regression tests (greedy outputs on fixed prompts; allow small drift).
- Task evals relevant to your product (MMLU-style, GSM8K, HumanEval, your own golden sets).
- Perplexity / KL-divergence of output distributions vs. a reference.
- Structured-output validity rates, tool-call success rates.

## Key takeaways

- Measure **TTFT, ITL/TPOT, throughput, and goodput** at **percentiles**.
- Compare systems with **throughput–latency curves**, not single numbers.
- Use **open-loop** load with **realistic length distributions**.
- Performance without a quality check is meaningless.

## Exercises

1. Benchmark your server at request rates 1, 2, 4, 8, 16, 32 req/s. Plot p50/p99 TTFT and output tokens/s. Find the knee.
2. Repeat with input length 200 vs. 8,000 tokens. How does the knee move?
3. Define an SLO (e.g. p99 TTFT < 1 s, p99 TPOT < 60 ms) and compute goodput at each rate.
