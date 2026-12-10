# Chapter 5 — Context Caching on Disk

> **Level:** Mid · **Goal:** understand DeepSeek's prefix-cache design, why they store it on SSD rather than only in HBM, and how API users benefit.

## 5.1 The idea

Most production traffic re-sends context: multi-turn chats, shared system prompts, agent transcripts, repeated documents. [Prefix caching](../Inference-Engineering-Docs/02-mid/07-kv-cache-engineering.md) skips prefill for parts already seen. Most engines keep that cache in **GPU memory**, which is small and short-lived. DeepSeek keeps it on a **distributed SSD file system (3FS)**, which is huge and lasts much longer.

This is unusually practical for DeepSeek because **MLA's KV cache is tiny**, about 69 KiB per token in BF16 (Chapter 2). A 10,000-token prefix is only about 0.7 GB. Reading that from fast distributed storage is far cheaper than recomputing 10,000 tokens of prefill on a 671B MoE model.

## 5.2 How it behaves (from the DeepSeek API docs)

- **Enabled by default** for all users. No code changes are needed.
- **Prefix matching by units:** "A subsequent request can only hit the cache if it fully matches a cache prefix unit."
- **Where units are created:** at request boundaries (the end of the user input and the end of the model output), at detected common prefixes, and at **fixed token intervals** for long inputs and outputs.
- **Build time and lifetime:** "Cache construction takes seconds". Unused caches are cleared "usually within a few hours to a few days". It is **best-effort**, with no guaranteed hit rate.
- **Visibility:** the response `usage` reports `prompt_cache_hit_tokens` and `prompt_cache_miss_tokens`.
- **Pricing:** cache-hit input is much cheaper. In the Day-6 analysis, R1 was priced at **$0.14/M input tokens on a cache hit vs $0.55/M on a miss** (and $2.19/M output). Current prices are on DeepSeek's pricing page.

## 5.3 How much it matters in production

Published 24-hour figures (Feb 27–28, 2025):
- Total input tokens: **608B**
- Cache hits on disk: **342B (56.3%)**

More than half of all input tokens skipped prefill. That means more than half of the prefill compute was avoided, and TTFT dropped for those requests.

## 5.4 Why SSD instead of only HBM or DRAM **(our reasoning)**

| Tier | Capacity per node | Lifetime of a cached prefix | Shared across replicas? |
|---|---|---|---|
| HBM | ~640 GB total (8×80 GB), mostly used by weights and live KV | Seconds to minutes | No |
| CPU DRAM | ~1–2 TB | Minutes to hours | No (without extra work) |
| **Distributed SSD (3FS)** | Petabytes across the cluster | **Hours to days** | **Yes**: any prefill node can read any cached prefix |

The last column is the key one. A shared cache removes the need for strict **cache-aware routing**. A user's next turn can go to any prefill node and still hit the cache, because the cache lives in the shared file system rather than on one GPU. This simplifies load balancing (Chapter 3) and keeps hit rates high as the cluster scales.

The cost is latency: reading from SSD over RDMA takes longer than reading from HBM. With 3FS throughput, small MLA KV entries, and layer-by-layer loading overlapped with compute, the read is still much faster than recomputing the prefix.

## 5.5 V4.1: smaller KV on SSD too

The V4.1-Flash announcement (Sep 2026) claims its KV cache uses **"1/4 the HBM"** and **"1/8 the SSD storage"** of the previous generation (Chapter 8). Shrinking the persistent cache directly increases how much history the disk cache can hold and how fast it can be read.

## 5.6 How to get high hit rates as an API user

1. **Keep stable content first:** system prompt, tool definitions, few-shot examples and documents, with the changing user message last.
2. **Never put timestamps, request IDs or random data at the start** of the prompt.
3. **Append rather than rewrite** in multi-turn and agent loops. Editing earlier turns invalidates everything after the edit.
4. **Reuse quickly:** caches are best-effort and expire after hours to days.
5. **Measure:** log `prompt_cache_hit_tokens / (hit + miss)` per feature.

## Key takeaways

- DeepSeek stores prefix KV on a **cluster-wide SSD file system**, which only makes sense because MLA's cache is so small.
- In the published day, **56.3% of input tokens** were served from the disk cache.
- A shared, persistent cache makes hit rates high and largely independent of which node serves a request.
- Users see the benefit as lower **cache-hit pricing** and lower TTFT, if their prompts are structured for reuse.

## Exercises

1. Estimate the SSD read time for a 20,000-token prefix (MLA, BF16) at 10 GB/s per client. Compare it with recompute time at 50% MFU on 32 H800s (≈ 2 × 37B FLOPs per token).
2. Using DeepSeek's API, send the same long system prompt twice, a few seconds apart, and inspect `prompt_cache_hit_tokens`.
3. Design a cache-unit policy: where would you place unit boundaries for an agent that adds tool results each turn?
