# Chapter 7 — KV-Cache Engineering

> **Level:** Mid · **Goal:** treat the KV cache as the scarce resource it is — shrink it, share it, reuse it, and tier it.

Recall: `KV bytes/token = 2 · L · H_kv · D_head · bytes`. Every technique in this chapter attacks one factor of that formula, or avoids recomputing/re-storing it.

## 7.1 Architectural reductions (decided at model-design time)

You usually don't choose the architecture, but you must understand it because it changes serving economics drastically.

### Multi-Head Attention (MHA)
Every query head has its own K/V head. `H_kv = H_q` (e.g. 32). Largest KV cache.

### Multi-Query Attention (MQA)
All query heads share **one** K/V head. `H_kv = 1`. KV shrinks 32×; some quality loss; awkward for tensor parallelism (the single KV head must be replicated).

### Grouped-Query Attention (GQA)
Query heads are split into groups; each group shares a K/V head. E.g. 32 Q heads, 8 KV heads → 4× smaller than MHA. The modern default (Llama 3, Qwen, Mistral).

```
MHA:  Q1 Q2 Q3 Q4 Q5 Q6 Q7 Q8      GQA (2 groups):  Q1 Q2 Q3 Q4 | Q5 Q6 Q7 Q8
      K1 K2 K3 K4 K5 K6 K7 K8                          K1         |  K2
MQA:  Q1 ... Q8 → K1
```

GQA also raises the arithmetic intensity of decode attention (each loaded K/V serves several query heads).

### Multi-head Latent Attention (MLA) — DeepSeek-V2/V3
Compresses K and V into a small shared **latent vector** per token (e.g. 512 dims + 64 for RoPE) instead of full per-head K/V. KV cache becomes several times smaller than even GQA. At decode time, projection matrices can be "absorbed" so attention runs directly over the latent cache. Requires specialized kernels (FlashMLA etc.).

### Sliding-window and hybrid attention
- **Sliding window** (e.g. Mistral 7B v0.1, some Gemma layers): each layer only attends to the last W tokens → KV per sequence capped at W tokens for those layers.
- **Hybrid local/global**: most layers sliding-window, some layers full attention (Gemma 2/3, GPT-OSS style). Engine must manage different cache sizes per layer type.
- **Linear attention / state-space layers** (Mamba, RWKV, hybrid models like Jamba, Qwen3-Next-style gated delta layers): constant-size recurrent state instead of a growing KV cache. Engines need a separate "state cache" manager alongside paged KV.

## 7.2 KV-cache quantization

Store K/V in FP8 (or INT8/INT4) instead of BF16:
- FP8 KV → **2× more tokens** in the same memory, and ~2× less memory traffic in decode attention.
- Usually negligible quality loss with per-tensor or per-head scales; INT4/2-bit KV (KIVI-style) needs more care, often keeping recent tokens in higher precision.

```bash
vllm serve <model> --kv-cache-dtype fp8
```

Always evaluate long-context tasks specifically — KV quantization errors accumulate over long sequences.

## 7.3 Prefix caching (automatic KV reuse)

Many requests share a prefix:
- The same **system prompt** (often thousands of tokens) on every request.
- **Multi-turn chat**: turn *n* contains all of turns 1…n−1.
- **Few-shot examples**, **RAG documents** reused across queries, **agent loops** re-sending a growing transcript.

If the KV for that prefix is already in memory, skip its prefill entirely. TTFT and prefill compute drop proportionally to the hit rate.

### Hash-based block caching (vLLM)
Each full block is identified by a hash of (parent block hash, tokens in this block, extra keys like LoRA ID / image hashes). New requests look up their block hashes; matching blocks are reused. Freed blocks stay in an **LRU** pool until memory is needed.

### Radix-tree caching (SGLang RadixAttention)
KV for all cached sequences is organized in a **radix tree** keyed by token sequences. Finds the longest matching prefix at token granularity; evicts leaves by LRU. Combined with cache-aware scheduling, it excels for agent/tool-calling workloads with branching conversations.

```
                [system prompt]
                /             \
         [user: Q1]          [user: Q7]
         /       \
 [asst: A1]    [asst: A1']
     |
 [user: Q2]
```

### Making prefix caching work in practice
- **Put static content first**, dynamic content last. A timestamp at the start of the system prompt destroys every cache hit.
- Keep tool definitions and system prompts byte-identical across requests.
- In multi-replica deployments, use **cache-aware routing** (Ch. 13) so the same conversation lands on the replica holding its prefix — otherwise hit rates collapse as you scale out.
- Measure hit rate (`prefix_cache_hits / queries` in tokens). Production chat/agent systems often see 50–90%.
- Providers price cached input tokens at a steep discount precisely because the compute is saved.

## 7.4 KV-cache offloading and tiering

HBM is small; CPU DRAM and SSD are big. Tier the cache:

```
GPU HBM  (hot, ~TB/s)  ──►  CPU DRAM (warm, ~50 GB/s over PCIe)  ──►  local NVMe / remote store (cold)
```

Uses:
- Keep evicted prefix blocks on CPU instead of discarding them → more hits for long-tail conversations (e.g. users returning after minutes).
- Share KV across replicas through a distributed KV store (LMCache, Mooncake store, NVIDIA Dynamo KV block manager).
- Support huge contexts that don't fit in HBM.

**Is reload faster than recompute?** Compare, per token:

```
reload cost    ≈ KV_bytes_per_token / link_bandwidth
recompute cost ≈ 2 · P / achieved_prefill_FLOPs      (+ attention cost, which grows with prefix length)
```

| Model | KV/token | Reload @ 50 GB/s (PCIe) | Reload @ 5 GB/s (SSD) | Recompute @ 500 TFLOPS |
|---|---|---|---|---|
| 8B (GQA) | 128 KiB | ~2.6 µs | ~26 µs | ~32 µs |
| 70B (GQA) | 320 KiB | ~6.5 µs | ~65 µs | ~280 µs |

So reloading from CPU memory is typically 10–40× cheaper than recomputing, and even SSD is competitive for large models. It becomes a loss when the link is slow or contended, when the GPU is idle anyway (recompute is "free"), or when per-request transfer setup overheads dominate for short prefixes. **Compute this ratio for your model, hardware and link** — and overlap transfers with computation (layer-by-layer pipelining) so reload latency is hidden.

## 7.5 Eviction policies

When memory is full, which cached blocks go first?
- **LRU** — default; works well for conversations.
- **Prefix-aware**: evict leaves before shared internal nodes (a shared system prompt is worth more than one user's tail).
- **Cost-aware**: weigh recompute cost (long prefixes are expensive to rebuild) and reuse probability.
- **Pinning**: keep known-hot prefixes (the main system prompt) resident.

## 7.6 Token-level KV compression (research → production)

For very long contexts, keep only the "important" tokens' KV:
- **Attention sinks / StreamingLLM**: keep the first few tokens plus a recent window.
- **H2O, SnapKV, PyramidKV**: keep tokens with high accumulated attention.
- **Quest / sparse retrieval attention**: keep all KV (maybe offloaded) but only load the top-k relevant pages each step.

These trade quality for memory and are workload-sensitive; validate on long-context benchmarks (RULER, needle-in-a-haystack, LongBench) before shipping.

## 7.7 KV-cache capacity planning

```
KV tokens available = (HBM × util − weights − overhead) / KV_bytes_per_token
Max concurrent sequences ≈ KV tokens available / average (prompt + output) length
```

Example: H100 80 GB, Llama-3.1-8B BF16:
- (80 × 0.9 − 16 − 2) GB ≈ 54 GB free
- BF16 KV 128 KiB/token → ~440K tokens; FP8 KV → ~880K tokens
- Average sequence 3K tokens → ~145 (BF16) or ~290 (FP8) concurrent sequences

Same GPU, Llama-3.1-70B FP8 needs ~70 GB of weights alone → only ~0–2 GB for KV: practically unusable. Use 2+ GPUs or a bigger-memory GPU. **Memory capacity, not compute, decides the hardware for big models with long contexts.**

## Key takeaways

- KV cache size is shaped by architecture (MHA → GQA → MQA/MLA, sliding windows, hybrids), precision (FP8 KV) and reuse (prefix caching).
- Prefix caching is often the **single largest TTFT and cost win** for chat and agents — but requires prompt discipline and cache-aware routing.
- Offloading is a calculation, not a default: compare reload bandwidth vs. recompute cost.

## Exercises

1. Compute KV per token for DeepSeek-V3 MLA (61 layers, 576 values per token per layer, BF16) and compare with a hypothetical GQA version (8 KV heads × 128 dims).
2. Send 200 requests sharing a 4K-token system prompt, with prefix caching on and off. Compare TTFT p50 and prefill tokens/s.
3. Add a timestamp to the start of the system prompt and re-measure the cache hit rate.
