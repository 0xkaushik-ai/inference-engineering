# Chapter 7 — DeepSeek Sparse Attention (V3.2)

> **Level:** Senior · **Goal:** understand how V3.2 cut long-context cost with learned sparse attention, and what it changes in serving.

## 7.1 The problem it solves

With MLA, the KV cache is small, but **attention compute still grows with context length**. Each decode step attends over every previous token, and prefill attention grows quadratically. R1-style reasoning and agent workloads have long contexts (average **4,989** tokens of KV per output token in the Feb 2025 data, and much more for agents), so attention became a growing share of cost.

## 7.2 What DSA is

From the announcement (Sep 29, 2025): DeepSeek-V3.2-Exp, "built on V3.1-Terminus, … debuts DeepSeek Sparse Attention (DSA) for faster, more efficient training & inference on long context", and "DSA achieves fine-grained sparse attention with minimal impact on output quality."

How it works **(from the V3.2 technical report; check the exact details there)**:

```
for each query token:
   1. Lightning indexer (cheap: few heads, low precision such as FP8)
      scores every previous token  →  relevance scores
   2. Select the top-k tokens (k = 2048 in the paper)
   3. Run full MLA attention over only those k tokens' latent KV
```

- The **indexer** still looks at all tokens, but it is very cheap per token. The expensive MLA attention runs over at most k tokens.
- Main attention cost goes from roughly **O(L²)** to **O(L·k)** for a sequence of length L.
- The model was **continued-trained** to adapt to sparse attention (indexer warm-up, then sparse training), so quality matches the dense V3.1-Terminus on most benchmarks.
- DSA is built on MLA in its MQA-style form (one shared latent KV per token), so the selected tokens' KV is shared by all query heads. This makes sparse gathers efficient.

## 7.3 Serving implications

| Aspect | Effect |
|---|---|
| Decode attention cost | Bounded by k tokens instead of the full context, so the per-step cost of long contexts stops growing (apart from the indexer) |
| Prefill cost for long prompts | Large reduction at long lengths. Short prompts (≤ k tokens) see little change |
| KV cache **size** | **Not reduced**: all tokens' KV must stay available because any of them may be selected |
| Memory access pattern | Gather-style reads of selected tokens. Kernels need paged, index-driven loads |
| New kernels | Indexer scoring (DeepGEMM later added an FP4 indexer) and sparse MLA attention (FlashMLA sparse kernels: up to **640 TFLOPS prefill / 410 TFLOPS decode** on H800) |
| Kernel languages | Key kernels released "in TileLang & CUDA" for research and portability |

**Note:** DSA reduces compute, not KV storage. V4 later addresses storage with compressed attention (Chapter 8).

## 7.4 Business result

The announcement paired the release with **"API prices cut by 50%+"**, effective immediately. A cheaper architecture led directly to a lower price. The official **DeepSeek-V3.2** (Dec 1, 2025) kept the same pricing and made DSA the production default. It was also DeepSeek's "first model to integrate thinking directly into tool-use".

## 7.5 Comparison with other long-context techniques

| Technique | Reduces compute? | Reduces KV memory? | Learned? |
|---|---|---|---|
| Sliding-window attention | Yes | Yes | Architectural, fixed |
| StreamingLLM / attention sinks | Yes | Yes | No (heuristic) |
| H2O / SnapKV (KV eviction) | Yes | Yes | No (heuristic, lossy) |
| Quest-style page selection | Yes | No (KV kept, maybe offloaded) | No |
| **DSA** | **Yes** | **No** | **Yes (trained indexer)** |
| V4 compressed attention (CSA/HCA) | Yes | **Yes** | Yes (Chapter 8) |

## Key takeaways

- DSA puts a cheap learned **indexer** in front of MLA and attends only to the **top-k** selected tokens.
- It bounds per-token attention compute for long contexts. KV memory is unchanged.
- It needs new kernels (indexer and sparse MLA) and justified a **50%+ price cut**.

## Exercises

1. For a 64K-token context with k = 2048, what fraction of dense attention FLOPs does the main attention do? What must the indexer's cost be for the total to stay below 10% of dense?
2. Why doesn't DSA reduce KV memory? Propose a tiering scheme (HBM / DRAM / SSD) that exploits the fact that only k tokens are read per step.
3. Benchmark V3.1-Terminus against V3.2 on the same hardware at 4K, 32K and 128K context and plot decode tokens/s.
