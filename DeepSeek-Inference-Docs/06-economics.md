# Chapter 6 — The Economics: Reading DeepSeek's Published Numbers

> **Level:** Senior · **Goal:** use the published 24-hour statistics to check the architecture's claims, derive unit costs, and practice the [capacity and cost reasoning](../Inference-Engineering-Docs/03-senior/14-cost-and-capacity-planning.md) from the main guide.

## 6.1 The published numbers (V3 + R1, combined)

Window: **12:00 PM Feb 27 to 12:00 PM Feb 28, 2025 (UTC+8)**, covering web, app and API traffic.

| Metric | Value |
|---|---|
| Hardware | H800 GPUs, 8 per node |
| Peak node occupancy | **278 nodes** |
| Average node occupancy | **226.75 nodes** |
| Cost assumption | **$2 per H800 GPU-hour** (leasing) |
| Daily cost | **$87,072** |
| Total input tokens | **608B**, of which **342B (56.3%)** hit the on-disk KV cache |
| Total output tokens | **168B** |
| Average output speed | **20–22 tokens/s** per user |
| Average KV cache length per output token | **4,989 tokens** |
| Per-node throughput, prefill | **~73.7k input tokens/s** (including cache hits) |
| Per-node throughput, decode | **~14.8k output tokens/s** |
| Theoretical daily revenue (all tokens at R1 prices) | **$562,027** |
| "Cost profit margin" | **545%** |

R1 prices used: **$0.14/M** input on a cache hit, **$0.55/M** on a miss, and **$2.19/M** output.

DeepSeek's own caveats: actual revenue is **much lower**, because V3 is priced well below R1, web and app usage is free, and off-peak discounts apply. The 545% is a **theoretical** margin on **GPU leasing cost only**. It excludes staff, R&D, training, networking, storage and power above the lease price.

## 6.2 Checking the arithmetic

- Cost: 226.75 nodes × 8 GPUs × $2 × 24 h = **$87,072** ✓
- Revenue: 342B × $0.14/M + 266B × $0.55/M + 168B × $2.19/M = $47,880 + $146,300 + $367,920 = **$562,100**, matching the published $562,027 to within rounding ✓
- Margin: (562,027 − 87,072) / 87,072 = **5.45, i.e. 545%** ✓

## 6.3 Derived unit costs **(our estimate)**

Average GPUs: 226.75 × 8 = **1,814 H800s**.

| Unit | Calculation | Result |
|---|---|---|
| Blended cost per 1M tokens (input + output) | $87,072 / 776,000 M | **≈ $0.11** |
| Cost per 1M output tokens, charging all cost to output | $87,072 / 168,000 M | **≈ $0.52** |
| Decode throughput per GPU | 14.8k / 8 | **≈ 1,850 output tokens/s** |
| Prefill throughput per GPU (including cache hits) | 73.7k / 8 | **≈ 9,200 input tokens/s** |

Even charging every dollar to output tokens, the cost is about **$0.52 per million output tokens**, roughly 4× below R1's list output price.

## 6.4 Checking the decode design against the numbers **(our estimate)**

**Concurrent sequences per GPU.** 1,850 tokens/s per GPU ÷ ~21 tokens/s per user ≈ **88 sequences per GPU**, or about 700 per node.

**KV memory per GPU.** 88 sequences × 4,989 tokens × ~69 KiB (MLA, BF16) ≈ **29 GiB**. That fits easily in an 80 GB H800 next to the replicated attention and dense weights and 3 experts. Without MLA (full MHA, ~3.8 MiB/token) the same load would need ~1.6 TiB per GPU, which is impossible. **MLA is what makes this operating point feasible.**

**Tokens per expert per step.** One EP144 decode unit holds 144 × 88 ≈ 12,700 sequences. Each decode step routes each token to 8 experts, giving ~101,000 token–expert assignments spread over 288 expert slots ≈ **350 tokens per expert slot per step**, before counting MTP draft tokens.

Is that enough? For an FP8 expert GEMM, arithmetic intensity ≈ 2 × tokens ≈ 700 FLOPs/byte. The H800's FP8 ridge point is about 1979 TFLOPS / 3.35 TB/s ≈ 590. So the expert matrix multiplies run **near or above the compute-bound regime**. This is the reason for EP144: no single GPU could gather 350 tokens per expert on its own.

**Step time.** At ~21 tokens/s per user, a step is about **48 ms** (less per step if MTP adds tokens). That slow, throughput-oriented operating point is what lets batches get so large.

> These estimates assume averages. Real traffic has variance, MTP changes tokens per step, and the KV dtype and overheads are not published.

## 6.5 What drives the margin

| Lever | Evidence in the data |
|---|---|
| Disk prefix cache | 56.3% of input tokens skipped prefill |
| MoE sparsity + large EP | ~350 tokens per expert slot per step in decode (estimated) |
| MLA | Hundreds of ~5K-token sequences per GPU |
| FP8 end to end | Half the memory traffic, double the tensor-core rate vs BF16 |
| MTP speculation | ~1.8× decode tokens/s (V3 report) |
| Elastic capacity | Average 226.75 nodes vs peak 278. Night capacity goes to research and training |
| Pricing design | Cache-hit discounts and off-peak discounts shift demand toward cheap-to-serve requests |

## 6.6 Caveats when comparing with other providers

- The $2/GPU-hour figure is a lease-price assumption, not DeepSeek's actual cost.
- A throughput-oriented operating point (~20 tokens/s per user) costs less than a latency-oriented one. Providers selling 100+ tokens/s per user pay more per token.
- The output is mostly from R1, whose long reasoning traces make decode work dominant.
- One day is a snapshot. Traffic mix, cache hit rates and model versions change.

## Key takeaways

- The published numbers are internally consistent, and the arithmetic checks out.
- Derived cost is roughly **$0.11 per million blended tokens**, or at most about **$0.52 per million output tokens**.
- The decode design (EP144, MLA, large batches) is what makes ~88 concurrent long-context sequences per GPU and compute-efficient expert matrix multiplies possible.
- The "545% margin" is theoretical: lease cost only, at R1 list prices for all traffic.

## Exercises

1. Recompute the margin assuming 30% of traffic is billed at R1 prices and the rest is free. Is the service still profitable on lease cost?
2. If the cache hit rate fell from 56.3% to 20%, how many extra prefill tokens per day would need computing? Using 9,200 tokens/s per GPU, how many extra GPUs would that take?
3. Redo the per-GPU KV calculation with an FP8 KV cache. How many more concurrent sequences fit?
