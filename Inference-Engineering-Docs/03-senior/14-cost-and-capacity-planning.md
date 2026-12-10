# Chapter 14 — Cost, Capacity Planning and Hardware Selection

> **Level:** Senior · **Goal:** turn performance numbers into dollars, capacity plans and hardware decisions that leadership can act on.

## 14.1 The unit economics of tokens

```
cost per 1M output tokens = (GPU $/hour × GPUs per replica) / (output tokens per hour per replica at SLO) × 1,000,000
```

Example (illustrative prices — use your real contracts):
- 1× H100 at $2.50/hour serving an 8B FP8 model
- Sustained 2,500 output tokens/s at SLO (plus inputs)
- Tokens/hour = 9.0M → **$0.28 per 1M output tokens**

Same GPU at only 30% average utilization (traffic valleys) → effective cost ≈ **$0.93 per 1M**. **Utilization matters as much as raw performance.**

### Input vs output token costs
Input tokens are processed in parallel (prefill, compute-bound) and are far cheaper per token than output tokens (decode, memory-bound, one at a time). Typically 3–5× (sometimes more) cheaper per token. Cached input tokens are cheaper still. Price and plan capacity for both separately:

```
GPU-seconds per request ≈ input_tokens / prefill_rate_per_GPU + output_tokens / decode_rate_per_GPU_at_batch
```

## 14.2 Building a capacity model

Step 1 — **Characterize demand** (from production data or product forecasts):
- Peak requests/s (and the shape: daily/weekly cycle, burst factor)
- Input and output length distributions (p50/p90/p99, not just means)
- Prefix-cache hit rate
- SLO per traffic class

Step 2 — **Characterize supply** (benchmark each candidate config):
- For each (hardware, parallelism, quantization, engine) config, sweep load with a realistic trace and record the max throughput at SLO (**goodput per replica**).

Step 3 — **Compute replicas:**
```
replicas_needed = ceil( peak_load / goodput_per_replica × (1 + headroom) ) + N_redundancy
```
Headroom (20–40%) covers burstiness, failures and forecast error. N+1 or N+2 per region/zone.

Step 4 — **Cost:**
```
monthly_cost = replicas × GPUs_per_replica × $/GPU-hour × 730
```
Compare with on-demand vs. reserved vs. spot mixes; add networking, storage and engineering overhead.

Step 5 — **Iterate:** sensitivity analysis — what if output length doubles (reasoning model)? What if cache hit rate drops from 70% to 30%?

### Worked example

Demand: chat product, peak 40 req/s, avg 2,000 input (60% cache hit) and 400 output tokens, SLO p99 TTFT < 1 s, p99 ITL < 50 ms. Model: 70B.

| Config | Goodput/replica (req/s at SLO) | GPUs/replica | Replicas (+30%, +1) | GPUs | Cost @ $2.5/GPU-h | 
|---|---|---|---|---|---|
| H100 ×4, BF16, TP=4 | 6 | 4 | 10 | 40 | $73k/mo |
| H100 ×2, FP8, TP=2 | 4 | 2 | 14 | 28 | $51k/mo |
| H200 ×1, FP8, TP=1 | 2.5 | 1 | 22 | 22 | ~$48k/mo at $3.0/h |

(Numbers illustrative.) The cheapest config is often the one with **fewer GPUs per replica, quantized, on higher-memory hardware** — but verify it meets the ITL SLO; TP=1 may fail tight latency targets.

## 14.3 Hardware selection framework

Questions to answer:
1. **Memory capacity**: do weights + required KV fit with fewer GPUs? (HBM size often decides.)
2. **Memory bandwidth**: decode-heavy workloads scale with TB/s.
3. **Compute (FP8/FP4 TFLOPS)**: prefill-heavy and large-batch workloads.
4. **Interconnect**: TP/EP needs NVLink-class domains; large MoE benefits from rack-scale domains (NVL72).
5. **Software maturity**: are your engine, kernels and quantization formats fast on this hardware *today*?
6. **Availability and price**: $/hour, contract terms, lead time, regions.
7. **Power and density**: for owned data centers, kW per rack and cooling (liquid cooling for Blackwell-class).

Compare on **$ per 1M tokens at your SLO for your workload** — never on spec-sheet TFLOPS or list price alone. A GPU twice the price that delivers 3× goodput is cheaper.

Example heuristics:
- Small models (≤ 8B), high volume: many cheaper GPUs (L4, L40S) or H100 with high batch; consider CPU for embeddings.
- 70B-class dense: H100/H200 with FP8; H200/MI300X let you use fewer GPUs per replica.
- Frontier MoE: high-bandwidth, large-NVLink-domain systems (H200/B200 nodes, GB200 NVL72) with EP + disaggregation.
- Ultra-low latency premium tier: specialized hardware or large-TP configurations with speculation.

## 14.4 Build vs. buy

| Option | Pros | Cons |
|---|---|---|
| Third-party model APIs | Zero ops, frontier models, pay per token | Less control, data governance, cost at high volume |
| Managed open-model inference providers | Open weights, less ops | Vendor lock-in on pricing/features |
| Cloud GPUs + self-hosted engine | Control, customization, cost at scale | Ops burden, GPU availability |
| Owned hardware / colocation | Lowest unit cost at sustained high utilization | Capex, long lead times, depreciation risk, staff |

Break-even analysis: self-hosting wins when **sustained utilization is high** and you have the team to run it. Include engineering salaries, on-call and opportunity cost.

## 14.5 Levers ranked by typical cost impact

| Lever | Typical gain | Notes |
|---|---|---|
| Right-size the model (smaller / distilled / routing easy queries to small models) | 2–20× | Biggest lever; needs quality evals |
| Fleet utilization (batch traffic, autoscaling, bin-packing) | 1.5–3× | Operational excellence |
| Prefix caching + cache-aware routing | 1.3–3× on input-heavy workloads | Prompt discipline |
| Quantization (FP8 → FP4) | 1.5–2.5× | Eval-gated |
| Batching/scheduler tuning | 1.2–2× | Often low-hanging fruit |
| Better hardware generation | 1.5–3× per $ (varies) | Software maturity lag |
| Speculative decoding | 1.5–3× latency; throughput gain varies by load | Best at low/medium batch |
| Kernel work | 1.1–1.5× | High effort, compounding |
| Disaggregation / large-scale EP | 1.3–2×+ at scale | High complexity |

## 14.6 Communicating to leadership

Translate engineering into business terms:
- "Moving from BF16 TP=4 to FP8 TP=2 cuts cost per 1M tokens by 38% with no measurable quality change on our eval suite; p99 ITL rises from 31 to 42 ms, within SLO."
- Present ranges and assumptions (traffic growth, length distributions).
- Show the throughput–latency curve so stakeholders see the trade-off they're choosing.
- Flag risks: GPU supply, vendor dependency, model roadmap changes (e.g. a reasoning model may 5× output tokens).

## Key takeaways

- Cost per token = hardware cost ÷ **goodput** — and real-world utilization often matters more than peak performance.
- Capacity plans come from realistic demand distributions × benchmarked goodput per config × headroom.
- Pick hardware by **$/token at SLO for your workload**; memory capacity and bandwidth usually dominate for LLMs.
- The largest savings usually come from model choice and utilization, not kernels.

## Exercises

1. Build a spreadsheet capacity model with inputs: peak RPS, length distributions, cache hit rate, goodput per replica, GPU price. Output: GPUs needed and $/1M tokens.
2. Recompute it assuming a reasoning model that produces 4× more output tokens. Which hardware config becomes optimal?
3. Calculate the break-even monthly token volume at which self-hosting a 70B model beats a $0.90 per 1M-token API price.
