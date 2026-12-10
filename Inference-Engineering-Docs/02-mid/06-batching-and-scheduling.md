# Chapter 6 — Batching and Scheduling

> **Level:** Mid · **Goal:** understand the scheduler — the component that most determines throughput and tail latency.

## 6.1 Why batching is the #1 optimization

From Chapter 3: in decode, reading the weights costs the same whether you serve 1 or 64 requests. So aggregate throughput grows almost linearly with batch size until either:

1. **KV-cache memory** runs out (can't fit more concurrent sequences), or
2. **compute** becomes the bottleneck (batch ≈ ridge point, a few hundred tokens), or
3. **latency SLOs** are violated (each step gets slower as batch grows).

The scheduler's job is to keep the batch as large as possible without breaking (1) or (3).

## 6.2 Static batching (the old way)

Group N requests, run them together until **all** finish, then start the next group.

```
req A ████████████████████████████
req B ████████░░░░░░░░░░░░░░░░░░░░   ░ = finished, slot wasted
req C ████████████░░░░░░░░░░░░░░░░
req D ███░░░░░░░░░░░░░░░░░░░░░░░░░
```

Problems: short requests wait for long ones; new arrivals wait for the whole batch; padding wastes compute. Utilization is terrible for LLMs because output lengths vary 100×.

## 6.3 Continuous (in-flight, iteration-level) batching

Introduced by the Orca paper (2022). The scheduler makes a decision **every decode step**:
- Finished sequences leave immediately.
- Waiting sequences join immediately (after their prefill).

```
step:   1 2 3 4 5 6 7 8 9 ...
slot0:  A A A A A A A A A
slot1:  B B B E E E E E E      ← E joins the moment B finishes
slot2:  C C C C C F F F F
slot3:  D G G G G G H H H
```

This alone gave 2–20× throughput gains over static batching. Every modern engine does it.

Because sequences in a batch have different lengths, there is no padding: tokens from all sequences are **flattened into one "ragged" batch**, and attention kernels use per-sequence offsets (varlen attention).

## 6.4 PagedAttention: virtual memory for the KV cache

**Problem:** if each request reserves contiguous KV memory for its *maximum* length, most of it sits empty (we don't know output length in advance). Early systems wasted 60–80% of KV memory to fragmentation and over-reservation.

**Solution (vLLM, 2023):** split the KV cache into fixed-size **blocks** (e.g. 16 tokens each), like OS pages. Each sequence has a **block table** mapping logical blocks → physical blocks anywhere in memory.

```
Sequence A logical blocks:  [0][1][2]          Physical KV pool:
Block table A:               7  2  9           ┌──┬──┬──┬──┬──┬──┬──┬──┬──┬──┐
                                               │  │  │A1│  │  │  │  │A0│  │A2│
Sequence B logical blocks:  [0][1]             │B0│  │  │B1│  │  │  │  │  │  │
Block table B:               0  3              └──┴──┴──┴──┴──┴──┴──┴──┴──┴──┘
```

Benefits:
- Waste limited to the last partial block per sequence (<4% typically).
- Allocate on demand as sequences grow.
- **Sharing**: multiple sequences can point to the same physical blocks (prefix caching, parallel sampling `n>1`, beam search) with copy-on-write.

The attention kernel reads K/V through the block table (an indirection), which costs a little but is well worth it.

## 6.5 Admission control and preemption

The scheduler admits a waiting request only if enough free blocks exist. But decode sequences grow, and memory can run out mid-flight. Then the scheduler must **preempt** a running sequence:

| Strategy | How | Cost |
|---|---|---|
| **Recompute** | Drop its KV blocks; later re-prefill prompt + generated tokens | Wasted compute (usually cheap for short sequences) |
| **Swap** | Copy its KV blocks to CPU memory; copy back later | PCIe bandwidth; good for long sequences |

Frequent preemption is a red flag → reduce `max-num-seqs`, increase memory for KV, quantize KV, or add capacity. Monitor the preemption counter.

Watermarks: engines keep a small reserve of free blocks so running sequences can grow without immediate preemption.

## 6.6 Mixing prefill and decode: the interference problem

A prefill of a 16K-token prompt can take hundreds of milliseconds. If the engine runs it as one step, **every decoding user stalls** for that duration → ITL spikes ("hiccups" in streaming).

Options:
1. **Prefill-prioritized** (early vLLM default): run waiting prefills first → great TTFT, bad ITL spikes.
2. **Decode-prioritized**: protect ITL, but TTFT suffers under load.
3. **Chunked prefill** (Sarathi-Serve): best of both.

## 6.7 Chunked prefill

Split long prompts into chunks (e.g. 512–2,048 tokens) and build every step from a fixed **token budget**:

```
token budget per step = 2048
step k:  [ 60 decode tokens (one per running seq) ] + [ 1988-token chunk of a new prompt ]
step k+1:[ 60 decode tokens ] + [ next chunk ]
```

Effects:
- Decode tokens "piggyback" on compute-bound prefill work → the decode part becomes almost free, raising GPU utilization.
- ITL is bounded by the step budget → smooth streaming.
- TTFT for long prompts slightly increases (spread over several steps).

Tuning `max-num-batched-tokens` (the budget):
- **Smaller** (e.g. 512–2,048): better ITL, slightly worse TTFT/throughput.
- **Larger** (e.g. 8,192–16,384): better TTFT and throughput, worse ITL.

## 6.8 Scheduling policies

- **FCFS** (first-come first-served): fair, simple, default.
- **Priority classes**: interactive traffic before batch traffic; preempt low-priority under pressure.
- **Shortest-job-first approximations**: prefer requests predicted to be short — reduces mean latency, risks starving long requests (needs aging).
- **Fairness across tenants**: token-based fair queuing (e.g. Virtual Token Counter) so one heavy tenant can't starve others.
- **Cache-aware scheduling**: prioritize requests whose prefix is already cached (SGLang's longest-prefix-match policy) to maximize hit rate.
- **Deadline/SLO-aware**: schedule to maximize goodput, deprioritizing requests that will miss SLO anyway.

## 6.9 Async scheduling and CPU overhead

Each step: scheduler decides batch (CPU) → prepare inputs (CPU) → launch GPU forward → sample → detokenize → stream. If the CPU part takes 5 ms and the GPU step takes 10 ms and they run serially, you lose a third of your throughput.

Modern engines:
- **Overlap** CPU scheduling of step *n+1* with GPU execution of step *n* (zero-overhead / async scheduling).
- Move detokenization and HTTP handling to **separate processes**.
- Use **CUDA graphs** to cut kernel launch overhead (Ch. 9).

Symptom of CPU-bound serving: GPU "SM active" well below 100% between steps, visible gaps in an Nsight Systems timeline.

## 6.10 Little's Law for sizing batches

```
Concurrency (L) = Throughput (λ) × Latency (W)
```

If each request generates 400 tokens at 40 tokens/s (W = 10 s for decode) and you want 20 requests/s per replica, you need ~200 concurrent sequences. Check the KV budget: 200 × (2K prompt + 400 out) × 128 KiB ≈ 60 GiB — feasible for an 8B model on an 80 GB GPU, not for a 70B model on two.

## 6.11 A tuning procedure

1. Set `max-model-len` to what you actually need.
2. Maximize memory for KV (`gpu-memory-utilization`), consider FP8 KV cache.
3. Sweep `max-num-seqs` (e.g. 32 → 512) at your target arrival rate; watch preemptions and p99 TPOT.
4. Sweep `max-num-batched-tokens` to balance TTFT vs. ITL.
5. Enable prefix caching if prompts share prefixes; measure the hit rate.
6. Re-run the throughput–latency curve; pick the operating point meeting your SLO.

## Key takeaways

- **Continuous batching** + **paged KV memory** are the foundation of every modern engine.
- Long prefills interfere with decodes; **chunked prefill** smooths ITL by mixing both in a fixed token budget.
- Preemptions, queue depth and KV utilization are the scheduler's vital signs.
- CPU overhead can silently waste GPU time — overlap it.

## Exercises

1. With vLLM, set `max-num-batched-tokens` to 512, 2048 and 8192. Measure p99 ITL and p50 TTFT with a mix of 200-token and 16K-token prompts.
2. Force preemptions by limiting `gpu-memory-utilization` and sending long outputs. Observe the preemption metric and latency.
3. Implement a toy continuous-batching scheduler in Python with a fake "model" whose step time = 10 ms + 0.1 ms × batch size. Compare throughput with static batching.
