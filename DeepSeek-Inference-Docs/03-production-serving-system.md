# Chapter 3 — The V3/R1 Production Serving System

> **Level:** Mid → Senior · **Goal:** understand DeepSeek's published production topology for V3/R1 and why each choice was made.
> **Primary source:** DeepSeek, *Day 6 — One More Thing: DeepSeek-V3/R1 Inference System Overview* (open-infra-index, Feb 2025).

## 3.1 Stated goals

DeepSeek states the objective as **"higher throughput and lower latency"**, achieved with **cross-node expert parallelism (EP)**:
- EP **scales the batch size**, which makes the expert matrix multiplies efficient and raises throughput.
- EP **spreads experts across GPUs**, so each GPU reads less weight memory per step, which lowers latency.

The overview also names the costs. EP adds cross-node communication, which must be overlapped with computation. It also forces **data parallelism (DP)** for the other layers, which then needs load balancing across DP instances.

## 3.2 Prefill/decode disaggregation

Prefill and decode run on **separate deployments with different parallelism**. This is the [disaggregated serving](../Inference-Engineering-Docs/03-senior/12-disaggregation-and-advanced-architectures.md) pattern applied at large scale.

### Prefill deployment

| Item | Published value |
|---|---|
| Parallelism | Routed experts **EP32**; MLA and shared expert **DP32** |
| Unit size | **4 nodes** (32 H800 GPUs) |
| Redundant routed experts | **32** |
| Per GPU | **9 routed experts + 1 shared expert** |

Check: 256 experts + 32 redundant copies = 288 expert slots, and 288 / 32 GPUs = 9 per GPU.

### Decode deployment

| Item | Published value |
|---|---|
| Parallelism | Routed experts **EP144**; MLA and shared expert **DP144** |
| Unit size | **18 nodes** (144 H800 GPUs) |
| Redundant routed experts | **32** |
| Per GPU | **2 routed experts + 1 shared expert** |

Check: 288 / 144 = 2 per GPU.

### Why decode uses a much bigger EP group **(our reasoning)**

- Decode steps carry only one token (or two with MTP) per sequence, so the number of tokens per step is small unless many GPUs pool their sequences. A group of 144 GPUs, each with its own data-parallel batch, sends **all** their tokens to just 2 experts per GPU. Each expert then sees a batch big enough to be efficient (see the estimate in Chapter 6).
- With only 2 experts per GPU, almost all of the HBM left after the replicated attention and dense weights goes to the **KV cache**. That supports more concurrent sequences, which in turn makes the batches bigger.
- Prefill already has thousands of tokens per request, so a smaller EP32 group reaches good efficiency with less communication.

### Earlier configuration in the V3 technical report **(from the V3 technical report)**

The V3 paper (Dec 2024) described a slightly different deployment: a **prefill** minimum unit of 4 nodes / 32 GPUs, with attention using TP4 plus sequence parallelism and DP8, and MoE using EP32; and a **decode** minimum unit of 40 nodes / 320 GPUs, with MoE at EP320 and one expert per GPU. The Day-6 production description (EP144, DP-only attention, 2 experts per GPU) shows the design changing in production. Treat specific numbers as tied to a point in time.

## 3.3 Hiding communication: overlap strategies

Cross-node all-to-all (dispatch tokens to experts, combine the results) is expensive, especially on H800s with reduced NVLink bandwidth. DeepSeek hides it behind computation.

### Prefill: dual micro-batch overlap
Split each batch into two micro-batches and alternate them, so one micro-batch's **communication** runs while the other's **computation** runs:

```
micro-batch A:  [attn A][dispatch A ~~~~][MoE A][combine A ~~~~]
micro-batch B:          [attn B]         [dispatch B ~~~~][MoE B][combine B ~~~~]
                compute and communication overlap in time ────►
```

### Decode: a 5-stage pipeline
In decode, the attention, dispatch, MoE and combine phases take **unequal** times. Simple two-way overlap leaves gaps, so DeepSeek **splits the attention layer into two steps** and runs a **5-stage pipeline** across two micro-batches to keep both compute and network busy.

DeepSeek published profiling traces of these schedules in the `profile-data` repository. You can open them in a trace viewer.

### Communication that doesn't steal compute
DeepEP's low-latency kernels for decode use RDMA and are designed so that waiting for communication does not occupy GPU streaming multiprocessors. See Chapter 4.

## 3.4 Three load balancers

With data-parallel attention and expert-parallel MoE, an imbalance anywhere makes everyone wait for the slowest GPU. DeepSeek runs three balancers:

| Balancer | Problem | Goals (as published) |
|---|---|---|
| **Prefill load balancer** | Different request counts and prompt lengths across DP instances | Balance **core-attention computation** across GPUs, and equalize **input tokens per GPU** (dispatch send load) |
| **Decode load balancer** | Different sequence counts and context lengths across DP instances | Balance **KV cache usage** across GPUs (attention load), and equalize **requests per GPU** (dispatch send load) |
| **Expert-parallel load balancer** | Some experts are popular | Balance expert computation and **"minimize the maximum dispatch receive load across all GPUs"**, using redundant copies of hot experts (EPLB, Chapter 4) |

**Lesson:** at this scale, the router and balancers are a core part of performance, not a side concern.

## 3.5 Precision on the wire

- **FP8**: matrix multiplications and **dispatch** transmissions (tokens sent to experts).
- **BF16**: core MLA computation and **combine** transmissions (expert outputs returned), where accuracy matters more.

Sending dispatch traffic in FP8 halves the bytes on the network for the larger of the two all-to-all directions.

## 3.6 Elastic capacity

The overview notes that DeepSeek **scales the number of inference nodes up at peak daytime and down at night**, and uses the freed nodes for research and training. Average occupancy was 226.75 nodes against a peak of 278 in the published window. Off-peak discounts give users an incentive to move work into the trough (later formalized as "off-peak rates 50% lower" in 2026).

## 3.7 The engine underneath

DeepSeek's April 2025 post states that its inference engine is "based on an early fork of vLLM". They did not open-source it whole because of:
- **Codebase divergence:** heavy customization for DeepSeek models.
- **Infrastructure dependencies:** ties to internal cluster-management tools.
- **Limited maintenance bandwidth.**

Instead they **extract standalone libraries** (FlashMLA, DeepEP, DeepGEMM, …), **share optimizations** upstream, and coordinate with open-source engines before model launches so support is ready on day 0. In practice vLLM and SGLang implement DeepSeek-style DP attention, large EP and prefill/decode disaggregation (Chapter 9).

## Key takeaways

- Prefill and decode are **separate pools with different parallelism**: EP32/DP32 on 4 nodes for prefill, EP144/DP144 on 18 nodes for decode.
- **Attention is data-parallel and experts are expert-parallel.** Redundant experts and three load balancers keep the GPUs evenly loaded.
- **Two-micro-batch overlap** (prefill) and a **5-stage pipeline** (decode) hide the all-to-all traffic.
- Precision is chosen per tensor and per message: FP8 for matrix multiplies and dispatch, BF16 for MLA and combine.

## Exercises

1. Why must attention be data-parallel when experts are spread across 144 GPUs? What would tensor-parallel attention cost on H800 links?
2. Draw a timeline of the decode 5-stage pipeline with attention split into two steps. Where are the bubbles if attention is not split?
3. If one expert receives 3× the average load, what happens to step time in an EP144 group without redundancy?
