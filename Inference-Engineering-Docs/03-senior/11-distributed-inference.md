# Chapter 11 — Distributed Inference

> **Level:** Senior · **Goal:** serve models that don't fit — or don't run fast enough — on one GPU, and choose the right parallelism for a given latency/throughput target.

## 11.1 Why go multi-GPU?

1. **Capacity**: weights + KV cache exceed one GPU's memory (70B BF16 = 140 GB; DeepSeek-V3 671B FP8 ≈ 700 GB).
2. **Latency**: splitting each layer across GPUs aggregates their memory bandwidth → faster decode per user.
3. **Throughput**: more replicas serve more users.

Each goal suggests a different parallelism strategy.

## 11.2 The parallelism toolbox

| Strategy | What's split | Communication | Helps |
|---|---|---|---|
| **Data parallel (DP) / replicas** | Nothing — full copies | None (between replicas) | Throughput |
| **Tensor parallel (TP)** | Each weight matrix across GPUs | All-reduce every layer (2× per layer) | Capacity + per-user latency |
| **Pipeline parallel (PP)** | Layers into stages on different GPUs | Point-to-point activations between stages | Capacity, cross-node |
| **Expert parallel (EP)** | MoE experts across GPUs | All-to-all token dispatch/combine | MoE capacity + throughput |
| **Sequence / context parallel (SP/CP)** | The sequence dimension (long prompts) | Ring/all-gather of KV | Very long context prefill |
| **Attention DP** | Attention runs data-parallel, MoE runs expert-parallel | Mixed | MoE with small KV heads (MLA) |

## 11.3 Tensor parallelism (Megatron-style)

For an MLP `Y = (X·A)·B`:
- Split **A by columns** across N GPUs: each computes `X·A_i` locally (no communication, the activation function is elementwise).
- Split **B by rows**: each computes `(X·A_i)·B_i`, a partial sum.
- **All-reduce** the partial sums → `Y`.

Attention: split **heads** across GPUs (QKV column-parallel, output projection row-parallel) → one all-reduce.

```
         X (replicated)
     ┌─────┼─────┐
   X·A₁  X·A₂  X·A₃ ...        (column-parallel, no comm)
     │     │     │
  ·B₁   ·B₂   ·B₃              (row-parallel → partial sums)
     └──all-reduce──┘
           Y
```

So **2 all-reduces per transformer layer**. Cost per all-reduce ≈ `2 · (N−1)/N · bytes / link_BW` + latency.

Properties:
- Each GPU holds `1/N` of the weights and `1/N` of the KV heads → decode step reads `1/N` of the bytes per GPU → near-linear latency speedup **if** communication is fast.
- Requires **NVLink-class** bandwidth; TP across PCIe or across nodes usually hurts.
- KV heads must divide evenly (or be replicated): a model with 8 KV heads at TP=16 replicates KV, wasting memory.
- Communication is latency-sensitive at small batch: optimized all-reduce kernels (custom one-shot/two-shot all-reduce, NVLS/multimem on NVSwitch) matter greatly.

Rule: **TP within a node (≤ 8 GPUs, or up to 72 in NVL72 domains)**.

## 11.4 Pipeline parallelism

Assign layers 1–20 to GPU0, 21–40 to GPU1, etc. Only the activation at stage boundaries moves (small: `batch × hidden` per token).

- Communication-light → works **across nodes** and over slower links.
- **Does not reduce per-token latency** — a token still passes every layer sequentially; it adds hop latency.
- Needs multiple micro-batches in flight to keep all stages busy (else "pipeline bubbles"). Continuous batching naturally provides concurrent micro-batches.

Use PP when the model doesn't fit in one node, or when interconnect is weak.

## 11.5 Data parallelism / replicas

Run independent copies behind a load balancer. Linear throughput scaling, no inter-replica communication, simplest to operate. Usually the outermost dimension: e.g. "8 replicas, each TP=4".

## 11.6 Mixture-of-Experts and expert parallelism

**MoE models** (Mixtral, DeepSeek-V3/R1, Qwen3-MoE, GPT-OSS, Llama 4, Kimi K2…) replace the MLP with many experts; a router sends each token to the top-k (e.g. 8 of 256). Only a fraction of parameters is **active** per token (DeepSeek-V3: 37B active of 671B total).

Implications:
- **Memory** scales with *total* params; **compute per token** scales with *active* params.
- At small batch, each token touches different experts → you still read many experts' weights → memory-bound and inefficient. MoE needs **large batches** to amortize expert weight reads (every expert should see many tokens).
- **Expert parallelism (EP)**: place different experts on different GPUs. Each layer does an **all-to-all dispatch** (send tokens to the GPUs holding their experts) and an **all-to-all combine**.
- Load imbalance: popular experts become hotspots → **redundant experts** (replicate hot experts) and expert-placement load balancers (e.g. EPLB).
- Communication libraries: DeepEP, NVSHMEM-based all-to-all, pplx-kernels; overlap via two-batch overlap (split batch into two micro-batches so one computes while the other communicates).

Large-scale MoE serving (e.g. DeepSeek-style): **attention data-parallel + MoE expert-parallel** across 16–300+ GPUs, combined with prefill/decode disaggregation (Chapter 12). This is the frontier of inference systems engineering.

## 11.7 Context / sequence parallelism

For 100K–1M-token prompts, prefill attention on one GPU is slow (quadratic). **Context parallelism** splits the sequence across GPUs; **Ring Attention** passes K/V blocks around a ring so each GPU attends its queries to all keys, overlapping communication with compute. Primarily a TTFT optimization for very long inputs.

## 11.8 Choosing a configuration

Inputs: model size, target per-user tokens/s, target TTFT, traffic, GPU type, interconnect.

Procedure:
1. **Minimum GPUs for capacity**: `(weights + min_KV_needed) / usable_HBM_per_GPU`, rounded up to a valid TP size.
2. **Latency check**: estimate decode step time at your target batch:
   `t ≈ (weights/TP + KV_read/TP) / BW + 2 · n_layers · allreduce_time(TP)`.
   Increase TP until per-user speed meets the target — with diminishing returns as communication grows.
3. **Throughput**: compute tokens/s per GPU for candidate TP sizes; fewer GPUs per replica usually gives better **per-GPU** throughput (less comm overhead) but worse per-user latency.
4. **Replicas**: `ceil(peak_load / per_replica_capacity_at_SLO)`, plus headroom.
5. **Validate** with benchmarks; the analytical model is a starting point.

Typical outcomes:
- 8B dense: TP=1, many replicas.
- 70B dense: TP=2 (FP8, H100/H200) for throughput; TP=4–8 for low latency.
- 400B+ dense: TP=8 within node; PP across nodes if needed.
- Large MoE: EP across many GPUs/nodes with attention DP; or TP=8 single-node for smaller deployments.

| Goal | Prefer |
|---|---|
| Lowest cost per token | Smallest TP that fits, many replicas, large batches |
| Lowest latency per user | Larger TP (up to node size), small batches, speculation |
| Model too big for node | TP within node × PP across nodes (or EP for MoE) |

## 11.9 Multi-node practicalities

- Inter-node networking: InfiniBand or RoCE, 400–800 Gb/s per GPU; GPUDirect RDMA.
- NCCL tuning (`NCCL_IB_HCA`, `NCCL_SOCKET_IFNAME`, topology files); verify bandwidth with `nccl-tests` before blaming the engine.
- Orchestration: Ray, Kubernetes with LeaderWorkerSet, Slurm; all ranks must start together and fail together.
- Failure domain grows: one bad GPU (Xid error, ECC fault) takes down a whole multi-node replica — health checks and fast replacement matter.
- Loading weights on many nodes simultaneously can saturate storage → stage weights locally, use peer-to-peer weight distribution.

## 11.10 Example launch commands

```bash
# 70B on 4 GPUs, tensor parallel
vllm serve meta-llama/Llama-3.1-70B-Instruct --tensor-parallel-size 4

# 2 nodes × 8 GPUs: TP=8 inside each node, PP=2 across nodes (Ray cluster)
vllm serve <405B-model> --tensor-parallel-size 8 --pipeline-parallel-size 2

# SGLang, large MoE with DP attention + expert parallelism
python -m sglang.launch_server --model-path deepseek-ai/DeepSeek-V3 \
  --tp 16 --dp 16 --enable-dp-attention --nnodes 2 --node-rank 0 --dist-init-addr <host:port>
```

(Flags evolve quickly; consult current docs.)

## Key takeaways

- **TP** cuts per-user latency and adds capacity but needs NVLink; **PP** adds capacity across slow links but not speed; **DP** adds throughput; **EP** is how MoE scales.
- MoE models are memory-heavy but compute-light per token and need big batches plus all-to-all communication.
- Choose the smallest parallel configuration that meets latency, then scale out with replicas.

## Exercises

1. Estimate the decode step time of a 70B BF16 model at batch 1 for TP = 2, 4, 8 on H100 (3.35 TB/s), assuming 15 µs per all-reduce and 160 all-reduces per step. Where do returns diminish?
2. Run `nccl-tests` `all_reduce_perf` on your machine; plot bandwidth vs. message size.
3. For a 671B-total / 37B-active MoE in FP8, how many H200s are needed just for weights? What batch size would make each expert see ≥ 32 tokens per step with 256 experts and top-8 routing?
