# Chapter 4 — The Kernels and Libraries

> **Level:** Mid → Senior · **Goal:** know what each open-source DeepSeek component does, where it sits in the serving path, and what performance it claims.

```
request ─► [vLLM-fork engine: scheduler, KV manager]
             │
             ├─ attention ──────► FlashMLA     (MLA decode/prefill; later sparse DSA kernels)
             ├─ linear / experts ► DeepGEMM     (FP8 GEMMs, grouped MoE GEMMs)
             ├─ dispatch/combine ► DeepEP       (expert all-to-all over NVLink + RDMA)
             ├─ expert placement ► EPLB         (redundant experts, load-balanced placement)
             └─ KV cache on SSD ─► 3FS          (distributed file system)
```

## 4.1 FlashMLA — attention kernels

**What:** DeepSeek's library of attention kernels for MLA (and later for sparse attention).

**Hopper era (Feb 2025 launch, Open-Source Week Day 1):**
- Decode kernel for MLA, **BF16**, **paged KV cache with block size 64**.
- Claimed **3000 GB/s** in memory-bound settings and **580 TFLOPS** (BF16) in compute-bound settings on H800 SXM5. A later update reported **up to 660 TFLOPS** on H800.
- Sep 29, 2025: **sparse attention kernels** for DeepSeek Sparse Attention (V3.2). On H800 they reach **up to 640 TFLOPS in prefill and 410 TFLOPS in decode**.

**Why it matters:** with weight absorption (Chapter 2), all 128 query heads attend over one shared latent cache, so decode attention has much higher arithmetic intensity than normal attention. A specialized kernel can therefore push it toward the compute limit instead of the bandwidth limit.

**2026 state (current README):**
- Powers **DeepSeek-V4.1** inference on **NVIDIA Blackwell (SM100/SM103)** and **Huawei Ascend 950**.
- The 2026-09-30 release **removed Hopper support and support for older models (V3 / V3.2 / V4.0)**, and changed the FP8/FP4 KV formats. The last commit that still has them is noted in the README.
- Decode accepts only **FP8 or FP4 KV caches**. A BF16 KV cache is not supported.
- Claimed on B200: fused kernel **up to 1460 TFLOPS (prefill) / 950 TFLOPS (decode)**; sparse prefill up to 1350 TFLOPS; sparse decode up to 1024 TFLOPS.
- On Ascend 950 (Nov 2026 update): **425 TFLOPS prefill (98.5% of peak)** and **372 TFLOPS decode (86.1%)**.

## 4.2 DeepGEMM — FP8 (and later FP4) GEMMs

**What:** a tensor-core GEMM library for the fine-grained-scaled FP8 format that V3 uses. It is JIT-compiled at runtime.

- Launch claim: **"Up to 1350+ FP8 TFLOPS on Hopper GPUs"**. An April 2025 update claimed **up to 1550 TFLOPS on H800**.
- **Grouped GEMMs for MoE**, grouped along the M (token) axis only:
  - **Contiguous layout:** tokens for each expert are packed one after another. Used in **prefill** (and training).
  - **Masked layout:** fixed-shape buffers with a per-expert valid-token mask. Used in **decode with CUDA graphs**, fed directly by DeepEP's low-latency dispatch output. Fixed shapes are what make CUDA-graph capture possible.
- Scale factors: FP32 on Hopper (SM90); packed **UE8M0** (power-of-two) scales on Blackwell (SM100).
- 2026 additions in the README: FP4 GEMMs, **FP8×FP4** GEMM, an **FP4 lightning indexer** and MQA scoring for sparse attention, a fused MoE with overlapped communication ("Mega MoE"), and HyperConnection kernels.

**Why it matters:** standard libraries did not support V3's per-tile/per-block scaling efficiently. DeepGEMM makes FP8 serving both fast and accurate.

## 4.3 DeepEP — expert-parallel communication

**What:** a communication library for MoE **dispatch** (send each token to its experts' GPUs) and **combine** (bring expert outputs back).

Original design (Feb 2025):
- **Normal (high-throughput) kernels** for prefill and training, using NVLink within a node and RDMA between nodes, with forwarding optimized for the asymmetric NVLink/RDMA bandwidth.
- **Low-latency kernels** for decode, using **pure RDMA** and a **hook-based overlap** design: communication proceeds in the background **without occupying SMs**, so the GPU can keep computing.
- **Native FP8 dispatch**, halving dispatch bytes.

2026 README:
- One unified `EPBuffer` interface covers both high-throughput and low-latency modes.
- Overlap is now expressed as "launch communication first and wait at the point where the expert computation needs its results", using deferred epilogues and events.
- Requires Hopper or newer, with an **Ascend 950** release that has the same API.
- An `Engram` fetch API returns per-layer completion hooks, used for V4.1's conditional memory (Chapter 8).

## 4.4 EPLB — expert-parallel load balancer

**What:** an algorithm that decides **which experts to replicate and where to place them**, given estimated expert loads.

- **Redundant experts:** copy hot experts (V3/R1 production used **32 redundant** routed experts) so their traffic is split.
- **Hierarchical policy:** when the number of nodes divides the number of expert groups, first place expert groups evenly across nodes (keeping traffic within nodes), then replicate and place within each node.
- **Global policy:** otherwise, replicate experts globally regardless of groups. This suits the large decode EP groups.
- Placement is recomputed periodically from observed loads.

## 4.5 3FS (Fire-Flyer File System) — storage for the KV cache

**What:** a high-performance distributed file system built on SSDs and RDMA, used for training data, checkpoints, and **inference KV-cache storage**.
- Claimed **6.6 TiB/s aggregate read throughput on a 180-node cluster**.
- It makes the **on-disk context cache** in Chapter 5 practical: cached KV blocks for prefixes live on SSD and are read back fast enough to beat recomputing them.

## 4.6 The others

- **DualPipe**: bidirectional pipeline parallelism for **training**. Not used in serving, but it comes from the same overlap-everything mindset.
- **profile-data**: published PyTorch profiler traces of training, prefill and decode overlap. They are worth opening to see the two-micro-batch schedule in practice.
- **smallpond**: a data-processing framework on 3FS (offline workloads).
- **TileLang**: V3.2's announcement says key GPU kernels were released "in TileLang & CUDA". TileLang is a higher-level kernel language, useful for fast iteration and porting to non-NVIDIA hardware.

## 4.7 What to learn from the library design

1. **Each library solves one bottleneck the model architecture creates.** MLA needs FlashMLA, fine-grained FP8 needs DeepGEMM, and large EP needs DeepEP and EPLB.
2. **Kernels are designed around CUDA graphs** (masked layouts, fixed shapes) because decode at scale cannot afford launch overhead.
3. **SM-free communication** (RDMA with hooks) matters as much as fast communication. Every SM spent polling the network is compute lost.
4. **Hardware moves on.** In 2026 the libraries dropped Hopper and added Blackwell and Ascend support. Expect DeepSeek's optimization targets to keep changing.

## Exercises

1. Clone FlashMLA at a Hopper-compatible commit (named in its README). Benchmark decode on an H100/H800 against FlashInfer's MLA kernel for batch 64 and context 4K.
2. Explain why the masked grouped-GEMM layout is needed for CUDA-graph decode but the contiguous layout is better for prefill.
3. Run EPLB on a synthetic skewed expert-load distribution (Zipf). Compare the maximum GPU load with and without 32 redundant experts.
