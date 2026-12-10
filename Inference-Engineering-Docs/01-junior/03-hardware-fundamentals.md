# Chapter 3 — Hardware Fundamentals: GPUs, Memory Bandwidth and the Roofline

> **Level:** Junior → Mid · **Goal:** predict performance on paper before you measure it.

## 3.1 Why GPUs

LLM inference is dominated by matrix multiplications (GEMMs). GPUs have thousands of parallel arithmetic units and, crucially, **very high-bandwidth memory (HBM)**. For LLMs, memory bandwidth and memory capacity matter as much as raw FLOPs.

## 3.2 Anatomy of a modern data-center GPU

```
┌───────────────────────────── GPU ─────────────────────────────┐
│  ┌────┐┌────┐┌────┐┌────┐   ...  ~132 Streaming Multiprocessors│
│  │ SM ││ SM ││ SM ││ SM │        each: CUDA cores, Tensor Cores, │
│  └────┘└────┘└────┘└────┘        registers, shared mem/L1 (~228KB)│
│                     L2 cache (~50 MB)                           │
├─────────────────────────────────────────────────────────────────┤
│            HBM (80–192+ GB, 2–8 TB/s)                           │
└─────────────────────────────────────────────────────────────────┘
          │ NVLink (GPU↔GPU, ~900 GB/s–1.8 TB/s)     │ PCIe (to CPU, ~64 GB/s)
```

Memory hierarchy — each level is faster but smaller:

| Level | Size (H100-class) | Bandwidth | Notes |
|---|---|---|---|
| Registers | ~256 KB / SM | highest | per-thread |
| Shared memory / L1 | ~228 KB / SM | ~tens of TB/s aggregate | programmer-managed tile cache |
| L2 | ~50 MB | ~10 TB/s | shared by all SMs |
| HBM | 80 GB | ~3.35 TB/s | where weights and KV cache live |
| CPU DRAM (over PCIe) | 100s GB–TBs | ~25–64 GB/s | offload tier |
| NVMe SSD | TBs | ~5–25 GB/s | cold tier |

**Tensor Cores** are specialized units for small matrix multiplies in low precision (FP16/BF16/FP8/FP4/INT8). Nearly all of a GPU's advertised FLOPs come from Tensor Cores; you only get them if your kernels use them.

## 3.3 Spec sheet numbers to know (approximate, dense, no sparsity)

| GPU | HBM | Bandwidth | BF16 TFLOPS | FP8 TFLOPS | Notes |
|---|---|---|---|---|---|
| A100 80GB SXM | 80 GB | ~2.0 TB/s | ~312 | — | Ampere; INT8 support |
| L40S | 48 GB GDDR6 | ~0.86 TB/s | ~362 | ~733 | PCIe, cheaper, low bandwidth |
| H100 SXM | 80 GB | ~3.35 TB/s | ~989 | ~1979 | Hopper; FP8 Transformer Engine |
| H200 SXM | 141 GB | ~4.8 TB/s | ~989 | ~1979 | Same compute, more/faster memory |
| B200 | ~180–192 GB | ~8 TB/s | ~2250 | ~4500 | Blackwell; FP4 support |
| AMD MI300X | 192 GB | ~5.3 TB/s | ~1300 | ~2600 | ROCm stack |

Also relevant: Google TPUs, AWS Inferentia/Trainium, Groq, Cerebras, and others — each with different memory/compute trade-offs. Vendors quote "with sparsity" numbers that are 2× higher; ignore those unless you use structured sparsity.

## 3.4 Arithmetic intensity and the roofline model

**Arithmetic intensity (AI)** = FLOPs performed / bytes moved from memory.

Every GPU has a **ridge point** = peak FLOPs / peak bandwidth:

- H100: 989e12 / 3.35e12 ≈ **295 FLOPs/byte** (BF16)
- A100: 312e12 / 2.0e12 ≈ **156 FLOPs/byte**

If your kernel's AI is below the ridge point, it is **memory-bound** (time = bytes / bandwidth). Above it, **compute-bound** (time = FLOPs / peak FLOPs).

```
 achievable
 FLOP/s  │                 ┌──────────────── compute roof (peak FLOP/s)
         │               ／
         │             ／
         │           ／  ← memory roof (slope = bandwidth)
         │         ／
         │       ／
         └──────┴──────────────────────────► arithmetic intensity (FLOP/byte)
                ridge point (~295 on H100 BF16)
```

### Applying it to LLM layers

For a linear layer with weights `[d_in × d_out]` in BF16 applied to `B` tokens:
- FLOPs = 2 · B · d_in · d_out
- Bytes (dominated by weights) ≈ 2 · d_in · d_out
- **AI ≈ B** (the number of tokens in the batch)

So:
- **Decode with batch 1**: AI ≈ 1 → deeply memory-bound.
- **Decode with batch 64**: AI ≈ 64 → still memory-bound on H100 (ridge ≈ 295).
- **Prefill of a 2,000-token prompt**: AI ≈ 2,000 → compute-bound.

With FP8 weights (1 byte), AI doubles for the same batch — one reason quantization helps decode so much.

Attention during decode is different: each request reads **its own** KV cache, so batching doesn't increase its arithmetic intensity (AI ≈ a small constant, related to the GQA group size). Decode attention is memory-bound at any batch size — that's why long contexts hurt decode throughput.

## 3.5 Estimating decode speed (the most useful estimate you'll ever make)

```
step_time ≈ max( (weight_bytes + kv_bytes_read) / bandwidth ,  2·P·B / peak_flops ) + overhead
tokens/s (aggregate) ≈ B / step_time
```

Example: Llama-3.1-8B, BF16, H100, batch 32, each request with 2K tokens of context:
- Weights: 16 GB
- KV read: 32 × 2048 × 128 KiB ≈ 8.6 GB
- Memory time: (16 + 8.6) GB / 3.35 TB/s ≈ 7.3 ms
- Compute time: 2 × 8e9 × 32 / 989e12 ≈ 0.5 ms
- → ~7.3 ms/step → ~137 tokens/s per user, ~4,400 tokens/s aggregate (in practice reach ~60–80% of this).

Notice: the KV cache already costs half as much time as the weights. As contexts get longer, **attention/KV reads dominate decode**.

## 3.6 Memory capacity budgeting

GPU memory must hold:

```
Total HBM = weights + KV cache + activations (temporary) + framework/CUDA overhead (graphs, workspace, ~1–3 GB)
```

Example: Llama-3.1-70B in BF16 = 140 GB of weights → **does not fit on one 80 GB H100**. Options:
- 2× H100 with tensor parallelism (Chapter 11) → 160 GB total, ~15 GB left for KV — tight.
- 4× H100 → ~170 GB free for KV cache — comfortable.
- FP8 quantization → 70 GB weights; fits on 1× H200 (141 GB) with ~60 GB KV.
- INT4/FP4 → ~35–40 GB.

Rule of thumb for weights: **params (billions) × bytes per param = GB**. 70B × 2 = 140 GB; 70B × 1 = 70 GB; 70B × 0.5 = 35 GB.

## 3.7 Interconnects

When a model spans multiple GPUs they must exchange activations every layer:

| Link | Bandwidth (approx, per direction per GPU) | Use |
|---|---|---|
| NVLink 4 (H100) | ~450 GB/s (900 GB/s bidirectional) | tensor parallel within a node |
| NVLink 5 (B200) | ~900 GB/s (1.8 TB/s bidirectional) | NVL72 rack-scale domains |
| PCIe Gen5 x16 | ~64 GB/s | CPU↔GPU, cheap multi-GPU |
| InfiniBand / RoCE | 400–800 Gb/s per NIC (50–100 GB/s) | across nodes |

Tensor parallelism across PCIe-only GPUs (e.g. L40S) is much less efficient than over NVLink. Spanning nodes is slower still. This drives the parallelism decisions in Chapter 11.

## 3.8 CPU and host-side matters too

- Tokenization, detokenization, scheduling, HTTP handling and sampling bookkeeping run on the CPU. A slow Python scheduler can leave a fast GPU idle between steps ("CPU overhead" / "launch-bound").
- Kernel launch overhead (~5–10 µs each) × hundreds of kernels per step matters for small models and small batches → solved by **CUDA graphs** (Chapter 9).
- Pinned host memory and enough PCIe lanes matter for KV offloading and model loading.

## 3.9 Tools to inspect hardware

```bash
nvidia-smi                       # memory use, utilization, power, clocks
nvidia-smi topo -m               # NVLink/PCIe topology between GPUs
nvidia-smi dmon -s pucm          # live power/util/clock/memory
nvtop                            # htop for GPUs
dcgmi dmon -e 1002,1003,1005     # DCGM: SM active, SM occupancy, DRAM active
```

**Warning:** `nvidia-smi` "GPU-Util" only means *some* kernel was running during the sample window. A GPU at "100% util" can be doing 5% of its peak math. Use DCGM metrics like **SM Active**, **Tensor Active**, and **DRAM Active** for real utilization.

## 3.10 MFU and MBU

Two efficiency metrics you'll use constantly:

- **MFU (Model FLOPs Utilization)** = achieved FLOP/s ÷ peak FLOP/s. Meaningful for prefill.
- **MBU (Model Bandwidth Utilization)** = achieved bytes/s ÷ peak bandwidth, where bytes = weights + KV read per step. Meaningful for decode.

Good systems reach ~50–70% MFU in prefill and ~60–85% MBU in decode. If you're at 20%, something (scheduling, kernel launch overhead, poor kernels, small batch) is wasting the hardware.

## Key takeaways

- Learn the **ridge point**: below it you're memory-bound, above it compute-bound.
- In linear layers, arithmetic intensity ≈ **number of tokens processed together**.
- Decode speed ≈ **bytes read per step ÷ memory bandwidth**; KV reads grow with context length.
- Memory **capacity** decides what fits and how many users you can batch; **bandwidth** decides how fast decode runs.

## Exercises

1. Compute the ridge point of an A100 for BF16. At what decode batch size does a BF16 linear layer become compute-bound?
2. Estimate step time and aggregate tokens/s for a 70B FP8 model on 1× H200, batch 16, 4K context each (KV in FP8, 160 KiB/token).
3. Run `nvidia-smi topo -m` on a multi-GPU machine and identify which GPU pairs are connected by NVLink.
