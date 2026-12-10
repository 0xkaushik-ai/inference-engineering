# Chapter 9 — Kernels and Compilers

> **Level:** Mid → Senior · **Goal:** understand what happens inside a forward pass at the GPU level, how to profile it, and the optimizations engines use.

## 9.1 What is a kernel?

A **kernel** is a function that runs on the GPU across thousands of threads. One forward pass of an LLM launches hundreds of kernels: GEMMs, attention, normalization, activation, rotary embeddings, sampling, all-reduce, etc.

Execution model (CUDA):
- **Thread** → grouped into **warps** of 32 (execute in lock-step) → grouped into **thread blocks** (run on one SM, share shared memory) → grouped into a **grid**.
- Performance comes from: keeping Tensor Cores fed, coalesced memory access, reusing data from shared memory/registers, and enough parallelism (**occupancy**) to hide memory latency.

## 9.2 Where the time goes

Typical decode step for a dense model (moderate batch, moderate context):

| Component | Share of time | Bound by |
|---|---|---|
| Linear layers (QKV, O, MLP up/gate/down) | 50–75% | Memory bandwidth (weights) |
| Attention | 10–40% (grows with context) | Memory bandwidth (KV) |
| Norms, activations, RoPE, residuals | 5–15% if unfused | Memory bandwidth, launch overhead |
| Sampling, logits | 2–10% (large vocab) | Memory / launch |
| Communication (multi-GPU) | 0–30% | Interconnect |
| CPU/launch gaps | 0–40% (!) if unoptimized | CPU |

Prefill: linear layers and (for long prompts) attention dominate, compute-bound.

## 9.3 FlashAttention

Naive attention materializes the `S × S` score matrix in HBM: `O(S²)` memory and massive memory traffic.

**FlashAttention** (Dao et al.) computes attention **tile by tile in on-chip SRAM** using an *online softmax* (running max and running sum), never writing the full score matrix to HBM:

```
for each block of Q (in SRAM):
    m = -inf; l = 0; acc = 0
    for each block of K, V (loaded into SRAM):
        S = Q_blk @ K_blkᵀ
        m_new = max(m, rowmax(S))
        P = exp(S - m_new)
        l = l·exp(m - m_new) + rowsum(P)
        acc = acc·exp(m - m_new) + P @ V_blk
        m = m_new
    O_blk = acc / l
```

Results: memory `O(S)`, much less HBM traffic, 2–4× faster; makes long contexts feasible. Versions: FA2 (better parallelism), FA3 (Hopper: async TMA, warp specialization, FP8), FA4/Blackwell-specific kernels.

### Decode attention is a different problem
In decode, Q has one token per sequence but K/V span thousands of tokens. The kernel must split work along the **sequence dimension** to use all SMs (**Flash-Decoding / split-K**), then reduce partial results. Paged KV adds block-table indirection. Libraries: FlashInfer, FlashAttention paged kernels, TensorRT-LLM XQA, FlashMLA for MLA models.

## 9.4 Kernel fusion

Every unfused elementwise op reads and writes the full activation tensor to HBM. Fusing several ops into one kernel keeps data in registers:

| Fusion | Saves |
|---|---|
| RMSNorm + residual add (+ quantize to FP8) | 2–3 HBM round-trips |
| QKV projection as one GEMM | 3 launches → 1, better GEMM efficiency |
| Gate + up projection as one GEMM, fused SiLU·mul | 1 launch + 1 round-trip |
| RoPE fused into attention or QKV epilogue | 1 round-trip |
| GEMM epilogue fusion (bias, activation, quantization) | 1 round-trip |
| All-reduce + RMSNorm (multi-GPU) | latency in tensor parallel |
| Fused top-k/top-p sampling | sorting large vocabularies |

## 9.5 GEMM libraries

Linear layers use highly tuned matrix-multiply kernels:
- **cuBLAS / cuBLASLt** — NVIDIA's library, heuristics choose a kernel per shape.
- **CUTLASS / CuTe** — templates to build custom GEMMs with fused epilogues, FP8/FP4, grouped GEMMs for MoE.
- **Triton** — Python DSL for writing GPU kernels; used heavily in vLLM, SGLang and `torch.compile`.
- **Marlin / Machete** — mixed-precision INT4×FP16 GEMMs for weight-only quantization.
- **DeepGEMM** — fine-grained-scaled FP8 GEMMs (DeepSeek).
- **hipBLASLt / Composable Kernel / AITER** — AMD equivalents.

Decode GEMMs are "skinny" (M = batch size, small; N, K large) — different kernels/tiling are optimal than for prefill. Engines often select or autotune per shape bucket.

## 9.6 CUDA graphs: killing launch overhead

At small batch sizes, a decode step might be only 5–10 ms of GPU work but hundreds of kernel launches at ~5–10 µs each of CPU time — the GPU idles while Python launches kernels.

**CUDA graphs** record a sequence of kernel launches once and replay it with a single launch:

```python
g = torch.cuda.CUDAGraph()
static_in = torch.zeros(batch, dtype=torch.long, device="cuda")
with torch.cuda.graph(g):
    static_out = model.decode_step(static_in)   # captured, not just executed

# each step:
static_in.copy_(next_tokens)
g.replay()                                       # one launch for the whole forward
```

Constraints: static shapes and memory addresses. Engines capture graphs for a set of **batch-size buckets** (1, 2, 4, 8, 16, … 512) and pad to the nearest bucket. Prefill (variable shapes) usually runs without full graphs or with piecewise graphs. Gains: 1.5–3× at small batch for small/medium models.

## 9.7 Compilers

- **torch.compile** (TorchDynamo + Inductor): traces PyTorch, fuses elementwise ops, generates Triton kernels; vLLM uses it with piecewise CUDA graphs.
- **TensorRT / TensorRT-LLM**: builds an optimized engine with fused layers and kernel autotuning for specific GPUs.
- **XLA** (JAX, TPUs), **TVM / MLC**, **OpenXLA/IREE**: graph compilers for other hardware.

Trade-offs: compile time (minutes) on every cold start unless cached; dynamic shapes are hard; debugging is harder. Always cache compilation artifacts in production.

## 9.8 Profiling workflow

Never optimize without a profile. Tools:

| Tool | Shows |
|---|---|
| **PyTorch Profiler** | Op-level timeline, CPU vs GPU, Chrome trace |
| **Nsight Systems (`nsys`)** | Whole-system timeline: CPU threads, kernel launches, gaps, NCCL, memcpy |
| **Nsight Compute (`ncu`)** | Deep per-kernel analysis: achieved bandwidth, occupancy, roofline position, stalls |
| **Engine profilers** | vLLM/SGLang built-in torch-profiler hooks |
| **rocprof / Omnitrace** | AMD |

```bash
nsys profile -t cuda,nvtx,osrt -o decode_trace --capture-range=cudaProfilerApi \
    python my_benchmark.py
ncu --set full -k regex:"gemm|attention" -c 20 -o kernels python my_benchmark.py
```

What to look for:
1. **Gaps between kernels** on the timeline → CPU/launch-bound → CUDA graphs, async scheduling.
2. **Per-kernel achieved bandwidth** vs. peak (decode kernels should hit 70–90% of HBM bandwidth).
3. **Long tail of small kernels** → fusion opportunities.
4. **Communication not overlapped** with compute.
5. **Unexpected host↔device copies** (e.g. `.item()` / `.cpu()` syncs in the hot loop).

## 9.9 Writing a simple Triton kernel (fused RMSNorm)

```python
import triton, triton.language as tl, torch

@triton.jit
def rmsnorm_kernel(X, W, Y, stride, N, eps, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    cols = tl.arange(0, BLOCK)
    mask = cols < N
    x = tl.load(X + row * stride + cols, mask=mask, other=0.0).to(tl.float32)
    rms = tl.sqrt(tl.sum(x * x, axis=0) / N + eps)
    w = tl.load(W + cols, mask=mask)
    y = (x / rms) * w
    tl.store(Y + row * stride + cols, y.to(tl.bfloat16), mask=mask)

def rmsnorm(x, w, eps=1e-6):
    y = torch.empty_like(x)
    N = x.shape[-1]
    rmsnorm_kernel[(x.shape[0],)](x, w, y, x.stride(0), N, eps, BLOCK=triton.next_power_of_2(N))
    return y
```

Benchmark it against the unfused PyTorch version (`x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + eps) * w`) — the fused version reads `x` once instead of several times.

## 9.10 Numerics and determinism

- Kernels accumulate in FP32 even when inputs are BF16/FP8.
- Different batch sizes → different GEMM/attention tilings and split-K reductions → slightly different floating-point sums → different greedy outputs. This is why "the same prompt gives different answers at temperature 0" in production.
- **Batch-invariant kernels** (fixed reduction order regardless of batch) give determinism at some performance cost — important for RL training/inference consistency and debugging.

## Key takeaways

- FlashAttention (prefill) and paged/split-K decode attention are the core attention kernels.
- Fusion removes memory round-trips; CUDA graphs remove launch overhead.
- Profile first: timelines show gaps (CPU-bound), kernel analyses show distance from the roofline.
- Floating-point non-associativity makes outputs batch-dependent unless you choose otherwise.

## Exercises

1. Profile 50 decode steps of an engine with Nsight Systems at batch 1 and batch 64. Measure the fraction of time the GPU is idle.
2. Implement the Triton RMSNorm above and measure achieved bandwidth vs. PyTorch.
3. Run the same greedy prompt alone and inside a batch of 63 other prompts; check if outputs differ.
