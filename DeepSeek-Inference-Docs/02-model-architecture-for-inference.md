# Chapter 2 — Model Architecture Through an Inference Lens

> **Level:** Junior → Mid · **Goal:** understand which V3/R1 design choices lower serving cost, and by how much.

Core V3/R1 facts: **671B total parameters, 37B active per token**, 61 transformer layers, MoE layers with **256 routed experts plus 1 shared expert**, of which **8 routed experts are activated per token**, and a 128K context. (Layer count and context length are from the V3 technical report. The "8 of 256" figure is restated in DeepSeek's Day-6 overview.)

## 2.1 Mixture-of-Experts: cheap tokens, big memory

In a MoE layer, a router picks the top-8 of 256 routed experts for each token. A shared expert is always applied as well.

```
token ──► router ──► top-8 of 256 routed experts ─┐
   └────────────────► shared expert ──────────────┴─► sum ──► next layer
```

Inference consequences:

| Property | Value | Effect |
|---|---|---|
| Compute per token | ~2 × 37B ≈ 74 GFLOPs | About as cheap as a 37B dense model |
| Weight memory | 671B params (~671 GB in FP8) | Needs many GPUs just to hold the weights |
| Sparsity | 8/256 = 3.1% of routed experts per token | Each expert sees only a small slice of the batch |

The last row is the important one. Recall from the [hardware chapter](../Inference-Engineering-Docs/01-junior/03-hardware-fundamentals.md) that a matrix multiply is efficient only when it processes enough tokens at once. If a decode step has 256 tokens on one GPU, each expert sees on average 256 × 8 / 256 = **8 tokens**. That is deeply memory-bound and wasteful. DeepSeek's own overview says this sparsity requires "an exceptionally large overall batch size". Chapter 3 shows how they get one: spread the experts over many GPUs and gather tokens from all of them.

**Routing limits.** **(from the V3 technical report)** V3 restricts each token's experts to a limited number of nodes (at most 4). This caps cross-node traffic per token. The model was trained with this limit, so inference can rely on it.

**Load balance.** V3 trains with an auxiliary-loss-free balancing method (a bias term on router scores), so experts get fairly even load. Inference still sees hot experts and handles them with redundant copies (Chapter 4, EPLB).

## 2.2 Multi-head Latent Attention (MLA): a tiny KV cache

Standard attention caches full K and V vectors for every head. MLA caches one small **latent vector** per token per layer. In V3 it has 512 dimensions plus a 64-dimension decoupled RoPE key, so **576 values**. At attention time, K and V for all 128 heads are reconstructed from it.

```
                 ┌── up-project ──► K for 128 heads
x ──► down-proj ─┤  (absorbed into Q / output projections at decode time)
   (latent, 512) └── up-project ──► V for 128 heads
cache only: latent (512) + rope key (64) = 576 values / token / layer
```

### How much smaller? **(our estimate)**

| Scheme | Values cached per token per layer | Bytes per token (61 layers, BF16) |
|---|---|---|
| Full MHA, 128 heads × 128 dims for K and V | 2 × 128 × 128 = 32,768 | ≈ 3.8 MiB |
| GQA with 8 KV heads × 128 dims | 2 × 8 × 128 = 2,048 | ≈ 244 KiB |
| **MLA (V3)** | **576** | **≈ 69 KiB** |

So a 5,000-token conversation needs about **335 MiB** of KV cache with MLA, compared with about 19 GiB with full MHA. This is what allows hundreds of concurrent sequences per GPU in decode (checked against the published numbers in Chapter 6).

### Weight absorption
Because the up-projections are linear, they can be folded into the query and output projections. Decode attention then runs **directly on the 576-dimension latent cache**. All 128 query heads share that single cached vector, so attention behaves like **MQA**: high arithmetic intensity and minimal KV reads. **FlashMLA** (Chapter 4) is the kernel built for exactly this.

### MLA and parallelism
The latent cache has no per-head structure to split, so splitting it across GPUs with tensor parallelism does not shrink it. In production DeepSeek uses **data parallelism for attention**: each GPU runs full attention for its own sequences and holds their whole KV cache. Tensor parallelism is not used for attention (Chapter 3).

## 2.3 Multi-Token Prediction (MTP): self-speculation

V3 is trained with an extra **MTP module** that predicts the token after next. At inference it acts as a built-in **draft model** for [speculative decoding](../Inference-Engineering-Docs/02-mid/10-speculative-decoding.md):

- **(from the V3 technical report)** The second-token acceptance rate is reported as roughly **85–90%**, giving about **1.8× tokens per second** in decode.
- With α ≈ 0.85 and one draft token, the expected tokens per step is 1 + 0.85 = 1.85, consistent with that figure.
- No separate draft model is needed, and the draft shares the target's embeddings and hidden states.

In the V4.1 generation the model card names a different method, **"DSpark speculative decoding"** (Chapter 8).

## 2.4 FP8 from training to serving

V3 was **trained in FP8**, using fine-grained scaling: small tiles of activations and blocks of weights each get their own scale. That means:

- Serving in FP8 is **native**, not a post-training approximation, so there is no quantization accuracy loss to evaluate.
- Weights take ~1 byte per parameter (~671 GB in total for V3).
- The Day-6 overview states that **matrix multiplications and expert-dispatch transmissions use FP8**, while **core MLA computation and combine transmissions use BF16**.

Fine-grained scaling needs special GEMM kernels, which is why **DeepGEMM** exists (Chapter 4).

## 2.5 Reasoning (R1) changes the workload

R1 shares V3's architecture but writes long reasoning chains. The Day-6 numbers show what that does to the workload:
- **Average KV cache length per output token: 4,989 tokens.** Decode attention reads a long context on every step.
- Output speed averaged **20–22 tokens/s per user**. This was a throughput-oriented operating point, not a latency-optimized one.

## Key takeaways

- **MoE** makes tokens cheap to compute but forces very large batches and many-GPU deployments.
- **MLA** cuts the KV cache roughly 50× compared with full MHA and lets decode attention run like MQA on a latent cache. It also pushes attention toward data parallelism.
- **MTP** gives built-in speculative decoding at about 1.8× decode speed.
- **Native FP8** gives quantization's speed and memory benefits without a separate accuracy evaluation.

## Exercises

1. Recompute the MLA KV size per token in FP8 instead of BF16. How many 5,000-token sequences fit in 40 GB?
2. With 8 of 256 experts active, how many tokens per decode step must an EP group process so that each expert sees at least 256 tokens?
3. Why does weight absorption make MLA decode attention behave like MQA? Sketch the matrix shapes.
