# Chapter 10 — Speculative Decoding and Other Decoding Accelerations

> **Level:** Mid → Senior · **Goal:** generate more than one token per expensive forward pass — losslessly.

## 10.1 The core idea

Decode is memory-bound: verifying **k tokens in one pass costs about the same as generating one** (the weights are read once either way). So:

1. A cheap **draft** mechanism guesses the next `γ` tokens.
2. The big **target** model checks all `γ` guesses in **one** forward pass (like a tiny prefill).
3. Accept the longest correct prefix, plus one bonus token from the target.

If guesses are often right, you get several tokens per target pass.

```
Draft proposes:   "the"  "cat"  "sat"  "on"
Target verifies:   ✓      ✓      ✗ → target says "is"
Output this step: "the cat is"   (3 tokens for 1 target pass + cheap drafting)
```

## 10.2 It's lossless: rejection sampling

With greedy decoding, accept while draft token = target argmax. With sampling, use **speculative sampling** (Leviathan et al., Chen et al., 2023):

```
for each draft token x with draft prob q(x) and target prob p(x):
    accept with probability min(1, p(x)/q(x))
    if rejected: sample from normalized max(0, p − q) and stop
```

This guarantees the output distribution is **exactly** the target model's distribution. Quality is unchanged (up to floating-point effects) — only speed changes.

## 10.3 How much speedup?

Let `α` = per-token acceptance rate, `γ` = draft length. Expected tokens per target pass:

```
E[tokens] = (1 − α^(γ+1)) / (1 − α)
```

| α | γ=3 | γ=5 | γ=8 |
|---|---|---|---|
| 0.6 | 2.18 | 2.38 | 2.47 |
| 0.7 | 2.53 | 2.94 | 3.20 |
| 0.8 | 2.95 | 3.69 | 4.33 |
| 0.9 | 3.44 | 4.69 | 6.13 |

Actual speedup = E[tokens] × (target step time) / (target verification time + drafting time). Verification of γ+1 tokens is slightly more expensive than a 1-token step, and drafting isn't free, so real speedups are typically **1.5–3.5×** at low batch.

## 10.4 Drafting methods

| Method | How it drafts | Pros / cons |
|---|---|---|
| **Draft model** | A small model of the same family (e.g. 1B drafting for 70B) | Simple; needs same tokenizer; extra memory & a second KV cache |
| **N-gram / prompt lookup** | Copy continuations of matching n-grams from the prompt or history | Free, no training; great for RAG, code editing, summarization (outputs copy inputs) |
| **Medusa** | Extra decoding heads on the target predict tokens t+2, t+3…; tree verification | Needs head training; no separate model |
| **EAGLE / EAGLE-2 / EAGLE-3** | Lightweight autoregressive head on the target's hidden features; dynamic draft trees | High acceptance; state of the art for many models; needs training per target |
| **MTP (Multi-Token Prediction)** | Model trained with extra MTP modules (e.g. DeepSeek-V3) reused as drafter | Very high acceptance, ships with the model |
| **Lookahead decoding** | Jacobi iterations + n-gram pool, no draft model | Training-free, uses spare compute |
| **Suffix decoding** | Suffix trees over past outputs (good for repetitive agent workloads) | Training-free, workload-specific |

### Tree verification
Instead of one chain of guesses, propose a **tree** of alternatives and verify all branches in one pass with a tree-shaped attention mask. Raises the expected accepted length at the cost of more verification tokens.

```
           "the"
          /     \
       "cat"   "dog"
       /   \       \
    "sat" "is"   "ran"
```

## 10.5 Configuration example (vLLM-style)

```bash
# Draft model
vllm serve meta-llama/Llama-3.1-70B-Instruct --tensor-parallel-size 4 \
  --speculative-config '{"model": "meta-llama/Llama-3.2-1B-Instruct", "num_speculative_tokens": 5}'

# N-gram prompt lookup
vllm serve <model> \
  --speculative-config '{"method": "ngram", "num_speculative_tokens": 5, "prompt_lookup_max": 4}'

# EAGLE-3 head
vllm serve <model> \
  --speculative-config '{"method": "eagle3", "model": "<eagle3-head-repo>", "num_speculative_tokens": 4}'
```

(Exact flags change across versions — check your engine's docs.)

## 10.6 When speculation hurts

Speculation spends **extra compute** to save **memory-bandwidth time**. When compute is the bottleneck, it backfires:

- **Large batch sizes**: the GPU is already compute-saturated; verifying rejected tokens is wasted FLOPs. Speedup shrinks and can go below 1× at high load.
- **Low acceptance**: creative high-temperature writing, mismatched draft model, different domain than draft training data.
- **Overheads**: draft model memory reduces KV capacity; extra scheduler complexity.

Mitigations: **dynamic speculation** — adjust γ (or disable) based on batch size and observed acceptance; measure acceptance per workload.

Best fit: **latency-sensitive, low-to-medium batch** serving (interactive chat, coding assistants, agents), large target models, predictable text (code, structured output, RAG).

## 10.7 Metrics to track

- Acceptance rate α (per position: first draft token is accepted more often than the fifth).
- Mean accepted length per step.
- Draft time vs. verify time.
- End-to-end TPOT and throughput vs. a non-speculative baseline **at your real batch sizes**.

## 10.8 Other decoding accelerations

- **Parallel sampling with shared prefix** (`n > 1`, best-of-n): prefill once, share KV blocks (copy-on-write).
- **Constrained decoding with jump-forward**: when the grammar forces a deterministic sequence (e.g. `{"name": "`), append it without model calls.
- **Early exit / layer skipping**: stop at intermediate layers when confident (self-speculative decoding uses the model's own early layers as the draft).
- **Diffusion / non-autoregressive LMs**: generate many tokens in parallel by iterative refinement — an active research area with different serving characteristics.

## Key takeaways

- Speculative decoding trades spare compute for fewer memory-bound steps, preserving the exact output distribution.
- Speedup depends on acceptance rate and batch size; it shines at low batch and fades at high batch.
- EAGLE-style heads and MTP modules give the best acceptance; n-gram lookup is a free win for input-copying workloads.

## Exercises

1. Compute expected tokens per pass for α = 0.75, γ = 4. If verification costs 1.15× a normal step and drafting costs 0.1×, what is the speedup?
2. Benchmark n-gram speculation on a summarization dataset vs. a creative-writing dataset. Compare acceptance rates.
3. Sweep concurrency 1 → 128 with and without speculation and find the crossover point where speculation stops helping.
