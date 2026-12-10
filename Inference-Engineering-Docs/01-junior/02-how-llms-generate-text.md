# Chapter 2 — How an LLM Generates Text

> **Level:** Junior · **Goal:** understand exactly what work the GPU does for every token, because every optimization in this guide targets a piece of it.

## 2.1 From text to tokens

Models don't see characters; they see **token IDs** produced by a tokenizer (usually BPE or SentencePiece).

```python
from transformers import AutoTokenizer
tok = AutoTokenizer.from_pretrained("meta-llama/Llama-3.1-8B-Instruct")
ids = tok("Inference engineering is fun!")["input_ids"]
print(ids)                      # e.g. [128000, 644, 2251, 15009, 374, 2523, 0]
print([tok.decode([i]) for i in ids])
```

Practical consequences:
- **Cost and latency scale with tokens, not characters.** Non-English text and code often use more tokens per word.
- Tokenization runs on the CPU; for very high request rates it can become a bottleneck (use the fast Rust tokenizers, run them in parallel).
- **Chat templates** wrap messages in special tokens (`<|start_header_id|>user<|end_header_id|>` …). Using the wrong template silently degrades quality — a classic junior bug.

## 2.2 The decoder-only transformer in one page

Nearly all modern LLMs are **decoder-only transformers**:

```
token ids ──► Embedding ──► [ Transformer Block ] × L ──► Final Norm ──► LM Head ──► logits (vocab size)

Transformer Block:
   x ──► RMSNorm ──► Self-Attention (Q,K,V projections, RoPE, attention, O projection) ──► + x
     ──► RMSNorm ──► MLP (gate/up projection, SiLU, down projection)               ──► + x
```

Where the parameters live (Llama-style model, hidden size `d`, MLP size ≈ 3.5d):
- Attention projections: ≈ `4·d²` per layer (less with GQA — see Chapter 7)
- MLP: ≈ `3·d·d_ff` ≈ `10.5·d²` per layer
- So roughly **⅔ of the weights are MLP**, ⅓ attention.

A useful rule of thumb: **a forward pass costs ≈ 2·P FLOPs per token**, where P is the parameter count (one multiply + one add per weight). An 8B model ≈ 16 GFLOPs per token.

Attention adds an extra term that grows with context length: ≈ `4·L·d·S` FLOPs per token when attending over `S` previous tokens. For short contexts it's small; for 100K-token contexts it dominates.

## 2.3 Autoregressive generation

The model outputs a probability distribution over the next token. To generate text:

```
tokens = prompt
repeat:
    logits = model(tokens)            # forward pass
    next   = sample(logits[-1])       # pick one token
    tokens.append(next)
until next == EOS or len == max
```

Naively, step *n* re-processes all *n* previous tokens — quadratic work. The **KV cache** fixes this.

## 2.4 The KV cache

In self-attention each token produces a **Query (Q)**, **Key (K)** and **Value (V)** vector. A new token's output depends on its own Q and on the K and V of *all previous tokens*. Those past K/V never change (causal attention), so we **compute them once and store them**.

```
Step t:  compute q_t, k_t, v_t for the new token only
         append k_t, v_t to cache
         attention(q_t, K_cache[0..t], V_cache[0..t])
```

Now each decode step processes **one new token** instead of the whole sequence.

### KV-cache size — the most important formula in this chapter

```
KV bytes per token = 2 (K and V) × L (layers) × H_kv (KV heads) × D_head (head dim) × bytes_per_value
```

Examples (FP16/BF16 = 2 bytes):

| Model | L | H_kv | D_head | KV per token | 8K-token request |
|---|---|---|---|---|---|
| Llama-3.1-8B (GQA) | 32 | 8 | 128 | 128 KiB | 1 GiB |
| Llama-3.1-70B (GQA) | 80 | 8 | 128 | 320 KiB | 2.5 GiB |
| Llama-2-7B (no GQA, MHA) | 32 | 32 | 128 | 512 KiB | 4 GiB |

So 32 concurrent 8K-token requests on Llama-3.1-70B need **80 GiB** of KV cache — as much as an entire H100. **The KV cache, not the weights, often limits how many users you can serve.** Chapters 6 and 7 are about managing it.

## 2.5 Two phases: prefill and decode

Every request has two very different phases:

### Prefill (a.k.a. prompt processing, context encoding)
- Processes **all prompt tokens in parallel** in one forward pass.
- Fills the KV cache for the prompt and produces the first output token.
- Big matrix-matrix multiplications → **compute-bound** (GPU math units busy).
- Determines **TTFT**. Cost grows with prompt length (and quadratically in attention for very long prompts).

### Decode (a.k.a. generation)
- Produces **one token per step** per request.
- Each step must read **all the weights** (and that request's KV cache) from GPU memory to do a small amount of math.
- Matrix-vector work → **memory-bandwidth-bound** (GPU math units mostly idle).
- Determines **TPOT / inter-token latency**.

```
Time ─────────────────────────────────────────────────────────►
|█████ prefill █████|▌|▌|▌|▌|▌|▌|▌|▌|▌|▌|▌|▌|▌|▌|▌|▌|▌|▌|▌|▌|
 one big parallel     many small sequential decode steps
 pass (compute-bound) (memory-bound)
 ^ TTFT ends here      each gap = TPOT
```

This prefill/decode asymmetry is **the single most important idea in LLM inference**. Batching (Ch. 6), chunked prefill (Ch. 6), speculative decoding (Ch. 10) and disaggregated serving (Ch. 12) all exist because of it.

## 2.6 Why decode is memory-bound: a back-of-envelope

Llama-3.1-8B in BF16 has ~16 GB of weights. An H100 SXM reads memory at ~3.35 TB/s.

- To produce **one token for one user**, the GPU must stream all 16 GB of weights through its compute units.
- Minimum time ≈ 16 GB / 3.35 TB/s ≈ **4.8 ms** → max ≈ **210 tokens/s** for a single user, no matter how fast the math units are.
- The math needed is only 2 × 8B = 16 GFLOPs; at ~990 TFLOPS that's 0.016 ms. The math units are idle >99% of the time.

**The fix:** process many users in the same step (batching). Reading the weights once and using them for 64 users costs almost the same time as for 1 user. That's why throughput scales almost linearly with batch size — until the KV cache fills memory or compute finally becomes the bottleneck.

## 2.7 Sampling: turning logits into tokens

The model outputs logits (unnormalized scores) over the vocabulary (~32K–256K entries). Common strategies:

| Method | What it does | Typical use |
|---|---|---|
| **Greedy** | Always pick the argmax | Deterministic tasks, tests, evals |
| **Temperature T** | Divide logits by T before softmax; T<1 sharper, T>1 flatter | Controls creativity |
| **Top-k** | Keep only the k most likely tokens | Remove the long tail |
| **Top-p (nucleus)** | Keep the smallest set whose probability sums to ≥ p | Most common default (p≈0.9–0.95) |
| **Min-p** | Keep tokens with prob ≥ min_p × max_prob | Robust at high temperature |
| **Repetition/presence/frequency penalties** | Down-weight already-used tokens | Reduce loops |
| **Beam search** | Track several candidate sequences | Translation; rare for chat |

```python
import torch
def sample(logits, temperature=0.7, top_p=0.9):
    if temperature == 0:
        return logits.argmax(-1)
    probs = torch.softmax(logits / temperature, dim=-1)
    sorted_p, idx = probs.sort(descending=True)
    cum = sorted_p.cumsum(-1)
    sorted_p[cum - sorted_p > top_p] = 0          # drop tokens past the nucleus
    sorted_p /= sorted_p.sum()
    return idx[torch.multinomial(sorted_p, 1)]
```

Inference-engineering notes:
- Sampling must be done **per request in a batch with different parameters** — engines implement batched samplers on the GPU.
- Sorting a 128K vocabulary per request per step is not free; good engines use fused, sort-free top-k/top-p kernels.
- Even "greedy" can be **non-deterministic** across batch sizes, because floating-point reductions happen in different orders. Bit-exact reproducibility needs special care ("batch-invariant" kernels).

## 2.8 Stopping and streaming

A request ends when it emits an **EOS token**, hits a **stop string**, or reaches **max_tokens**. Engines stream tokens back to the client as they're produced (Server-Sent Events over HTTP), detokenizing incrementally — careful, because one token may be half of a UTF-8 character or a word piece that changes when the next token arrives.

## 2.9 Putting it together: life of a request

```
1. HTTP request arrives with messages, sampling params
2. Apply chat template → tokenize (CPU)
3. Scheduler admits the request when KV-cache memory is available
4. Prefill: one forward pass over the prompt, KV cache filled, first token sampled → TTFT
5. Decode loop: each step, the request joins a batch with other requests,
   one token produced, streamed to the client → TPOT
6. Stop condition reached → KV cache freed (or kept for prefix caching)
7. Usage (prompt tokens, completion tokens) returned for billing/metrics
```

## Key takeaways

- Cost ≈ **2·P FLOPs per token**; KV cache ≈ **2·L·H_kv·D_head·bytes per token**.
- **Prefill is compute-bound** and sets TTFT; **decode is memory-bound** and sets TPOT.
- The KV cache trades memory for compute and often becomes *the* capacity limit.
- Batching works because decode leaves the compute units nearly idle.

## Exercises

1. Compute the KV cache size per token for a model with L=64, H_kv=8, D_head=128 in FP16 and FP8.
2. For a 70B model in BF16 on a GPU with 3.35 TB/s bandwidth, estimate the single-user upper bound on decode tokens/s.
3. Implement the generation loop by hand using `model(input_ids, past_key_values=..., use_cache=True)` in Hugging Face and compare speed with and without the cache for a 1,000-token output.
