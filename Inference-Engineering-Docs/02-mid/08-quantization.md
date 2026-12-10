# Chapter 8 — Quantization

> **Level:** Mid · **Goal:** use fewer bits per number to cut memory, raise throughput and lower cost — without breaking the model.

## 8.1 Why quantization works for inference

- **Decode is memory-bound** → halving bytes per weight ≈ doubles decode speed at small batch sizes.
- **Smaller weights** → more memory for KV cache → bigger batches → more throughput.
- **Lower-precision Tensor Cores** (FP8, INT8, FP4) → 2–4× more FLOPs for compute-bound prefill.
- **Fewer GPUs** per model → less inter-GPU communication, lower cost.

## 8.2 Number formats

| Format | Bits | Notes |
|---|---|---|
| FP32 | 32 | Training master weights; never serve in it |
| BF16 | 16 | 8-bit exponent (FP32 range), 7-bit mantissa; default serving precision |
| FP16 | 16 | 5-bit exponent; more precision, overflow risk |
| FP8 E4M3 | 8 | Inference weights/activations (Hopper+, MI300+) |
| FP8 E5M2 | 8 | More range; gradients / sometimes KV |
| INT8 | 8 | Integer with scale; well supported since Turing/Ampere |
| INT4 | 4 | Weight-only, with group-wise scales |
| FP4 (NVFP4, MXFP4) | 4 | Blackwell-native; micro-scaled blocks (16 or 32 values share a scale) |

### The basic quantization equation

```
q = round(x / s) + z           (quantize)
x ≈ s · (q − z)                (dequantize)
```

- `s` = scale, `z` = zero point (0 for symmetric quantization).
- **Granularity** of `s`: per-tensor → per-channel → per-group (e.g. every 128 weights) → per-block (micro-scaling, 16–32 values). Finer = more accurate, small metadata overhead.

## 8.3 What to quantize

| Scheme | Notation | Speeds up | Typical tools |
|---|---|---|---|
| Weight-only INT4/INT8 | W4A16, W8A16 | Decode (memory-bound) | AWQ, GPTQ, bitsandbytes, GGUF (llama.cpp) |
| Weights + activations FP8 | W8A8-FP8 | Decode and prefill | FP8 via llm-compressor, TensorRT Model Optimizer |
| Weights + activations INT8 | W8A8-INT8 | Decode and prefill (Ampere) | SmoothQuant |
| FP4 weights + activations | W4A4 (NVFP4/MXFP4) | Everything, on Blackwell | TensorRT Model Optimizer, llm-compressor |
| KV cache | FP8/INT8/INT4 KV | Decode attention, capacity | Engine flag (Ch. 7) |

**Weight-only** dequantizes weights to BF16 inside the GEMM kernel; compute stays in 16-bit. Great at small batches, less benefit at large batches where you become compute-bound (the dequantization work can even slow it down).

**Weight + activation (W8A8 / W4A4)** runs the matmul on low-precision Tensor Cores: gains in both regimes.

**Rule of thumb today:** on Hopper/MI300, **FP8 W8A8** is the default "near-lossless" choice; on Blackwell, evaluate **NVFP4/MXFP4**; on older or consumer GPUs, **INT4 weight-only (AWQ/GPTQ)**.

## 8.4 The outlier problem

LLM activations contain rare **outlier channels** with magnitudes 100× larger than the rest. A single per-tensor scale either clips the outliers (big error) or wastes resolution on everyone else. Solutions:

- **Finer granularity** (per-token activation scales, per-channel weight scales, block scales).
- **SmoothQuant**: mathematically migrate scale from activations to weights: `Y = (X·diag(s)⁻¹)·(diag(s)·W)`. Activations become easier to quantize; weights absorb it.
- **Rotation methods** (QuaRot, SpinQuant): multiply by orthogonal (e.g. Hadamard) matrices to spread outliers across channels; the rotation cancels mathematically.
- **Mixed precision**: keep sensitive layers (often first/last layers, LM head, some attention projections) in higher precision.

## 8.5 Post-Training Quantization (PTQ) algorithms

| Method | Idea |
|---|---|
| **Round-to-nearest (RTN)** | Just round with good scales. Works well for FP8; poor for INT4. |
| **GPTQ** | Quantize weights column by column, using second-order (Hessian) info from calibration data to adjust remaining weights and compensate error. |
| **AWQ** | Protect the ~1% "salient" weight channels (identified by activation magnitude) by scaling them up before quantization. Fast and robust. |
| **SmoothQuant** | Enables W8A8 by balancing activation/weight ranges. |
| **QAT / quantization-aware fine-tuning** | Train (briefly) with simulated quantization; best quality at 4 bits and below. Some models now ship natively trained/released in FP8 or 4-bit formats. |

PTQ needs a **calibration dataset** (a few hundred samples). Use data resembling your production traffic (chat, code, your language) — calibration on generic English text can hurt code or multilingual quality.

### Example: FP8 with llm-compressor

```python
from llmcompressor import oneshot
from llmcompressor.modifiers.quantization import QuantizationModifier

recipe = QuantizationModifier(targets="Linear", scheme="FP8_DYNAMIC", ignore=["lm_head"])
oneshot(model="meta-llama/Llama-3.1-8B-Instruct", recipe=recipe,
        output_dir="Llama-3.1-8B-Instruct-FP8-dynamic")
```

```bash
vllm serve ./Llama-3.1-8B-Instruct-FP8-dynamic --kv-cache-dtype fp8
```

(`FP8_DYNAMIC` = static per-channel weight scales + dynamic per-token activation scales; no calibration data needed.)

## 8.6 Evaluating quantized models

Never trust "it looks fine". Evaluate:

1. **Benchmarks relevant to you**: MMLU/MMLU-Pro (knowledge), GSM8K/MATH (reasoning — very sensitive to quantization), HumanEval/LiveCodeBench (code), long-context (RULER), multilingual, instruction following (IFEval).
2. **Distributional metrics**: perplexity on held-out data; **KL divergence** between baseline and quantized next-token distributions; token "flip rate" (how often greedy top-1 differs).
3. **Your product evals**: golden sets, LLM-as-judge pairwise comparisons, tool-call success rates.
4. **A/B in production** with guardrails before a full rollout.

Typical results (vary by model): FP8 W8A8 ≈ within ~0.5–1% of BF16; INT4 weight-only (AWQ/GPTQ) ≈ 1–3% drop; naive INT4 W4A4 can be much worse without rotations/QAT. **Reasoning and long-generation tasks degrade first** because small errors compound over thousands of tokens.

## 8.7 Performance expectations

- Decode at small batch: W4A16 ≈ up to 2.5–3.5× vs BF16; W8A8 FP8 ≈ 1.6–1.9×.
- Prefill / large batch: FP8 ≈ 1.3–1.8× vs BF16; weight-only INT4 ≈ little gain or even slower.
- Capacity: FP8 halves weight memory, freeing room for KV cache — often the bigger win for throughput.

Real speedup depends on having **good kernels** for your format on your GPU (Marlin/Machete for INT4 mixed-precision on NVIDIA, CUTLASS FP8, etc.). A format without fast kernels is just slow compression.

## 8.8 Other compression techniques

- **Pruning / sparsity**: 2:4 structured sparsity has hardware support, but quality-preserving sparse LLMs are hard; rarely used in production LLMs today.
- **Distillation**: train a smaller "student" to mimic a large "teacher" — often a bigger win than any quantization (an 8B distilled model vs. a 70B one is ~9× cheaper).
- **Low-rank / weight sharing**: niche.

## 8.9 Decision guide

```
Is quality loss tolerable at all?
 └─ No  → BF16 + FP8 KV only after eval
 └─ Yes →
     GPU supports FP8 (H100/H200/MI300/L40S/Ada)? → FP8 W8A8 (+ FP8 KV)  ← start here
     Blackwell?                                   → evaluate NVFP4 / MXFP4
     Older GPU / memory-starved / edge?           → INT4 weight-only (AWQ / GPTQ / GGUF)
     Still too big/slow?                          → smaller or distilled model
```

## Key takeaways

- Quantization speeds up memory-bound decode and frees memory for KV cache.
- FP8 is the near-lossless default on modern accelerators; 4-bit needs careful algorithms and evaluation.
- Outliers are the core difficulty; SmoothQuant, rotations and fine-grained scales address them.
- Gate every quantized model with task-relevant evals, especially reasoning and long-context.

## Exercises

1. Quantize an 8B model to FP8 and to INT4 AWQ. Measure memory, decode tokens/s at batch 1 and 64, and GSM8K accuracy for each.
2. Compute the KL divergence between BF16 and INT4 next-token distributions on 1,000 prompts.
3. Explain why W4A16 helps less at batch 256 than at batch 1.
