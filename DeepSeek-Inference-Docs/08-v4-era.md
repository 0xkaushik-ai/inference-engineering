# Chapter 8 — The V4 Era (2026)

> **Level:** Senior · **Goal:** see where DeepSeek's inference design went next: million-token contexts, compressed attention, FP4, conditional memory, and an encoder–decoder split between prefill and decode.
>
> **Scope note:** this chapter uses only what DeepSeek states in its API news posts, Hugging Face model cards and kernel READMEs (fetched 2026-12-10). We have **not** read the V4/V4.1 technical reports. Where a mechanism is described only by name, we say so rather than guessing how it works. Interpretations are marked **(our reading)**.

## 8.1 DeepSeek-V4 Preview (Apr 24, 2026)

| Model | Total params | Active params | Context |
|---|---|---|---|
| **DeepSeek-V4-Pro** | **1.6T** | **49B** | **1M** |
| **DeepSeek-V4-Flash** | **284B** | **13B** | **1M** |

Inference-relevant facts:
- **Attention:** "Token-wise compression + DSA". The model card names **Compressed Sparse Attention (CSA)** and **Heavily Compressed Attention (HCA)**.
- **Efficiency claim:** at 1M context, V4-Pro needs **27% of the per-token inference FLOPs and 10% of the KV cache** of V3.2.
- **Precision:** "FP4 + FP8 Mixed". **MoE expert parameters are FP4**, and most other parameters are FP8.
- **Modes:** Thinking / Non-Thinking (the card lists Non-think, Think High, Think Max). For Think Max the card recommends a context window of **at least 384K tokens**.
- Recommended sampling: temperature 1.0, top_p 1.0.
- The older `deepseek-chat` and `deepseek-reasoner` API names were retired after Jul 24, 2026.

**(our reading)** V3.2's DSA cut compute but not KV memory (Chapter 7). V4's compression addresses the memory side. A 10× smaller KV cache at 1M tokens is what makes million-token contexts affordable to serve. FP4 experts halve expert weight bytes again compared with FP8. That matters because MoE weight reads dominate decode memory traffic.

## 8.2 V4-Pro GA (Aug 13, 2026): pricing follows cost

- **Selectable reasoning effort** for V4-Pro and V4-Flash: *low* for simple tasks, *high* for daily agent workflows, *max* for complex tasks.
- **Off-peak rates 50% lower than peak.** This formalizes the elastic-capacity idea from Chapter 3: night-time GPUs are cheaper for DeepSeek, and pricing pushes flexible demand there.
- Native support for the OpenAI Responses API.

Reasoning effort is effectively a **user-controlled output-token budget**. Since decode is the dominant cost for reasoning models, this is one of the most direct cost levers available.

## 8.3 DeepSeek-V4.1-Flash (Sep 10, 2026): a different shape

The model card describes a significant architectural change:

| Item | Published value |
|---|---|
| Parameters | **552B** "backbone" MoE (HF metadata lists 763B total) |
| Layout | **40 layers = 20-layer causal encoder + 20-layer decoder** |
| Active parameters | **8B per token in prefill, 16B per token in decode** |
| Experts | **1 shared + 384 routed** per MoE layer, **6 routed active** per token |
| Attention | **"CSA2"**, with per-layer modes **Full**, **Reindex** or **Reuse** |
| KV cache | **FP4 main KV** (E2M1, one E4M3 scale per 16 channels), global KV ≈ **890 bytes per token**, "roughly 1/4 of DeepSeek-V4-Flash" |
| Persistent KV | **"SWA Bounded Replay"** reduces the persistent KV footprint to **~1/8** of V4-Flash |
| Memory | **Engram conditional memory: 196B parameters, sparsely accessed via token-based lookup** |
| Speculative decoding | **"DSpark speculative decoding"** |
| Reasoning effort | Integer **1–100** |
| Recommended sampling | temperature 1.0, top_p 0.95 or 1.0, max_tokens ≥ 256K |

The announcement summarizes the KV cache as using **"1/4 the HBM"** and **"1/8 the SSD storage"** of the previous generation.

### What these mean for inference **(our reading)**

- **Different active parameters for prefill and decode** (8B vs 16B) fit naturally with [prefill/decode disaggregation](../Inference-Engineering-Docs/03-senior/12-disaggregation-and-advanced-architectures.md). The prompt goes through a cheaper path, and generation uses more capacity. Input tokens become even cheaper relative to output tokens.
- **FP4 KV at ~890 bytes/token**, compared with ~69 KiB/token for V3's BF16 MLA cache, is roughly a **80× reduction per token** (the two numbers may not measure exactly the same thing; see the note below). That is what makes 1M-token sessions, and a disk cache holding far more history, practical.
- **"Bounded Replay" plus SSD figures** suggest the persistent (disk-cached) state is designed to be small and partly reconstructed on reload. That is a trade between storage and a bounded amount of recomputation.
- **Engram conditional memory** adds a large table of parameters (196B) that is **looked up** by token rather than multiplied for every token. In serving this looks more like an embedding lookup than a GEMM. DeepEP's 2026 README includes an `Engram` fetch API that returns per-layer completion hooks, which suggests these lookups are fetched over the interconnect and overlapped with compute.
- **CSA2 "Reuse" layers** suggest some layers reuse another layer's attention selection or KV, which would cut both compute and memory. We have not verified the mechanism.

> **Number note:** the FlashMLA README lists V4.1 KV layouts of **528 bytes/token (FP8)** and **288 bytes/token (FP4)**, while the model card gives **~890 bytes/token** for the global KV. These likely measure different things (per attention-layer type, or per component, versus the total). Check the technical report before using either number for capacity planning.

### Deployment notes from DeepSeek
- The model cards give vLLM and SGLang launch examples (`vllm serve "deepseek-ai/DeepSeek-V4.1-Flash"`, `python3 -m sglang.launch_server --model-path ...`). They do not give GPU counts or quantization recipes.
- DeepSeek says it will "work closely with the open-source community on V4.1-Flash inference support", and invites contact for "large-scale deployment with 2,000 GPUs + a storage cluster". So the reference deployment pairs a **GPU fleet with a storage cluster**, continuing the disk-KV design from Chapter 5.

## 8.4 Hardware shift: Blackwell and Ascend

- FlashMLA (Sep 30, 2026 release) **dropped Hopper** and **V3/V3.2/V4.0 support**. It now targets **NVIDIA SM100/SM103 (Blackwell)** and **Huawei Ascend 950**, with performance figures for both (Chapter 4).
- DeepEP has an Ascend 950 release with the "same API and full performance".
- DeepGEMM uses **UE8M0** power-of-two scale factors on Blackwell and has added FP4 and FP8×FP4 GEMMs.

**(our reading)** DeepSeek's stack has become **multi-vendor**, with the same model served on NVIDIA and Chinese accelerators. Supporting both is a large ongoing kernel effort, and it explains the investment in portable kernel languages such as TileLang.

## 8.5 The trajectory in one table

| Generation | Attention | KV per token (approx.) | Weights | Context | Main serving idea |
|---|---|---|---|---|---|
| V3 / R1 | MLA | ~69 KiB (BF16 latent) | FP8 | 128K | Large EP + PD disaggregation + disk KV |
| V3.2 | MLA + DSA (top-k) | same as V3 | FP8 | 128K | Bound attention compute |
| V4 | CSA / HCA + DSA | "10% of V3.2" at 1M | FP4 experts + FP8 | 1M | Shrink KV, FP4 experts |
| V4.1-Flash | CSA2 (Full/Reindex/Reuse), SWA bounded replay | ~890 B (FP4, global) | FP4/FP8 + Engram | ≥256K outputs advised | Encoder–decoder split, conditional memory |

## Key takeaways

- V4 targets **1M-token contexts** by compressing attention and the KV cache, and uses **FP4 for experts**.
- V4.1-Flash splits prefill (8B active) from decode (16B active) **inside the architecture**, adds 196B-parameter **conditional memory**, and stores KV in **FP4**.
- Pricing now follows cost directly: **reasoning effort** and **off-peak discounts**.
- The kernel stack moved to **Blackwell and Ascend** and dropped Hopper.

## Exercises

1. At ~890 bytes/token, how much HBM does a single 1M-token session's global KV cache need? Compare with V3's MLA in BF16.
2. Explain why different active parameter counts for prefill and decode favor disaggregated serving. How would you size the prefill and decode pools differently?
3. Read the V4.1 technical report and fill in the "(our reading)" sections with the actual mechanisms. Note where our interpretations were wrong.
