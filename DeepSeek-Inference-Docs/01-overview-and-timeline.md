# Chapter 1 — Overview and Timeline

> **Level:** Junior · **Goal:** know who DeepSeek is, which models matter for inference, and why their system is worth studying.

## 1.1 Why study DeepSeek's inference

1. **Very low prices.** DeepSeek's API prices have been far below most frontier competitors. Those prices are only sustainable with a very efficient serving system.
2. **Unusual openness.** DeepSeek released the model weights, the core kernels (FlashMLA, DeepEP, DeepGEMM), a load balancer (EPLB), a file system (3FS), profiling traces, and a production overview with real cost and throughput numbers.
3. **Constrained hardware.** V3/R1 were served on **NVIDIA H800** GPUs. The H800 is an export-compliant Hopper part whose NVLink bandwidth is reduced compared with the H100. Many of DeepSeek's design choices work around slow GPU-to-GPU links. Later kernels also target **Huawei Ascend** NPUs.
4. **Co-design.** Architecture decisions such as MLA, MoE routing limits and MTP were made with serving cost in mind. This is the clearest public example of model and serving teams designing together.

## 1.2 Timeline of inference-relevant milestones

| Date | Milestone | Why it matters for inference |
|---|---|---|
| 2024 (V2) | Multi-head Latent Attention (MLA) and the DeepSeekMoE design introduced | KV cache shrinks dramatically, and MoE makes tokens cheap |
| Sep 2024 | Fire-Flyer AI-HPC paper (SC24) | Hardware/software co-design of their cluster |
| Dec 2024 | **DeepSeek-V3**: 671B total / 37B active MoE, FP8 training, MTP | The model behind most of this folder |
| Jan 2025 | **DeepSeek-R1** reasoning model (same base architecture) | Long outputs make serving decode-heavy |
| Feb 24–28, 2025 | **Open-Source Week**: FlashMLA, DeepEP, DeepGEMM, DualPipe + EPLB + profile data, 3FS + smallpond | The building blocks of their serving stack |
| Feb/Mar 2025 | **"Day 6": V3/R1 Inference System Overview** | Published topology, throughput, cache hits, cost and margin |
| Apr 2025 | "The Path to Open-Sourcing the DeepSeek Inference Engine" | Their engine is an early **vLLM fork**. They contribute upstream rather than open-sourcing it whole |
| May 2025 | ISCA '25 paper: *Insights into DeepSeek-V3: Scaling Challenges and Reflections on Hardware for AI Architectures* | Lessons and hardware wish-list |
| Sep 29, 2025 | **DeepSeek-V3.2-Exp** with **DeepSeek Sparse Attention (DSA)** | Long-context cost cut; API prices dropped "50%+" |
| Dec 1, 2025 | **DeepSeek-V3.2** (official) and V3.2-Speciale | DSA becomes the production default |
| Apr 24, 2026 | **DeepSeek-V4 Preview**: V4-Pro (1.6T/49B) and V4-Flash (284B/13B), 1M context | Compressed sparse attention, FP4 experts |
| Aug 13, 2026 | V4-Pro GA: selectable reasoning effort, off-peak pricing 50% lower | Pricing that follows the cost of serving |
| Sep 10, 2026 | **DeepSeek-V4.1-Flash**: causal encoder–decoder MoE, Engram memory, FP4 KV | Smaller KV again: "1/4 the HBM", "1/8 the SSD" |
| Sep 30, 2026 | FlashMLA drops Hopper support and targets Blackwell (SM100/SM103) and Ascend 950 | Hardware generation shift |

## 1.3 The big picture of their serving stack (V3/R1 era)

```
         Web / App / API traffic
                    │
            Gateway + router
                    │
   ┌────────────────┴─────────────────┐
   ▼                                  ▼
PREFILL pool                      DECODE pool
(units of 4 nodes = 32 H800s)     (units of 18 nodes = 144 H800s)
 attention: data parallel (DP32)   attention: data parallel (DP144)
 experts: expert parallel (EP32)   experts: expert parallel (EP144)
 dual micro-batch overlap          5-stage pipeline overlap
   │                                  ▲
   └──── KV cache handed over ────────┘
                    │
          KV cache on SSD (3FS)  ◄── repeated prefixes skip prefill
```

Engine: a heavily customized **early fork of vLLM**. Kernels: **FlashMLA** for attention, **DeepGEMM** for FP8 matrix multiplies, and **DeepEP** for expert all-to-all communication.

## 1.4 How to read this folder

- If you are new to inference, read chapters 1–3 of the main guide first: [How LLMs generate text](../Inference-Engineering-Docs/01-junior/02-how-llms-generate-text.md) and [Hardware fundamentals](../Inference-Engineering-Docs/01-junior/03-hardware-fundamentals.md).
- Chapters 2–5 here explain the parts. Chapter 6 checks the published numbers. Chapters 7–8 cover newer generations. Chapter 9 turns it into lessons and practical instructions.

## Key takeaways

- DeepSeek is a rare frontier lab that published real production inference numbers.
- Its efficiency comes from designing the model and serving system together, under constrained interconnect bandwidth.
- The architecture has moved from V3 (MoE + MLA + FP8) to V3.2 (sparse attention) to V4/V4.1 (compressed attention, FP4, conditional memory, 1M context).
