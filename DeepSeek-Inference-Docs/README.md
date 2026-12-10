# How Inference Works at DeepSeek

A chapter-by-chapter study of how DeepSeek serves its models: the model-architecture choices that make inference cheap, the production serving system for DeepSeek-V3/R1, the kernels and libraries they open-sourced, their disk-based KV cache, the economics they published, and how the design changed through V3.2 (sparse attention) and V4/V4.1.

DeepSeek is a useful case study because it is one of the few frontier labs that has **published concrete production numbers**: deployment topology, per-node throughput, cache-hit rates, daily cost and theoretical margin. That lets us check the ideas in the main guide ([Inference-Engineering-Docs](../Inference-Engineering-Docs/README.md)) against a real system.

> **Sources and accuracy.** Facts in this folder were checked against DeepSeek's own public pages on 2026-12-10 (GitHub `open-infra-index`, `FlashMLA`, `DeepEP`, `DeepGEMM`, the DeepSeek API docs and news pages, and Hugging Face model cards). See [sources.md](sources.md). Text marked **(our estimate)** is our own back-of-envelope reasoning, not a DeepSeek figure. Text marked **(from the V3 technical report)** comes from that paper. We did not read it again for this folder, so check exact values against it. DeepSeek moves fast, so check the live sources before relying on any detail.

## Table of contents

| # | Chapter | Level |
|---|---|---|
| 1 | [Overview and Timeline](01-overview-and-timeline.md) | Junior |
| 2 | [Model Architecture Through an Inference Lens: MoE, MLA, MTP, FP8](02-model-architecture-for-inference.md) | Junior → Mid |
| 3 | [The V3/R1 Production Serving System: Disaggregation and Large-Scale Expert Parallelism](03-production-serving-system.md) | Mid → Senior |
| 4 | [The Kernels and Libraries: FlashMLA, DeepEP, DeepGEMM, EPLB, 3FS](04-kernels-and-libraries.md) | Mid → Senior |
| 5 | [Context Caching on Disk](05-context-caching-on-disk.md) | Mid |
| 6 | [The Economics: Reading DeepSeek's Published Numbers](06-economics.md) | Senior |
| 7 | [DeepSeek Sparse Attention (V3.2)](07-sparse-attention-v3-2.md) | Senior |
| 8 | [The V4 Era: Compressed Attention, FP4, Engram, Encoder–Decoder](08-v4-era.md) | Senior |
| 9 | [Lessons for Inference Engineers, and Running DeepSeek Models Yourself](09-lessons-and-running-it-yourself.md) | All levels |
| — | [Sources](sources.md) | — |

## The story in one paragraph

DeepSeek designs its models together with its serving system. **MoE** (671B parameters, 37B active in V3) makes each token cheap to compute. **MLA** shrinks the KV cache so huge batches fit in memory. **FP8** halves memory traffic. **MTP** lets the model draft its own tokens for speculative decoding. In production, prefill and decode run on **separate GPU pools**. Experts are spread across **dozens to hundreds of GPUs** (EP32 for prefill, EP144 for decode), so every expert sees a large batch. Communication is hidden behind computation with **two-micro-batch overlap**. The KV cache is kept on a **distributed SSD file system (3FS)**, so repeated prompts skip prefill: 56.3% of input tokens hit the cache in their published 24-hour sample. Later generations push further: **sparse attention** (V3.2), then **compressed sparse attention, FP4 experts and FP4 KV caches, and conditional memory** (V4/V4.1), targeting 1M-token contexts on Blackwell GPUs and Huawei Ascend NPUs.
