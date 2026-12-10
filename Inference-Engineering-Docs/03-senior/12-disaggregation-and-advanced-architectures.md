# Chapter 12 — Disaggregated Serving and Advanced Architectures

> **Level:** Senior · **Goal:** design serving systems for the hardest workloads: long contexts, reasoning models, agents, multimodal, and frontier-scale MoE.

## 12.1 Prefill/decode disaggregation

Prefill is compute-bound; decode is memory-bound (Chapter 2). Running both on the same GPU causes:
- **Interference**: prefills inflate decode ITL; decodes slow prefills (chunked prefill mitigates but doesn't eliminate).
- **Coupled tuning**: one parallelism/batch configuration must serve two very different workloads.

**Disaggregation** (DistServe, Splitwise, Mooncake; now in vLLM, SGLang, NVIDIA Dynamo, llm-d) runs them on **separate GPU pools**:

```
             ┌─────────────┐   KV cache transfer   ┌─────────────┐
 request ──► │ Prefill pool│ ────(NVLink/RDMA)────►│ Decode pool │ ──► tokens
             │ compute-    │                       │ memory-     │
             │ optimized   │                       │ optimized   │
             └─────────────┘                       └─────────────┘
```

Benefits:
- TTFT and ITL tuned **independently** (different TP, batch sizes, even different GPU types).
- Decode GPUs run huge, stable batches without prefill hiccups → better ITL and throughput.
- Scale each pool by its own demand (input-heavy vs output-heavy traffic).

Costs:
- **KV transfer**: e.g. 4K tokens × 320 KiB (70B) ≈ 1.3 GB per request. Needs RDMA (NIXL, Mooncake transfer engine, UCX) and layer-wise streaming to overlap with prefill.
- More complex routing, failure handling, capacity balancing (P:D ratio).
- For short prompts or small deployments, the overhead can exceed the gain — co-located serving with chunked prefill is often good enough.

When to disaggregate: large scale, strict ITL SLOs, long prompts, large MoE models (where EP decode needs very large batches).

## 12.2 KV-cache-centric architecture

At scale, the KV cache becomes a first-class distributed resource:
- **Global prefix cache**: KV blocks stored in a distributed pool (GPU HBM → CPU DRAM → SSD → remote), indexed by prefix hash.
- **Cache-aware routing**: the router knows which worker holds which prefix (via KV events) and scores workers by `overlap − load`.
- Systems: Mooncake (Kimi), NVIDIA Dynamo KV router + KV block manager, llm-d, LMCache, SGLang HiCache.

This turns "repeated context" — system prompts, documents, agent histories — from repeated compute into a storage lookup.

## 12.3 Long-context serving

At 128K–1M tokens:
- **Prefill** is quadratic in attention → seconds to minutes. Use FlashAttention, context parallelism, chunked prefill, and prefix caching for reused documents.
- **KV memory**: 1M tokens × 128 KiB ≈ 122 GiB for one request on an 8B GQA model. Use FP8 KV, offloading, MLA/hybrid-architecture models, sparse attention.
- **Decode attention** dominates step time; batch sizes collapse because each request holds so much KV.
- **Scheduling**: isolate long-context requests (separate pools or max-context-tier routing) so they don't destroy latency for short requests.
- Pricing tiers by context length exist for real cost reasons.

## 12.4 Reasoning models and agents

Reasoning models generate thousands to tens of thousands of "thinking" tokens before answering; agents call tools in loops with ever-growing context.

Implications:
- **Decode-dominated**: output tokens ≫ input tokens → decode throughput and KV capacity are king; speculative decoding (especially MTP/EAGLE) is very valuable.
- **Long-lived requests**: E2E latency of minutes; KV held for a long time → lower concurrency.
- **Agent loops**: each turn resends the transcript → **prefix caching is essential**; cache-aware routing with session affinity.
- Tool-call waits: KV sits idle while a tool runs → offload KV to CPU during the wait, reload on resume.
- **Budget controls**: reasoning effort / max thinking tokens trade quality for cost and latency.
- Metrics shift from TTFT to **time to final answer** and **tokens per task**.

## 12.5 Multimodal inference

Vision-language and audio models add an **encoder** (e.g. ViT) whose outputs become tokens:
- An image may become 256–4,000+ tokens → large prefill cost and KV size.
- **Encoder disaggregation**: run the vision encoder on separate workers / batch it independently (encoder–prefill–decode, "EPD").
- **Cache encoder outputs** by image hash (same image across turns).
- Preprocessing (image decode/resize, video frame sampling) on CPU can bottleneck; parallelize it.

Generative media (image/video diffusion, TTS) has its own patterns: compute-bound multi-step denoising, step distillation, caching across denoising steps, sequence parallelism for video.

## 12.6 Structured generation at scale

Grammar-constrained decoding needs a token mask per request per step. With 128K+ vocabularies and complex JSON schemas, CPU mask computation can exceed GPU step time. Production patterns:
- Pre-compiled grammars cached by schema hash.
- Mask computation overlapped with the GPU forward pass.
- Jump-forward decoding for deterministic spans.
- Monitoring of grammar compile time and per-step mask latency.

## 12.7 LoRA and multi-model serving

- **Multi-LoRA**: one base model, hundreds of fine-tuned adapters. Batched kernels (Punica / S-LoRA style SGMV/BGMV) apply different adapters to different requests in the same batch. Adapters are paged between GPU, CPU and storage; prefix cache keys include the adapter ID.
- **Model multiplexing**: many small models sharing GPUs, swapped on demand — fast weight loading (and GPU memory snapshots) becomes the critical path.
- **Fractional GPUs**: MIG partitions or MPS for small models with low traffic.

## 12.8 Edge and on-device inference

Phones, laptops and browsers: tight memory (4–16 GB shared), low bandwidth (50–150 GB/s), power limits.
- Aggressive quantization (4-bit, even 2–3 bit), small models (1–8B), distillation.
- Runtimes: llama.cpp/GGUF, MLX (Apple), ExecuTorch, Core ML, MLC/WebLLM (WebGPU), ONNX Runtime.
- Hybrid: small on-device model with cloud fallback; on-device draft + cloud target speculation.

## 12.9 Alternative hardware

| Hardware | Characteristic | Fit |
|---|---|---|
| NVIDIA GPUs | Most mature software ecosystem | Default |
| AMD MI300/MI350 | Large HBM, ROCm maturing quickly | Memory-heavy models, cost |
| Google TPU | Systolic arrays, large pods, JAX/XLA | Large-scale Google-stack serving |
| AWS Inferentia/Trainium | Cost-optimized, Neuron SDK | AWS-centric fleets |
| SRAM-based (Groq, Cerebras) | Enormous on-chip bandwidth → very fast per-user decode | Ultra-low-latency products |
| CPUs | Huge memory, low bandwidth | Small models, embeddings, offline |

Porting cost (kernels, quantization formats, engine support) is real — weigh it against hardware savings.

## Key takeaways

- **Disaggregate prefill and decode** when scale and SLO strictness justify KV-transfer complexity.
- The KV cache becomes a distributed, tiered, routable resource at scale.
- Reasoning/agent workloads shift the bottleneck to decode and context reuse; long contexts shift it to memory and attention.
- Multimodal, LoRA and structured output each add their own serving subsystems.

## Exercises

1. For a 70B model with 8K-token prompts at 10 req/s, compute the KV transfer bandwidth needed between prefill and decode pools. Is a 400 Gb/s NIC per node enough?
2. Design a serving topology for an agent product: 20K-token transcripts, 10 tool calls per task, 500 output tokens per turn. Which caches, routing and pools do you need?
3. Estimate the maximum number of concurrent 128K-token requests for an 8B GQA model with FP8 KV on an H200.
