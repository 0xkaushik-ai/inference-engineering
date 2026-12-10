# Inference Engineering — From Junior to Senior

A complete, chapter-by-chapter guide to **inference engineering**: the discipline of taking a trained machine-learning model (especially a Large Language Model) and serving it to real users **fast, cheaply, reliably, and at scale**.

Training makes a model *smart*. Inference engineering makes it *useful*: every token a user ever sees is produced by an inference system.

---

## How to use this guide

The chapters build on each other. Each part matches a career level:

| Level | What you should be able to do after this part |
|-------|-----------------------------------------------|
| **Junior** (Part I) | Explain how an LLM produces tokens, run a model with a serving framework, measure latency and throughput correctly, reason about GPU memory. |
| **Mid-level** (Part II) | Tune a serving stack: batching, KV-cache management, quantization, kernels, speculative decoding. Explain *why* each optimization works. |
| **Senior** (Part III) | Design multi-GPU / multi-node inference platforms, make cost/latency trade-offs, run production fleets, debug hard performance problems, and lead technical decisions. |

Each chapter ends with **Key takeaways** and **Exercises**. Do the exercises — inference engineering is learned by measuring.

---

## Table of contents

### Part I — Junior: Foundations
1. [What Is Inference Engineering?](01-junior/01-what-is-inference-engineering.md)
2. [How an LLM Generates Text: The Forward Pass, Prefill, Decode and the KV Cache](01-junior/02-how-llms-generate-text.md)
3. [Hardware Fundamentals: GPUs, Memory Bandwidth and the Roofline](01-junior/03-hardware-fundamentals.md)
4. [Your First Serving Stack: Frameworks, APIs and Sampling](01-junior/04-first-serving-stack.md)
5. [Metrics and Benchmarking Done Right](01-junior/05-metrics-and-benchmarking.md)

### Part II — Mid-level: Optimization
6. [Batching and Scheduling: Continuous Batching, PagedAttention, Chunked Prefill](02-mid/06-batching-and-scheduling.md)
7. [KV-Cache Engineering: Prefix Caching, GQA/MLA, Offloading](02-mid/07-kv-cache-engineering.md)
8. [Quantization: Weights, Activations and KV Cache](02-mid/08-quantization.md)
9. [Kernels and Compilers: FlashAttention, Fusion, CUDA Graphs](02-mid/09-kernels-and-compilers.md)
10. [Speculative Decoding and Other Decoding Accelerations](02-mid/10-speculative-decoding.md)

### Part III — Senior: Systems, Scale and Leadership
11. [Distributed Inference: Tensor, Pipeline, Expert and Data Parallelism](03-senior/11-distributed-inference.md)
12. [Disaggregated Serving and Advanced Architectures (MoE, Long Context, Reasoning Models)](03-senior/12-disaggregation-and-advanced-architectures.md)
13. [Production Platforms: Routing, Autoscaling, Multi-Tenancy, Reliability, Observability](03-senior/13-production-platforms.md)
14. [Cost, Capacity Planning and Hardware Selection](03-senior/14-cost-and-capacity-planning.md)
15. [The Senior Playbook: Debugging, Case Studies and Technical Leadership](03-senior/15-senior-playbook.md)

### Appendices
- [A. Glossary](appendix/A-glossary.md)
- [B. Formula Cheat Sheet](appendix/B-formula-cheat-sheet.md)
- [C. Learning Roadmap and Reading List](appendix/C-roadmap-and-reading-list.md)

---

## Conventions

- Numbers for hardware are approximate public spec-sheet values; always measure on your own system.
- "FP16/BF16" = 2 bytes per value, "FP8/INT8" = 1 byte, "INT4/FP4" = 0.5 byte.
- `B` = batch size, `S` = sequence length, `L` = number of layers, `d` = hidden size, `P` = parameter count.
- Code examples use Python and common open-source tools (PyTorch, vLLM, SGLang, TensorRT-LLM, Hugging Face).
