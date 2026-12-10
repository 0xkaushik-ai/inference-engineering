<div align="center">

# Inference Engineering

**A complete, open guide to serving large language models fast, cheaply and reliably: from your first `vllm serve` to designing GPU fleets. Plus a source-checked case study of how DeepSeek runs inference at scale, and a hands-on embeddings course with 27 runnable Python scripts.**

![Chapters](https://img.shields.io/badge/chapters-39-blue)
![Scripts](https://img.shields.io/badge/runnable%20scripts-27%20passing-brightgreen)
![Levels](https://img.shields.io/badge/levels-junior%20→%20senior-success)
![Format](https://img.shields.io/badge/format-Markdown-lightgrey)
![Updated](https://img.shields.io/badge/updated-Dec%202026-orange)

</div>

---

## What is inference engineering?

Training makes a model smart. **Inference engineering makes it useful.** Every token a user sees comes from an inference system. For a successful model, serving usually costs more over its lifetime than training it.

Inference engineering combines ML, GPU programming, distributed systems and production SRE. It answers questions like these:

- Why does my GPU sit at 5% of its compute capacity while generating text?
- How many users can one H100 serve for a 70B model, and at what latency?
- Should I quantize, add GPUs, enable speculative decoding, or split prefill and decode?
- What does a million output tokens actually cost me?

This repository teaches you to answer them **from first principles and with measurements**.

---

## What's inside

```
.
├── Inference-Engineering-Docs/     ← Part A: the full course (15 chapters + 3 appendices)
│   ├── 01-junior/                    foundations
│   ├── 02-mid/                       optimization
│   ├── 03-senior/                    systems, scale, leadership
│   └── appendix/                     glossary, formulas, reading list
│
├── DeepSeek-Inference-Docs/        ← Part B: case study (9 chapters, source-checked)
│
└── Embeddings-Course/              ← Part C: hands-on course (15 chapters + 27 runnable scripts)
    ├── 01-junior/  02-mid/  03-senior/
    └── code/                         every concept has a script you can run on a laptop CPU
```

### Part A — [Inference Engineering: From Junior to Senior](Inference-Engineering-Docs/README.md)

| Level | Chapter | You will learn |
|---|---|---|
| 🟢 Junior | [1. What Is Inference Engineering?](Inference-Engineering-Docs/01-junior/01-what-is-inference-engineering.md) | The role, the stack, and the trade-off between latency, throughput and cost |
| 🟢 Junior | [2. How LLMs Generate Text](Inference-Engineering-Docs/01-junior/02-how-llms-generate-text.md) | Tokens, prefill vs. decode, the KV cache, sampling |
| 🟢 Junior | [3. Hardware Fundamentals](Inference-Engineering-Docs/01-junior/03-hardware-fundamentals.md) | GPUs, HBM bandwidth, the roofline model, MFU/MBU |
| 🟢 Junior | [4. Your First Serving Stack](Inference-Engineering-Docs/01-junior/04-first-serving-stack.md) | vLLM, SGLang, TensorRT-LLM, OpenAI-compatible APIs, structured output |
| 🟢 Junior | [5. Metrics and Benchmarking](Inference-Engineering-Docs/01-junior/05-metrics-and-benchmarking.md) | TTFT, ITL, goodput, percentiles, realistic load tests |
| 🟡 Mid | [6. Batching and Scheduling](Inference-Engineering-Docs/02-mid/06-batching-and-scheduling.md) | Continuous batching, PagedAttention, chunked prefill, preemption |
| 🟡 Mid | [7. KV-Cache Engineering](Inference-Engineering-Docs/02-mid/07-kv-cache-engineering.md) | GQA/MLA, prefix caching, offloading, eviction |
| 🟡 Mid | [8. Quantization](Inference-Engineering-Docs/02-mid/08-quantization.md) | FP8, INT4, FP4, AWQ, GPTQ, SmoothQuant, evaluating quality |
| 🟡 Mid | [9. Kernels and Compilers](Inference-Engineering-Docs/02-mid/09-kernels-and-compilers.md) | FlashAttention, kernel fusion, CUDA graphs, Triton, profiling |
| 🟡 Mid | [10. Speculative Decoding](Inference-Engineering-Docs/02-mid/10-speculative-decoding.md) | Draft models, EAGLE, Medusa, MTP, when it helps and when it hurts |
| 🔴 Senior | [11. Distributed Inference](Inference-Engineering-Docs/03-senior/11-distributed-inference.md) | Tensor, pipeline, data and expert parallelism; MoE |
| 🔴 Senior | [12. Disaggregation and Advanced Architectures](Inference-Engineering-Docs/03-senior/12-disaggregation-and-advanced-architectures.md) | Separate prefill/decode pools, long context, reasoning, multimodal, LoRA |
| 🔴 Senior | [13. Production Platforms](Inference-Engineering-Docs/03-senior/13-production-platforms.md) | Routing, autoscaling, serving many customers, reliability, observability |
| 🔴 Senior | [14. Cost and Capacity Planning](Inference-Engineering-Docs/03-senior/14-cost-and-capacity-planning.md) | $/token, capacity models, choosing hardware, build vs. buy |
| 🔴 Senior | [15. The Senior Playbook](Inference-Engineering-Docs/03-senior/15-senior-playbook.md) | Debugging method, 6 case studies, review checklist, leading a team |
| 📎 | [Appendix A: Glossary](Inference-Engineering-Docs/appendix/A-glossary.md) · [B: Formula Cheat Sheet](Inference-Engineering-Docs/appendix/B-formula-cheat-sheet.md) · [C: Roadmap & Reading List](Inference-Engineering-Docs/appendix/C-roadmap-and-reading-list.md) | |

### Part B — [How Inference Works at DeepSeek](DeepSeek-Inference-Docs/README.md)

One of the few frontier labs to publish real production numbers: deployment topology, per-node throughput, cache-hit rates, daily cost and margin. Facts were checked against DeepSeek's own published sources on 2026-12-10.

| # | Chapter | Highlights |
|---|---|---|
| 1 | [Overview and Timeline](DeepSeek-Inference-Docs/01-overview-and-timeline.md) | From V2 to V4.1, and why DeepSeek is worth studying |
| 2 | [Model Architecture for Inference](DeepSeek-Inference-Docs/02-model-architecture-for-inference.md) | MoE 671B/37B, MLA (≈69 KiB KV per token), MTP, native FP8 |
| 3 | [Production Serving System](DeepSeek-Inference-Docs/03-production-serving-system.md) | Separate prefill/decode pools, EP32 prefill / EP144 decode, overlap, 3 load balancers |
| 4 | [Kernels and Libraries](DeepSeek-Inference-Docs/04-kernels-and-libraries.md) | FlashMLA, DeepGEMM, DeepEP, EPLB, 3FS |
| 5 | [Context Caching on Disk](DeepSeek-Inference-Docs/05-context-caching-on-disk.md) | 56.3% of input tokens served from an SSD KV cache |
| 6 | [The Economics](DeepSeek-Inference-Docs/06-economics.md) | $87k/day, ≈$0.11 per 1M tokens, what the "545% margin" really means |
| 7 | [Sparse Attention (V3.2)](DeepSeek-Inference-Docs/07-sparse-attention-v3-2.md) | Learned top-k attention and a 50%+ price cut |
| 8 | [The V4 Era](DeepSeek-Inference-Docs/08-v4-era.md) | 1M context, FP4 experts and KV, encoder–decoder split, Engram memory |
| 9 | [Lessons and Running It Yourself](DeepSeek-Inference-Docs/09-lessons-and-running-it-yourself.md) | Ten lessons, hardware sizing, vLLM/SGLang commands |
| — | [Sources](DeepSeek-Inference-Docs/sources.md) | Every primary source used |

### Part C — [Embeddings: A Hands-On Course](Embeddings-Course/README.md)

Learn embeddings by running code. Each concept is followed by a short Python script that runs on a laptop CPU with free models and no API keys. All 27 scripts were run, and each chapter shows the real output.

| Level | Chapter | You will build |
|---|---|---|
| 🟢 Junior | [1. What Are Embeddings?](Embeddings-Course/01-junior/01-what-are-embeddings.md) | king − man + woman by hand; plot real embeddings |
| 🟢 Junior | [2. Similarity Math](Embeddings-Course/01-junior/02-similarity-math.md) | Cosine, dot product and distance from scratch |
| 🟢 Junior | [3. From Words to Sentences](Embeddings-Course/01-junior/03-from-words-to-sentences.md) | Tokenization → transformer → pooling, rebuilt by hand |
| 🟢 Junior | [4. Using Embedding Models](Embeddings-Course/01-junior/04-using-embedding-models.md) | Truncation, batching, comparing models |
| 🟢 Junior | [5. Semantic Search From Scratch](Embeddings-Course/01-junior/05-semantic-search.md) | A 20-line search engine vs BM25 |
| 🟡 Mid | [6. Vector Search at Scale](Embeddings-Course/02-mid/06-vector-search-at-scale.md) | FAISS: exact vs HNSW vs IVF vs PQ |
| 🟡 Mid | [7. Measuring Retrieval Quality](Embeddings-Course/02-mid/07-retrieval-evaluation.md) | Recall@k, MRR, nDCG from scratch |
| 🟡 Mid | [8. RAG: Chunking, Hybrid, Reranking](Embeddings-Course/02-mid/08-rag-chunking-hybrid-reranking.md) | BM25 + dense fusion and a cross-encoder |
| 🟡 Mid | [9. Fine-Tuning Embeddings](Embeddings-Course/02-mid/09-fine-tuning-embeddings.md) | Teach a model your jargon (hit@1 0.33 → 1.00) |
| 🟡 Mid | [10. Compression](Embeddings-Course/02-mid/10-compression-quantization-matryoshka.md) | int8 and binary vectors, rescoring, Matryoshka |
| 🔴 Senior | [11. Serving Embedding Models](Embeddings-Course/03-senior/11-serving-embedding-models.md) | FastAPI server with micro-batching and caching |
| 🔴 Senior | [12. Vector Databases in Production](Embeddings-Course/03-senior/12-vector-databases-in-production.md) | Filtering, updates, model versioning |
| 🔴 Senior | [13. Multimodal and Advanced](Embeddings-Course/03-senior/13-multimodal-and-advanced-embeddings.md) | CLIP image search, late interaction |
| 🔴 Senior | [14. Cost, Scale and System Design](Embeddings-Course/03-senior/14-cost-scale-and-system-design.md) | Capacity and cost calculator |
| 🔴 Senior | [15. Capstone Project](Embeddings-Course/03-senior/15-capstone-project.md) | A complete, evaluated retrieval system |

**Quick start:** `cd Embeddings-Course && pip install -r requirements.txt && cd code && python ch05_semantic_search.py`

---

## Reading paths

| You are… | Start here | Then |
|---|---|---|
| **New to LLM serving** | Part A, chapters 1 → 5 | Do the exercises; benchmark a real server |
| **Running a model in production** | Chapters 5, 6, 7, 13 | Chapters 8 and 10 for quick wins |
| **Optimizing performance** | Chapters 3, 9, 6 | Chapters 8, 10, 11 |
| **Designing a platform or planning capacity** | Chapters 11–15 | All of Part B |
| **Curious how DeepSeek is so cheap** | Part B, chapters 2, 3, 6 | Part A chapters 7 and 11 for background |
| **Building search or RAG** | Part C, chapters 5–8 | Chapters 10–12 |
| **Learning by coding** | Part C from chapter 1, running every script | Capstone (Part C, chapter 15) |
| **Preparing for interviews** | Appendix B formulas + Chapter 15 | Chapter-end exercises |

---

## The five ideas everything else builds on

1. **Prefill is compute-bound; decode is memory-bound.** Prompt processing runs in parallel. Generation goes one token at a time and is limited by reading weights from memory.
2. **Batching is the main optimization.** Reading the weights once for 64 users costs about the same as for one user.
3. **The KV cache is the scarce resource.** `KV bytes/token = 2 × layers × KV heads × head dim × bytes`. It often limits concurrency more than the weights do.
4. **Measure goodput, not throughput.** Report tokens/s that *meet the SLO*, at percentiles, under realistic load.
5. **Cost per token = hardware cost ÷ goodput × (1 / utilization).** Model choice and fleet utilization usually beat kernel tuning.

---

## How each chapter is structured

- **Level and goal** at the top
- First-principles explanation with **worked numbers** you can check by hand
- **Code and commands** (Python, PyTorch, vLLM, SGLang, Triton, Nsight)
- **Tables** of trade-offs, symptoms and causes
- **Key takeaways** and **exercises** at the end

---

## Accuracy notes

- Hardware figures are approximate public spec values; always measure on your own system.
- Engine flags (vLLM, SGLang, TensorRT-LLM) change often; check the current docs before copying commands.
- In Parts A and B, code samples are illustrative and have **not** all been run end to end. In Part C, every script was run and `python Embeddings-Course/tools/run_all.py` checks them all.
- In Part B, values not stated by DeepSeek are marked **(our estimate)** or **(our reading)**.

Found an error or something out of date? Please open an issue or a pull request.

---

## Contributing

Contributions are welcome:

1. Fork the repository and create a branch.
2. Keep the existing chapter structure (goal → explanation → takeaways → exercises).
3. Cite primary sources for any new numbers.
4. Open a pull request describing what changed and why.

Especially valuable: tested benchmark results, answer keys for the exercises, diagrams, and updates for new engines and hardware.

---

## Disclaimer

This is an independent educational resource. It is not affiliated with or endorsed by DeepSeek, NVIDIA, AMD, the vLLM or SGLang projects, or any other company or project mentioned. All trademarks belong to their owners.

<div align="center">

**If this helped you, consider giving the repository a ⭐**

</div>
