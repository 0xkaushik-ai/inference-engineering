# Appendix C — Learning Roadmap and Reading List

## Roadmap

### Junior (months 0–6)
- [ ] Python, PyTorch basics, transformer architecture (read *Attention Is All You Need*, Karpathy's nanoGPT).
- [ ] Run models with Hugging Face; then serve with vLLM and SGLang.
- [ ] Learn TTFT/ITL/throughput/goodput; build a benchmark client; draw throughput–latency curves.
- [ ] Compute KV-cache sizes and memory budgets by hand for 5 models.
- [ ] Basic Linux, Docker, Kubernetes, Prometheus/Grafana.
- **Project:** deploy a model with an OpenAI-compatible API, streaming, metrics dashboard and a load-test report.

### Mid-level (months 6–24)
- [ ] Read the engine source: scheduler, KV-cache manager, model runner of vLLM or SGLang.
- [ ] Quantize models (FP8, AWQ, GPTQ) and evaluate them properly.
- [ ] Profile with Nsight Systems/Compute; write Triton kernels; understand FlashAttention.
- [ ] Configure and measure speculative decoding.
- [ ] Tensor parallelism on multi-GPU nodes; NCCL basics.
- **Project:** improve goodput of a production-like deployment by ≥ 2× with a written report of each change's contribution.

### Senior (24+ months)
- [ ] Multi-node serving, MoE + expert parallelism, prefill/decode disaggregation.
- [ ] Cache-aware routing, autoscaling, multi-tenancy, reliability engineering.
- [ ] Capacity planning, cost models, hardware evaluation.
- [ ] Contribute upstream to an engine or kernel library.
- [ ] Lead design reviews; mentor; partner with research on serving-friendly architectures.
- **Project:** design and defend an inference platform proposal for a new model launch: hardware, parallelism, SLOs, capacity, cost, rollout plan.

## Essential papers

**Foundations**
- Vaswani et al., *Attention Is All You Need* (2017)
- Pope et al., *Efficiently Scaling Transformer Inference* (2022) — the best single paper on inference trade-offs
- Williams et al., *Roofline: An Insightful Visual Performance Model* (2009)

**Serving systems and scheduling**
- Yu et al., *Orca: A Distributed Serving System for Transformer-Based Generative Models* (OSDI 2022) — continuous batching
- Kwon et al., *Efficient Memory Management for LLM Serving with PagedAttention* (SOSP 2023) — vLLM
- Zheng et al., *SGLang: Efficient Execution of Structured Language Model Programs* (2023/2024) — RadixAttention
- Agrawal et al., *Taming Throughput-Latency Tradeoff in LLM Inference with Sarathi-Serve* (OSDI 2024) — chunked prefill
- Zhong et al., *DistServe* (OSDI 2024); Patel et al., *Splitwise* (ISCA 2024) — disaggregation
- Qin et al., *Mooncake: A KVCache-centric Disaggregated Architecture* (2024)
- Sheng et al., *S-LoRA* (2023); Chen et al., *Punica* (2023) — multi-LoRA serving

**Attention and kernels**
- Dao et al., *FlashAttention* 1/2/3 (2022–2024)
- Ainslie et al., *GQA* (2023); Shazeer, *Fast Transformer Decoding: One Write-Head is All You Need* (MQA, 2019)
- DeepSeek-AI, *DeepSeek-V2* (MLA) and *DeepSeek-V3* technical reports (MoE, MTP, FP8, large-scale EP serving)
- Ye et al., *FlashInfer* (2025)
- Liu et al., *Ring Attention* (2023)

**Quantization**
- Frantar et al., *GPTQ* (2022)
- Lin et al., *AWQ* (2023)
- Xiao et al., *SmoothQuant* (2022)
- Ashkboos et al., *QuaRot* (2024); Liu et al., *SpinQuant* (2024)
- Micikevicius et al., *FP8 Formats for Deep Learning* (2022)

**Speculative decoding**
- Leviathan et al., *Fast Inference from Transformers via Speculative Decoding* (2023)
- Chen et al., *Accelerating LLM Decoding with Speculative Sampling* (2023)
- Cai et al., *Medusa* (2024)
- Li et al., *EAGLE*, *EAGLE-2*, *EAGLE-3* (2024–2025)

**KV-cache compression**
- Xiao et al., *StreamingLLM / Attention Sinks* (2023)
- Zhang et al., *H2O* (2023); Li et al., *SnapKV* (2024)
- Liu et al., *KIVI* (2024)

## Codebases worth reading

- vLLM — scheduler, block manager, model runner
- SGLang — RadixAttention, router, DP-attention / EP
- TensorRT-LLM — in-flight batching, kernels, plugins
- FlashInfer, FlashAttention — attention kernels
- llama.cpp — compact, readable end-to-end inference with quantization
- nanoGPT / gpt-fast — minimal, readable PyTorch inference with compile, quantization, speculation
- NVIDIA Dynamo, llm-d — distributed/disaggregated serving and KV-aware routing

## Practice ideas

1. Implement a mini inference engine (~1,000 lines): paged KV cache, continuous batching, greedy/top-p sampling, streaming HTTP. Compare with vLLM.
2. Implement speculative decoding with a small draft model by hand and verify output distribution equivalence statistically.
3. Write a trace-driven simulator of a serving cluster (arrival process, step-time model, router policies) and test routing/autoscaling policies cheaply.
4. Reproduce a published benchmark and explain every difference from the paper's numbers.
