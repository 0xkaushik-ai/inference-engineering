# Appendix A — Glossary

| Term | Definition |
|---|---|
| **Activation** | Intermediate tensor produced by a layer during the forward pass. |
| **Admission control** | Deciding whether to accept/queue/reject a request based on capacity. |
| **All-reduce** | Collective operation that sums tensors across GPUs and gives every GPU the result (used in tensor parallelism). |
| **All-to-all** | Collective where every GPU sends distinct data to every other GPU (used in expert parallelism). |
| **Arithmetic intensity** | FLOPs per byte moved from memory; determines memory- vs compute-bound. |
| **AWQ** | Activation-aware Weight Quantization; 4-bit weight PTQ method protecting salient channels. |
| **Batch size** | Number of sequences (or tokens) processed in one forward pass. |
| **BF16** | 16-bit "brain float": 8-bit exponent, 7-bit mantissa. |
| **Block table** | Per-sequence mapping from logical KV blocks to physical blocks (PagedAttention). |
| **Cache-aware routing** | Sending requests to the replica that already holds their prefix KV cache. |
| **Chunked prefill** | Splitting long prompt processing into chunks mixed with decode tokens each step. |
| **Cold start** | Time from launching a replica to serving its first request. |
| **Context parallelism** | Splitting the sequence dimension across GPUs (e.g. Ring Attention). |
| **Continuous batching** | Iteration-level scheduling: sequences join/leave the batch each step. |
| **CUDA graph** | Recorded sequence of GPU kernel launches replayed with one launch. |
| **DCGM** | NVIDIA Data Center GPU Manager; health and performance telemetry. |
| **Decode** | Autoregressive generation phase, one token per step per sequence; memory-bound. |
| **Disaggregated serving** | Running prefill and decode on separate GPU pools, transferring KV between them. |
| **Distillation** | Training a smaller model to imitate a larger one. |
| **Draft model** | Cheap model proposing tokens in speculative decoding. |
| **EAGLE / Medusa / MTP** | Speculative decoding methods using extra heads/modules on the target model. |
| **E2E latency** | Total time from request to final token. |
| **Expert parallelism (EP)** | Distributing MoE experts across GPUs. |
| **FlashAttention** | IO-aware attention kernel computing in on-chip SRAM tiles with online softmax. |
| **FP8 (E4M3/E5M2)** | 8-bit floating-point formats. |
| **GEMM** | General matrix-matrix multiply. |
| **Goodput** | Throughput counting only requests that meet the SLO. |
| **GPTQ** | Second-order PTQ method quantizing weights column by column with error compensation. |
| **GQA / MQA / MHA / MLA** | Grouped-Query / Multi-Query / Multi-Head / Multi-head Latent Attention. |
| **HBM** | High Bandwidth Memory on GPUs. |
| **ITL** | Inter-Token Latency — time between consecutive output tokens. |
| **KV cache** | Stored attention keys and values for past tokens. |
| **LoRA** | Low-Rank Adaptation; small adapter weights for fine-tuning; multi-LoRA serving batches many adapters. |
| **MBU** | Model Bandwidth Utilization: achieved / peak memory bandwidth. |
| **MFU** | Model FLOPs Utilization: achieved / peak FLOP/s. |
| **MoE** | Mixture-of-Experts: sparse layers routing each token to a subset of experts. |
| **NCCL** | NVIDIA Collective Communications Library. |
| **NVLink / NVSwitch** | High-bandwidth GPU-to-GPU interconnect / switch. |
| **Occupancy** | Fraction of GPU thread slots in use; helps hide latency. |
| **PagedAttention** | KV cache stored in fixed-size non-contiguous blocks, like virtual memory. |
| **Pipeline parallelism (PP)** | Splitting layers into stages across GPUs. |
| **Preemption** | Evicting a running sequence (recompute or swap) when KV memory is exhausted. |
| **Prefill** | Parallel processing of the prompt; compute-bound; sets TTFT. |
| **Prefix caching** | Reusing KV for shared prompt prefixes across requests. |
| **PTQ / QAT** | Post-Training Quantization / Quantization-Aware Training. |
| **RadixAttention** | SGLang's radix-tree-based prefix cache. |
| **Ridge point** | Peak FLOP/s ÷ peak bandwidth; the roofline's transition point. |
| **RoPE** | Rotary Positional Embedding. |
| **Roofline model** | Performance model bounded by compute and memory bandwidth. |
| **SLO** | Service Level Objective, e.g. p99 TTFT < 1 s. |
| **SmoothQuant** | Shifts activation outliers into weights to enable W8A8. |
| **Speculative decoding** | Draft-then-verify to generate multiple tokens per target pass, losslessly. |
| **SM** | Streaming Multiprocessor — a GPU compute unit. |
| **Tensor Core** | GPU unit for low-precision matrix multiply-accumulate. |
| **Tensor parallelism (TP)** | Splitting weight matrices across GPUs within each layer. |
| **Token** | Unit of text the model reads/writes. |
| **TPOT** | Time Per Output Token, averaged over a request's decode phase. |
| **Triton** | Python DSL for writing GPU kernels (also the name of NVIDIA's inference server — different thing). |
| **TTFT** | Time To First Token. |
| **W8A8 / W4A16** | Notation: weight bits / activation bits. |
