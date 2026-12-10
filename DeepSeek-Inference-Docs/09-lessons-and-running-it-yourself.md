# Chapter 9 — Lessons for Inference Engineers, and Running DeepSeek Models Yourself

> **Level:** All · **Goal:** turn the case study into principles you can apply, and practical guidance for self-hosting DeepSeek-style models.

## 9.1 Ten lessons

1. **Co-design the model and the serving system.** MLA, routing limits, MTP and FP8 training were all choices made at model-design time that cut serving cost. Inference engineers should be involved in architecture reviews.
2. **Find the bottleneck the architecture creates, and build exactly that.** MoE sparsity requires huge batches, which requires large EP, which requires fast all-to-all, which led to DeepEP. Fine-grained FP8 led to DeepGEMM. MLA led to FlashMLA.
3. **Separate prefill and decode once you are at scale.** They have different bottlenecks, so give them different parallelism (EP32 vs EP144) and different hardware pools. V4.1 even gives them different active parameter counts.
4. **Hide communication, don't just speed it up.** Two-micro-batch overlap, a 5-stage decode pipeline, and communication that doesn't occupy SMs.
5. **Balance everything.** Attention load, dispatch load and expert load each have their own balancer. The slowest GPU sets the pace for all of them.
6. **Treat the KV cache as storage, not just memory.** A shared SSD cache served 56.3% of input tokens. A small KV cache (MLA, later FP4) is what makes this possible.
7. **Choose the operating point deliberately.** ~20 tokens/s per user with very large batches gives low cost per token. Sell faster tiers at higher prices if needed.
8. **Make pricing follow cost.** Cache-hit discounts, off-peak discounts and reasoning-effort controls each move demand toward cheaper-to-serve requests.
9. **Elastic capacity:** shrink inference at night and give the GPUs to research and training. Average fleet utilization drives cost as much as kernel speed does.
10. **Publish and measure.** DeepSeek's numbers can be checked against each other (Chapter 6). Hold your own system to the same standard with real throughput, hit rates and cost per token.

## 9.2 What not to copy blindly

- **Large EP needs scale.** EP144 decode only pays off with thousands of concurrent sequences. A small deployment with tens of users should use one node with TP/EP=8 instead.
- **A ~20 tokens/s operating point** suits a free consumer app and a cheap API. It may not suit coding agents or voice products.
- **A disk-based KV cache** needs a fast distributed file system and an RDMA network. Without them, use HBM and DRAM tiers (vLLM/SGLang hierarchical caches, LMCache, Mooncake).
- **Lease prices and margins** in the published numbers are not your costs.

## 9.3 Running DeepSeek models yourself

### Sizing the weights **(our estimate)**

| Model | Weights (approx.) | Minimum practical hardware for weights + KV |
|---|---|---|
| V3 / R1 / V3.2 (671B, FP8) | ~690 GB including non-expert layers | 1 node of 8× H200 (141 GB each) or 8× B200; or 2 nodes of 8× H100/H800 |
| V4-Flash (284B, FP4 experts + FP8) | Roughly 150–200 GB | 1 node of 4–8 high-memory GPUs (check the model card) |
| V4-Pro (1.6T, FP4 experts + FP8) | Roughly 0.9–1 TB | Multi-GPU Blackwell node(s) or multiple nodes |
| V4.1-Flash (552B backbone, plus 196B Engram) | Check the model card | Check the model card and the engine's docs |

Always add room for the KV cache and engine overhead, and confirm against the model card and your engine's docs. Kernel support (FlashMLA now targets Blackwell and Ascend) affects which GPUs are practical for the newest models.

### Engines

Both major open-source engines implement DeepSeek-style serving:
- **SGLang:** MLA kernels, DP attention, large-scale EP with DeepEP, two-batch overlap, EPLB, prefill/decode disaggregation, MTP speculation. SGLang has published large-scale reproductions of DeepSeek's design.
- **vLLM:** MLA support (FlashMLA / FlashInfer backends), data-parallel attention with expert parallelism, DeepEP and DeepGEMM integration, disaggregated prefill, MTP speculation.

Starting points (flags change between versions; check the current docs):

```bash
# Single 8-GPU node, V3-family model in FP8
vllm serve deepseek-ai/DeepSeek-V3.2 --tensor-parallel-size 8

# SGLang, single node
python3 -m sglang.launch_server --model-path deepseek-ai/DeepSeek-V3.2 --tp 8

# SGLang, DP attention + expert parallelism (multi-node; see SGLang docs for
# --enable-dp-attention, --moe-a2a-backend deepep, EPLB and PD-disaggregation flags)
python3 -m sglang.launch_server --model-path deepseek-ai/DeepSeek-V3.2 \
  --tp 16 --dp 16 --enable-dp-attention --nnodes 2 --node-rank 0 --dist-init-addr <host:port>

# V4.1-Flash, per its model card
vllm serve "deepseek-ai/DeepSeek-V4.1-Flash"
```

### A scaling path

| Stage | Setup | When |
|---|---|---|
| 1 | One node, TP8 (or EP8), MTP on, prefix caching on | Up to moderate traffic; lowest complexity |
| 2 | Several single-node replicas + cache-aware router | More traffic; keep each replica simple |
| 3 | DP attention + EP across 2–4 nodes | Big batches needed for MoE efficiency |
| 4 | Prefill/decode disaggregation + large EP decode (tens to hundreds of GPUs) + shared KV store | Very large scale, the DeepSeek-style design |

Move to the next stage only when measurements show you need it. Each stage adds operational risk.

### Checklist for self-hosting
- [ ] Use the model's recommended sampling parameters (temperature, top_p, max_tokens). Reasoning models need large `max_tokens`.
- [ ] Turn on MTP or the model's speculative decoding method, and measure the acceptance rate at your real batch sizes.
- [ ] Use the native FP8/FP4 checkpoints. Don't re-quantize without running evaluations.
- [ ] Structure prompts for prefix caching (Chapter 5).
- [ ] Watch expert load imbalance and enable EPLB-style rebalancing for EP deployments.
- [ ] Benchmark with **long outputs and long contexts**. DeepSeek's own traffic averaged ~5K tokens of context per output token.

## 9.4 Where to go next

- Main guide chapters: [Distributed inference](../Inference-Engineering-Docs/03-senior/11-distributed-inference.md), [Disaggregation](../Inference-Engineering-Docs/03-senior/12-disaggregation-and-advanced-architectures.md), [Cost and capacity](../Inference-Engineering-Docs/03-senior/14-cost-and-capacity-planning.md).
- Read the V3, V3.2, V4 and V4.1 technical reports, and the ISCA '25 paper *Insights into DeepSeek-V3*.
- Open DeepSeek's `profile-data` traces and find the overlap patterns described in Chapter 3.
