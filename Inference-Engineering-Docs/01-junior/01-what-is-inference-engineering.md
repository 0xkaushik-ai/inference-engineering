# Chapter 1 — What Is Inference Engineering?

> **Level:** Junior · **Prerequisites:** basic Python, a rough idea of what a neural network is

## 1.1 Training vs. inference

A machine-learning model has two lives:

| | Training | Inference |
|---|---|---|
| Goal | Learn the weights | Use the weights to produce outputs |
| Happens | Once (or periodically) | Millions/billions of times |
| Direction | Forward **and** backward pass | Forward pass only |
| Optimized for | Total throughput (samples/sec over weeks) | Latency, throughput, **cost per request**, reliability |
| Failure mode | Job crashes, you restart from a checkpoint | Users see errors or slow responses *right now* |
| Cost profile | Big one-time capex | Ongoing opex that grows with usage |

For popular models, the lifetime cost of **inference far exceeds the cost of training**. A model trained once for $X may cost 10×X to serve over its lifetime. That is why inference engineering is its own discipline.

## 1.2 What an inference engineer does

An inference engineer is responsible for the path:

```
User request ─► API gateway ─► Router ─► Model server ─► GPU kernels ─► tokens ─► User
```

Typical responsibilities:

1. **Serving** — deploying models behind an API (HTTP/gRPC), streaming outputs.
2. **Performance** — reducing latency (how fast one user gets an answer) and increasing throughput (how many users one GPU can handle).
3. **Efficiency / cost** — getting more tokens per dollar: batching, quantization, better kernels, better hardware choices.
4. **Scaling** — running models too big for one GPU; running fleets of thousands of GPUs.
5. **Reliability** — uptime, graceful degradation, autoscaling, capacity planning.
6. **Correctness** — making sure optimizations don't silently degrade model quality.
7. **Observability** — knowing what the system is doing at every layer.

It sits at the intersection of **ML**, **systems/distributed computing**, **GPU programming**, and **SRE/production engineering**.

## 1.3 The three fundamental tensions

Almost every decision in inference engineering is a trade-off among three things:

```
              Latency
               /\
              /  \
             /    \
            /______\
     Throughput    Cost
   (and quality is the hidden 4th axis)
```

- **Latency vs. throughput:** Batching more requests together raises throughput (more tokens/sec per GPU) but each user waits a little longer.
- **Throughput vs. cost:** More GPUs = more throughput but more money. Better utilization = more throughput for the same money.
- **Quality vs. everything:** Quantization, smaller models, and aggressive approximations make things faster and cheaper, but may reduce accuracy.

A good inference engineer can state, for any system: *"We are optimizing for X subject to constraints Y and Z."* For example: "Maximize tokens/sec per GPU subject to p99 time-to-first-token < 500 ms and no measurable quality loss on our eval suite."

## 1.4 Why LLM inference is special

Classic ML inference (image classifier, recommender) is usually: one input → one forward pass → one output. LLM inference is different:

1. **Autoregressive generation** — the model produces one token at a time, and each token requires a full forward pass through the model. A 500-token answer = ~500 sequential forward passes.
2. **Variable length** — inputs range from 10 to 1,000,000 tokens; outputs from 1 to tens of thousands. Requests are wildly heterogeneous.
3. **State** — the model keeps a growing per-request memory (the **KV cache**) that can be larger than the model itself.
4. **Huge models** — billions to trillions of parameters; often won't fit on a single GPU.
5. **Memory-bound** — generation speed is usually limited by how fast you can read weights from memory, not by how fast you can compute.
6. **Streaming UX** — users watch tokens appear, so *time to first token* and *smoothness* both matter.

We will unpack each of these in the following chapters.

## 1.5 A mental model of the stack

```
┌──────────────────────────────────────────────────────────┐
│ Product / Application (chat app, agent, RAG pipeline)    │
├──────────────────────────────────────────────────────────┤
│ API layer: OpenAI-compatible HTTP, auth, rate limiting   │
├──────────────────────────────────────────────────────────┤
│ Routing / load balancing (cache-aware, LoRA-aware)       │
├──────────────────────────────────────────────────────────┤
│ Inference engine: vLLM, SGLang, TensorRT-LLM, TGI ...    │
│  - scheduler (batching), KV-cache manager, sampler       │
├──────────────────────────────────────────────────────────┤
│ Model runtime: PyTorch / TensorRT / custom graph         │
├──────────────────────────────────────────────────────────┤
│ Kernels: FlashAttention, GEMMs (cuBLAS/CUTLASS), NCCL    │
├──────────────────────────────────────────────────────────┤
│ Hardware: GPU (HBM, SMs, Tensor Cores), NVLink, network  │
└──────────────────────────────────────────────────────────┘
```

Junior engineers mostly work in the top four layers. Mid-level engineers reach into the engine and kernels. Senior engineers own decisions across the entire stack, including hardware.

## 1.6 Vocabulary you need on day one

| Term | Meaning |
|---|---|
| **Token** | A chunk of text (≈ ¾ of an English word on average). Models read and write tokens. |
| **Prompt / input** | Tokens sent to the model. |
| **Completion / output** | Tokens generated by the model. |
| **Prefill** | Processing the whole prompt in one parallel pass. |
| **Decode** | Generating output tokens one at a time. |
| **KV cache** | Saved attention keys/values so past tokens don't need recomputing. |
| **TTFT** | Time To First Token — latency until the first output token. |
| **TPOT / ITL** | Time Per Output Token / Inter-Token Latency — gap between streamed tokens. |
| **Throughput** | Tokens (or requests) processed per second, usually per GPU. |
| **Batch** | Multiple requests processed together in one forward pass. |
| **Quantization** | Storing numbers with fewer bits (e.g. 16 → 8 or 4) to save memory and time. |

## 1.7 A tiny first example

Run a model the naive way with Hugging Face Transformers:

```python
import time, torch
from transformers import AutoTokenizer, AutoModelForCausalLM

name = "Qwen/Qwen2.5-0.5B-Instruct"   # small enough for a laptop GPU or CPU
tok = AutoTokenizer.from_pretrained(name)
model = AutoModelForCausalLM.from_pretrained(name, torch_dtype=torch.bfloat16, device_map="auto")

prompt = "Explain what a GPU is in one paragraph."
inputs = tok(prompt, return_tensors="pt").to(model.device)

t0 = time.perf_counter()
out = model.generate(**inputs, max_new_tokens=128, do_sample=False)
dt = time.perf_counter() - t0

n_new = out.shape[1] - inputs["input_ids"].shape[1]
print(tok.decode(out[0], skip_special_tokens=True))
print(f"{n_new} tokens in {dt:.2f}s  ->  {n_new/dt:.1f} tokens/s")
```

This works, but it handles one request at a time, wastes memory, and doesn't stream. Everything in the rest of this guide is about how to do dramatically better — typically **10–100× more throughput** on the same hardware.

## 1.8 Career shape

| Level | Typical scope |
|---|---|
| Junior | Deploy and benchmark models with existing frameworks; fix config issues; write load tests; read dashboards. |
| Mid | Tune and extend engines; implement quantization/speculation; profile kernels; own a service end-to-end. |
| Senior | Architect fleets; choose hardware; design scheduling/routing/disaggregation; set SLOs and cost targets; mentor; make build-vs-buy calls. |
| Staff+ | Multi-year strategy, co-design with model/research teams and hardware vendors. |

## Key takeaways

- Inference is the forward pass, repeated at massive scale; its cost dominates the lifetime cost of a successful model.
- Every decision trades off **latency, throughput, cost and quality**.
- LLM inference is hard because it is **autoregressive, stateful, variable-length and memory-bound**.

## Exercises

1. Run the example above. Record tokens/sec. Then change `max_new_tokens` to 512 — does tokens/sec change? Why might it?
2. Run it on CPU vs. GPU and compare.
3. Write down, in one sentence each, what "latency" and "throughput" mean for a chat application.
